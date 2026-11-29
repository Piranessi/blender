# SPDX-License-Identifier: GPL-2.0-or-later
"""
bl_claude.loop: act, glance, keep or undo.

The way a person sculpts: use one big tool, look, decide. Each call hands back a small
picture (a PNG path to read), not numbers to reason about.

    review(ob)                      -> inspection sheet: all sides plus a close-up of every part
    glance(ob)                      -> picture of the object as it is
    attempt(ob, action, label)      -> runs action(ob); picture = before | after | close-up
    keep() / undo()                 -> decide about the last attempt
    sheet(ob, {"a": fn, "b": fn})   -> picture = base | a | b ...; then pick("a") or pick(None)

Seeing detail: every call takes focus= (a point, or the name of a recipe part such as "head")
and radius=, which frames the picture on that spot instead of the whole object.

Reference photos: set_reference([paths]) once, and every picture starts with the reference(s)
on the left, so each glance is a comparison. Several references are fine (mixing animals).
See bl_claude.reference for finding CC0 photos.

Actions are callables taking the object, e.g. lambda ob: bl_claude.hands.stroke(ob, ...).
Needs a GUI window (it renders through a 3D viewport, without changing what the user sees).
The object must be in Object Mode when called; actions may enter and leave Sculpt Mode.
"""

import os
import tempfile

import bpy
import gpu
import numpy as np
from mathutils import Matrix, Vector

_OUT = os.path.join(tempfile.gettempdir(), "bl_claude_loop")
_last = {}     # State of the last attempt().
_sheet = {}    # State of the last sheet().
_count = [0]
_refs = []     # Reference photos as float arrays (rows bottom-up), shown first in every picture.


def set_reference(paths=None):
    """Photos to show at the left of every picture. A path, a list of paths, or None to clear."""
    _refs.clear()
    if not paths:
        return "no reference"
    for path in ([paths] if isinstance(paths, str) else paths):
        img = bpy.data.images.load(path)
        try:
            w, h = img.size
            px = np.empty(w * h * 4, np.float32)
            img.pixels.foreach_get(px)
            _refs.append(px.reshape(h, w, 4).copy())
        finally:
            bpy.data.images.remove(img)
    return "%d reference(s)" % len(_refs)


def _ref_panels(size):
    panels = []
    for px in _refs:
        h, w = px.shape[:2]
        scale = size / max(w, h)
        nw, nh = max(int(w * scale), 1), max(int(h * scale), 1)
        small = px[(np.arange(nh) / scale).astype(int).clip(0, h - 1)][:, (np.arange(nw) / scale).astype(int).clip(0, w - 1)]
        canvas = np.full((size, size, 4), 0.08, np.float32)
        y0, x0 = (size - nh) // 2, (size - nw) // 2
        canvas[y0:y0 + nh, x0:x0 + nw] = small
        canvas[..., 3] = 1.0
        panels.append(canvas)
    return panels


def _focus(ob, focus, radius=None):
    """Frame (center, half) for a point or a named recipe part. None if there is no focus."""
    if focus is None:
        return None
    if isinstance(focus, str):
        attr = ob.data.attributes.get("R_" + focus) or ob.data.attributes.get(focus)
        if attr is None:
            raise KeyError("no region %r on %s" % (focus, ob.name))
        wts = np.empty(len(ob.data.vertices), np.float32)
        attr.data.foreach_get("value", wts)
        m = np.array(ob.matrix_world, np.float32)
        w = _co(ob.data)[wts > 0.5] @ m[:3, :3].T + m[:3, 3]
        lo, hi = w.min(0), w.max(0)
        return (lo + hi) / 2, radius or float(np.linalg.norm(hi - lo)) * 0.6
    return np.array(focus, np.float32), radius or _frame(ob)[1] * 0.3


def _object(ob):
    if isinstance(ob, str):
        ob = bpy.data.objects[ob]
    if ob is None:
        ob = bpy.context.view_layer.objects.active
    return ob


def _view3d():
    for win in bpy.context.window_manager.windows:
        for area in win.screen.areas:
            if area.type == 'VIEW_3D':
                region = next(r for r in area.regions if r.type == 'WINDOW')
                return win, area, region
    raise RuntimeError("bl_claude.loop needs a window with a 3D viewport")


def _co(mesh):
    a = np.empty(len(mesh.vertices) * 3, np.float32)
    mesh.vertices.foreach_get("co", a)
    return a.reshape(-1, 3)


def _bounds(ob, mesh=None):
    co = _co(mesh or ob.data)
    m = np.array(ob.matrix_world, np.float32)
    w = co @ m[:3, :3].T + m[:3, 3]
    return w.min(0), w.max(0)


def _shot(eye_dir, center, half, size):
    """One square picture, orthographic, looking at `center` from `eye_dir`."""
    win, area, region = _view3d()
    space = area.spaces.active
    eye_dir = Vector(eye_dir).normalized()
    dist = half * 4.0 + 1.0
    cam = Matrix.Translation(Vector(center) + eye_dir * dist) @ \
        eye_dir.to_track_quat('Z', 'Y').to_matrix().to_4x4()
    proj = Matrix.Identity(4)
    near, far = 0.01, dist * 2.0
    proj[0][0] = 1.0 / half
    proj[1][1] = 1.0 / half
    proj[2][2] = -2.0 / (far - near)
    proj[2][3] = -(far + near) / (far - near)

    off = gpu.types.GPUOffScreen(size, size)
    overlays = space.overlay.show_overlays
    space.overlay.show_overlays = False
    # Shade so small forms read at thumbnail size: ridges lit, creases dark, soft shadow.
    shading, was = space.shading, {}
    for key, value in (("light", 'STUDIO'), ("color_type", 'SINGLE'), ("single_color", (0.8, 0.8, 0.8)),
                       ("show_cavity", True), ("cavity_type", 'BOTH'), ("cavity_ridge_factor", 1.2),
                       ("cavity_valley_factor", 1.4), ("curvature_ridge_factor", 1.2),
                       ("curvature_valley_factor", 1.4), ("show_shadows", True), ("shadow_intensity", 0.35)):
        try:
            was[key] = getattr(shading, key)
            if key == "single_color":
                was[key] = tuple(was[key])
            setattr(shading, key, value)
        except Exception:
            was.pop(key, None)
    try:
        with bpy.context.temp_override(window=win, area=area, region=region):
            off.draw_view3d(bpy.context.scene, bpy.context.view_layer, space, region,
                            cam.inverted(), proj, do_color_management=True, draw_background=True)
        buf = off.texture_color.read()
        buf.dimensions = size * size * 4
        px = np.array(buf, dtype=np.float32).reshape(size, size, 4)
        if px.max() > 1.5:
            px /= 255.0
    finally:
        space.overlay.show_overlays = overlays
        for key, value in was.items():
            try:
                setattr(shading, key, value)
            except Exception:
                pass
        off.free()
    px[..., 3] = 1.0
    return px


def _save(panels, path=None):
    """Panels side by side with a thin gap, written as a PNG. Returns the path."""
    os.makedirs(_OUT, exist_ok=True)
    h = panels[0].shape[0]
    panels = _ref_panels(h) + list(panels)
    gap = np.ones((h, 4, 4), np.float32)
    strip = [panels[0]]
    for p in panels[1:]:
        strip += [gap, p]
    px = np.concatenate(strip, axis=1)
    if path is None:
        _count[0] += 1
        path = os.path.join(_OUT, "look_%03d.png" % _count[0])
    img = bpy.data.images.new("bl_claude_loop", px.shape[1], px.shape[0], alpha=False)
    try:
        img.pixels.foreach_set(np.clip(px, 0.0, 1.0).ravel())
        img.filepath_raw = path
        img.file_format = 'PNG'
        img.save()
    finally:
        bpy.data.images.remove(img)
    return path


def _grid(panels, columns):
    """Panels in rows of `columns`, read left to right, top to bottom."""
    size = panels[0].shape[0]
    blank = np.full((size, size, 4), 0.08, np.float32)
    blank[..., 3] = 1.0
    panels = list(panels)
    while len(panels) % columns:
        panels.append(blank)
    gap = np.ones((size, 4, 4), np.float32)
    rows = []
    for r in range(0, len(panels), columns):
        row = [panels[r]]
        for p in panels[r + 1:r + columns]:
            row += [gap, p]
        rows.append(np.concatenate(row, axis=1))
    line = np.ones((4, rows[0].shape[1], 4), np.float32)
    grid = rows[-1]                      # Image memory is bottom-up: last row goes first.
    for row in reversed(rows[:-1]):
        grid = np.concatenate([grid, line, row], axis=0)
    return grid


def review(ob=None, size=224, columns=4, parts=None, path=None, isolate=True):
    """Inspection sheet for judging whether a sculpt is finished.

    Row one: front, side, back, three-quarter. Then one close-up per named part (recipe parts by
    default), each seen from the side that part faces. Nothing hides at this zoom: bare or
    lumpy parts show. Returns the picture path and the panel order.
    """
    ob = _object(ob)
    bpy.context.view_layer.update()
    names = list(parts) if parts else sorted(a.name[2:] for a in ob.data.attributes if a.name.startswith("R_"))
    center, half = _frame(ob)
    order = ["front", "side", "back", "three-quarter"]
    m = np.array(ob.matrix_world, np.float32)
    normals = np.empty(len(ob.data.vertices) * 3, np.float32)
    ob.data.vertices.foreach_get("normal", normals)
    normals = normals.reshape(-1, 3) @ m[:3, :3].T
    panels = []
    with _Isolate(ob, isolate):
        for eye in ((0, -1, 0.15), (1, -0.1, 0.15), (0, 1, 0.2), (0.7, -0.8, 0.4)):
            panels.append(_shot(eye, center, half, size))
        for name in names:
            wts = np.empty(len(ob.data.vertices), np.float32)
            ob.data.attributes["R_" + name].data.foreach_get("value", wts)
            sel = wts > 0.5
            if not sel.any():
                continue
            n = normals[sel].mean(0)
            n[0] = abs(n[0])                 # Mirrored pairs: look at the +X one.
            if np.linalg.norm(n) < 0.15:
                n = np.array([0.6, -0.8, 0.3], np.float32)
            n = n / np.linalg.norm(n) + np.array([0.0, 0.0, 0.25], np.float32)
            w = _co(ob.data)[sel] @ m[:3, :3].T + m[:3, 3]
            w = w[w[:, 0] >= np.median(w[:, 0]) - 1e-6] if (w[:, 0].max() - w[:, 0].min()) > half else w
            lo, hi = w.min(0), w.max(0)
            panels.append(_shot(tuple(n), (lo + hi) / 2, max(float(np.linalg.norm(hi - lo)) * 0.65, half * 0.12), size))
            order.append(name)
    refs, _refs[:] = list(_refs), []
    try:
        grid = _grid(_ref_panels(size) * 0 + panels, columns) if not refs else None
        if refs:
            _refs[:] = refs
            grid = _grid(_ref_panels(size) + panels, columns)
            order = ["reference"] * len(refs) + order
            _refs[:] = []
        out = _save([grid], path)
    finally:
        _refs[:] = refs
    return dict(picture=out, panels=order, columns=columns)


class _Isolate:
    """Hide every other object while a picture is taken."""

    def __init__(self, ob, on):
        self.ob, self.on, self.hidden = ob, on, []

    def __enter__(self):
        if self.on:
            for o in bpy.context.view_layer.objects:
                if o is not None and o is not self.ob and not o.hide_get():
                    o.hide_set(True)
                    self.hidden.append(o)
            bpy.context.view_layer.update()

    def __exit__(self, *exc):
        for o in self.hidden:
            try:
                o.hide_set(False)
            except ReferenceError:
                pass


_VIEWS = {"front": (0, -1, 0.12), "back": (0, 1, 0.12), "left": (-1, 0, 0.12), "right": (1, 0, 0.12),
          "top": (0, -0.2, 1), "iso": (0.6, -1, 0.35)}


def _frame(ob, mesh=None):
    lo, hi = _bounds(ob, mesh)
    return (lo + hi) / 2, float(np.linalg.norm(hi - lo)) * 0.55


def glance(ob=None, views=("iso",), size=256, isolate=True, path=None, focus=None, radius=None):
    """Picture of the object from one or more named views (or eye-direction vectors)."""
    ob = _object(ob)
    bpy.context.view_layer.update()
    center, half = _focus(ob, focus, radius) or _frame(ob)
    with _Isolate(ob, isolate):
        panels = [_shot(_VIEWS.get(v, v), center, half, size) for v in views]
    return _save(panels, path)


def _change_view(ob, before, after_mesh):
    """Where to look from to see what changed, and the close-up frame. None if no change."""
    if len(before.vertices) != len(after_mesh.vertices):
        return _VIEWS["iso"], None, dict(changed=None, topology_changed=True)
    a, b = _co(before), _co(after_mesh)
    d = np.linalg.norm(b - a, axis=1)
    moved = d > 1e-6
    if not moved.any():
        return _VIEWS["iso"], None, dict(changed=0, max_move_mm=0.0)
    n = np.empty(len(after_mesh.vertices) * 3, np.float32)
    after_mesh.vertices.foreach_get("normal", n)
    m = np.array(ob.matrix_world, np.float32)
    normal = (n.reshape(-1, 3)[moved] * d[moved, None]).sum(0) @ m[:3, :3].T
    if np.linalg.norm(normal) < 1e-9:
        normal = np.array(_VIEWS["iso"], np.float32)
    # Look from the side the change faces, but always at eye level like a person would: one of
    # eight directions around the object, slightly from above.
    angle = np.round(np.arctan2(normal[1], normal[0]) / (np.pi / 4)) * (np.pi / 4) \
        if np.hypot(normal[0], normal[1]) > 0.2 * np.linalg.norm(normal) else -np.pi / 3
    eye = np.array([np.cos(angle), np.sin(angle), 0.3], np.float32)
    w = b[moved] @ m[:3, :3].T + m[:3, 3]
    lo, hi = w.min(0), w.max(0)
    zoom = ((lo + hi) / 2, max(float(np.linalg.norm(hi - lo)) * 0.7, 1e-4))
    info = dict(changed=int(moved.sum()), max_move_mm=round(float(d.max()) * 1000, 2),
                at=[round(float(v), 3) for v in (lo + hi) / 2])
    return tuple(eye), zoom, info


def _restore(ob, before):
    """Put the `before` mesh back onto the object and free what it replaces."""
    if len(before.vertices) == len(ob.data.vertices):
        ob.data.vertices.foreach_set("co", _co(before).ravel())
        ob.data.update()
        bpy.data.meshes.remove(before)
    else:
        old, name = ob.data, ob.data.name
        ob.data = before
        bpy.data.meshes.remove(old)
        before.name = name


def attempt(ob, action, label="", size=256, isolate=True, focus=None, radius=None, view=None):
    """Run action(ob), then return a picture: before | after | close-up of the change."""
    ob = _object(ob)
    if ob.mode != 'OBJECT':
        raise RuntimeError("attempt() needs the object in Object Mode")
    if _last:
        keep()
    before = ob.data.copy()
    try:
        result = action(ob)
    except Exception:
        _restore(ob, before)
        raise
    bpy.context.view_layer.update()
    eye, zoom, info = _change_view(ob, before, ob.data)
    if view is not None:
        eye = _VIEWS.get(view, view)
    center, half = _frame(ob)
    zoom = _focus(ob, focus, radius) or zoom
    after_mesh = ob.data
    with _Isolate(ob, isolate):
        after = _shot(eye, center, half, size)
        panels = [None, after]
        if zoom and zoom[1] < half * 0.9:
            panels.append(_shot(eye, zoom[0], zoom[1], size))
        ob.data = before
        bpy.context.view_layer.update()
        panels[0] = _shot(eye, center, half, size)
        ob.data = after_mesh
        bpy.context.view_layer.update()
    _last.update(ob=ob, before=before, label=label)
    info.update(label=label, picture=_save(panels), panels="before | after" + (" | close-up" if len(panels) > 2 else ""))
    if isinstance(result, dict) and "brush" in result:
        info["brush"] = result["brush"]
    return info


def keep():
    """Accept the last attempt."""
    if _last:
        try:
            bpy.data.meshes.remove(_last["before"])
        except ReferenceError:
            pass
        label = _last.get("label", "")
        _last.clear()
        return "kept " + label
    return "nothing to keep"


def undo():
    """Throw the last attempt away."""
    if not _last:
        return "nothing to undo"
    _restore(_last["ob"], _last["before"])
    label = _last.get("label", "")
    _last.clear()
    return "undid " + label


def sheet(ob, variants, size=224, isolate=True, view=None, focus=None, radius=None):
    """Try each variant from the same starting point. Picture: base | variant 1 | variant 2 ..."""
    ob = _object(ob)
    if ob.mode != 'OBJECT':
        raise RuntimeError("sheet() needs the object in Object Mode")
    if _last:
        keep()
    pick(None)
    name = ob.data.name
    base = ob.data
    results, errors = {}, {}
    for key, action in variants.items():
        ob.data = base.copy()
        try:
            action(ob)
            results[key] = ob.data
        except Exception as ex:
            errors[key] = str(ex)[:120]
            junk = ob.data
            ob.data = base
            bpy.data.meshes.remove(junk)
    ob.data = base
    eye = _VIEWS.get(view, view) if view else None
    if eye is None:
        eye = _VIEWS["iso"]
        for mesh in results.values():
            e, _zoom, info = _change_view(ob, base, mesh)
            if info.get("changed"):
                eye = e
                break
    center, half = _focus(ob, focus, radius) or _frame(ob)
    panels = []
    with _Isolate(ob, isolate):
        bpy.context.view_layer.update()
        panels.append(_shot(eye, center, half, size))
        for mesh in results.values():
            ob.data = mesh
            bpy.context.view_layer.update()
            panels.append(_shot(eye, center, half, size))
        ob.data = base
        bpy.context.view_layer.update()
    _sheet.update(ob=ob, base=base, results=results, name=name)
    return dict(picture=_save(panels), panels=" | ".join(["base"] + list(results)), errors=errors)


def pick(name):
    """Apply one variant from the last sheet (or None to keep the base) and free the rest."""
    if not _sheet:
        return "no sheet"
    ob, base, results = _sheet["ob"], _sheet["base"], _sheet["results"]
    chosen = results.pop(name, None) if name else None
    for mesh in results.values():
        bpy.data.meshes.remove(mesh)
    if chosen is not None:
        ob.data = chosen
        bpy.data.meshes.remove(base)
        chosen.name = _sheet["name"]
    else:
        ob.data = base
    _sheet.clear()
    return "picked " + str(name)
