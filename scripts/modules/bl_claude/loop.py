# SPDX-License-Identifier: GPL-2.0-or-later
"""
bl_claude.loop: act, glance, keep or undo.

The way a person sculpts: use one big tool, look, decide. Each call hands back a small
picture (a PNG path to read), not numbers to reason about.

    review(ob)                      -> inspection sheet: all sides plus a labelled close-up of every part
    parts(ob)                       -> the part names you can pass as focus= or region=
    where(picture, x, y)            -> what is at a spot in a saved picture: 3D point and part, or photo x, y
    glance(ob)                      -> picture of the object as it is
    attempt(ob, action, label)      -> runs action(ob); picture = before | after | close-up
    keep() / undo()                 -> decide about the last attempt
    sheet(ob, {"a": fn, "b": fn})   -> picture = base | a | b ...; then pick("a") or pick(None)

Seeing detail: every call takes focus= (a point, one of parts(ob), or a list of them) and
radius=, which frames the picture on that spot instead of the whole object. With focus=,
attempt() shows before and after both zoomed there.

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

# One folder per Blender process: two windows must never overwrite each other's pictures.
_OUT = os.path.join(tempfile.gettempdir(), "bl_claude_loop", str(os.getpid()))
_last = {}     # State of the last attempt().
_sheet = {}    # State of the last sheet().
_count = [0]
_refs = []     # Reference photos as float arrays (rows bottom-up), shown first in every picture.
_ref_paths = []
_meta = {}     # id(panel array) -> what that panel shows, so a saved picture can be pointed into.
_shooting = [None]


def set_reference(paths=None):
    """Photos to show at the left of every picture. A path, a list of paths, or None to clear."""
    _refs.clear()
    _ref_paths.clear()
    if not paths:
        return "no reference"
    for path in ([paths] if isinstance(paths, str) else paths):
        img = bpy.data.images.load(path)
        try:
            w, h = img.size
            px = np.empty(w * h * 4, np.float32)
            img.pixels.foreach_get(px)
            _refs.append(px.reshape(h, w, 4).copy())
            _ref_paths.append(path)
        finally:
            bpy.data.images.remove(img)
    return "%d reference(s)" % len(_refs)


def _ref_panels(size):
    panels = []
    for i, px in enumerate(_refs):
        h, w = px.shape[:2]
        scale = size / max(w, h)
        nw, nh = max(int(w * scale), 1), max(int(h * scale), 1)
        small = px[(np.arange(nh) / scale).astype(int).clip(0, h - 1)][:, (np.arange(nw) / scale).astype(int).clip(0, w - 1)]
        canvas = np.full((size, size, 4), 0.08, np.float32)
        y0, x0 = (size - nh) // 2, (size - nw) // 2
        canvas[y0:y0 + nh, x0:x0 + nw] = small
        canvas[..., 3] = 1.0
        panels.append(canvas)
        _meta[id(canvas)] = dict(kind="photo", photo=_ref_paths[i] if i < len(_ref_paths) else None, w=w, h=h)
    return panels


def _focus(ob, focus, radius=None):
    """Frame (center, half) for a point or a named recipe part. None if there is no focus."""
    if focus is None:
        return None
    if isinstance(focus, str) or (len(focus) and isinstance(focus[0], str)):
        wts = _weights(ob, focus)
        m = np.array(ob.matrix_world, np.float32)
        w = _co(ob.data)[wts > 0.5] @ m[:3, :3].T + m[:3, 3]
        lo, hi = w.min(0), w.max(0)
        return (lo + hi) / 2, radius or float(np.linalg.norm(hi - lo)) * 0.6
    return np.array(focus, np.float32), radius or _frame(ob)[1] * 0.3


def parts(ob=None):
    """Names usable as focus= and region=: the recipe parts of this object."""
    return sorted(a.name[2:] for a in _object(ob).data.attributes if a.name.startswith("R_"))


def _weights(ob, names):
    """Per-vertex weight of one named part, or of several joined (a list of names)."""
    out = np.zeros(len(ob.data.vertices), np.float32)
    for name in ([names] if isinstance(names, str) else names):
        attr = ob.data.attributes.get("R_" + name) or ob.data.attributes.get(name)
        if attr is None:
            raise KeyError("no part %r on %s; parts are: %s" % (name, ob.name, ", ".join(parts(ob))))
        w = np.empty(len(out), np.float32)
        attr.data.foreach_get("value", w)
        out = np.maximum(out, w)
    return out


def _fit(eye, lo, hi, pad=1.1):
    """Half-width that just frames the box lo..hi seen from `eye` (so the object fills the panel)."""
    q = Vector(eye).normalized().to_track_quat('Z', 'Y')
    ext = (np.array(hi) - np.array(lo)) / 2
    return float(max(np.abs(np.array(q @ Vector((1, 0, 0)))) @ ext,
                     np.abs(np.array(q @ Vector((0, 1, 0)))) @ ext)) * pad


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


def _shot(eye_dir, center, half, size, label=None):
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
    painted = any(o.type == 'MESH' and not o.hide_get() and o.data.color_attributes.get("Color")
                  for o in bpy.context.view_layer.objects if o is not None)
    k = 0.45 if painted else 1.0       # Painted models: lighter creases, so the colours stay true.
    for key, value in (("light", 'STUDIO'), ("color_type", 'VERTEX' if painted else 'SINGLE'),
                       ("single_color", (0.8, 0.8, 0.8)),
                       ("show_specular_highlight", not painted), ("show_cavity", True), ("cavity_type", 'BOTH'), ("cavity_ridge_factor", 1.2 * k),
                       ("cavity_valley_factor", 1.4 * k), ("curvature_ridge_factor", 1.2 * k),
                       ("curvature_valley_factor", 1.4 * k), ("show_shadows", True),
                       ("shadow_intensity", 0.35 * k)):
        try:
            was[key] = getattr(shading, key)
            if key == "single_color":
                was[key] = tuple(was[key])
            setattr(shading, key, value)
        except Exception:
            was.pop(key, None)
    # Colours as painted: the scene's film look (AgX, Filmic) would grey and darken them.
    vs = bpy.context.scene.view_settings
    film = (vs.view_transform, vs.look)
    try:
        vs.view_transform, vs.look = 'Standard', 'None'
    except Exception:
        pass
    try:
        with bpy.context.temp_override(window=win, area=area, region=region):
            off.draw_view3d(bpy.context.scene, bpy.context.view_layer, space, region,
                            cam.inverted(), proj, do_color_management=True, draw_background=True)
        if label:
            try:
                import blf
                with off.bind():
                    with gpu.matrix.push_pop(), gpu.matrix.push_pop_projection():
                        gpu.matrix.load_identity()
                        gpu.matrix.load_projection_matrix(Matrix(((2 / size, 0, 0, -1), (0, 2 / size, 0, -1),
                                                                  (0, 0, -1, 0), (0, 0, 0, 1))))
                        blf.size(0, max(size / 16.0, 11.0))
                        for dx, dy, col in ((1, -1, (0, 0, 0, 1)), (0, 0, (1, 0.85, 0.2, 1))):
                            blf.position(0, 6 + dx, size - size / 16.0 - 8 + dy, 0)
                            blf.color(0, *col)
                            blf.draw(0, str(label))
            except Exception:
                pass
        buf = off.texture_color.read()
        buf.dimensions = size * size * 4
        px = np.array(buf, dtype=np.float32).reshape(size, size, 4)
        if px.max() > 1.5:
            px /= 255.0
    finally:
        try:
            vs.view_transform, vs.look = film
        except Exception:
            pass
        space.overlay.show_overlays = overlays
        for key, value in was.items():
            try:
                setattr(shading, key, value)
            except Exception:
                pass
        off.free()
    px[..., 3] = 1.0
    _meta[id(px)] = dict(kind="view", object=_shooting[0], label=label, eye=[float(v) for v in eye_dir],
                         center=[float(v) for v in center], half=float(half))
    return px


def _save(panels, path=None, placed=None):
    """Panels side by side with a thin gap, written as a PNG. Returns the path.

    A small .json beside the PNG records what each panel shows; where() reads it.
    """
    import json
    os.makedirs(_OUT, exist_ok=True)
    h = panels[0].shape[0]
    if placed is None:
        panels = _ref_panels(h) + list(panels)
        placed = [(p, i * (h + 4), 0, h) for i, p in enumerate(panels)]
    gap = np.ones((h, 4, 4), np.float32)
    strip = [panels[0]]
    for p in panels[1:]:
        strip += [gap, p]
    px = np.concatenate(strip, axis=1)
    cells = [dict(_meta.get(id(p), {"kind": "other"}), x=int(x), y=int(y), size=int(sz)) for p, x, y, sz in placed]
    _meta.clear()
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
    try:
        with open(path + ".json", "w") as f:
            json.dump(dict(width=int(px.shape[1]), height=int(px.shape[0]), cells=cells), f)
    except OSError:
        pass
    return path


def where(picture, x, y):
    """Point at a spot in a saved picture and get back what is there.

    x, y are fractions of the whole picture (0..1 from the left, from the top), so they hold
    however the picture was scaled when you looked at it. On a model panel the answer is the 3D
    point and the part under it; on a reference photo it is the photo's own x, y (ready to use
    as a pin or for color.sample). Use this instead of estimating coordinates by eye.
    """
    import json
    with open(picture + ".json") as f:
        meta = json.load(f)
    px_, py_ = x * meta["width"], y * meta["height"]
    for c in meta["cells"]:
        if c["x"] <= px_ < c["x"] + c["size"] and c["y"] <= py_ < c["y"] + c["size"]:
            break
    else:
        return dict(kind="gap", note="that spot is between panels")
    lx, ly = (px_ - c["x"]) / c["size"], (py_ - c["y"]) / c["size"]
    if c["kind"] == "photo":
        scale = 1.0 / max(c["w"], c["h"])
        nw, nh = c["w"] * scale, c["h"] * scale
        fx, fy = (lx - (1 - nw) / 2) / nw, (ly - (1 - nh) / 2) / nh
        if not (0 <= fx <= 1 and 0 <= fy <= 1):
            return dict(kind="photo", photo=c["photo"], note="outside the photo (the dark border)")
        return dict(kind="photo", photo=c["photo"], x=round(fx, 3), y=round(fy, 3))
    if c["kind"] != "view" or not c.get("object") or c["object"] not in bpy.data.objects:
        return dict(kind=c["kind"], note="nothing to point at in this panel")
    ob = bpy.data.objects[c["object"]]
    eye = Vector(c["eye"]).normalized()
    q = eye.to_track_quat('Z', 'Y')
    origin = Vector(c["center"]) + (q @ Vector((1, 0, 0))) * ((lx * 2 - 1) * c["half"]) \
        + (q @ Vector((0, 1, 0))) * ((1 - ly * 2) * c["half"]) + eye * (c["half"] * 4 + 1)
    inv = ob.matrix_world.inverted()
    hit, loc, _n, face = ob.ray_cast(inv @ origin, inv.to_3x3() @ (-eye))
    if not hit:
        return dict(kind="view", label=c.get("label"), object=ob.name, note="background, not the model")
    vert = ob.data.polygons[face].vertices[0]
    best, name = 0.0, None
    for a in ob.data.attributes:
        if a.name.startswith("R_") and a.data[vert].value > best:
            best, name = a.data[vert].value, a.name[2:]
    return dict(kind="view", label=c.get("label"), object=ob.name, part=name,
                point=[round(v, 4) for v in ob.matrix_world @ loc])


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
    placed = [(p, (i % columns) * (size + 4), (i // columns) * (size + 4), size) for i, p in enumerate(panels)]
    return grid, placed


def review(ob=None, size=256, columns=4, parts=None, path=None, isolate=True):
    """Inspection sheet for judging whether a sculpt is finished.

    Row one: front, side, back, three-quarter. Then one close-up per named part (recipe parts by
    default), each seen from the side that part faces. Nothing hides at this zoom: bare or
    lumpy parts show. Returns the picture path and the panel order.
    """
    ob = _object(ob)
    _shooting[0] = ob.name
    bpy.context.view_layer.update()
    names = list(parts) if parts else sorted(a.name[2:] for a in ob.data.attributes if a.name.startswith("R_"))
    lo, hi = _bounds(ob)
    center, half = (lo + hi) / 2, _frame(ob)[1]
    order = ["front", "side", "back", "three-quarter"]
    m = np.array(ob.matrix_world, np.float32)
    world = _co(ob.data) @ m[:3, :3].T + m[:3, 3]
    normals = np.empty(len(ob.data.vertices) * 3, np.float32)
    ob.data.vertices.foreach_get("normal", normals)
    normals = normals.reshape(-1, 3) @ m[:3, :3].T
    panels = []
    with _Isolate(ob, isolate):
        for name, eye in zip(list(order), ((0, -1, 0.15), (1, -0.1, 0.15), (0, 1, 0.2), (0.7, -0.8, 0.4))):
            panels.append(_shot(eye, center, _fit(eye, lo, hi), size, label=name))
        for name in names:
            sel = _weights(ob, name) > 0.5
            if not sel.any():
                continue
            x = world[sel, 0]
            if x.min() < center[0] - half * 0.08 and x.max() > center[0] + half * 0.08:
                side = sel & (world[:, 0] > center[0])
                if side.sum() < sel.sum() * 0.7:      # A mirrored pair, not one part on the midline.
                    sel = side
            plo, phi = world[sel].min(0), world[sel].max(0)
            # Look from the way the part's surface faces (an eye from its side, a tail from behind),
            # or failing that from the side of the animal it sits on. Always near eye level.
            n = normals[sel].mean(0)
            n[2] = 0.0
            if np.linalg.norm(n) < 0.2:
                n = (plo + phi) / 2 - center
                n[2] = 0.0
            if np.linalg.norm(n) < half * 0.05:
                n = np.array([0.7, -0.8, 0.0], np.float32)
            n = n / np.linalg.norm(n)
            n[2] = 0.25
            panels.append(_shot(tuple(n), (plo + phi) / 2,
                                max(float(np.linalg.norm(phi - plo)) * 0.75, half * 0.2), size, label=name))
            order.append(name)
    refs = list(_refs)
    if refs:
        panels = _ref_panels(size) + panels
        order = ["reference"] * len(refs) + order
    grid, placed = _grid(panels, columns)
    _refs[:] = []
    try:
        out = _save([grid], path, placed=placed)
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
    _shooting[0] = ob.name
    bpy.context.view_layer.update()
    zoom = _focus(ob, focus, radius)
    lo, hi = _bounds(ob)
    with _Isolate(ob, isolate):
        panels = []
        for v in views:
            if isinstance(v, str) and v not in _VIEWS:
                raise KeyError("no view %r; views are: %s (or an eye vector)" % (v, ", ".join(_VIEWS)))
            eye = _VIEWS.get(v, v)
            center, half = zoom or ((lo + hi) / 2, _fit(eye, lo, hi))
            panels.append(_shot(eye, center, half, size, label=v if isinstance(v, str) else None))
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
    whole = float(np.linalg.norm(b.max(0) - b.min(0)))
    if np.linalg.norm(hi - lo) > 0.6 * whole:     # Spread out (fur): close-up where it moved most.
        zoom = (b[int(d.argmax())] @ m[:3, :3].T + m[:3, 3], whole * 0.16)
    info = dict(changed=int(moved.sum()), max_move_mm=round(float(d.max()) * 1000, 2),
                at=[round(float(v), 3) for v in (lo + hi) / 2])
    return tuple(eye), zoom, info


def _restore(ob, before):
    """Put the `before` mesh back onto the object (shape, colour, everything) and free what it replaces."""
    old, name = ob.data, ob.data.name
    ob.data = before
    bpy.data.meshes.remove(old)
    before.name = name
    bpy.context.view_layer.update()


def attempt(ob, action, label="", size=256, isolate=True, focus=None, radius=None, view=None):
    """Run action(ob), then return a picture: before | after | close-up of the change."""
    ob = _object(ob)
    if ob.mode != 'OBJECT':
        raise RuntimeError("attempt() needs the object in Object Mode")
    _shooting[0] = ob.name
    _focus(ob, focus, radius)          # A bad focus name fails here, before anything changes.
    if _last:
        keep()
    before = ob.data.copy()
    try:
        result = action(ob)
    except Exception:
        _restore(ob, before)
        raise
    if len(before.vertices) != len(ob.data.vertices) and before.color_attributes.get("Color") \
            and not ob.data.color_attributes.get("Color"):
        from . import color                      # A rebuild made a new mesh: bring the paint along.
        color.carry(ob, before)
    bpy.context.view_layer.update()
    eye, zoom, info = _change_view(ob, before, ob.data)
    if view is not None:
        eye = _VIEWS.get(view, view)
    lo, hi = _bounds(ob)
    center, half = (lo + hi) / 2, _fit(eye, lo, hi)
    focused = _focus(ob, focus, radius)
    after_mesh = ob.data
    # With focus=: before and after both zoomed there, then the whole. Without: whole, whole, close-up.
    if focused:
        frames = [("before", focused), ("after", focused), ("after, whole", (center, half))]
    else:
        frames = [("before", (center, half)), ("after", (center, half))]
        if zoom:
            frames.append(("after, close-up", zoom))
    panels = [None] * len(frames)
    with _Isolate(ob, isolate):
        for i, (name, (c, h)) in enumerate(frames):
            if i:
                panels[i] = _shot(eye, c, h, size, label=name)
        ob.data = before
        bpy.context.view_layer.update()
        panels[0] = _shot(eye, frames[0][1][0], frames[0][1][1], size, label="before")
        ob.data = after_mesh
        bpy.context.view_layer.update()
    _last.update(ob=ob, before=before, label=label)
    info.update(label=label, picture=_save(panels), panels=" | ".join(f[0] for f in frames))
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
    _shooting[0] = ob.name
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
    lo, hi = _bounds(ob)
    center, half = _focus(ob, focus, radius) or ((lo + hi) / 2, _fit(eye, lo, hi))
    panels = []
    with _Isolate(ob, isolate):
        bpy.context.view_layer.update()
        panels.append(_shot(eye, center, half, size, label="base"))
        for key, mesh in results.items():
            ob.data = mesh
            bpy.context.view_layer.update()
            panels.append(_shot(eye, center, half, size, label=key))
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
