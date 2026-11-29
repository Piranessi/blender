# SPDX-License-Identifier: GPL-2.0-or-later
"""
bl_claude.hands: real sculpt brushes driven by 3D points.

    from bl_claude import hands
    hands.stroke("Icosphere", "Draw", [(0, 0, 1), (0.3, 0, 0.95)], radius=0.2)
    hands.grab(ob, at=(0, 0, 1), delta=(0, 0, 0.3), radius=0.4)
    hands.brushes()          # names of the essentials sculpt brushes

Points are world space. The stroke runs the real operator
(bpy.ops.sculpt.brush_stroke with world_space=True), so it needs a window with
a 3D viewport (not -b background mode). The brush size is a world radius in
metres (scene-locked size). With world_space, grab-family brushes (Grab, Snake
Hook, Thumb, Elastic, Pose, Nudge...) follow the true 3D movement between
points, and the active vertex is the one nearest the first point. Brush,
size, strength, symmetry and object mode are restored afterwards.

Each call returns a short dict: brush, number of samples, verts moved, max move.
Notes: symmetry=None keeps the mesh's own setting (usually off), so pass symmetry="X" to mirror
a stroke or a grab. invert=True reverses a brush (Draw digs, Inflate/Deflate deflates).
"""

import bpy
import mathutils
import numpy as np

__all__ = ("stroke", "grab", "brushes", "activate_brush")

_ESSENTIALS = "brushes/essentials_brushes-mesh_sculpt.blend/Brush/"


def _object(ob):
    if isinstance(ob, str):
        found = bpy.data.objects.get(ob)
        if found is None:
            raise KeyError("no object named %r" % ob)
        return found
    return ob


def _view3d():
    """Override dict for the largest VIEW_3D window region on screen."""
    wm = bpy.context.window_manager
    best = None
    for win in wm.windows:
        for area in win.screen.areas:
            if area.type != 'VIEW_3D':
                continue
            region = next((r for r in area.regions if r.type == 'WINDOW'), None)
            if region and (best is None or region.width * region.height > best[3]):
                best = (win, area, region, region.width * region.height)
    if best is None:
        raise RuntimeError("hands needs a 3D viewport; not available in background mode")
    win, area, region, _ = best
    return dict(window=win, screen=win.screen, area=area, region=region)


def brushes():
    """Names of the essentials mesh sculpt brushes."""
    import os
    path = os.path.join(bpy.utils.system_resource('DATAFILES'), "assets", "brushes",
                        "essentials_brushes-mesh_sculpt.blend")
    with bpy.data.libraries.load(path) as (src, _dst):
        return sorted(src.brushes)


def activate_brush(name):
    """Make the essentials sculpt brush `name` current (must be in Sculpt Mode)."""
    sculpt = bpy.context.scene.tool_settings.sculpt
    if sculpt.brush and sculpt.brush.name == name:
        return sculpt.brush
    bpy.ops.brush.asset_activate(asset_library_type='ESSENTIALS',
                                 relative_asset_identifier=_ESSENTIALS + name)
    if not sculpt.brush or sculpt.brush.name != name:
        raise ValueError("could not activate brush %r (see hands.brushes())" % name)
    return sculpt.brush


def _co(ob):
    a = np.empty(len(ob.data.vertices) * 3, np.float32)
    ob.data.vertices.foreach_get("co", a)
    return a.reshape(-1, 3)


def _resample(points, step):
    """Points along the polyline every `step` metres (keeps both ends)."""
    if len(points) < 2 or step <= 0:
        return points
    seg = np.linalg.norm(np.diff(points, axis=0), axis=1)
    total = float(seg.sum())
    if total <= 0:
        return points[:1]
    n = max(int(np.ceil(total / step)), 1) + 1
    cum = np.concatenate([[0.0], np.cumsum(seg)])
    t = np.linspace(0.0, total, n)
    return np.stack([np.interp(t, cum, points[:, k]) for k in range(3)], axis=1).astype(np.float32)


class _Saved:
    """Set attributes and remember old values, to put them back later."""

    def __init__(self):
        self.items = []

    def set(self, owner, attr, value):
        if owner is None or not hasattr(owner, attr):
            return
        try:
            old = getattr(owner, attr)
            setattr(owner, attr, value)
            self.items.append((owner, attr, old))
        except Exception:
            pass

    def restore(self):
        for owner, attr, old in reversed(self.items):
            try:
                setattr(owner, attr, old)
            except Exception:
                pass
        self.items.clear()


def stroke(ob, brush, points, radius, strength=None, pressure=1.0, symmetry=None,
           invert=False, spacing=None, smooth=False, restore=True):
    """Run sculpt brush `brush` along world-space `points` with world `radius`.

    pressure: scalar or one value per input point.
    symmetry: None (keep the mesh's setting) or a string of axes, e.g. "X", "XY", "".
    invert:   stroke in the inverted direction (Ctrl behaviour). smooth: Shift behaviour.
    spacing:  sample distance in metres; default from the brush spacing (% of diameter).
    restore:  put the previous brush, settings and object mode back afterwards.
    """
    ob = _object(ob)
    pts = np.asarray(points, np.float32).reshape(-1, 3)
    if len(pts) == 0:
        raise ValueError("no points")
    press = np.broadcast_to(np.asarray(pressure, np.float32), (len(pts),)).copy()

    override = _view3d()
    saved = _Saved()
    view_layer = bpy.context.view_layer
    old_active = view_layer.objects.active
    old_mode = ob.mode
    with bpy.context.temp_override(**override):
        if view_layer.objects.active is not ob:
            if bpy.context.object and bpy.context.object.mode != 'OBJECT':
                bpy.ops.object.mode_set(mode='OBJECT')
            view_layer.objects.active = ob
        ob.select_set(True)
        if ob.mode != 'SCULPT':
            bpy.ops.object.mode_set(mode='SCULPT')
            # Tells Claude Guard this Sculpt Mode is Claude's own, not the user sculpting.
            bpy.app.driver_namespace["claude_owns_mode"] = True

        ts = bpy.context.scene.tool_settings
        old_brush = ts.sculpt.brush.name if ts.sculpt.brush else None
        try:
            br = activate_brush(brush)
        except Exception:
            # An unknown brush name must not leave the user's Blender stuck in Sculpt Mode.
            if restore and old_mode != 'SCULPT':
                bpy.ops.object.mode_set(mode=old_mode)
                bpy.app.driver_namespace.pop("claude_owns_mode", None)
            raise
        try:
            ups =getattr(ts, "unified_paint_settings", None) or \
                getattr(ts.sculpt, "unified_paint_settings", None)
            for owner in (ups, br):
                saved.set(owner, "use_locked_size", 'SCENE')
                saved.set(owner, "unprojected_size", radius * 2.0)
                saved.set(owner, "unprojected_radius", radius)
            if strength is not None:
                saved.set(br, "strength", float(strength))
                saved.set(ups, "strength", float(strength))
            if symmetry is not None and hasattr(ob.data, "use_mirror_x"):
                for axis in "XYZ":
                    saved.set(ob.data, "use_mirror_" + axis.lower(), axis in symmetry.upper())

            if spacing is None:
                spacing = 2.0 * radius * max(getattr(br, "spacing", 10), 1) / 100.0
            # Interpolate pressure along the path before resampling it.
            seg = np.linalg.norm(np.diff(pts, axis=0), axis=1) if len(pts) > 1 else np.zeros(0)
            cum_in = np.concatenate([[0.0], np.cumsum(seg)])
            samples = _resample(pts, spacing)
            seg_s = np.linalg.norm(np.diff(samples, axis=0), axis=1) if len(samples) > 1 \
                else np.zeros(0)
            cum_s = np.concatenate([[0.0], np.cumsum(seg_s)])
            p_s = np.interp(cum_s, cum_in, press) if len(pts) > 1 else press[:1].repeat(len(samples))

            inv = ob.matrix_world.inverted()
            items = []
            for i, (p, pr) in enumerate(zip(samples, p_s)):
                local = inv @ mathutils.Vector(p.tolist())
                items.append(dict(name="", location=tuple(local), mouse=(0, 0), mouse_event=(0, 0),
                                  pressure=float(pr), size=50.0, is_start=(i == 0),
                                  time=i * 0.01, x_tilt=0.0, y_tilt=0.0))

            before = _co(ob)
            mode = 'SMOOTH' if smooth else ('INVERT' if invert else 'NORMAL')
            result = bpy.ops.sculpt.brush_stroke(stroke=items, mode=mode, world_space=True)
            moved = np.linalg.norm(_co(ob) - before, axis=1)
        finally:
            if restore:
                saved.restore()
                if old_brush and old_brush != brush:
                    try:
                        activate_brush(old_brush)
                    except Exception:
                        pass
                if old_mode != 'SCULPT':
                    bpy.ops.object.mode_set(mode=old_mode)
                    bpy.app.driver_namespace.pop("claude_owns_mode", None)
                if old_active is not ob and old_active is not None:
                    try:
                        view_layer.objects.active = old_active
                    except Exception:
                        pass

    return dict(brush=brush, result=sorted(result)[0], samples=len(items),
                verts_moved=int((moved > 1e-6).sum()), max_move=round(float(moved.max()), 5)
                if len(moved) else 0.0)


def grab(ob, at, delta, radius, brush="Grab", steps=8, strength=1.0, **kw):
    """Move the surface around world point `at` by the world vector `delta` with the Grab brush.

    Works along any direction, including straight along the view axis. strength=1.0 (default)
    makes the point under `at` move by about the full `delta`; None keeps the brush strength.
    Other grab-family brushes ("Snake Hook", "Elastic Grab", "Thumb", "Pose") also fit here.
    """
    at = np.asarray(at, np.float32).reshape(3)
    delta = np.asarray(delta, np.float32).reshape(3)
    t = np.linspace(0.0, 1.0, max(int(steps), 2), dtype=np.float32)[:, None]
    points = at + t * delta
    return stroke(ob, brush, points, radius, strength=strength, spacing=0, **kw)


def on_surface(ob, points):
    """World points snapped onto the object's surface."""
    ob = _object(ob)
    m = ob.matrix_world
    mi = m.inverted()
    return [tuple(m @ ob.closest_point_on_mesh(mi @ mathutils.Vector(tuple(p)))[1]) for p in points]


def path(ob, points, n=40, relax=4):
    """A smooth line on the surface through a few rough control points (world space).

    Use it for anything drawn as a line (rims, mouths, ridges, folds): strokes along raw
    hand-typed points come out wobbly.
    """
    pts = np.asarray(points, np.float64)
    seg = np.linalg.norm(np.diff(pts, axis=0), axis=1)
    cum = np.concatenate([[0.0], np.cumsum(seg)])
    t = np.linspace(0.0, cum[-1], n)
    res = np.stack([np.interp(t, cum, pts[:, k]) for k in range(3)], 1)
    res = np.array(on_surface(ob, res))
    for _ in range(relax):
        res[1:-1] = (res[:-2] + 2.0 * res[1:-1] + res[2:]) / 4.0
        res = np.array(on_surface(ob, res))
    return [tuple(p) for p in res]


def flow(ob, brush="Draw", region=None, direction=(0.0, 1.0, -0.5), away_from=None, count=400,
         length=0.024, radius=0.003, strength=0.3, steps=8, jitter=0.25, seed=0, symmetry=None,
         invert=False, coverage=None):
    """Many short strokes that follow a direction over the surface: fur, feathers, wrinkles, scales.

    One call lays `count` strokes starting at random places in `region` (a recipe part name, a
    list of names for one continuous coat across several parts, or None for everywhere). Each runs `length` metres along `direction` (a world vector), or away
    from the point `away_from`, bending with the surface and fading out. Judge it with one glance.

    The defaults give soft fur tufts on an animal about 12 cm long (400 strokes covers one part;
    use region=None and a higher count for the whole body). Scale length and radius with the
    animal. Shorter and finer (length 0.01, radius 0.0015) suits a face; brush "Draw Sharp"
    gives wiry hair; invert=True cuts grooves for wrinkles or feather barbs. Which of soft and
    wiry reads as fur depends on the animal: put both on a loop.sheet and pick by eye.

    coverage= sets the stroke count from the region's size instead of `count`: 1.0 means the
    strokes together would paint the region once, 3 is a normal coat, 6 is dense. To layer a
    second pass without stripes, change `seed`. Strokes thinner than about 1.5x the mesh's
    voxel size leave no mark.
    """
    ob = _object(ob)
    me = ob.data
    m = np.array(ob.matrix_world, np.float64)
    co = np.empty(len(me.vertices) * 3, np.float32)
    me.vertices.foreach_get("co", co)
    co = co.reshape(-1, 3).astype(np.float64) @ m[:3, :3].T + m[:3, 3]
    w = np.ones(len(co))
    if region is not None:
        from . import loop
        w = np.clip(loop._weights(ob, region).astype(np.float64), 0.0, 1.0)
    if w.sum() <= 0:
        raise ValueError("region is empty")
    if coverage is not None:
        area = sum(p.area for p in me.polygons) * float(w.sum()) / len(co)
        count = int(min(max(coverage * area / (length * 2.0 * radius), 20), 4000))
    rng = np.random.default_rng(seed)
    starts = rng.choice(len(co), size=count, p=w / w.sum())
    mw = ob.matrix_world
    mwi = mw.inverted()
    rot = mw.to_3x3()
    paths = []
    for i in starts:
        p = co[i].copy()
        pts = [tuple(p)]
        for _ in range(steps):
            d = (p - np.asarray(away_from, np.float64)) if away_from is not None \
                else np.asarray(direction, np.float64).copy()
            d = d / (np.linalg.norm(d) + 1e-12) + jitter * rng.normal(size=3)
            _ok, loc, nrm, _idx = ob.closest_point_on_mesh(mwi @ mathutils.Vector(tuple(p)))
            n = np.array(rot @ nrm)
            n /= np.linalg.norm(n) + 1e-12
            d -= n * float(d @ n)
            d /= np.linalg.norm(d) + 1e-12
            p = p + d * (length / steps)
            p = np.array(mw @ ob.closest_point_on_mesh(mwi @ mathutils.Vector(tuple(p)))[1])
            pts.append(tuple(p))
        paths.append(pts)
    old_mode = ob.mode
    moved = 0
    try:
        taper = np.linspace(1.0, 0.25, steps + 1)
        for pts in paths:
            r = stroke(ob, brush, pts, radius, strength=strength, pressure=taper, symmetry=symmetry,
                       invert=invert, restore=False)
            moved += r["verts_moved"]
    finally:
        if old_mode != 'SCULPT' and ob.mode == 'SCULPT':
            with bpy.context.temp_override(**_view3d()):
                bpy.ops.object.mode_set(mode=old_mode)
            bpy.app.driver_namespace.pop("claude_owns_mode", None)
    return dict(brush=brush, strokes=len(paths), verts_touched=moved)
