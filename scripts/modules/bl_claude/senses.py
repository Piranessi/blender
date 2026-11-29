# SPDX-License-Identifier: GPL-2.0-or-later
"""
bl_claude.senses: let Claude "see" an object as small arrays, without touching
the user's viewport or camera.

    from bl_claude import senses
    views = senses.look("Suzanne", size=96)            # 6 orthographic views
    v = views["front"]
    v["silhouette"]   # (H, W) bool, row 0 = top of the image
    v["depth"]        # (H, W) float32 distance along the view axis, nan = background
    v["normal"]       # (H, W, 3) float32 world space normal, 0 = background
    v["region"]       # (H, W) int32 face set / point attribute id, -1 = background
    v["position"]     # (H, W, 3) float32 world space hit point, nan = background
    senses.pixel_to_point(v, row, col)  # -> world point on the surface or None
    print(senses.describe_view(v, "depth"))   # 24x24 grid of digits, cheap to read
    senses.outline(ob, "front")         # {'pixels': (N,2) [row, col], 'points': (N,3)}

Views: names 'front','back','left','right','top','bottom','iso' (orthographic,
framed on the object's bounding box), or explicit (eye, target) pairs, which
render in perspective (fov 50 deg) and are keyed "view0", "view1", ...

Implementation: CPU ray casting with mathutils BVHTree on the evaluated mesh
(works in background mode, and in Sculpt Mode reads the live sculpted
positions through the depsgraph). Each view also carries 'cam_to_world'
(4x4), 'ortho' and 'scale'/'fov' so a pixel can be mapped back by hand.
"""

import math
import numpy as np
import bpy
from mathutils import Vector, Matrix
from mathutils.bvhtree import BVHTree

NAMED = {
    # name: (direction from target to eye, up)
    "front": ((0, -1, 0), (0, 0, 1)),
    "back": ((0, 1, 0), (0, 0, 1)),
    "left": ((-1, 0, 0), (0, 0, 1)),
    "right": ((1, 0, 0), (0, 0, 1)),
    "top": ((0, 0, 1), (0, 1, 0)),
    "bottom": ((0, 0, -1), (0, -1, 0)),
    "iso": ((1, -1, 1), (0, 0, 1)),
}
DEFAULT_VIEWS = ("front", "back", "left", "right", "top", "iso")
DEFAULT_PASSES = ("depth", "normal", "silhouette", "region")


def _ob(ob):
    return bpy.data.objects[ob] if isinstance(ob, str) else ob


def _mesh_arrays(ob, region_attr=None):
    """World space verts, triangles, and per-triangle region id from the evaluated mesh."""
    dg = bpy.context.evaluated_depsgraph_get()
    if ob.mode == 'SCULPT':
        # Make sure the latest sculpt changes are flushed to the depsgraph.
        ob.data.update_tag()
        dg.update()
    ob_eval = ob.evaluated_get(dg)
    me = ob_eval.to_mesh()
    try:
        me.calc_loop_triangles()
        nv, nt = len(me.vertices), len(me.loop_triangles)
        co = np.empty(nv * 3, np.float32)
        me.vertices.foreach_get("co", co)
        co = co.reshape(-1, 3)
        mw = np.array(ob.matrix_world, np.float32)
        co = co @ mw[:3, :3].T + mw[:3, 3]
        tris = np.empty(nt * 3, np.int32)
        me.loop_triangles.foreach_get("vertices", tris)
        tris = tris.reshape(-1, 3)
        tpoly = np.empty(nt, np.int32)
        me.loop_triangles.foreach_get("polygon_index", tpoly)
        region, region_name = _region_ids(me, tris, tpoly, region_attr)
    finally:
        ob_eval.to_mesh_clear()
    return co, tris, region, region_name


def _region_ids(me, tris, tpoly, name):
    """Per-triangle ids from a named int attribute (point or face), else face sets."""
    attrs = me.attributes
    cands = [name] if name else []
    cands.append(".sculpt_face_set")
    for n in cands:
        a = attrs.get(n)
        if a is None or a.domain not in {'POINT', 'FACE'}:
            continue
        if a.data_type in {'INT', 'INT8', 'BOOLEAN'}:
            key = "value"
        elif a.data_type == 'FLOAT':
            key = "value"
        else:
            continue
        vals = np.empty(len(a.data), np.float64)
        a.data.foreach_get(key, vals)
        vals = vals.astype(np.int32)
        if a.domain == 'FACE':
            return vals[tpoly], n
        return vals[tris[:, 0]], n  # point domain: id of the triangle's first corner
    return np.zeros(len(tris), np.int32), None


def _camera(view, center, radius):
    """Return (name, eye, cam_to_world 4x4, ortho, scale_or_fov)."""
    if isinstance(view, str):
        d, up = NAMED[view]
        d = Vector(d).normalized()
        eye = center + d * radius * 3.0
        target = center
        up = Vector(up)
        ortho, scale = True, radius * 2.0 * 1.05
    else:
        eye, target = Vector(view[0]), Vector(view[1])
        up = Vector((0, 0, 1))
        ortho, scale = False, math.radians(50.0)
    fwd = (target - eye).normalized()
    if abs(fwd.dot(up)) > 0.999:
        up = Vector((0, 1, 0))
    right = fwd.cross(up).normalized()
    up = right.cross(fwd).normalized()
    m = Matrix.Identity(4)
    m.col[0][:3] = right
    m.col[1][:3] = up
    m.col[2][:3] = -fwd  # camera looks down -Z, like Blender cameras
    m.col[3][:3] = eye
    return eye, m, ortho, scale


def _rays(cam, ortho, scale, size):
    """Ray origins and directions, (size*size, 3), row 0 = top."""
    c = np.array(cam, np.float64)
    right, up, back, eye = c[:3, 0], c[:3, 1], c[:3, 2], c[:3, 3]
    t = (np.arange(size) + 0.5) / size * 2.0 - 1.0  # -1..1
    u = np.tile(t, size)                 # columns
    v = np.repeat(-t, size)              # rows, top first
    if ortho:
        half = scale / 2.0
        org = eye + np.outer(u * half, right) + np.outer(v * half, up)
        dirs = np.tile(-back, (size * size, 1))
    else:
        h = math.tan(scale / 2.0)
        dirs = np.outer(u * h, right) + np.outer(v * h, up) - back
        dirs /= np.linalg.norm(dirs, axis=1, keepdims=True)
        org = np.tile(eye, (size * size, 1))
    return org, dirs, -back


def look(ob, views=DEFAULT_VIEWS, size=96, passes=DEFAULT_PASSES, region_attr=None):
    """Render ob from several views into numpy arrays. See module docstring."""
    ob = _ob(ob)
    co, tris, tri_region, region_name = _mesh_arrays(ob, region_attr)
    bvh = BVHTree.FromPolygons(co.tolist(), tris.tolist(), all_triangles=True)
    lo, hi = co.min(0), co.max(0)
    center = Vector(((lo + hi) / 2).tolist())
    radius = max(float(np.linalg.norm(hi - lo)) / 2.0, 1e-4)
    if isinstance(views, (str, tuple)) and len(views) == 2 and not isinstance(views[0], str):
        views = [views]  # a single (eye, target) pair
    if isinstance(views, str):
        views = [views]
    out = {}
    for i, view in enumerate(views):
        key = view if isinstance(view, str) else "view%d" % i
        eye, cam, ortho, scale = _camera(view, center, radius)
        if ortho:  # frame tightly on the projected extent
            c = np.array(cam, np.float32)
            rel = co - np.array(center, np.float32)
            ext = max(np.abs(rel @ c[:3, 0]).max(), np.abs(rel @ c[:3, 1]).max())
            scale = float(ext) * 2.0 * 1.05
        org, dirs, fwd = _rays(cam, ortho, scale, size)
        n = size * size
        pos = np.full((n, 3), np.nan, np.float32)
        nrm = np.zeros((n, 3), np.float32)
        reg = np.full(n, -1, np.int32)
        cast = bvh.ray_cast
        for k in range(n):
            loc, normal, idx, _d = cast(Vector(org[k]), Vector(dirs[k]))
            if loc is not None:
                pos[k] = loc
                if normal.dot(Vector(dirs[k])) > 0:
                    normal = -normal
                nrm[k] = normal
                reg[k] = tri_region[idx]
        hit = ~np.isnan(pos[:, 0])
        depth = np.full(n, np.nan, np.float32)
        depth[hit] = (pos[hit] - np.array(eye, np.float32)) @ np.array(fwd, np.float32)
        r = {
            "size": size, "ortho": ortho, "cam_to_world": np.array(cam, np.float32),
            "eye": np.array(eye, np.float32), "position": pos.reshape(size, size, 3),
            "coverage": float(hit.mean()),
        }
        r["scale" if ortho else "fov"] = scale
        if "depth" in passes:
            r["depth"] = depth.reshape(size, size)
            if hit.any():
                r["depth_range"] = (float(np.nanmin(depth)), float(np.nanmax(depth)))
        if "normal" in passes:
            r["normal"] = nrm.reshape(size, size, 3)
        if "silhouette" in passes:
            r["silhouette"] = hit.reshape(size, size)
        if "region" in passes:
            r["region"] = reg.reshape(size, size)
            r["region_source"] = region_name
        out[key] = r
    return out


def pixel_to_point(v, row, col):
    """World space surface point under pixel (row, col) of one view, or None."""
    p = v["position"][row, col]
    return None if np.isnan(p[0]) else p.copy()


def pixel_ray(v, row, col):
    """(origin, direction) of the ray through pixel (row, col), from the view matrices."""
    s = v["size"]
    c = v["cam_to_world"].astype(np.float64)
    u = (col + 0.5) / s * 2 - 1
    w = -((row + 0.5) / s * 2 - 1)
    if v["ortho"]:
        h = v["scale"] / 2
        return (c[:3, 3] + u * h * c[:3, 0] + w * h * c[:3, 1]).astype(np.float32), -c[:3, 2].astype(np.float32)
    h = math.tan(v["fov"] / 2)
    d = u * h * c[:3, 0] + w * h * c[:3, 1] - c[:3, 2]
    return c[:3, 3].astype(np.float32), (d / np.linalg.norm(d)).astype(np.float32)


def describe_view(v, mode="depth", grid=24):
    """Turn one view into a grid x grid text block.

    mode 'depth': digits 0 (nearest) .. 9 (farthest), '.' background.
    mode 'silhouette': '#' object, '.' background.
    mode 'normal': dominant world axis of the normal: X x Y y Z z (upper = +).
    mode 'region': region id as 0-9 then a-z (mod 36), '.' background.
    """
    s = v["size"]
    idx = (np.arange(grid) * s / grid + s / grid / 2).astype(int).clip(0, s - 1)
    hit = ~np.isnan(v["position"][:, :, 0])[np.ix_(idx, idx)]
    if mode == "depth":
        d = v["depth"][np.ix_(idx, idx)]
        lo, hi = v.get("depth_range", (0.0, 1.0))
        q = np.nan_to_num((d - lo) / max(hi - lo, 1e-6) * 9.999).clip(0, 9).astype(int)
        cells = np.where(hit, q.astype(str), ".")
    elif mode == "silhouette":
        cells = np.where(hit, "#", ".")
    elif mode == "normal":
        nn = v["normal"][np.ix_(idx, idx)]
        ax = np.abs(nn).argmax(-1)
        sign = np.take_along_axis(nn, ax[..., None], -1)[..., 0] > 0
        lut = np.array([["x", "X"], ["y", "Y"], ["z", "Z"]])
        cells = np.where(hit, lut[ax, sign.astype(int)], ".")
    elif mode == "region":
        chars = np.array(list("0123456789abcdefghijklmnopqrstuvwxyz"))
        rg = v["region"][np.ix_(idx, idx)]
        cells = np.where(hit, chars[np.mod(rg, 36)], ".")
    else:
        raise ValueError(mode)
    head = "%s %dx%d coverage=%.2f" % (mode, grid, grid, v["coverage"])
    if mode == "depth" and "depth_range" in v:
        head += " depth=%.3f..%.3f" % v["depth_range"]
    return head + "\n" + "\n".join("".join(r) for r in cells)


def outline(ob, view="front", size=96):
    """Silhouette contour of the largest outer boundary, ordered (Moore tracing).

    Returns {'pixels': (N,2) int [row, col], 'points': (N,3) world surface points}.
    ob may also be a view dict from look(), then 'view' and 'size' are ignored.
    """
    v = ob if isinstance(ob, dict) else next(iter(look(ob, [view] if isinstance(view, str) else [view], size, ("silhouette",)).values()))
    m = np.pad(v["silhouette"], 1)
    rows, cols = np.nonzero(m)
    if not len(rows):
        return {"pixels": np.zeros((0, 2), np.int32), "points": np.zeros((0, 3), np.float32)}
    start = (rows[0], cols[0])  # topmost-leftmost pixel: always on the outer boundary
    nb = [(-1, 0), (-1, 1), (0, 1), (1, 1), (1, 0), (1, -1), (0, -1), (-1, -1)]
    path, cur, back = [start], start, 6  # we came from the left (west)
    for _ in range(m.size):
        for k in range(8):
            d = (back + 1 + k) % 8
            nr, nc = cur[0] + nb[d][0], cur[1] + nb[d][1]
            if m[nr, nc]:
                back = (d + 4) % 8
                cur = (nr, nc)
                break
        else:
            break  # single isolated pixel
        if cur == start:
            break
        path.append(cur)
    px = np.array(path, np.int32) - 1
    pts = v["position"][px[:, 0], px[:, 1]]
    return {"pixels": px, "points": pts.astype(np.float32)}
