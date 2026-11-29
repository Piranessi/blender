# SPDX-License-Identifier: GPL-2.0-or-later
"""
bl_claude.color: colour on the model, taken from the reference photo, and a UV texture of it.

Shape plus colour is what reads as real; carved surface detail adds far less. Colour is painted
per vertex (the block-out mesh is dense enough), shows in every bl_claude.loop picture, and is
undone by loop.undo() like any other attempt. Each call is one big action to glance at.

    palette(photo, n=5)              -> the photo's main colours, most common first
    sample(photo, x, y)              -> the colour at a spot in the photo (0..1 from the left, from the top)
    fill(ob, color, region)          -> flat coat on a part, a list of parts, or everything
    gradient(ob, top, bottom)        -> two colours blended by height, or by="facing" for a pale belly
    speckle(ob, color, region)       -> broken-up patches or streaks of a second colour
    dab(ob, at, radius, color)       -> a round spot: eye, nose, ear tip, tail tip
    texture(ob, size=1024)           -> UV unwrap, bake the colour to an image, set up the material

Colours are "#rrggbb" or (r, g, b) in 0..1, as you would read them off a photo. Region names
are the recipe parts (bl_claude.loop.parts(ob)). Needs Object Mode.
"""

import os

import bpy
import numpy as np

NAME = "Color"
_BASE = "#b8b8b8"


def _object(ob):
    if isinstance(ob, str):
        ob = bpy.data.objects[ob]
    return ob or bpy.context.view_layer.objects.active


def _rgb(c):
    """A colour as read off a photo, to the linear values the mesh stores."""
    if isinstance(c, str):
        c = c.lstrip("#")
        c = [int(c[i:i + 2], 16) / 255.0 for i in (0, 2, 4)]
    c = np.array(c[:3], np.float32)
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4).astype(np.float32)


def _hex(c):
    return "#%02x%02x%02x" % tuple(int(round(float(v) * 255)) for v in np.clip(c[:3], 0, 1))


def _get(ob):
    me = ob.data
    attr = me.color_attributes.get(NAME)
    if attr is None:
        attr = me.color_attributes.new(NAME, 'FLOAT_COLOR', 'POINT')
        attr.data.foreach_set("color", np.tile(np.append(_rgb(_BASE), 1.0).astype(np.float32), len(me.vertices)))
    me.color_attributes.active_color = attr
    me.color_attributes.render_color_index = list(me.color_attributes).index(attr)
    a = np.empty(len(me.vertices) * 4, np.float32)
    attr.data.foreach_get("color", a)
    return attr, a.reshape(-1, 4)


def _put(ob, attr, a):
    attr.data.foreach_set("color", a.ravel())
    ob.data.update()


def _world(ob):
    me = ob.data
    co = np.empty(len(me.vertices) * 3, np.float32)
    me.vertices.foreach_get("co", co)
    m = np.array(ob.matrix_world, np.float32)
    return co.reshape(-1, 3) @ m[:3, :3].T + m[:3, 3]


def _soften(me, w, rounds):
    """Blur a per-vertex mask along the mesh so colour edges are soft, not stair-stepped."""
    if not rounds:
        return w
    e = np.empty(len(me.edges) * 2, np.int32)
    me.edges.foreach_get("vertices", e)
    e = e.reshape(-1, 2)
    n = len(w)
    deg = np.bincount(e[:, 0], minlength=n) + np.bincount(e[:, 1], minlength=n) + 1
    w = w.astype(np.float64)
    for _ in range(rounds):
        w = (w + np.bincount(e[:, 0], weights=w[e[:, 1]], minlength=n)
             + np.bincount(e[:, 1], weights=w[e[:, 0]], minlength=n)) / deg
    return w.astype(np.float32)


def _mask(ob, region, soften):
    if region is None:
        return np.ones(len(ob.data.vertices), np.float32)
    from . import loop
    return _soften(ob.data, np.clip(loop._weights(ob, region), 0.0, 1.0), soften)


def _blend(ob, color, amount):
    """Mix `color` (one colour, or one per vertex) into the mesh by a per-vertex amount."""
    attr, a = _get(ob)
    t = np.clip(amount, 0.0, 1.0)[:, None]
    a[:, :3] = a[:, :3] * (1.0 - t) + color * t
    _put(ob, attr, a)
    return dict(painted=int((amount > 0.02).sum()), of=len(a))


def fill(ob, color, region=None, amount=1.0, soften=3):
    """A flat coat of one colour on a part, a list of parts, or (region=None) the whole model."""
    ob = _object(ob)
    return _blend(ob, _rgb(color), _mask(ob, region, soften) * amount)


def gradient(ob, top, bottom, region=None, by="height", middle=0.5, sharp=1.0, amount=1.0, soften=3):
    """Two colours blended across the model.

    by="height": `top` above, `bottom` below (dark back, pale legs).
    by="facing": `top` where the surface faces up, `bottom` where it faces down. This is the pale
    belly and dark back most animals have, and it follows the shape instead of cutting straight across.
    middle moves the boundary (0..1); sharp above 1 tightens it, below 1 spreads it.
    """
    ob = _object(ob)
    mask = _mask(ob, region, soften)
    if by == "facing":
        n = np.empty(len(ob.data.vertices) * 3, np.float32)
        ob.data.vertices.foreach_get("normal", n)
        t = (n.reshape(-1, 3) @ np.array(ob.matrix_world, np.float32)[:3, :3].T)[:, 2] * 0.5 + 0.5
    else:
        z = _world(ob)[:, 2]
        on = mask > 0.5 if (mask > 0.5).any() else np.ones(len(z), bool)
        t = (z - z[on].min()) / max(float(z[on].max() - z[on].min()), 1e-9)
    t = np.clip((t - middle) * sharp * 2.0 + 0.5, 0.0, 1.0)
    t = (t * t * (3.0 - 2.0 * t))[:, None]
    return _blend(ob, _rgb(bottom) * (1.0 - t) + _rgb(top) * t, mask * amount)


def _noise(p, seed):
    """Smooth 3D value noise, 0..1, for an array of points."""
    i = np.floor(p).astype(np.int64)
    f = (p - i).astype(np.float32)
    f = f * f * (3.0 - 2.0 * f)

    def h(x, y, z):
        v = (x * 73856093) ^ (y * 19349663) ^ (z * 83492791) ^ (seed * 2654435761)
        v = (v ^ (v >> 13)) * 1274126177
        return ((v ^ (v >> 16)) & 0xFFFF).astype(np.float32) / 65535.0

    out = 0.0
    for dx in (0, 1):
        for dy in (0, 1):
            for dz in (0, 1):
                wgt = (f[:, 0] if dx else 1 - f[:, 0]) * (f[:, 1] if dy else 1 - f[:, 1]) * (f[:, 2] if dz else 1 - f[:, 2])
                out = out + wgt * h(i[:, 0] + dx, i[:, 1] + dy, i[:, 2] + dz)
    return out


def speckle(ob, color, region=None, size=0.004, cover=0.4, amount=0.7, stretch=(1.0, 1.0, 1.0),
            seed=0, soften=3):
    """Break a coat up with patches of a second colour, so it does not look like plastic.

    size is the patch size in metres; cover is how much of the region gets the colour (0..1).
    stretch=(1, 4, 1) pulls patches into streaks along Y (nose to tail): a ticked, furry coat.
    Large size with low cover gives markings; small size with cover 0.5 gives grain.
    """
    ob = _object(ob)
    p = _world(ob) / (np.array(stretch, np.float32) * size)
    n = _noise(p, seed) * 0.65 + _noise(p * 2.3 + 11.0, seed + 1) * 0.35
    cut = np.quantile(n, 1.0 - cover)
    t = np.clip((n - cut) / 0.06 + 0.5, 0.0, 1.0)
    return _blend(ob, _rgb(color), t * _mask(ob, region, soften) * amount)


def dab(ob, at, radius, color, symmetry=None, amount=1.0, hard=0.6):
    """A round spot of colour at a world point: an eye, a nose, an ear tip. symmetry="X" mirrors it.

    `at` may also be a part name (the spot sits at that part's centre). hard is how much of the
    radius is solid colour before it fades (0 is all fade, 1 is a crisp edge).
    """
    ob = _object(ob)
    w = _world(ob)
    if isinstance(at, str):
        from . import loop
        sel = loop._weights(ob, at) > 0.5
        pts = w[sel]
        if symmetry:
            pts = pts[pts[:, 0] > ob.matrix_world.translation.x]
        at = (pts.min(0) + pts.max(0)) / 2
    at = np.array(at, np.float32)
    spots = [at]
    if symmetry and "X" in symmetry.upper():
        cx = ob.matrix_world.translation.x
        spots.append(np.array([2 * cx - at[0], at[1], at[2]], np.float32))
    t = np.zeros(len(w), np.float32)
    for s in spots:
        d = np.linalg.norm(w - s, axis=1) / radius
        t = np.maximum(t, np.clip((1.0 - d) / max(1.0 - hard, 1e-3), 0.0, 1.0))
    return _blend(ob, _rgb(color), t * amount)


def _photo(path):
    img = bpy.data.images.load(path)
    try:
        w, h = img.size
        px = np.empty(w * h * 4, np.float32)
        img.pixels.foreach_get(px)
        return px.reshape(h, w, 4)[::-1, :, :3].copy()      # Top row first, as you see it.
    finally:
        bpy.data.images.remove(img)


def sample(photo, x, y, r=0.03):
    """The colour at a spot in a photo: x from the left, y from the top, both 0..1."""
    px = _photo(photo)
    h, w = px.shape[:2]
    k = max(int(r * max(w, h)), 1)
    cx, cy = int(x * (w - 1)), int(y * (h - 1))
    return _hex(np.median(px[max(cy - k, 0):cy + k + 1, max(cx - k, 0):cx + k + 1].reshape(-1, 3), axis=0))


def palette(photo, n=5, box=None):
    """The main colours of a photo, most common first, as (colour, share).

    box=(x0, y0, x1, y1) in 0..1 limits it to part of the photo, so the animal's colours are
    not drowned by grass or sky.
    """
    px = _photo(photo)
    h, w = px.shape[:2]
    if box:
        px = px[int(box[1] * h):max(int(box[3] * h), 1), int(box[0] * w):max(int(box[2] * w), 1)]
    px = px.reshape(-1, 3)
    px = px[:: max(len(px) // 20000, 1)]
    rng = np.random.default_rng(0)
    mid = px[rng.choice(len(px), n, replace=False)]
    for _ in range(12):
        lab = np.argmin(((px[:, None] - mid[None]) ** 2).sum(2), axis=1)
        for k in range(n):
            if (lab == k).any():
                mid[k] = px[lab == k].mean(0)
    share = np.bincount(lab, minlength=n) / len(px)
    return [(_hex(mid[k]), round(float(share[k]), 2)) for k in np.argsort(-share)]


def texture(ob, size=1024, path=None):
    """Give the model UVs and a texture image of its colour, and a material that uses it.

    The mesh is unwrapped (existing UVs are kept), the painted colour is drawn into the image,
    and the material's base colour is wired to it. This is what an export to a game engine or
    another program carries. Returns the image path.
    """
    import gpu
    from gpu_extras.batch import batch_for_shader
    from mathutils import Matrix
    ob = _object(ob)
    me = ob.data
    attr, col = _get(ob)
    if not me.uv_layers:
        me.uv_layers.new(name="UVMap")
        from .hands import _view3d
        bpy.context.view_layer.objects.active = ob
        with bpy.context.temp_override(**_view3d()):
            bpy.ops.object.mode_set(mode='EDIT')
            try:
                bpy.ops.mesh.select_all(action='SELECT')
                bpy.ops.uv.smart_project(island_margin=0.003)
            finally:
                bpy.ops.object.mode_set(mode='OBJECT')
        me = ob.data
    me.calc_loop_triangles()
    tri = np.empty(len(me.loop_triangles) * 3, np.int32)
    me.loop_triangles.foreach_get("loops", tri)
    uv = np.empty(len(me.loops) * 2, np.float32)
    me.uv_layers.active.data.foreach_get("uv", uv)
    lv = np.empty(len(me.loops), np.int32)
    me.loops.foreach_get("vertex_index", lv)
    pos = uv.reshape(-1, 2)[tri] * 2.0 - 1.0
    rgba = col[lv[tri]].copy()
    rgba[:, 3] = 1.0
    back = np.append(col[:, :3].mean(0), 1.0)           # Seams fade to the average colour, not black.

    off = gpu.types.GPUOffScreen(size, size, format='RGBA32F')
    try:
        with off.bind():
            fb = gpu.state.active_framebuffer_get()
            fb.clear(color=tuple(float(v) for v in back))
            with gpu.matrix.push_pop(), gpu.matrix.push_pop_projection():
                gpu.matrix.load_identity()
                gpu.matrix.load_projection_matrix(Matrix.Identity(4))
                shader = gpu.shader.from_builtin('SMOOTH_COLOR')
                gpu.state.blend_set('NONE')
                batch_for_shader(shader, 'TRIS', {"pos": pos.tolist(), "color": rgba.tolist()}).draw(shader)
            buf = fb.read_color(0, 0, size, size, 4, 0, 'FLOAT')
        buf.dimensions = size * size * 4
        px = np.array(buf, dtype=np.float32)
    finally:
        off.free()

    name = ob.name + "_color"
    img = bpy.data.images.get(name)
    if img is None or tuple(img.size) != (size, size):
        if img is not None:
            bpy.data.images.remove(img)
        img = bpy.data.images.new(name, size, size, alpha=False, float_buffer=False)
    img.pixels.foreach_set(np.clip(px, 0.0, 1.0) ** (1 / 2.2))   # Stored as an ordinary sRGB picture.
    path = path or os.path.join(os.path.dirname(bpy.data.filepath) or bpy.app.tempdir, name + ".png")
    img.filepath_raw = path
    img.file_format = 'PNG'
    img.save()

    mat = bpy.data.materials.get(name) or bpy.data.materials.new(name)
    mat.use_nodes = True
    nodes, links = mat.node_tree.nodes, mat.node_tree.links
    bsdf = next((n for n in nodes if n.type == 'BSDF_PRINCIPLED'), None) or nodes.new("ShaderNodeBsdfPrincipled")
    tex = nodes.get("claude_color") or nodes.new("ShaderNodeTexImage")
    tex.name = "claude_color"
    tex.image = img
    links.new(tex.outputs["Color"], bsdf.inputs["Base Color"])
    bsdf.inputs["Roughness"].default_value = 0.85
    if not me.materials:
        me.materials.append(mat)
    else:
        me.materials[0] = mat
    return dict(image=path, size=size, islands_from="existing UVs" if len(me.uv_layers) > 1 else "smart unwrap",
                material=mat.name)
