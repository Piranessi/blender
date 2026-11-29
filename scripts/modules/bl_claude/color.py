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
    project(ob, photo, box, view)    -> the photo itself laid onto the model from one side
    cutout(photo, box, pins)         -> picture of which part of the photo counts as the animal
    check(ob)                        -> what no photo reached and what is still flat, per part, with a picture
    carry(ob, old_mesh)              -> bring the paint onto a rebuilt mesh (loop.attempt does it for you)
    adjust(ob, brightness, saturation, contrast) -> tune what is painted, by eye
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


def adjust(ob, brightness=1.0, saturation=1.0, contrast=1.0, region=None, soften=3):
    """Tune the colour already on the model by eye: 1.0 leaves a setting alone.

    Photos are often duller than they look (fur in shade, grey light). saturation=1.4 and
    brightness=1.15 after a project() is a common fix. Put two or three settings on a sheet.
    """
    ob = _object(ob)
    attr, a = _get(ob)
    c = np.where(a[:, :3] <= 0.0031308, a[:, :3] * 12.92, 1.055 * np.clip(a[:, :3], 0, None) ** (1 / 2.4) - 0.055)
    grey = c.mean(1, keepdims=True)
    c = grey + (c - grey) * saturation
    c = (c - 0.5) * contrast + 0.5
    c = np.clip(c * brightness, 0.0, 1.0)
    lin = np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4).astype(np.float32)
    return _blend(ob, lin, _mask(ob, region, soften))


def _cutout(px, box, spots=(), pale=False):
    """Which photo pixels are the animal: 1 animal, 0 background, soft at the edge.

    Background is learned from outside the box, the animal from the middle of the box and from
    around any pinned features; each pixel goes to whichever it resembles more, and specks
    (grass blades over fur, fur-coloured dirt) are then cleaned away.
    """
    h, w = px.shape[:2]

    def feat(c):         # Colour plus hue, so dark grass is still unlike dark fur.
        tot = c.sum(-1, keepdims=True) + 0.05
        return np.concatenate([c, c / tot * 1.5], axis=-1)

    def model(samples, k=5):
        samples = samples[:: max(len(samples) // 6000, 1)]
        mid = samples[np.random.default_rng(0).choice(len(samples), k, replace=False)].copy()
        for _ in range(10):
            lab = np.argmin(((samples[:, None] - mid[None]) ** 2).sum(2), axis=1)
            for i in range(k):
                if (lab == i).any():
                    mid[i] = samples[lab == i].mean(0)
        return mid

    f = feat(px)
    ys, xs = np.mgrid[0:h, 0:w]
    x0, y0, x1, y1 = box[0] * w, box[1] * h, box[2] * w, box[3] * h
    out = (xs < x0) | (xs > x1) | (ys < y0) | (ys > y1)
    core = (np.abs(xs - (x0 + x1) / 2) < (x1 - x0) * 0.2) & (np.abs(ys - (y0 + y1) / 2) < (y1 - y0) * 0.2)
    for sx_, sy_ in spots:
        core |= (xs - sx_ * w) ** 2 + (ys - sy_ * h) ** 2 < (0.025 * max(w, h)) ** 2
    if out.sum() < 50 or core.sum() < 50:
        return np.ones((h, w), np.float32)
    rim = np.concatenate([px[:4].reshape(-1, 3), px[-4:].reshape(-1, 3), px[:, :4].reshape(-1, 3), px[:, -4:].reshape(-1, 3)])
    if rim.std(0).max() < 0.04:                      # Plain backdrop (a drawn sheet): no guessing needed.
        m = _plain(px, np.median(rim, 0))
        if pale:
            m &= _box((~_pale(px, np.median(rim, 0))).astype(np.float32), 3) > 0.6
        m = m.astype(np.float32)
        m = (_box(m, max(int(max(h, w) * 0.005), 2)) > 0.97).astype(np.float32)   # Outline pixels are half backdrop.
        m[out] = 0.0
        return np.clip((_box(m, 1) - 0.5) * 4.0 + 0.5, 0.0, 1.0).astype(np.float32)
    flat = f.reshape(-1, f.shape[-1])
    dist = lambda mid: np.sqrt(((flat[:, None] - mid[None]) ** 2).sum(2)).min(1).reshape(h, w)
    m = (dist(model(f[core])) < dist(model(f[out]))).astype(np.float32)
    m[out] = 0.0
    for _ in range(3):                               # Clean specks, soften the edge.
        m = np.clip((_box(m, max(int(max(w, h) * 0.006), 1)) - 0.5) * 4.0 + 0.5, 0.0, 1.0).astype(np.float32)
    return m


def _pale(px, bg):
    """Whitish see-through things on a sheet (insect wings): little colour, lighter than the backdrop."""
    return ((px.max(2) - px.min(2)) < 0.1) & (px.mean(2) > float(np.mean(bg)))


def _plain(px, bg, tol=0.07):
    """Figure on a plain backdrop: everything the backdrop colour cannot reach from the border.
    Grey armour or a white beard on a grey sheet stays part of the figure, as long as it has an outline."""
    like = np.abs(px - bg).max(2) <= tol
    h, w = like.shape
    reach = np.zeros_like(like)
    reach[0], reach[-1], reach[:, 0], reach[:, -1] = like[0], like[-1], like[:, 0], like[:, -1]
    for _ in range(60):
        before = int(reach.sum())
        for axis in (1, 0):
            a, r = (like, reach) if axis == 1 else (like.T, reach.T)
            ids = np.cumsum(~a, axis=1) + np.arange(a.shape[0])[:, None] * (a.shape[1] + 1)
            hit = np.zeros(int(ids.max()) + 1, bool)
            hit[ids[r]] = True
            r |= a & hit[ids]
        if int(reach.sum()) == before:
            break
    return ~reach


def _box(m, k):
    """Box blur of a 2D array, radius k pixels."""
    h, w = m.shape
    c = np.cumsum(np.cumsum(np.pad(m, k + 1, mode="edge"), 0), 1)
    return ((c[2 * k + 1:, 2 * k + 1:] - c[:-2 * k - 1, 2 * k + 1:] - c[2 * k + 1:, :-2 * k - 1]
             + c[:-2 * k - 1, :-2 * k - 1])[:h, :w] / (2 * k + 1) ** 2).astype(np.float32)


def cutout(photo, box, pins=None, path=None):
    """Picture of what project() will treat as the animal in this photo (the rest is dimmed green).

    Look at it before projecting: if grass is kept or fur is lost, move the box or add pins.
    """
    from . import loop
    px = _photo(photo)
    m = _cutout(px, box, list((pins or {}).values()))[..., None]
    show = px * m + (px * 0.25 + np.array([0.0, 0.35, 0.0], np.float32)) * (1.0 - m)
    show = np.concatenate([show, np.ones(show.shape[:2] + (1,), np.float32)], axis=2)[::-1]
    keep, loop._refs[:] = list(loop._refs), []
    try:
        return loop._save([show], path)
    finally:
        loop._refs[:] = keep


_SIDES = {"right": (1, 0, 0), "left": (-1, 0, 0), "front": (0, -1, 0), "back": (0, 1, 0), "top": (0, 0, 1)}


def _align(ob, box, view="right", flip=False, region=None, pins=None, soften=3):
    """How the photo sits on the model from one view.

    u, v: each vertex in the model's own outline box seen from the view (0..1, v downward).
    sol: the map from (u, v, 1) to photo x, y. fx, fy: each vertex's place in the photo.
    """
    from mathutils import Vector
    eye = Vector(_SIDES.get(view, view)).normalized()
    q = eye.to_track_quat('Z', 'Y')
    right, up = np.array(q @ Vector((1, 0, 0)), np.float32), np.array(q @ Vector((0, 1, 0)), np.float32)
    co = _world(ob)
    mask = _mask(ob, region, soften)
    on = mask > 0.5 if region is not None else np.ones(len(co), bool)
    sx, sy = co @ right, co @ up
    x0, xs = float(sx[on].min()), max(float(sx[on].max() - sx[on].min()), 1e-9)
    y1, ys = float(sy[on].max()), max(float(sy[on].max() - sy[on].min()), 1e-9)
    u, v = (sx - x0) / xs, (y1 - sy) / ys
    src = [(0, 0), (1, 0), (0, 1), (1, 1)]
    dst = [(box[0] + cu * (box[2] - box[0]), box[1] + cv * (box[3] - box[1])) for cu, cv in src]
    wt = [1.0] * 4
    if pins and len(pins) >= 2:
        from . import loop
        side = co @ np.array(eye, np.float32)
        wt = [0.2] * 4                                   # With pins, the box is only a loose guide.
        for name, where in pins.items():
            if isinstance(name, str):
                sel = loop._weights(ob, name) > 0.5
                sel &= side >= np.median(side[sel])      # Of a mirrored pair, the one facing the view.
                src.append((float(np.median(u[sel])), float(np.median(v[sel]))))
            else:
                p = np.array(name, np.float32)
                src.append((float((p @ right - x0) / xs), float((y1 - p @ up) / ys)))
            dst.append((1.0 - where[0], where[1]) if flip else tuple(where))
            wt.append(1.0)
    A = np.array([(a, b, 1.0) for a, b in src]) * np.array(wt)[:, None]
    sol = np.linalg.lstsq(A, np.array(dst) * np.array(wt)[:, None], rcond=None)[0]
    fx, fy = (np.stack([u, v, np.ones_like(u)], 1) @ sol).T
    return dict(eye=eye, right=right, up=up, co=co, mask=mask, on=on, u=u, v=v, fx=fx, fy=fy, sol=sol,
                span=(xs, ys))


def project(ob, photo, box, view="right", flip=False, region=None, amount=1.0, both_sides=True,
            key=True, soften=3, pins=None, spread=120, occlude=True, pale=False):
    """Lay the photo itself onto the model, as if projected from one side.

    box=(x0, y0, x1, y1), 0..1 from the left and from the top, is the animal's outline box in the
    photo. It is stretched onto the model's outline as seen from `view` ("right", "left", "front",
    "back", "top", or an eye vector), so the model's pose must roughly match the photo: nose over
    nose, rump over rump. flip=True mirrors the photo when the animal faces the other way.

    pins={"eye": (x, y), "snout": (x, y), "tail": (x, y)} says where named parts (or 3D points)
    are in the photo. With two or more pins the photo is shifted, scaled and sheared so those
    features land on the model's, with the box only as a loose guide. Use pins whenever the
    pose differs at all from the photo (ears, head angle): without them the eye lands on the cheek.

    both_sides also paints the far side with the same picture (animals are near enough symmetric).
    Surfaces seen edge-on get little colour, so a second call from another view fills them.
    key=True removes the background (grass, sky) so it is not painted; cutout(photo, box, pins)
    shows what will be kept. key=False paints everything in the box.
    spread carries the projected colour along the surface into what the view could not see
    (the top of the back, the front of the face from a side photo), so those do not stay a flat
    strip of base colour. 0 turns it off.
    occlude: surfaces hidden behind another part from this view (ribs behind an arm) are skipped.
    pale: on a drawn sheet, do not paint whitish see-through things (wings lying over the body).
    Parts the photo does not really show (feet sunk in grass) are best left out of region= and
    given a plain fill() afterwards.
    This gives real markings and colour variation in one action. Fix what it misses with fill/dab.
    """
    from mathutils import Vector
    ob = _object(ob)
    px = _photo(photo)
    if flip:
        px = px[:, ::-1]
    h, w = px.shape[:2]
    al = _align(ob, box, view, flip, region, pins, soften)
    eye, co, mask, u, fx, fy = al["eye"], al["co"], al["mask"], al["u"], al["fx"], al["fy"]
    inside = (fx >= 0) & (fx <= 1) & (fy >= 0) & (fy <= 1) & (u >= -0.02) & (u <= 1.02)
    ix = np.clip((fx * (w - 1)).astype(int), 0, w - 1)
    iy = np.clip((fy * (h - 1)).astype(int), 0, h - 1)
    got = px[iy, ix]

    n = np.empty(len(co) * 3, np.float32)
    ob.data.vertices.foreach_get("normal", n)
    facing = (n.reshape(-1, 3) @ np.array(ob.matrix_world, np.float32)[:3, :3].T) @ np.array(eye, np.float32)
    if both_sides:
        facing = np.abs(facing)
    t = np.clip((facing - 0.12) / 0.45, 0.0, 1.0) * inside * mask
    if occlude:                          # Not through an arm onto the ribs behind it.
        from mathutils.bvhtree import BVHTree
        tree = BVHTree.FromObject(ob, bpy.context.evaluated_depsgraph_get())
        loc = np.empty(len(co) * 3, np.float32)
        ob.data.vertices.foreach_get("co", loc)
        loc = loc.reshape(-1, 3)
        ray = np.array(ob.matrix_world.inverted().to_3x3() @ eye, np.float32)
        ray /= np.linalg.norm(ray)
        far = (n.reshape(-1, 3) @ ray) < 0
        step = float(np.ptp(loc, 0).max()) * 0.004
        for i in np.where(t > 0.01)[0]:
            d = -ray if far[i] else ray
            if tree.ray_cast(Vector(loc[i] + d * step), Vector(d))[0] is not None:
                t[i] = 0.0

    sure = np.ones(len(co), bool)        # Photo pixels that are animal, not background.
    if key:
        cut = _cutout(px, box, [((1.0 - p[0], p[1]) if flip else p) for p in (pins or {}).values()], pale)
        m = cut[iy, ix]
        t = t * m
        # Only pixels well inside the outline spread: the outline itself is fur mixed with background.
        sure = _box(cut, max(int(max(w, h) * 0.02), 1))[iy, ix] > 0.97

    lin = np.where(got <= 0.04045, got / 12.92, ((got + 0.055) / 1.055) ** 2.4).astype(np.float32)
    t = _soften(ob.data, t.astype(np.float32), 1)
    if spread:
        me = ob.data
        e = np.empty(len(me.edges) * 2, np.int32)
        me.edges.foreach_get("vertices", e)
        e = e.reshape(-1, 2)
        nv = len(t)
        seen = (t > 0.5) & sure
        # Only clearly seen, clearly animal colour spreads; faint traces of background must not.
        acc = (np.concatenate([lin * t[:, None], t[:, None]], axis=1) * seen[:, None]).astype(np.float64)
        fixed = acc.copy()
        deg = (np.bincount(e[:, 0], minlength=nv) + np.bincount(e[:, 1], minlength=nv) + 1)[:, None]
        for _ in range(spread):
            nxt = acc.copy()
            for k in range(4):
                nxt[:, k] += np.bincount(e[:, 0], weights=acc[e[:, 1], k], minlength=nv) \
                    + np.bincount(e[:, 1], weights=acc[e[:, 0], k], minlength=nv)
            acc = nxt / deg
            acc[seen] = fixed[seen]                  # What the photo showed stays as it was.
        reach = acc[:, 3] > 1e-4
        lin = lin.copy()
        lin[reach] = (acc[reach, :3] / acc[reach, 3:4]).astype(np.float32)
        t = np.where(seen, t, 0.0)
        _cover(ob, np.where(seen, t, 0.0) * amount)
        t = np.maximum(t, reach * mask * np.clip(acc[:, 3] / 0.02, 0.0, 1.0).astype(np.float32))
    else:
        _cover(ob, t * amount)
    return _blend(ob, lin, t * amount)


def _cover(ob, t):
    """Remember which vertices got their colour straight from a photo (for check())."""
    me = ob.data
    attr = me.attributes.get("claude_photo") or me.attributes.new("claude_photo", 'FLOAT', 'POINT')
    old = np.empty(len(me.vertices), np.float32)
    attr.data.foreach_get("value", old)
    attr.data.foreach_set("value", np.maximum(old, t.astype(np.float32)))


def heal(ob, rounds=25, below=0.5):
    """Colour everything no photo reached from the nearest photo-coloured surface around it.

    Use after the last project(): insides of legs, under the chin, under the arms. It flows
    along the surface, so a gap takes the colour of its own edges. check() afterwards still
    shows these places in magenta: they are guessed, not seen."""
    ob = _object(ob)
    me = ob.data
    attr, col = _get(ob)
    cov = me.attributes.get("claude_photo")
    if cov is None:
        raise ValueError("nothing has been projected onto %s yet" % ob.name)
    t = np.empty(len(me.vertices), np.float32)
    cov.data.foreach_get("value", t)
    seen = t >= below
    e = np.empty(len(me.edges) * 2, np.int32)
    me.edges.foreach_get("vertices", e)
    e = e.reshape(-1, 2)
    nv = len(t)
    if not seen.any():
        raise ValueError("no photo-coloured surface on %s to heal from" % ob.name)
    from mathutils.kdtree import KDTree
    co = np.empty(nv * 3, np.float32)
    me.vertices.foreach_get("co", co)
    co = co.reshape(-1, 3)
    src = np.where(seen)[0]
    kd = KDTree(len(src))
    for j, i in enumerate(src):
        kd.insert(co[i], j)
    kd.balance()
    got = ~seen
    for i in np.where(got)[0]:                       # Start from the nearest seen colour, however far.
        col[i, :3] = col[src[kd.find(co[i])[1]], :3]
    deg = (np.bincount(e[:, 0], minlength=nv) + np.bincount(e[:, 1], minlength=nv) + 1)[:, None]
    rgb = col[:, :3].astype(np.float64)
    for _ in range(rounds):                          # Then let it even out along the surface.
        nxt = rgb.copy()
        for k in range(3):
            nxt[:, k] += np.bincount(e[:, 0], weights=rgb[e[:, 1], k], minlength=nv) \
                + np.bincount(e[:, 1], weights=rgb[e[:, 0], k], minlength=nv)
        nxt /= deg
        rgb[got] = nxt[got]
    col[:, :3] = rgb.astype(np.float32)
    _put(ob, attr, col)
    return "%d of %d vertices healed" % (int(got.sum()), nv)


def check(ob, size=300, path=None):
    """What is still wrong with the colour, as a list (worst first) and a picture.

    For every part: how much of it got its colour straight from a photo, and whether it is one
    flat colour. In the picture, everything no photo reached is tinted magenta. Flat or
    uncovered is not always a fault (inner ears, soles), but it is where to look next.
    """
    from . import loop
    ob = _object(ob)
    attr, a = _get(ob)
    cov = np.zeros(len(a), np.float32)
    if ob.data.attributes.get("claude_photo"):
        ob.data.attributes["claude_photo"].data.foreach_get("value", cov)
    srgb = np.clip(a[:, :3], 0, None) ** (1 / 2.2)
    rows = []
    for name in loop.parts(ob):
        sel = loop._weights(ob, name) > 0.5
        if not sel.any():
            continue
        rows.append(dict(part=name, from_photo=round(float((cov[sel] > 0.3).mean()), 2),
                         flat=bool(srgb[sel].std(0).mean() < 0.02)))
    rows.sort(key=lambda r: (r["from_photo"], not r["flat"]))
    keep = a.copy()
    miss = (cov < 0.3)[:, None]
    a[:, :3] = np.where(miss, a[:, :3] * 0.35 + np.array([0.65, 0.0, 0.55], np.float32), a[:, :3])
    _put(ob, attr, a)
    try:
        pic = loop.glance(ob, views=((1, -0.4, 0.2), "front", (-0.7, 0.8, 0.3), "top"), size=size, path=path)
    finally:
        _put(ob, attr, keep)
    return dict(picture=pic, magenta="no photo reached here", from_photo_overall=round(float((cov > 0.3).mean()), 2),
                parts=rows)


def carry(ob, old_mesh):
    """Bring the paint from an older mesh of this object onto its new mesh (after a rebuild).

    loop.attempt() does this by itself when an action rebuilds the mesh, so adding or moving a
    part late no longer costs the colour. The UVs do not survive: run texture(ob, redo=True).
    """
    from mathutils import kdtree
    ob = _object(ob)
    src = old_mesh.color_attributes.get(NAME)
    if src is None:
        return dict(carried=0)
    n = len(old_mesh.vertices)
    oc = np.empty(n * 3, np.float32)
    old_mesh.vertices.foreach_get("co", oc)
    oc = oc.reshape(-1, 3)
    kd = kdtree.KDTree(n)
    for i, p in enumerate(oc):
        kd.insert(p, i)
    kd.balance()
    me = ob.data
    nc = np.empty(len(me.vertices) * 3, np.float32)
    me.vertices.foreach_get("co", nc)
    idx = np.fromiter((kd.find(p)[1] for p in nc.reshape(-1, 3)), np.int64, len(me.vertices))
    col = np.empty(n * 4, np.float32)
    src.data.foreach_get("color", col)
    attr, _a = _get(ob)
    _put(ob, attr, col.reshape(-1, 4)[idx])
    if old_mesh.attributes.get("claude_photo"):
        cov = np.empty(n, np.float32)
        old_mesh.attributes["claude_photo"].data.foreach_get("value", cov)
        _cover(ob, cov[idx])
    return dict(carried=len(idx))


def _relaxed(me, rounds=20):
    """Vertex positions with the fine relief smoothed away (for unwrapping only)."""
    e = np.empty(len(me.edges) * 2, np.int32)
    me.edges.foreach_get("vertices", e)
    e = e.reshape(-1, 2)
    co = np.empty(len(me.vertices) * 3, np.float32)
    me.vertices.foreach_get("co", co)
    co = co.reshape(-1, 3).astype(np.float64)
    n = len(co)
    deg = (np.bincount(e[:, 0], minlength=n) + np.bincount(e[:, 1], minlength=n) + 1)[:, None]
    for _ in range(rounds):
        acc = co.copy()
        for k in range(3):
            acc[:, k] += np.bincount(e[:, 0], weights=co[e[:, 1], k], minlength=n) \
                + np.bincount(e[:, 1], weights=co[e[:, 0], k], minlength=n)
        co = acc / deg
    return co.astype(np.float32)


def texture(ob, size=1024, path=None, redo=False):
    """Give the model UVs and a texture image of its colour, and a material that uses it.

    The mesh is unwrapped (existing UVs are kept unless redo=True), the painted colour is drawn
    into the image, and the material's base colour is wired to it. The unwrap is worked out on
    a smoothed copy of the shape, so fur and wrinkles do not shatter it into crumbs. This is what an export to a game engine or
    another program carries. Returns the image path.
    """
    import gpu
    from gpu_extras.batch import batch_for_shader
    from mathutils import Matrix
    ob = _object(ob)
    me = ob.data
    attr, col = _get(ob)
    unwrapped = False
    if redo or not me.uv_layers:
        if not me.uv_layers:
            me.uv_layers.new(name="UVMap")
        from .hands import _view3d
        bpy.context.view_layer.objects.active = ob
        real = np.empty(len(me.vertices) * 3, np.float32)
        me.vertices.foreach_get("co", real)
        me.vertices.foreach_set("co", _relaxed(me).ravel())
        me.update()
        try:
            with bpy.context.temp_override(**_view3d()):
                bpy.ops.object.mode_set(mode='EDIT')
                try:
                    bpy.ops.mesh.select_all(action='SELECT')
                    bpy.ops.uv.smart_project(angle_limit=1.4, island_margin=0.004)
                finally:
                    bpy.ops.object.mode_set(mode='OBJECT')
        finally:
            ob.data.vertices.foreach_set("co", real)
            ob.data.update()
        me = ob.data
        attr, col = _get(ob)
        unwrapped = True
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
    back = np.append(col[:, :3].mean(0), 0.0)           # Alpha 0 marks pixels no island covers.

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
        px = np.array(buf, dtype=np.float32).reshape(size, size, 4)
    finally:
        off.free()
    # Grow every island outward a few pixels so seams never show the background colour.
    done = px[..., 3] > 0.5
    for _ in range(8):
        acc = np.zeros_like(px[..., :3])
        cnt = np.zeros(px.shape[:2], np.float32)
        for dy, dx in ((0, 1), (0, -1), (1, 0), (-1, 0)):
            acc += np.roll(px[..., :3] * done[..., None], (dy, dx), (0, 1))
            cnt += np.roll(done, (dy, dx), (0, 1))
        grow = ~done & (cnt > 0)
        px[grow, :3] = acc[grow] / cnt[grow][:, None]
        done = done | grow
    px[..., 3] = 1.0
    px = px.ravel()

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
    return dict(image=path, size=size, unwrapped=unwrapped, material=mat.name)
