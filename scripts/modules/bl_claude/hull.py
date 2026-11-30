# SPDX-License-Identifier: GPL-2.0-or-later
"""
bl_claude.hull: a whole body straight from a turnaround sheet, instead of guessed capsules.

A sheet from bl_claude.genref (or any drawing with a plain background) shows the same subject
straight on from two directions. That is enough for a block-out with the right proportions:

    v = hull.views(sheet, kind="humanoid")        -> {"front": path, "side": path, "back": path}, one crop each
    hull.build("Elf", v["front"], v["side"])      -> the object: front outline exactly, depth from the side view
    hull.paint("Elf", v)                          -> every view projected on as colour

How it works, so you know what to expect: the first picture's outline is blown up like a
balloon (limbs come out round), then each height is made as deep as the second picture says,
with its small bumps (nose, chin, brow) kept as a ridge down the middle. Both outlines are
reproduced. What neither outline shows is not there: eye sockets, cheeks, nostrils; arms
held against the body merge into it, and anything that overlaps
in the first picture (a tail behind the legs, the far wing, paired legs seen from the side) is
one lump or missing. Cut those out with erase= and add them as recipe parts
(cb.add_part with mirror), exactly as for any recipe: the hull is the recipe part "body".

kinds: "front+side" (people: front picture, then side picture facing left)
       "side+top"   (long animals: side picture facing left, then top picture with the head to the left)
"""

import os

import numpy as np

from . import color as _c

DIR = os.path.expanduser("~/claudes-room/hulls")
_BAND = 6            # Cells of true-ish distance kept either side of the surface.


# ---------------------------------------------------------------------------- pictures

def _blur(m, k):
    return _c._box(m.astype(np.float32), k) if k > 0 else m.astype(np.float32)


def _bg(px):
    edge = np.concatenate([px[:6].reshape(-1, 3), px[-6:].reshape(-1, 3), px[:, :6].reshape(-1, 3),
                           px[:, -6:].reshape(-1, 3)])
    return np.median(edge, 0)


def _figure(px, pale=False):
    """Which pixels are the subject on a plain background. pale=True also drops whitish see-through
    things (insect wings), so only the solid body is left."""
    bg = _bg(px)
    fg = _c._plain(px, bg)
    if pale:
        fg &= _blur(~_c._pale(px, bg), 3) > 0.6      # Wing veins and edges go with the wing.
    k = max(int(max(px.shape[:2]) * 0.002), 1)
    return _blur(fg, k) > 0.5                        # Opening: ground lines and specks vanish.


def _runs(on, min_len, min_gap):
    """[start, stop) runs of True in a 1D array; short gaps joined, short runs dropped."""
    out, start = [], None
    for i, c in enumerate(list(on) + [False]):
        if c and start is None:
            start = i
        elif not c and start is not None:
            if out and start - out[-1][1] < min_gap:
                out[-1][1] = i
            else:
                out.append([start, i])
            start = None
    return [r for r in out if r[1] - r[0] >= min_len]


def _components(m):
    """Label connected blobs of a bool image (0 = background), by spreading the smallest label."""
    lab = np.where(m, np.arange(1, m.size + 1).reshape(m.shape), 0)
    for _ in range(400):
        before = lab.copy()
        for axis in (1, 0):
            a, mm = (lab, m) if axis == 1 else (lab.T, m.T)
            run = np.cumsum(~mm, axis=1) + np.arange(a.shape[0])[:, None] * (a.shape[1] + 1)
            low = np.full(int(run.max()) + 1, m.size + 2)
            np.minimum.at(low, run[mm], a[mm])
            a[mm] = low[run[mm]]
        if (lab == before).all():
            break
    return lab


_ORDER = {"humanoid": ("front", "side", "back"), "piece": ("front", "side", "back", "top", "threequarter"), "creature": ("side", "front", "top"),
          "long": ("side", "top", "front")}


def _write(px, path):
    import bpy
    h, w = px.shape[:2]
    img = bpy.data.images.new("hull_crop", w, h, alpha=False)
    try:
        rgba = np.concatenate([px[::-1], np.ones((h, w, 1), np.float32)], 2)
        img.pixels.foreach_set(rgba.ravel())
        img.filepath_raw, img.file_format = path, "PNG"
        img.save()
    finally:
        bpy.data.images.remove(img)
    return path


def views(sheet, kind="humanoid", names=None):
    """Cut a turnaround sheet into one picture per view. Returns {view name: path}.

    names overrides the order of views on the sheet (left to right, then top to bottom).
    Look at the crops once (loop.show or Read): generators sometimes swap or drop a view.
    """
    names = tuple(names or _ORDER[kind])
    px = _c._photo(sheet)
    fg = _figure(px)
    h, w = fg.shape
    f = max(int(max(h, w) / 400), 1)                          # Label connected figures at reduced size.
    small = fg[: h // f * f, : w // f * f].reshape(h // f, f, w // f, f).any((1, 3))
    lab = _components(small)
    ids, area = np.unique(lab[lab > 0], return_counts=True)
    ids = ids[np.argsort(-area)][:len(names)]
    bg = _bg(px)
    stem = os.path.splitext(sheet)[0].replace("-turnaround", "")
    out = {}
    if len(ids) == len(names) and area.max() and np.sort(area)[::-1][len(names) - 1] > 0.15 * area.max():
        boxes = []
        for i in ids:
            rr, cc = np.where(lab == i)
            boxes.append((cc.min() * f, rr.min() * f, (cc.max() + 1) * f, (rr.max() + 1) * f, i))
        # Left to right; in a "long" sheet the two on the left are stacked, top first.
        boxes.sort(key=lambda b_: b_[0] + b_[2])
        if kind == "long":
            boxes[:-1] = sorted(boxes[:-1], key=lambda b_: b_[1])
        big = np.kron(lab, np.ones((f, f), lab.dtype))
        big = np.pad(big, ((0, h - big.shape[0]), (0, w - big.shape[1])))
        for name, (a, c, b, d, i) in zip(names, boxes):
            m = int(max(b - a, d - c) * 0.06) + 4
            grow = _blur(big == i, f + 1) > 0.01                # The figure with a rim, nothing of its neighbours.
            own = np.where(grow[:, :, None], px, bg[None, None, :]).astype(np.float32)
            out[name] = _write(own[max(c - m, 0):d + m, max(a - m, 0):b + m], "%s-%s.png" % (stem, name))
        return out
    # Figures touch each other: fall back to cutting at the thinnest columns.
    cover = fg.mean(0)
    col_runs = _runs(cover > 0.01, w * 0.03, w * 0.012)
    if kind != "long" and len(col_runs) < len(names) and col_runs:
        a0, b0 = col_runs[0][0], col_runs[-1][1]
        cuts = [a0]
        for k in range(1, len(names)):
            mid = a0 + (b0 - a0) * k / len(names)
            lo_, hi_ = int(mid - (b0 - a0) * 0.1), int(mid + (b0 - a0) * 0.1)
            cuts.append(lo_ + int(np.argmin(cover[lo_:hi_])))
        cuts.append(b0)
        col_runs = [[cuts[k], cuts[k + 1]] for k in range(len(names))]
    blobs = []
    for a, b in col_runs:
        for c, d in _runs(fg[:, a:b].mean(1) > 0.01, h * 0.05, h * 0.03):
            blobs.append((a, c, b, d))
    blobs = sorted(sorted(blobs, key=lambda r: -(r[2] - r[0]) * (r[3] - r[1]))[:len(names)])
    if len(blobs) != len(names):
        raise ValueError("found %d figures on the sheet, expected %d (%s): pass names= for the views that "
                         "are there, or ask for the sheet again" % (len(blobs), len(names), ", ".join(names)))
    for name, (a, c, b, d) in zip(names, blobs):
        m = int(max(b - a, d - c) * 0.06) + 4
        own = np.full(px.shape, bg, np.float32)       # Neighbouring figures must not peek into the margin.
        own[c:d, a:b] = px[c:d, a:b]
        out[name] = _write(own[max(c - m, 0):d + m, max(a - m, 0):b + m], "%s-%s.png" % (stem, name))
    return out


def _mask(path, pale=False, erase=(), turn=0):
    """Tight bool mask of the figure in a crop. erase: boxes (x0, y0, x1, y1 as fractions of the
    crop) to blank out first. turn: quarter turns (anticlockwise) applied before use."""
    px = _c._photo(path)
    fg = _figure(px, pale)
    h, w = fg.shape
    for x0, y0, x1, y1 in erase:
        fg[int(y0 * h):int(y1 * h), int(x0 * w):int(x1 * w)] = False
    if turn:
        fg = np.rot90(fg, turn)
    rows, cols = np.where(fg.any(1))[0], np.where(fg.any(0))[0]
    return fg[rows.min():rows.max() + 1, cols.min():cols.max() + 1]


def _resize(m, rows, cols):
    k = max(int(m.shape[0] / rows / 2), 0)
    s = _blur(m, k)
    return s[np.linspace(0, m.shape[0] - 1, rows).astype(int)][:, np.linspace(0, m.shape[1] - 1, cols).astype(int)] > 0.5


# ---------------------------------------------------------------------------- inflation

def _poisson(mask):
    """u with laplacian(u) = -2 inside the mask, 0 outside. sqrt(u) is a half-circle across any strip."""
    def solve(m, u, rounds):
        for _ in range(rounds):
            p = np.pad(u, 1)
            u = (p[:-2, 1:-1] + p[2:, 1:-1] + p[1:-1, :-2] + p[1:-1, 2:] + 2.0) * 0.25 * m
        return u

    h, w = mask.shape
    f = 4
    H, W = (h + f - 1) // f * f, (w + f - 1) // f * f
    big = np.zeros((H, W), np.float32)
    big[:h, :w] = mask
    small = big.reshape(H // f, f, W // f, f).mean((1, 3)) > 0.5
    u = solve(small, np.zeros(small.shape, np.float32), 1500)
    u = np.kron(u, np.ones((f, f), np.float32)) * (f * f)
    return solve(big, u * big, 250)[:h, :w]


def _outside(mask, band):
    """Rough distance (cells) from the mask for cells outside it, up to band."""
    d = np.zeros(mask.shape, np.float32)
    grown = mask.copy()
    for i in range(1, band + 1):
        p = np.pad(grown, 1)
        nxt = p[:-2, 1:-1] | p[2:, 1:-1] | p[1:-1, :-2] | p[1:-1, 2:]
        if i % 2 == 0:
            nxt |= p[:-2, :-2] | p[2:, 2:] | p[:-2, 2:] | p[2:, :-2]
        d[nxt & ~grown] = i
        grown = nxt
    d[~grown] = band + 1
    return d


def _box1(a, k):
    return np.convolve(np.pad(a, k, mode="edge"), np.ones(2 * k + 1) / (2 * k + 1), mode="valid")


def _depths(sec, n):
    """Near and far edge (cells) of the main run in each row of the second picture: once as drawn
    (short spikes such as tails removed), once as the broad shape with small features smoothed off."""
    lo, hi = np.full(n, np.nan), np.full(n, np.nan)
    for i in range(n):
        runs = _runs(sec[i], 1, 2)
        if runs:
            lo[i], hi[i] = max(runs, key=lambda r: r[1] - r[0])
    ok = ~np.isnan(lo)
    x = np.arange(n)
    lo, hi = np.interp(x, x[ok], lo[ok]), np.interp(x, x[ok], hi[ok])

    def drawn(a):
        p = np.pad(a, 3, mode="edge")
        return _box1(np.median(np.stack([p[k:k + n] for k in range(7)]), 0), 2)

    lo, hi = drawn(lo), drawn(hi)
    k = max(n // 50, 2)
    broad = lambda a: _box1(_box1(a, k), k)
    return lo, hi, broad(lo), broad(hi)


def _inflate(P, e, limb=0.6, ridge=0.3):
    """Half-depth (cells) at every cell of the first picture P[i, a]; which cells are limbs; and
    how much of the second picture's small features (nose, chin) each cell takes: all of it on
    the middle line of a single trunk, fading to the sides; all of it on paired legs."""
    h = np.sqrt(np.maximum(_poisson(P), 0.0))
    n = len(P)
    top = np.maximum(h.max(1), 0.5)
    p = np.pad(top, 4, mode="edge")                                          # Row-to-row jitter makes ridges.
    top_s = np.convolve(np.median(np.stack([p[k:k + n + 4] for k in range(5)]), 0), np.ones(5) / 5, mode="valid")
    s = np.ones(P.shape, np.float32)
    mid = np.zeros(P.shape, np.float32)
    is_limb = np.zeros(P.shape, bool)
    nref = np.zeros(n, int)
    cols = np.arange(P.shape[1], dtype=np.float32)
    for i in range(n):
        refs = []
        for a, b in _runs(P[i], 1, 1):
            mine = max(float(h[i, a:b].max()), 0.5)
            if mine >= limb * top[i]:
                s[i, a:b] = e[i] / max(top_s[i], mine)
                refs.append((a, b))
            else:
                s[i, a:b] = min(1.0, e[i] / mine)
                is_limb[i, a:b] = True
        nref[i] = len(refs)
        for a, b in refs:
            if len(refs) > 1:
                mid[i, a:b] = h[i, a:b] / max(float(h[i, a:b].max()), 0.5)
            else:
                mid[i, a:b] = np.exp(-((cols[a:b] - (a + b - 1) / 2) / max(ridge * (b - a) / 2, 1.0)) ** 2)
    w = _blur(P, 3)
    s = _blur(s * P, 3) / np.maximum(w, 1e-6)                                # Soften the steps at armpit, crotch.
    return h * s * P, is_limb, nref, _blur(mid, 1) * P


def _neck(P, is_limb, nref):
    """Row of the neck in a front picture: the narrowest single trunk in the upper part."""
    n = len(P)
    width = (P & ~is_limb).sum(1).astype(float)
    band = np.arange(int(n * 0.08), int(n * 0.42))
    band = band[nref[band] == 1] if (nref[band] == 1).any() else band
    return int(band[np.argmin(width[band] + 0.02 * np.abs(band - n * 0.16) * width[band].mean() / 10)])


def _labels(P, is_limb, nref):
    """Body part of every cell of a front picture: head, torso, arm, hand, leg, foot."""
    n, w = P.shape
    lab = np.zeros(P.shape, np.uint8)                                      # 0 torso
    names = ["torso", "head", "arm", "hand", "leg", "foot"]
    ref = P & ~is_limb
    neck = _neck(P, is_limb, nref)
    lab[:neck][ref[:neck]] = 1
    lab[is_limb] = 2
    rows = np.where(is_limb.any(1))[0]
    if len(rows):
        cut = int(rows.max() - 0.2 * (rows.max() - rows.min()))
        lab[cut:][is_limb[cut:]] = 3
    legs = (nref >= 2) & (np.arange(n) > n * 0.45)
    if legs.any():
        top = int(np.where(legs)[0].min())
        lab[top:][ref[top:]] = 4
        lab[int(n * 0.93):][ref[int(n * 0.93):]] = 5
    return lab, names


def _pool(a):
    n, w = a.shape[0] // 2, a.shape[1] // 2
    return a[:2 * n, :2 * w].reshape(n, 2, w, 2).mean((1, 3))


def _volume(near, far, P, c):
    """Signed distance-ish field F[i, a, b] (cells, negative inside). near and far are the depths
    either side of the centre line c, at double resolution; a slanted outline read at cell size
    comes out as stair-steps, which show as rings, so everything is halved here."""
    out = -_outside(P, 2 * _BAND + 4)
    near, far = (_pool(_blur(np.where(P, m, out), 1)) / 2 for m in (near, far))
    c = c[:2 * len(near)].reshape(-1, 2).mean(1).astype(np.float32) / 2
    lo = int(np.floor((c - near.max(1)).min())) - _BAND - 1
    hi = int(np.ceil((c + far.max(1)).max())) + _BAND + 2
    d = np.arange(lo, hi, dtype=np.float32)[None, None, :] - c[:, None, None]
    F = np.where(d < 0, -d - near[:, :, None], d - far[:, :, None])
    g = np.gradient(F)
    F = F / np.maximum(np.sqrt(g[0] ** 2 + g[1] ** 2 + g[2] ** 2), 1.0)
    F = np.clip(F, -_BAND, _BAND)
    for ax in range(3):                                                    # One light blur: no stair-steps.
        F = (np.roll(F, 1, ax) + 2 * F + np.roll(F, -1, ax)) * 0.25
    return F.astype(np.float32), lo


# ---------------------------------------------------------------------------- build

def build(name, first, second, kind="front+side", height=0.18, rows=400, symmetric=True, pale=False,
          erase=(), erase_second=(), turn_second=0, limb=0.6, ridge=0.3, detail=1.0, trunk_detail=0.15, at=(0.0, 0.0, 0.0)):
    """Make object `name` from two straight-on pictures of the same subject.

    kind "front+side": first = front picture, second = side picture facing left. height is how
      tall the figure is, in metres (0.15 to 0.2 keeps every tool's default sizes right).
    kind "side+top": first = side picture facing left, second = top picture with the head to the
      left (turn_second=1 turns a head-up top picture). height is the LENGTH, nose to tail.
    rows: how many cells along that height/length. 400 is about 0.45 mm at 18 cm; small features
      (fingers, ears) need at least 3 cells across.
    symmetric: make left and right the same (front+side only).
    pale=True ignores whitish see-through things such as insect wings.
    erase / erase_second: boxes (x0, y0, x1, y1, fractions of that crop) to blank out, for things
      to add back as mirrored recipe parts: paired legs seen from the side, antlers, wings.
    ridge, detail: small features of the second picture's outline (nose, chin, brow, heel) are put
      on the middle line of the body and fade to the sides; ridge is how wide (share of the
      body's half-width there), detail scales them (0 leaves them out). trunk_detail is the share
      kept between neck and legs, low because arms and shoulder plates overlap the trunk there.
    limb: a strip narrower than this share of the widest strip at its height stays round
      (arms beside a torso). Raise toward 0.9 if arms come out flattened.
    The result is an ordinary recipe object with one part "body", plus regions head, torso, arm,
    hand, leg, foot for people. Add, edit and rebuild parts with cb.* as usual.
    """
    import claude_bridge as cb
    P = _mask(first, pale, erase)
    S = _mask(second, pale, erase_second, turn_second)
    fine = rows * 2
    if kind == "front+side":
        cols = max(int(round(fine * P.shape[1] / P.shape[0])), 8)
        cols += -cols % 4
        P = _resize(P, fine, cols)
        if symmetric:
            P = (_blur(P, 1) + _blur(P[:, ::-1], 1)) > 1.0
        S = _resize(S, fine, max(int(round(fine * S.shape[1] / S.shape[0])), 8))
    elif kind == "side+top":
        zs = max(int(round(fine * P.shape[0] / P.shape[1])), 8)
        P = _resize(P, zs + zs % 2, fine).T                                # -> [length, height(top first)]
        S = _resize(S, max(int(round(fine * S.shape[0] / S.shape[1])), 8), fine).T
    else:
        raise ValueError("kind is 'front+side' or 'side+top'")
    lo_d, hi_d, lo_b, hi_b = _depths(S, fine)
    k = max(fine // 12, 2)
    c = _box1((lo_b + hi_b) / 2, k)                                        # A calm centre line.
    if kind == "side+top":
        c = np.full(fine, float(c.mean()))
        lo_d, hi_d = lo_b, hi_b
    e = (hi_b - lo_b) / 2
    hs, is_limb, nref, mid = _inflate(P, np.maximum(e, 0.75), limb, ridge)
    if kind == "front+side":
        # Small bumps count fully on the head (nose, chin) and on paired legs (heels, toes). On the
        # trunk the side outline is mostly arms, hands and shoulder plates, which are not on the middle line.
        keep = np.full(fine, trunk_detail, np.float32)
        keep[:_neck(P, is_limb, nref)] = 1.0
        keep[(nref >= 2) & (np.arange(fine) > fine * 0.45)] = 1.0
        mid = mid * _box1(keep, 3)[:fine, None]
    shift = ((lo_b + hi_b) / 2 - c)[:, None]                               # Broad shape leans off the centre line.
    if kind == "side+top":
        shift = shift * 0.0
    lean = np.clip(shift / np.maximum(e, 0.75)[:, None], -0.8, 0.8)         # In proportion: thin edges stay thin.
    lean = np.where(is_limb, 0.0, lean)
    near = np.maximum(hs * (1 - lean) + (lo_b - lo_d)[:, None] * mid * detail, hs * 0.25)
    far = np.maximum(hs * (1 + lean) + (hi_d - hi_b)[:, None] * np.maximum(mid, 0.6 * (hs > 0) * (mid > 0)) * detail,
                     hs * 0.25)
    F, blo = _volume(near, far, P, c - c.mean())
    P = _pool(P.astype(np.float32)) > 0.5
    is_limb, nref = is_limb[::2, ::2][:P.shape[0], :P.shape[1]], nref[::2][:P.shape[0]]
    n = P.shape[0]
    cell = height / n
    pad = _BAND + 1
    F = np.pad(F, ((pad, pad), (pad, pad), (0, 0)), constant_values=float(_BAND))
    if kind == "front+side":
        lab2, names = _labels(P, is_limb, nref)
        lab = np.pad(lab2, pad)[:, :, None]
        # [i (top first), a = x, b = y]  ->  [x, y, z]
        vol = F.transpose(1, 2, 0)[:, :, ::-1]
        L3 = np.broadcast_to(lab, F.shape).transpose(1, 2, 0)[:, :, ::-1]
        lo = np.array([-(P.shape[1] - 1) / 2 - pad, blo, -pad], np.float64) * cell
    else:
        names, L3 = ["body"], None
        # [i = y (nose first), a = z (top first), b = x]  ->  [x, y, z]
        vol = F.transpose(2, 0, 1)[:, :, ::-1]
        lo = np.array([blo, -(n - 1) / 2 - pad, -pad], np.float64) * cell
    os.makedirs(DIR, exist_ok=True)
    path = os.path.join(DIR, name + ".npz")
    save = dict(F=np.ascontiguousarray(vol) * cell, lo=lo, h=cell)
    if L3 is not None:
        save.update(lab=np.ascontiguousarray(L3), names=np.array(names))
    np.savez_compressed(path, **save)
    out = cb.build({"voxel": cell, "blend": cell * 2,
                    "parts": [{"name": "body", "shape": "grid", "file": path, "at": list(at)}]}, name)
    out["cell_mm"] = round(cell * 1000, 2)
    import bpy
    import json
    bpy.data.objects[name]["claude_hull"] = json.dumps(dict(
        kind=kind, first=first, second=second, pale=pale, erase=list(erase), erase_second=list(erase_second),
        turn_second=turn_second, cell=cell, n=int(n), first_cols=int(P.shape[1]),
        second_cols=int(S.shape[1]) // 2, centre=float(c.mean()) / 2, regions=names))
    return out


def _info(ob):
    import json
    if "claude_hull" not in ob:
        raise KeyError("%s was not made by hull.build()" % ob.name)
    return json.loads(ob["claude_hull"])


def place(ob, picture, x, y):
    """Where a spot in one of the two build pictures is on the model (object-local x, y, z).

    x, y are fractions of that crop, from the left and from the top. Use it to position parts you
    add by hand, such as a tail traced along the side picture: the missing coordinate (depth
    into the picture) is put on the body's middle plane."""
    ob = _c._object(ob)
    inf = _info(ob)
    which = "first" if picture == inf["first"] else "second" if picture == inf["second"] else None
    if which is None:
        raise ValueError("picture must be one of the two this model was built from")
    px = _c._photo(picture)
    fg = _figure(px, inf["pale"])
    h, w = fg.shape
    for x0, y0, x1, y1 in inf["erase" if which == "first" else "erase_second"]:
        fg[int(y0 * h):int(y1 * h), int(x0 * w):int(x1 * w)] = False
    px_x, px_y = x * w, y * h
    if which == "second" and inf["turn_second"]:
        fg = np.rot90(fg, inf["turn_second"])
        for _ in range(inf["turn_second"] % 4):
            px_x, px_y = px_y, w - px_x
            w, h = h, w
    rows, cols = np.where(fg.any(1))[0], np.where(fg.any(0))[0]
    u = (px_x - cols.min()) / max(cols.max() + 1 - cols.min(), 1)       # 0..1 across the figure's own box
    v = (px_y - rows.min()) / max(rows.max() + 1 - rows.min(), 1)
    cell, n = inf["cell"], inf["n"]
    at = np.array(json_at(ob), np.float64)
    if inf["kind"] == "front+side":
        z = (1 - v) * n * cell
        if which == "first":
            p = ((u - 0.5) * inf["first_cols"] * cell, 0.0, z)
        else:
            p = (0.0, (u * inf["second_cols"] - inf["centre"]) * cell, z)
    else:
        yy = (u - 0.5) * n * cell
        if which == "first":
            p = (0.0, yy, (1 - v) * inf["first_cols"] * cell)
        else:
            p = ((v - 0.5) * inf["second_cols"] * cell, yy, inf["first_cols"] * cell / 2)
    return tuple(round(float(a + b), 5) for a, b in zip(p, at))


def json_at(ob):
    import claude_bridge as cb
    for p in cb.recipe.recipe(ob)["parts"]:
        if p.get("shape") == "grid":
            return p.get("at", (0, 0, 0))
    return (0, 0, 0)


def slab(ob, picture, keep, name="wing", thickness=0.0015, out=0.01, tilt=0.0, mirror=True, hinge=None,
         paint=True):
    """Add a flat part cut out of the side picture: a wing, fin, sail, crest or flat tail.

    keep is the box (x0, y0, x1, y1, fractions of the crop) holding that part; everything of the
    figure inside it becomes a sheet `thickness` thick with rounded edges, standing where the
    picture shows it. out moves it sideways from the middle plane (metres), tilt leans it
    outward (degrees) about hinge, a spot in the picture (x, y) that stays put: the wing root.
    Without hinge, the bottom middle of keep. mirror=True makes the pair.
    The part is painted from the same picture, both faces. For a wing that was erased for
    build(), keep is usually that same erase box."""
    import claude_bridge as cb
    from . import loop
    ob = _c._object(ob)
    inf = _info(ob)
    side = inf["first"] if inf["kind"] == "side+top" else inf["second"]
    if picture != side:
        raise ValueError("slab() cuts from the side picture this model was built from")
    px = _c._photo(picture)
    fg = _figure(px, False)
    h, w = fg.shape
    x0, y0, x1, y1 = keep
    part = np.zeros_like(fg)
    part[int(y0 * h):int(y1 * h), int(x0 * w):int(x1 * w)] = fg[int(y0 * h):int(y1 * h), int(x0 * w):int(x1 * w)]
    rows, cols = np.where(part.any(1))[0], np.where(part.any(0))[0]
    if not len(rows):
        raise ValueError("nothing of the figure is inside keep=%r" % (keep,))
    r0, r1, c0, c1 = rows.min(), rows.max() + 1, cols.min(), cols.max() + 1
    lo_w = np.array(place(ob, picture, c0 / w, r1 / h))            # bottom-left of the part, on the model
    hi_w = np.array(place(ob, picture, c1 / w, r0 / h))
    at0 = np.array(json_at(ob), np.float64)
    cell = inf["cell"]
    ny, nz = max(int(round((hi_w[1] - lo_w[1]) / cell)), 4), max(int(round((hi_w[2] - lo_w[2]) / cell)), 4)
    P = _resize(part[r0:r1, c0:c1], 2 * nz, 2 * ny).T                 # [y, z(top first)], double resolution
    hs = np.minimum(np.sqrt(np.maximum(_poisson(P), 0.0)), thickness / cell) * P
    F, blo = _volume(hs, hs, P, np.zeros(P.shape[0]))
    pad = _BAND + 1
    F = np.pad(F, ((pad, pad), (pad, pad), (0, 0)), constant_values=float(_BAND))
    vol = F.transpose(2, 0, 1)[:, :, ::-1]
    hx, hy = hinge if hinge else ((x0 + x1) / 2, y1)
    root = np.array(place(ob, picture, hx, hy)) - at0
    lo = np.array([blo * cell, lo_w[1] - at0[1] - pad * cell, lo_w[2] - at0[2] - pad * cell]) - root
    os.makedirs(DIR, exist_ok=True)
    path = os.path.join(DIR, "%s-%s.npz" % (ob.name, name))
    np.savez_compressed(path, F=np.ascontiguousarray(vol) * cell, lo=lo, h=cell)
    spec = {"name": name, "shape": "grid", "file": path, "mirror": bool(mirror), "blend": cell,
            "at": [float(out), float(root[1] + at0[1]), float(root[2] + at0[2])]}
    if tilt:
        spec["rot"] = [0.0, float(tilt), 0.0]
    import bpy
    import json
    old = ob.data.copy() if ob.data.color_attributes.get(_c.NAME) else None
    res = cb.add_part(ob, spec)
    if old is not None:                               # Adding a part remakes the mesh; keep its paint.
        _c.carry(ob, old)
        bpy.data.meshes.remove(old)
    inf.setdefault("slabs", [])
    inf["slabs"] = [s_ for s_ in inf["slabs"] if s_["name"] != name] + [
        dict(name=name, box=[c0 / w, r0 / h, c1 / w, r1 / h])]
    ob["claude_hull"] = json.dumps(inf)
    if paint:
        _paint_slabs(ob, inf, picture)
    return res


def _paint_slabs(ob, inf, picture):
    from . import loop
    for s_ in inf.get("slabs", ()):
        if s_["name"] in loop.parts(ob):
            _c.project(ob, picture, tuple(s_["box"]), view="right", both_sides=True, spread=0,
                       region=s_["name"], occlude=False)


def paint(ob, views, order=("side", "front", "back", "top"), saturation=1.0, brightness=1.0, armless_side=False):
    """Project every view of the sheet onto the model as colour. views is what views() returned.

    The body made by build() and flat parts made by slab() are painted. Parts you added by hand
    (capsule legs, tail, horns) only get the nearest colour: fix them with color.fill.
    Call it after the last part is added: adding a part remakes the mesh."""
    from . import loop
    ob = _c._object(ob)
    inf = _info(ob)
    own = [p for p in inf["regions"] if p in loop.parts(ob)]
    done = []
    for v in order:
        if v not in views:
            continue
        px = _c._photo(views[v])
        fg = _figure(px, inf["pale"])
        h, w = fg.shape
        key = "erase" if views[v] == inf["first"] else "erase_second" if views[v] == inf["second"] else None
        for x0, y0, x1, y1 in (inf[key] if key else ()):
            fg[int(y0 * h):int(y1 * h), int(x0 * w):int(x1 * w)] = False
        picture = views[v]
        if v == "top" and inf["kind"] == "side+top":
            # The top picture lies head-left; seen from above the model's head points down the picture.
            turns = inf["turn_second"] + 1
            picture = os.path.splitext(views[v])[0] + "-turned.png"
            _write(np.rot90(px, turns).copy(), picture)
            fg = np.rot90(fg, turns)
            h, w = fg.shape
        rows, cols = np.where(fg.any(1))[0], np.where(fg.any(0))[0]
        box = (cols.min() / w, rows.min() / h, (cols.max() + 1) / w, (rows.max() + 1) / h)
        side = v == "side"
        # In a side picture the arm and hand lie over the trunk; on the model they are out to the
        # side, so the trunk would get a hand painted on its hip. Front and back cover it.
        # armless_side=True: the sheet's side view was drawn without arms (genref asks for that), so
        # it shows the trunk's side properly; then it is the arms that must not take colour from it.
        skip = () if not side or len(own) < 2 else ("arm", "hand") if armless_side else ("torso",)
        region = [p for p in own if p not in skip]
        _c.project(ob, picture, box, view="right" if side else v, both_sides=side, spread=0, region=region,
                   pale=inf["pale"])
        done.append(v)
    _paint_slabs(ob, inf, inf["first"] if inf["kind"] == "side+top" else inf["second"])
    _c.heal(ob, below=0.9)
    if saturation != 1.0 or brightness != 1.0:
        _c.adjust(ob, saturation=saturation, brightness=brightness)
    return "painted from: " + ", ".join(done)
