# SPDX-License-Identifier: GPL-2.0-or-later
"""
bl_claude.match: get the model's shape from the photo, not from memory.

Proportions guessed from memory make toys. These two tools compare the model's outline with
the animal's outline in a reference photo, and pull the model toward it.

    outline(ob, photo, box, view, pins)   -> picture: where the model's outline and the photo's disagree
    fit(ob, photo, box, view, pins)       -> one action: stretch the model so its outline follows the photo's

box, view, pins and flip mean the same as in bl_claude.color.project(); use the same values for
both, so the shape you fit is the shape you then paint. fit() is an ordinary action: run it
through loop.attempt() and keep or undo by eye. Do the big proportions in the recipe first;
fit() is for the last tenth (a back that is too flat, a rump that is too small).
"""

import numpy as np

from . import color as _c

_G = 256
_PAD = 0.2


def _masks(ob, photo, box, view, flip, region, pins):
    """Model outline and photo outline as two grids in the model's own outline box (padded)."""
    px = _c._photo(photo)
    if flip:
        px = px[:, ::-1]
    h, w = px.shape[:2]
    al = _c._align(ob, box, view, flip, region, pins)
    cut = _c._cutout(px, box, [((1.0 - p[0], p[1]) if flip else p) for p in (pins or {}).values()])
    on = al["on"]
    gi = lambda t: np.clip(((t + _PAD) / (1 + 2 * _PAD) * (_G - 1)).astype(int), 0, _G - 1)
    model = np.zeros((_G, _G), np.float32)
    model[gi(al["v"][on]), gi(al["u"][on])] = 1.0
    model = (_c._box(model, 2) > 0.03).astype(np.float32)
    g = np.linspace(-_PAD, 1 + _PAD, _G, dtype=np.float32)
    gu, gv = np.meshgrid(g, g)
    f = np.stack([gu.ravel(), gv.ravel(), np.ones(_G * _G, np.float32)], 1) @ al["sol"]
    inside = (f[:, 0] >= 0) & (f[:, 0] <= 1) & (f[:, 1] >= 0) & (f[:, 1] <= 1)
    ix = np.clip((f[:, 0] * (w - 1)).astype(int), 0, w - 1)
    iy = np.clip((f[:, 1] * (h - 1)).astype(int), 0, h - 1)
    photo_mask = ((cut[iy, ix] > 0.5) & inside).reshape(_G, _G).astype(np.float32)
    return al, model, photo_mask, g


def outline(ob, photo, box, view="right", flip=False, region=None, pins=None, path=None):
    """Picture of where the model's outline and the photo's outline disagree.

    Grey: they agree. Red: the model sticks out where the photo's animal does not (too big
    here, or a part posed differently, like ears held up). Blue: the photo's animal reaches
    where the model does not (too small here). `agreement` is the share that overlaps, 0..1.
    """
    from . import loop
    ob = _c._object(ob)
    _al, model, pm, _g = _masks(ob, photo, box, view, flip, region, pins)
    img = np.full((_G, _G, 4), 0.1, np.float32)
    both, m_only, p_only = (model > 0) & (pm > 0), (model > 0) & (pm == 0), (model == 0) & (pm > 0)
    img[both, :3] = 0.6
    img[m_only, :3] = (0.9, 0.25, 0.2)
    img[p_only, :3] = (0.2, 0.45, 0.95)
    img[..., 3] = 1.0
    xs, ys = _al["span"]                              # Shown in the model's true proportions.
    big = 2 * _G
    wide, tall = (big, max(int(big * ys / xs), 8)) if xs >= ys else (max(int(big * xs / ys), 8), big)
    img = img[::-1][np.linspace(0, _G - 1, tall).astype(int)][:, np.linspace(0, _G - 1, wide).astype(int)]
    canvas = np.full((big, big, 4), 0.1, np.float32)
    canvas[..., 3] = 1.0
    y0, x0 = (big - tall) // 2, (big - wide) // 2
    canvas[y0:y0 + tall, x0:x0 + wide] = img
    img = canvas
    loop._shooting[0] = ob.name
    union = max(float(((model > 0) | (pm > 0)).sum()), 1.0)
    return dict(picture=loop._save([img], path), agreement=round(float(both.sum()) / union, 2),
                red="model sticks out past the photo's animal", blue="photo's animal reaches past the model")


def fit(ob, photo, box, view="right", flip=False, region=None, pins=None, strength=1.0, limit=0.2,
        sides=("top", "bottom")):
    """Stretch the model so its outline follows the photo's, column by column across the view.

    At each place along the animal (nose to tail in a side view) the model's top and bottom are
    moved to the photo's top and bottom, and everything between follows in proportion. Only
    vertices in `region` move (leave out parts posed differently from the photo, such as ears).
    strength 0..1 is how far to go; limit caps any move, as a share of the animal's height.
    sides=("top",) follows only the photo's upper outline and leaves the underside alone: use it
    when the photo hides the feet or belly (grass, water, snow), or the model gets squashed.
    """
    ob = _c._object(ob)
    al, _model, pm, g = _masks(ob, photo, box, view, flip, region, pins)
    on, u, v = al["on"], al["u"], al["v"]
    bins = 64
    edges = np.linspace(0.0, 1.0, bins + 1)
    col = np.clip((u * bins).astype(int), 0, bins - 1)
    m_top, m_bot, p_top, p_bot = (np.full(bins, np.nan) for _ in range(4))
    for b in range(bins):
        sel = on & (col == b) & (u >= 0) & (u <= 1)
        if sel.sum() > 3:
            m_top[b], m_bot[b] = v[sel].min(), v[sel].max()
        cols = (g >= edges[b]) & (g < edges[b + 1])
        rows = np.where(pm[:, cols].any(1))[0]
        if len(rows):
            p_top[b], p_bot[b] = g[rows.min()], g[rows.max()]
    ok = ~(np.isnan(m_top) | np.isnan(p_top))
    if ok.sum() < 4:
        raise ValueError("the photo outline and the model barely overlap: check box and pins with outline()")
    x = (edges[:-1] + edges[1:]) / 2

    def smooth(a):
        a = np.interp(x, x[ok], a[ok])
        return np.convolve(np.pad(a, 3, mode="edge"), np.ones(7) / 7, mode="valid")

    m_top, m_bot, p_top, p_bot = (smooth(a) for a in (m_top, m_bot, p_top, p_bot))
    mt, mb = np.interp(u, x, m_top), np.interp(u, x, m_bot)
    pt = np.interp(u, x, p_top) if "top" in sides else mt
    pb = np.interp(u, x, p_bot) if "bottom" in sides else mb
    rel = np.clip((v - mt) / np.maximum(mb - mt, 1e-6), 0.0, 1.0)
    dv = np.clip((pt + rel * (pb - pt) - v) * strength, -limit, limit)
    dv = dv * al["mask"] * ((u >= 0) & (u <= 1))
    dv = _c._soften(ob.data, dv.astype(np.float32), 8)
    move = (-dv * al["span"][1])[:, None] * al["up"][None, :]          # v runs downward.
    me = ob.data
    local = np.empty(len(me.vertices) * 3, np.float32)
    me.vertices.foreach_get("co", local)
    inv = np.array(ob.matrix_world.inverted(), np.float32)[:3, :3]
    me.vertices.foreach_set("co", (local.reshape(-1, 3) + move @ inv.T).ravel())
    me.update()
    return dict(moved=int((np.abs(dv) > 1e-4).sum()), max_move_mm=round(float(np.abs(dv).max() * al["span"][1]) * 1000, 2))
