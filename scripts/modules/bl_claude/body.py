# SPDX-License-Identifier: GPL-2.0-or-later
"""
bl_claude.body: a body grown from rules, not drawn from memory and not copied from a preset.

There are no animals, no part names and no muscle names in here. The only input is a frame:

    frame = {"nodes": {id: (x, y, z)},              joints, in metres, Z up
             "rods":  [(id_a, id_b, radius)],       rigid pieces between joints
             "root":  id,                           where the tree is counted from
             "cores": [{"rod": i, "radii": (rx, ry, rz)}],   hollow cages hung off a rod
             "knobs": {id: 1.5}}                    optional: a bigger pulley wheel at that joint

Everything else follows from six rules (the user's, 2026-11-29):

  1 scaffold  rigid rods joined at points; everything hangs off it
  2 core      a hollow cage on the scaffold: big, but light for its size
  3 muscle    goes where movement is. Each joint gets muscle in proportion to what it must move
              or hold up: (mass beyond the joint) x (how far out that mass sits). The muscle sits on
              the rod before the joint and thins toward the joint. A rod with nothing beyond it stays bare.
              Bodies are hydraulic pulley systems: the muscle is a pump of fixed volume pulling a
              cable over the joint, and the joint knob is the pulley wheel. So a bigger knob (more
              leverage) needs less muscle, and a muscle on the inside of a bent joint, being
              shorter, bulges. Muscles come in pairs either side of the rod, since a cable only pulls.
  4 fat       settles where movement is least: thickest by the core, gone by the far ends
  5 gravity   all soft tissue hangs from the scaffold; muscle sags a little, fat sags a lot
  6 skin      one smooth wrap over all of it
  7 column    gravity curves the rods that carry the cages: an S standing on end, high over
              the supports and low between them lying level (see settle)

    grow(frame, "Name")                     -> the object; regions scaffold, core, muscle, fat
    grow(frame, "Name", fat=1.5, muscle=0.7, gravity=(0, 0, -1))
    layers("Name")                          -> colours the regions so you can see what the rules did

symmetric(nodes, rods) mirrors a half-frame across x = 0 so you only write one side.
"""

import numpy as np

DENSITY = dict(scaffold=1.8, muscle=1.06, fat=0.9, core=0.35)     # Relative; the core is mostly air and soft organs.
SAG = dict(muscle=0.08, fat=0.55, core=0.25)                      # How far each hangs, as a share of its own thickness.


def symmetric(nodes, rods, cores=()):
    """Mirror a half-frame across x = 0. Nodes with x != 0 get a twin (id, "m"); rods and cores follow."""
    out_n, twin = {}, {}
    for k, p in nodes.items():
        out_n[k] = tuple(p)
        if abs(p[0]) > 1e-9:
            twin[k] = (k, "m")
            out_n[twin[k]] = (-p[0], p[1], p[2])
    out_r, index = [], {}
    for i, (a, b, r) in enumerate(rods):
        index[i] = len(out_r)
        out_r.append((a, b, r))
        if a in twin or b in twin:
            out_r.append((twin.get(a, a), twin.get(b, b), r))
    return dict(nodes=out_n, rods=out_r, cores=[dict(c, rod=index[c["rod"]]) for c in cores])


def _unit(v):
    n = np.linalg.norm(v)
    return v / n if n > 1e-12 else np.array([0.0, 0.0, 1.0])


def _tree(frame):
    """Orient every rod away from the root. Returns rods as (parent node, child node, radius) and children lists."""
    nodes = {k: np.array(p, float) for k, p in frame["nodes"].items()}
    link = {k: [] for k in nodes}
    for i, (a, b, r) in enumerate(frame["rods"]):
        link[a].append((b, i))
        link[b].append((a, i))
    order, seen, rods = [frame["root"]], {frame["root"]}, {}
    for n in order:
        for m, i in link[n]:
            if m not in seen:
                seen.add(m)
                order.append(m)
                rods[i] = (n, m, float(frame["rods"][i][2]))
    below = {i: [j for j, (p, _c, _r) in rods.items() if p == c] for i, (_p, c, _r) in rods.items()}
    return nodes, rods, below


def settle(frame, gravity=(0.0, 0.0, -1.0), forward=(0.0, -1.0, 0.0), curve=1.0, pieces=3):
    """Let gravity curve the column: the run of rods that carries the cages. Returns a new frame.

    Drawn straight, a column is wrong, because its load is never on its own line.
      Standing on end (along gravity): the cages hang in front of it, so to keep the weight over
        the support it leans back behind each cage and comes forward between them: an S, with as
        many bends as there are cages.
      Lying level (across gravity): it is a loaded line held up at the places legs meet it. It
        stays high over each support, hangs lowest between them, and the free ends past the last
        support droop: high to low.
    A column that turns from level to upright gets each rule in proportion. Whatever hangs off
    the column moves with the point it hangs from. Each column rod becomes `pieces` shorter rods."""
    cores = list(frame.get("cores", ()))
    rods = list(frame["rods"])
    if not curve or not cores:
        return frame
    g, fwd = _unit(np.array(gravity, float)), np.array(forward, float)
    nodes = {k: np.array(v, float) for k, v in frame["nodes"].items()}
    caged = {c["rod"] for c in cores}
    keep = set(range(len(rods)))
    while True:                                                          # Strip every branch that carries no cage.
        deg = {}
        for i in keep:
            for n in rods[i][:2]:
                deg[n] = deg.get(n, 0) + 1
        loose = [i for i in keep if i not in caged and (deg[rods[i][0]] == 1 or deg[rods[i][1]] == 1)]
        if not loose:
            break
        keep -= set(loose)
    if not keep or max(deg.values()) > 2:
        return frame                                                     # Not one line: leave it as drawn.
    ends = [n for n, d in deg.items() if d == 1]
    if len(ends) != 2:
        return frame
    path, line, left = [ends[0]], [], set(keep)
    while left:
        i = next(i for i in left if path[-1] in rods[i][:2])
        left.discard(i)
        line.append(i)
        path.append(rods[i][1] if rods[i][0] == path[-1] else rods[i][0])
    at = np.array([nodes[n] for n in path])
    run = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(at, axis=0), axis=1))])
    total = float(run[-1])
    cage_at = sorted((run[k] + run[k + 1]) / 2 for k, i in enumerate(line) if i in caged)
    xs, ys = [0.0], [0.0]                                                # Back behind each cage, forward between.
    for k, c in enumerate(cage_at):
        if k:
            xs.append((cage_at[k - 1] + c) / 2)
            ys.append(-1.0)
        xs.append(c)
        ys.append(1.0)
    xs.append(total)
    ys.append(0.0)

    def wave(u):
        k = int(np.clip(np.searchsorted(xs, u) - 1, 0, len(xs) - 2))
        t = (u - xs[k]) / max(xs[k + 1] - xs[k], 1e-9)
        return ys[k] + (ys[k + 1] - ys[k]) * (1 - np.cos(np.pi * float(np.clip(t, 0, 1)))) / 2

    height = {k: float(-(v @ g)) for k, v in nodes.items()}              # Where the ground holds the column up.
    floor, size = min(height.values()), float(np.ptp(np.array(list(nodes.values())), 0).max())
    link = {n: [] for n in nodes}
    for i, (a, b, _r) in enumerate(rods):
        if i not in keep:
            link[a].append(b)
            link[b].append(a)
    hangs = {}                                                           # Off-column node -> the column node it hangs from.
    held = []
    for k, n in enumerate(path):
        seen, todo = set(), [n]
        while todo:
            m = todo.pop()
            for q in link[m]:
                if q not in seen and q not in path:
                    seen.add(q)
                    hangs[q] = k
                    todo.append(q)
        if any(height[q] - floor < 0.04 * size for q in seen):
            held.append(run[k])

    def hang(u):
        if not held:
            return 0.0
        if u <= held[0]:
            return 0.10 * (held[0] - u) ** 2 / max(held[0], 1e-9)
        if u >= held[-1]:
            return 0.10 * (u - held[-1]) ** 2 / max(total - held[-1], 1e-9)
        k = int(np.searchsorted(held, u)) - 1
        a, b = held[k], held[k + 1]
        t = (u - a) / max(b - a, 1e-9)
        return 0.07 * (b - a) * 4 * t * (1 - t) * (1.0 if any(a < c < b for c in cage_at) else 0.4)

    def moved(u, tangent):
        lean = float(np.linalg.norm(g - (g @ tangent) * tangent))        # 1 lying level, 0 standing on end.
        back = -(fwd - (fwd @ tangent) * tangent)
        back = back / np.linalg.norm(back) if np.linalg.norm(back) > 0.2 else np.zeros(3)
        return curve * (back * 0.035 * total * wave(u) * (1 - lean) + g * hang(u) * lean)

    shift = []
    for k in range(len(path)):
        shift.append(moved(run[k], _unit(at[min(k + 1, len(path) - 1)] - at[max(k - 1, 0)])))
    out_n = {n: tuple(nodes[n] + (shift[path.index(n)] if n in path else shift[hangs[n]] if n in hangs else 0))
             for n in nodes}
    out_r, where = [], {}
    for i, (a, b, r) in enumerate(rods):
        if i not in keep:
            where[i] = len(out_r)
            out_r.append((a, b, r))
            continue
        k = line.index(i)
        tangent = _unit(at[k + 1] - at[k])
        ids = [path[k]]
        for j in range(1, pieces):
            f = j / pieces
            ids.append(("c", k, j))
            out_n[ids[-1]] = tuple(at[k] + (at[k + 1] - at[k]) * f + moved(run[k] + (run[k + 1] - run[k]) * f, tangent))
        ids.append(path[k + 1])
        where[i] = len(out_r) + pieces // 2                              # The cage hangs from the middle piece.
        out_r.extend((ids[j], ids[j + 1], r) for j in range(pieces))
    return dict(frame, nodes=out_n, rods=out_r, cores=[dict(c, rod=where[c["rod"]]) for c in cores])


def plan(frame, muscle=1.0, fat=1.0, gravity=(0.0, 0.0, -1.0), forward=(0.0, -1.0, 0.0), curve=1.0):
    """Work out every tissue from the frame. Returns a list of recipe parts and the numbers behind them."""
    frame = settle(frame, gravity, forward, curve)
    nodes, rods, below = _tree(frame)
    g = _unit(np.array(gravity, float))
    fwd = np.array(forward, float)
    size = float(np.ptp(np.array(list(nodes.values())), 0).max())
    length = {i: float(np.linalg.norm(nodes[c] - nodes[p])) for i, (p, c, _r) in rods.items()}
    cores = [dict(c) for c in frame.get("cores", ())]
    for c in cores:
        p, ch, r = rods[c["rod"]]
        rad = np.array(c["radii"], float)
        mid = (nodes[p] + nodes[ch]) / 2
        axis = _unit(nodes[ch] - nodes[p])
        down = g - (g @ axis) * axis                                     # A level rod: the cage hangs under it.
        ahead = fwd - (fwd @ axis) * axis                                # An upright rod: it sits in front of it.
        lean = float(np.linalg.norm(down))
        c["at"] = (mid + _unit(down) * float(abs(rad @ np.abs(_unit(down)))) * 0.55 * lean
                   + _unit(ahead) * float(abs(rad @ np.abs(_unit(ahead)))) * 0.35 * (1 - lean)
                   + g * float(abs(rad @ np.abs(g))) * SAG["core"] * 0.5 + np.array(c.get("offset", (0, 0, 0)), float))
        c["rad"] = rad
        c["mass"] = 4.19 * rad.prod() * DENSITY["core"]

    # How far each rod is from a core, along the scaffold (for fat) and how near the ground it is (for load).
    dist = {i: np.inf for i in rods}
    for c in cores:
        dist[c["rod"]] = 0.0
    for _ in range(len(rods)):
        for i, (p, ch, _r) in rods.items():
            for j, (p2, c2, _r2) in rods.items():
                if i != j and len({p, ch} & {p2, c2}):
                    dist[i] = min(dist[i], dist[j] + (length[i] + length[j]) / 2)
    if not cores:
        dist = {i: 0.0 for i in rods}

    height = {k: float(-(v @ g)) for k, v in nodes.items()}
    floor = min(height.values())
    feet = [i for i in rods if not below[i] and height[rods[i][1]] - floor < 0.04 * size]

    mass = {i: 3.14 * rods[i][2] ** 2 * length[i] * DENSITY["scaffold"] for i in rods}
    belly = {i: 0.0 for i in rods}                                       # Muscle radius carried on each rod.
    pad = {i: 0.0 for i in rods}                                         # Fat thickness on each rod.
    hub = {}                                                             # Muscle at the root for rods that start there.
    size_of = {}                                                         # Pull needed on each rod, as one round muscle's radius.
    demand = {}
    for _ in range(3):                                                   # Tissue adds mass, which adds demand: settle.
        soft = {i: 3.14 * length[i] * (belly[i] ** 2 * 1.2 * DENSITY["muscle"]
                                       + ((rods[i][2] + belly[i] + pad[i]) ** 2 - (rods[i][2] + belly[i]) ** 2)
                                       * DENSITY["fat"]) for i in rods}
        own = {i: mass[i] + soft[i] + sum(c["mass"] for c in cores if c["rod"] == i) for i in rods}

        def beyond(i):                                                   # Mass and balance point of rod i and all past it.
            p, ch, _r = rods[i]
            m, at = own[i], (nodes[p] + nodes[ch]) / 2 * own[i]
            for j in below[i]:
                mj, cj = beyond(j)
                m, at = m + mj, at + cj * mj
            return m, at / m

        total = sum(own.values())
        for i, (p, ch, _r) in rods.items():
            m, at = beyond(i)
            arm = at - nodes[p]
            swing = m * (0.35 * np.linalg.norm(arm) + np.linalg.norm(arm - (arm @ g) * g))
            carry = 0.0
            if feet:                                                     # A rod on the way to the ground holds up the rest.
                under = [f for f in feet if f == i or _is_below(below, i, f)]
                if under:
                    carry = (total - m) * len(under) / len(feet) * 0.3 * length[i]
            demand[i] = swing + carry
        for i in rods:
            belly[i] = 0.0
        hub = {}
        for i, (p, ch, _r) in rods.items():                              # The muscle for rod i lives on the rod before it.
            knob = frame.get("knobs", {}).get(p, 1.0)                     # Pulley wheel: more leverage, less pump.
            r = muscle * 0.62 * (demand[i] / knob) ** (1.0 / 3.0)
            before = [j for j, (_p2, c2, _r2) in rods.items() if c2 == p]
            size_of[i] = r
            if before:
                belly[before[0]] = float(np.hypot(belly[before[0]], r))  # Several rods beyond: areas add.
            else:
                hub[i] = r
        reach = max(size * 0.28, 1e-6)
        for i in rods:
            still = 1.0 / (1.0 + 3.0 * belly[i] / max(size * 0.05, 1e-6))  # Little muscle here means little movement.
            pad[i] = fat * size * 0.011 * np.exp(-dist[i] / reach) * (0.4 + 0.6 * still) if below[i] or dist[i] == 0 else 0.0

    parts = []
    for i, (p, ch, r) in rods.items():
        a, b = nodes[p], nodes[ch]
        parts.append(dict(name="scaffold", shape="capsule", a=a, b=b, r1=r * 1.15, r2=r, blend=r * 0.6))
    joined = {}
    for i, (p, ch, r) in rods.items():
        for n in (p, ch):
            joined.setdefault(n, []).append(r)
    for n, rr in joined.items():                                         # The pulley wheel at every joint.
        if len(rr) > 1:
            parts.append(dict(name="scaffold", shape="sphere", at=nodes[n],
                              r=max(rr) * 1.45 * frame.get("knobs", {}).get(n, 1.0) ** 0.5, blend=max(rr) * 0.6))
    for c in cores:
        parts.append(dict(name="core", shape="ellipsoid", at=c["at"], radii=c["rad"], blend=size * 0.02))
    for i, (p, ch, r) in rods.items():
        a, b = nodes[p], nodes[ch]
        axis = _unit(b - a)
        side = fwd - (fwd @ axis) * axis                                 # Movement is mostly fore and aft...
        if np.linalg.norm(side) < 0.3:
            side = -g - (-g @ axis) * axis                               # ...or up and down, for rods pointing forward.
        side = _unit(side)
        other = np.cross(axis, side)
        rm = belly[i]
        for j in below[i]:                                               # Straps on this rod that pull the next one.
            parts.extend(_straps(nodes, rods[i], rods[j], size_of[j], g, frame.get("knobs", {}).get(ch, 1.0)))
        if i in hub:                                                     # A rod that starts at the root is pulled from a neighbour there.
            near = [k for k in rods if k != i and rods[k][0] == p]
            if near:
                q = max(near, key=lambda k: rods[k][2] * length[k])
                back = (rods[q][1], rods[q][0], rods[q][2])              # Read that rod toward the root.
                parts.extend(_straps(nodes, back, rods[i], hub[i], g, frame.get("knobs", {}).get(p, 1.0)))
        t = pad[i]
        if t > size * 0.0025:
            drop = g * t * SAG["fat"]
            body_r = r + rm * 0.55
            parts.append(dict(name="fat", shape="capsule", a=a + axis * length[i] * 0.1 + drop,
                              b=a + axis * length[i] * 0.85 + drop, r1=body_r + t, r2=body_r * 0.8 + t * 0.6,
                              blend=t * 1.2))
    for c in cores:
        t = fat * size * 0.012
        if t > 1e-6:
            hang = float(abs(c["rad"] @ np.abs(g)))
            parts.append(dict(name="fat", shape="ellipsoid", at=c["at"] + g * (t * SAG["fat"] + hang * 0.22 * fat),
                              radii=c["rad"] * (0.8 + 0.08 * fat) + t * 0.5, blend=size * 0.03))
    for q in parts:                                                      # Plain lists for the recipe.
        for k, v in list(q.items()):
            if isinstance(v, np.ndarray):
                q[k] = [float(x) for x in v]
            elif isinstance(v, (np.floating, float)):
                q[k] = float(v)
    facts = dict(size=size, feet=len(feet), rods=len(rods),
                 muscle_mm={i: round(belly[i] * 1000, 1) for i in rods if belly[i] > 0},
                 fat_mm={i: round(pad[i] * 1000, 1) for i in rods if pad[i] > 0})
    return parts, facts


def _strap(a, b, out, width, thick, name="muscle"):
    """One flat strap from a to b: wide across, thin along `out`, tapering to both ends."""
    from mathutils import Matrix
    z = _unit(b - a)
    y = _unit(out - (out @ z) * z)
    x = np.cross(y, z)
    rot = Matrix(np.stack([x, y, z], 1).tolist()).to_euler('XYZ')
    return dict(name=name, shape="ellipsoid", at=(a + b) / 2, rot=[float(np.degrees(v)) for v in rot],
                radii=np.array([width, thick, np.linalg.norm(b - a) / 2 * 1.04]), blend=thick * 1.2)


def _turn(v, axis, angle):
    """v turned about axis (v is across the axis)."""
    return v * np.cos(angle) + np.cross(axis, v) * np.sin(angle)


def _straps(nodes, before, after, pull, g, knob=1.0, twist=0.6):
    """Flat straps anchored on the rod `before`, pulled tight over the joint onto the rod `after`,
    grouped by what they do.

    Groups, by where the pull is needed: the holders (the side that keeps the next rod from
    falling or the joint from folding: half of all the muscle), the folders opposite them (a
    quarter), and one steadier on each flank. Within a group the straps lie side by side,
    overlapping, alternately short-and-deep and long-and-over. Every strap starts part of a turn
    (`twist`, radians) round the bone from where it lands, so it winds a little on the way; the two
    sides of a body wind in mirror image. A strap the pose has shortened is thicker (same volume)."""
    pp, p, rq = before
    _p, c, rr = after
    A, J, C = nodes[pp], nodes[p], nodes[c]
    axis, nxt = _unit(J - A), _unit(C - J)
    lq, lr = float(np.linalg.norm(J - A)), float(np.linalg.norm(C - J))
    across = lambda v: v - (v @ axis) * axis
    hold = across(-g) + across(axis - nxt)                               # Up, and the outside of the bend.
    if np.linalg.norm(hold) < 0.15:
        up = -g - (-g @ nxt) * nxt
        hold = across(up)
    if np.linalg.norm(hold) < 0.15:
        hold = np.cross(axis, [1.0, 0.0, 0.0]) if abs(axis[0]) < 0.9 else np.cross(axis, [0.0, 0.0, 1.0])
    hold = _unit(hold)
    flank = np.cross(axis, hold)
    hand = -1.0 if J[0] < -1e-6 else 1.0                                 # Mirror the winding across the body.
    total = 3.14 * pull * pull * 0.8
    wheel = max(rq, rr) * 1.45 * knob ** 0.5
    out = []
    for way0, share, n in ((hold, 0.5, 3), (-hold, 0.26, 2), (flank, 0.12, 1), (-flank, 0.12, 1)):
        area = total * share / n
        width = float(np.sqrt(area / (3.14 * 0.22)))
        thick = 0.22 * width
        step = min(1.5 * width / max(rq + thick, 1e-9), 0.7)             # Side by side, overlapping.
        for k in range(n):
            start, land, lift = ((0.08, 0.26, 1.5), (0.36, 0.14, 0.5))[k % 2]
            way = _turn(way0, axis, (k - (n - 1) / 2) * step)
            way2 = _unit(way - (way @ nxt) * nxt)                        # The same side, seen from the next rod.
            over = J + _unit(way + way2) * (wheel + thick * lift * 0.6)
            landing = J + nxt * lr * land + way2 * (rr + thick * 0.4)
            pts = []                                                     # The belly's path round the bone.
            for f in (0.0, 1 / 3, 2 / 3):
                w = _turn(way, axis, hand * twist * (1 - f))
                bulge = thick * (lift + 0.5 * np.sin(np.pi * f))
                pts.append((A + axis * lq * (start + (0.96 - start) * f) + w * (rq + bulge), w))
            pts.append((over, way))
            rest = lq * (1 - start) + lr * land
            taut = float(sum(np.linalg.norm(pts[i + 1][0] - pts[i][0]) for i in range(3)) + np.linalg.norm(landing - over))
            fat_ = float(np.clip(np.sqrt(rest / max(taut, 1e-9)), 0.8, 1.5))
            sag = g * thick * SAG["muscle"]
            for i in (0, 1):                                             # Two overlapping pieces follow the curve.
                out.append(_strap(pts[i][0] + sag, pts[i + 2][0] + sag * (1 - i), pts[i + 1][1], width, thick * fat_))
            out.append(dict(name="muscle", shape="capsule", a=over, b=landing, r1=thick * 0.55, r2=thick * 0.4,
                            blend=thick))
    return out


def _is_below(below, i, f):
    return any(j == f or _is_below(below, j, f) for j in below[i])


def grow(frame, name="Body", voxel=None, skin=1.0, **rules):
    """Grow a body on a frame. rules: muscle=, fat= (1.0 is average), curve= (how far gravity bends the column; 0 leaves it as drawn), gravity=, forward=.
    skin is how tightly the wrap follows what is under it (lower: tighter, shows more)."""
    import claude_bridge as cb
    parts, facts = plan(frame, **rules)
    size = facts["size"]
    out = cb.build({"voxel": voxel or size / 260, "blend": size * 0.012 * skin, "parts": parts}, name)
    out["facts"] = facts
    return out


def layers(ob, scaffold="#e8e2d0", core="#b9a5c9", muscle="#b0403a", fat="#e9cf7a"):
    """Colour each tissue so the picture shows what the rules put where."""
    from . import color, loop
    ob = color._object(ob)
    have = loop.parts(ob)
    for name, c in (("scaffold", scaffold), ("core", core), ("muscle", muscle), ("fat", fat)):
        if name in have:
            color.fill(ob, c, region=name, soften=1)
    return have
