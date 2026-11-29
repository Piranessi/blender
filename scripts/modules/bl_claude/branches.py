# SPDX-License-Identifier: GPL-2.0-or-later
"""
bl_claude.branches: branch instead of undo.

Cheap in-memory snapshots of a mesh. Fork, try variants, measure, keep the winner.

    from bl_claude import branches as br
    a = br.snap(ob, "base")          # -> "b1"
    ... edit ...
    b = br.snap(ob, "bigger nose")   # stores only the moved verts (delta vs parent)
    br.diff(ob, a, b)                # {'moved': 120, 'max': 0.04, 'mean': ..., 'bbox': ..., 'volume_delta': ...}
    br.restore(ob, a)                # switches to Object Mode for the write, then back
    print(br.tree(ob))
    br.try_variants(ob, {"x1.1": f1, "x1.2": f2}, score=lambda o: br.volume(o), keep="best")
    br.drop("b2"); br.prune(ob, keep=10)
    br.persist(ob) / br.load(ob)     # optional: snapshots as hidden fake-user meshes in the .blend

Snapshots store positions; if topology changed since the parent they store the full mesh
(topology, every generic attribute incl. mask / face sets / UVs, vertex groups). With the
same topology they store only moved vertices and changed attributes.
Reading works in any mode (Edit Mode is synced first; live sculpt positions are read
directly). Not supported: dyntopo / multires sculpt data, shape keys (base mesh only).
"""

import zlib
import bpy
import numpy as np

_SNAPS = {}      # id -> dict
_CURRENT = {}    # object session_uid -> snap id
_COUNTER = [0]
_TOPO_ATTRS = {"position", ".edge_verts", ".corner_vert", ".corner_edge"}
_TYPES = {  # data_type -> (prop, width, dtype)
    'FLOAT': ('value', 1, np.float32), 'INT': ('value', 1, np.int32),
    'FLOAT_VECTOR': ('vector', 3, np.float32), 'FLOAT_COLOR': ('color', 4, np.float32),
    'BYTE_COLOR': ('color', 4, np.float32), 'BOOLEAN': ('value', 1, bool),
    'FLOAT2': ('vector', 2, np.float32), 'INT8': ('value', 1, np.int32),
    'INT32_2D': ('value', 2, np.int32), 'QUATERNION': ('value', 4, np.float32),
    'FLOAT4X4': ('value', 16, np.float32),
}


def _ob(ob):
    return bpy.data.objects[ob] if isinstance(ob, str) else ob


def _sync(ob):
    if ob.mode == 'EDIT':
        ob.update_from_editmode()


# ---------------------------------------------------------------- read / write state

def _read_state(ob):
    """Full mesh state as numpy arrays."""
    _sync(ob)
    me = ob.data
    nv, ne, nl, nf = len(me.vertices), len(me.edges), len(me.loops), len(me.polygons)
    co = np.empty(nv * 3, np.float32); me.vertices.foreach_get("co", co)
    ev = np.empty(ne * 2, np.int32); me.edges.foreach_get("vertices", ev)
    cv = np.empty(nl, np.int32); me.loops.foreach_get("vertex_index", cv)
    ce = np.empty(nl, np.int32); me.loops.foreach_get("edge_index", ce)
    ls = np.empty(nf, np.int32); me.polygons.foreach_get("loop_start", ls)
    attrs = {}
    for a in me.attributes:
        if a.name in _TOPO_ATTRS or a.data_type not in _TYPES:
            continue
        prop, w, dt = _TYPES[a.data_type]
        arr = np.empty(len(a.data) * w, dt)
        a.data.foreach_get(prop, arr)
        attrs[a.name] = (a.domain, a.data_type, arr)
    vg = None
    if ob.vertex_groups:
        w = np.zeros((nv, len(ob.vertex_groups)), np.float32)
        for v in me.vertices:
            for g in v.groups:
                w[v.index, g.group] = g.weight
        vg = ([g.name for g in ob.vertex_groups], w)
    sig = (nv, ne, nl, nf, zlib.crc32(cv.tobytes()), zlib.crc32(ls.tobytes()))
    return {"co": co.reshape(-1, 3), "topo": {"ev": ev, "cv": cv, "ce": ce, "ls": ls},
            "sig": sig, "attrs": attrs, "vg": vg}


def _write_state(ob, st):
    """Write a state into ob.data. Object must be in Object Mode."""
    me = ob.data
    t = st["topo"]
    if _read_sig(me) != st["sig"]:
        me.clear_geometry()
        me.vertices.add(len(st["co"]))
        me.edges.add(len(t["ev"]) // 2)
        me.loops.add(len(t["cv"]))
        me.polygons.add(len(t["ls"]))
        me.edges.foreach_set("vertices", t["ev"])
        me.loops.foreach_set("vertex_index", t["cv"])
        me.loops.foreach_set("edge_index", t["ce"])
        me.polygons.foreach_set("loop_start", t["ls"])
    me.vertices.foreach_set("co", st["co"].ravel())
    for a in list(me.attributes):
        if a.name not in _TOPO_ATTRS and a.name not in st["attrs"] and not a.name.startswith(".") \
                and a.data_type in _TYPES:
            me.attributes.remove(a)
    for name, (domain, dtype, arr) in st["attrs"].items():
        a = me.attributes.get(name)
        if a is not None and (a.domain != domain or a.data_type != dtype):
            me.attributes.remove(a); a = None
        if a is None:
            a = me.attributes.new(name, dtype, domain)
        a.data.foreach_set(_TYPES[dtype][0], arr)
    if st["vg"] is not None:
        names, w = st["vg"]
        for i, n in enumerate(names):
            g = ob.vertex_groups.get(n) or ob.vertex_groups.new(name=n)
            g.remove(list(range(len(me.vertices))))
            for val in np.unique(w[:, i][w[:, i] > 0]):
                g.add(np.nonzero(w[:, i] == val)[0].tolist(), float(val), 'REPLACE')
    me.update()


def _read_sig(me):
    cv = np.empty(len(me.loops), np.int32); me.loops.foreach_get("vertex_index", cv)
    ls = np.empty(len(me.polygons), np.int32); me.polygons.foreach_get("loop_start", ls)
    return (len(me.vertices), len(me.edges), len(me.loops), len(me.polygons),
            zlib.crc32(cv.tobytes()), zlib.crc32(ls.tobytes()))


# ---------------------------------------------------------------- encode / resolve

def _encode(st, parent_id):
    """Snapshot record: delta vs parent if topology is the same, else full."""
    if parent_id in _SNAPS:
        p = _resolve(parent_id)
        if p["sig"] == st["sig"]:
            moved = np.nonzero(np.any(st["co"] != p["co"], axis=1))[0].astype(np.int32)
            changed = {k: v for k, v in st["attrs"].items()
                       if k not in p["attrs"] or not np.array_equal(v[2], p["attrs"][k][2])}
            vg = st["vg"]
            vg_same = (vg is None and p["vg"] is None) or (
                vg is not None and p["vg"] is not None and vg[0] == p["vg"][0]
                and np.array_equal(vg[1], p["vg"][1]))
            return {"kind": "delta", "idx": moved, "val": st["co"][moved].copy(),
                    "attrs": changed, "names": list(st["attrs"]),
                    "vg": "same" if vg_same else vg, "sig": st["sig"]}
    return {"kind": "full", **st}


def _resolve(sid):
    chain = []
    s = sid
    while _SNAPS[s]["rec"]["kind"] == "delta":
        chain.append(s)
        s = _SNAPS[s]["parent"]
    base = _SNAPS[s]["rec"]
    st = {"co": base["co"].copy(), "topo": base["topo"], "sig": base["sig"],
          "attrs": dict(base["attrs"]), "vg": base["vg"]}
    for c in reversed(chain):
        r = _SNAPS[c]["rec"]
        st["co"][r["idx"]] = r["val"]
        st["attrs"] = {k: r["attrs"].get(k, st["attrs"].get(k)) for k in r["names"]}
        if r["vg"] != "same":
            st["vg"] = r["vg"]
    return st


def _size(rec):
    n = sum(v.nbytes for k, v in rec.items() if isinstance(v, np.ndarray))
    n += sum(v[2].nbytes for v in rec["attrs"].values())
    if rec["kind"] == "full":
        n += sum(v.nbytes for v in rec["topo"].values())
    return n


# ---------------------------------------------------------------- public API

def snap(ob, name=None, parent=None):
    """Snapshot ob's mesh. Parent is the object's current snapshot. Returns an id like 'b3'."""
    ob = _ob(ob)
    _COUNTER[0] += 1
    sid = "b%d" % _COUNTER[0]
    parent = parent or _CURRENT.get(ob.session_uid)
    st = _read_state(ob)
    rec = _encode(st, parent)
    _SNAPS[sid] = {"id": sid, "name": name or sid, "owner": ob.session_uid, "owner_name": ob.name,
                   "parent": parent if parent in _SNAPS else None, "rec": rec}
    _CURRENT[ob.session_uid] = sid
    return sid


def _in_object_mode(ob, fn):
    """Run fn() with ob in Object Mode, switching modes if needed. Returns a note."""
    prev = ob.mode
    if prev == 'OBJECT':
        fn(); return "object mode"
    vl = bpy.context.view_layer
    prev_active = vl.objects.active
    vl.objects.active = ob
    try:
        with bpy.context.temp_override(active_object=ob, object=ob):
            bpy.ops.object.mode_set(mode='OBJECT')
        fn()
        with bpy.context.temp_override(active_object=ob, object=ob):
            bpy.ops.object.mode_set(mode=prev)
    finally:
        vl.objects.active = prev_active
    return "switched %s -> OBJECT -> %s for the write" % (prev, prev)


def restore(ob, sid):
    """Put snapshot sid back on ob (any object; topology is rebuilt if needed)."""
    ob = _ob(ob)
    st = _resolve(sid)
    note = _in_object_mode(ob, lambda: _write_state(ob, st))
    _CURRENT[ob.session_uid] = sid
    return {"restored": sid, "mode": note, "verts": len(st["co"])}


def volume(ob_or_state):
    """Signed volume in world space (closed meshes)."""
    if isinstance(ob_or_state, dict):
        st, mat = ob_or_state, None
    else:
        ob = _ob(ob_or_state); st, mat = _read_state(ob), ob.matrix_world
    co, t = st["co"].astype(np.float64), st["topo"]
    ls, cv = t["ls"], t["cv"]
    tot = np.diff(np.append(ls, len(cv)))
    vol = 0.0
    for k in range(3, int(tot.max()) + 1 if len(tot) else 0):
        f = ls[tot >= k]
        a, b, c = co[cv[f]], co[cv[f + k - 2]], co[cv[f + k - 1]]
        vol += np.einsum("ij,ij->i", a, np.cross(b, c)).sum() / 6.0
    if mat is not None:
        vol *= float(mat.determinant())
    return float(vol)


def diff(ob, a, b):
    """Compact numbers comparing snapshot a to b (b may be 'now' for the live mesh)."""
    ob = _ob(ob)
    sa = _resolve(a)
    sb = _read_state(ob) if b == "now" else _resolve(b)
    m = np.array(ob.matrix_world, np.float64)
    det = float(np.linalg.det(m[:3, :3]))
    out = {"a": a, "b": b, "verts": (len(sa["co"]), len(sb["co"])),
           "volume_delta": round(float(volume(sb) - volume(sa)) * det, 6)}
    if sa["sig"] != sb["sig"]:
        out["topology"] = "changed"
        return out
    wa = sa["co"] @ m[:3, :3].T + m[:3, 3]
    wb = sb["co"] @ m[:3, :3].T + m[:3, 3]
    d = np.linalg.norm(wb - wa, axis=1)
    mv = d > 1e-6
    out.update(moved=int(mv.sum()), max=round(float(d.max()), 6) if len(d) else 0.0,
               mean=round(float(d[mv].mean()), 6) if mv.any() else 0.0)
    if mv.any():
        pts = np.vstack([wa[mv], wb[mv]])
        out["bbox"] = [np.round(pts.min(0), 4).tolist(), np.round(pts.max(0), 4).tolist()]
    ch = [k for k in sb["attrs"] if k not in sa["attrs"] or not np.array_equal(sa["attrs"][k][2], sb["attrs"][k][2])]
    if ch:
        out["attrs_changed"] = ch
    return out


def tree(ob):
    """Short text of ob's branch tree. '*' marks the current snapshot."""
    ob = _ob(ob)
    mine = {k: s for k, s in _SNAPS.items() if s["owner"] == ob.session_uid}
    if not mine:
        return "%s: no snapshots" % ob.name
    cur = _CURRENT.get(ob.session_uid)
    kids = {}
    for k, s in mine.items():
        kids.setdefault(s["parent"] if s["parent"] in mine else None, []).append(k)
    total = sum(_size(s["rec"]) for s in mine.values())
    lines = ["%s: %d snaps, %.1f KB" % (ob.name, len(mine), total / 1024)]

    def walk(k, depth):
        s = mine[k]; r = s["rec"]
        what = ("full %dv" % len(r["co"])) if r["kind"] == "full" else ("d%dv" % len(r["idx"]))
        lines.append("%s%s%s %r %s" % ("  " * depth, "*" if k == cur else " ", k, s["name"], what))
        for c in sorted(kids.get(k, []), key=lambda x: int(x[1:])):
            walk(c, depth + 1)
    for root in sorted(kids.get(None, []), key=lambda x: int(x[1:])):
        walk(root, 0)
    return "\n".join(lines)


def drop(sid):
    """Forget a snapshot. Its children are re-encoded against its parent."""
    s = _SNAPS.get(sid)
    if s is None:
        return False
    kids = [k for k, c in _SNAPS.items() if c["parent"] == sid]
    states = {k: _resolve(k) for k in kids}
    for k in kids:
        _SNAPS[k]["parent"] = s["parent"]
    for k in kids:
        _SNAPS[k]["rec"] = _encode(states[k], s["parent"])
    del _SNAPS[sid]
    for uid, cur in list(_CURRENT.items()):
        if cur == sid:
            _CURRENT[uid] = s["parent"]
    return True


def prune(ob=None, keep=10):
    """Keep the newest `keep` snapshots (per object, or of ob only) and the current one."""
    uids = {_ob(ob).session_uid} if ob is not None else {s["owner"] for s in _SNAPS.values()}
    dropped = []
    for uid in uids:
        ids = sorted((k for k, s in _SNAPS.items() if s["owner"] == uid), key=lambda x: int(x[1:]))
        for k in ids[:-keep] if keep > 0 else ids:
            if k != _CURRENT.get(uid):
                drop(k); dropped.append(k)
    return dropped


def try_variants(ob, variants, score, keep="best"):
    """Run each variant(ob_copy) on a hidden duplicate, score(ob_copy) -> float, apply the winner.

    keep: 'best' (highest score), 'min' (lowest), or 'none' (only report).
    Returns {'base': id, 'scores': {name: score or 'error: ...'}, 'winner': name, 'snap': id}.
    """
    ob = _ob(ob)
    base = snap(ob, "before try_variants")
    base_st = _resolve(base)
    coll = bpy.context.scene.collection
    scores, states = {}, {}
    try:
        scores["(base)"] = float(score(ob))
    except Exception as e:
        scores["(base)"] = "error: %s" % e
    for name, fn in variants.items():
        dup = ob.copy()
        dup.data = bpy.data.meshes.new("~try_" + name)
        dup.name = "~try_" + name
        coll.objects.link(dup)
        dup.hide_render = True
        try:
            dup.hide_set(True)
        except Exception:
            pass
        try:
            _write_state(dup, base_st)
            fn(dup)
            scores[name] = float(score(dup))
            states[name] = _read_state(dup)
        except Exception as e:
            scores[name] = "error: %s" % e
        finally:
            me = dup.data
            bpy.data.objects.remove(dup)
            bpy.data.meshes.remove(me)
    ok = {k: v for k, v in scores.items() if k in states}
    out = {"base": base, "scores": {k: (round(v, 6) if isinstance(v, float) else v) for k, v in scores.items()}}
    if not ok or keep == "none":
        out["winner"] = None
        return out
    win = (max if keep == "best" else min)(ok, key=ok.get)
    out["winner"] = win
    out["mode"] = _in_object_mode(ob, lambda: _write_state(ob, states[win]))
    out["snap"] = snap(ob, win, parent=base)
    return out


# ---------------------------------------------------------------- optional persistence

_PFX = "~branch_"


def persist(ob):
    """Save ob's snapshots into the .blend as hidden fake-user meshes (rewrites all)."""
    ob = _ob(ob)
    for me in [m for m in bpy.data.meshes if m.get("bl_claude_owner") == ob.name]:
        bpy.data.meshes.remove(me)
    tmp = bpy.data.objects.new("~branch_tmp", bpy.data.meshes.new("~branch_tmp"))
    n = 0
    try:
        for k, s in _SNAPS.items():
            if s["owner"] != ob.session_uid:
                continue
            me = bpy.data.meshes.new(_PFX + ob.name + "_" + k)
            tmp.data = me
            st = _resolve(k)
            if st["vg"] is not None:
                for g in st["vg"][0]:
                    tmp.vertex_groups.new(name=g)
            _write_state(tmp, st)
            tmp.vertex_groups.clear()
            me.use_fake_user = True
            me["bl_claude_owner"] = ob.name
            me["bl_claude_snap"] = k
            me["bl_claude_name"] = s["name"]
            me["bl_claude_parent"] = s["parent"] or ""
            me["bl_claude_vg"] = list(st["vg"][0]) if st["vg"] else []
            n += 1
    finally:
        old = tmp.data
        bpy.data.objects.remove(tmp)
        if old.users == 0 and not old.use_fake_user:
            bpy.data.meshes.remove(old)
    return n


def load(ob):
    """Rebuild in-memory snapshots of ob from meshes written by persist(). Returns old->new ids."""
    ob = _ob(ob)
    found = sorted((m for m in bpy.data.meshes if m.get("bl_claude_owner") == ob.name),
                   key=lambda m: int(m["bl_claude_snap"][1:]))
    tmp = bpy.data.objects.new("~branch_tmp", None)
    ids = {}
    for me in found:
        tmp2 = bpy.data.objects.new("~branch_tmp2", me)
        for g in me.get("bl_claude_vg", []):
            tmp2.vertex_groups.new(name=g)
        st = _read_state(tmp2)
        bpy.data.objects.remove(tmp2)
        _COUNTER[0] += 1
        sid = "b%d" % _COUNTER[0]
        par = ids.get(me["bl_claude_parent"])
        _SNAPS[sid] = {"id": sid, "name": me["bl_claude_name"], "owner": ob.session_uid,
                       "owner_name": ob.name, "parent": par, "rec": _encode(st, par)}
        ids[me["bl_claude_snap"]] = sid
        _CURRENT[ob.session_uid] = sid
    bpy.data.objects.remove(tmp)
    return ids
