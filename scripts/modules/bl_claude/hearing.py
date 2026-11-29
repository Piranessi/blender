# SPDX-License-Identifier: GPL-2.0-or-later
"""
hearing: a feed of what the user does, so Claude can follow along without screenshots.

    import bl_claude.hearing as h
    h.listen()                    # on by default after register()
    n = h.last_id()
    ... user works ...
    h.feed(since=n)               # [{'id': 13, 'kind': 'stroke', ...}, ...]
    h.feed(kinds={'stroke'})      # only strokes
    print(h.summary(since=n))     # "3 strokes: 2 Draw on the upper front, 1 Smooth ..."

Event kinds: 'operator', 'mode', 'active', 'undo', 'redo', 'load', 'save', 'stroke'.
Every event has id (increasing), kind, t (seconds since listen), and kind-specific fields.

Strokes come from bpy.app.handlers.sculpt_stroke_pre/post (C++ patch in sculpt.cc).
Stroke fields: object, brush, brush_type, radius (world), strength, start/end (world),
path (world length), steps, changed (verts moved), bbox [[min],[max]] of moved verts (world),
max_disp (world), topology_changed, dyntopo. Change stats come from a position snapshot taken
in Python right before the stroke; they are None for dyntopo/multires (the mesh is not updated).
Operators are read from window_manager.operators (REGISTER/UNDO operators the user ran). Operators
called from Python are not listed by Blender unless called with undo, e.g.
bpy.ops.transform.translate('EXEC_DEFAULT', True, value=...). Props left at default are dropped.
"""

import time
from collections import deque

import bpy
import numpy as np
from bpy.app.handlers import persistent

MAX_EVENTS = 2000
_events = deque(maxlen=MAX_EVENTS)
_next_id = 1
_on = False
_t0 = time.time()
_state = {"mode": None, "active": None, "last_op": 0, "snap": None, "snap_name": None}
_SKIP_OPS = {"SCULPT_OT_brush_stroke", "sculpt.brush_stroke"}


def _emit(kind, **fields):
    global _next_id
    ev = {"id": _next_id, "kind": kind, "t": round(time.time() - _t0, 2)}
    ev.update(fields)
    _events.append(ev)
    _next_id += 1
    return ev


def _r(v, n=4):
    return [round(float(x), n) for x in v]


def _obj(o):
    if isinstance(o, str):
        return bpy.data.objects.get(o)
    return o


# ---------------------------------------------------------------- public API

def feed(since=0, kinds=None, limit=50):
    """Events with id > since (oldest first), optionally only these kinds, at most `limit` (newest kept)."""
    if isinstance(kinds, str):
        kinds = {kinds}
    out = [e for e in _events if e["id"] > since and (not kinds or e["kind"] in kinds)]
    return out[-limit:] if limit else out


def last_id():
    """Id of the newest event (0 if none). Pass it as `since` later."""
    return _events[-1]["id"] if _events else 0


def listen(on=True):
    """Start (or stop) listening. Safe to call repeatedly."""
    global _on
    hs = bpy.app.handlers
    pairs = [
        (hs.depsgraph_update_post, _on_depsgraph), (hs.undo_post, _on_undo), (hs.redo_post, _on_redo),
        (hs.load_post, _on_load), (hs.save_post, _on_save),
    ]
    if hasattr(hs, "sculpt_stroke_post"):
        pairs += [(hs.sculpt_stroke_pre, _on_stroke_pre), (hs.sculpt_stroke_post, _on_stroke_post)]
    for lst, fn in pairs:
        if fn in lst:
            lst.remove(fn)
        if on:
            lst.append(fn)
    if on and not bpy.app.timers.is_registered(_timer):
        bpy.app.timers.register(_timer, first_interval=0.5, persistent=True)
    if not on and bpy.app.timers.is_registered(_timer):
        bpy.app.timers.unregister(_timer)
    _on = on
    return _on


def clear():
    _events.clear()


def summary(since=0):
    """A few lines of plain text describing events after `since`, grouping runs of strokes."""
    evs = feed(since, limit=0)
    if not evs:
        return "nothing happened"
    lines, run = [], []

    def flush():
        if not run:
            return
        groups = {}
        for e in run:
            groups.setdefault(e["brush"], []).append(e)
        parts = []
        for b, es in groups.items():
            regions = {}
            for e in es:
                regions[e.get("region", "")] = regions.get(e.get("region", ""), 0) + 1
            reg = max(regions, key=regions.get)
            parts.append("%d %s%s" % (len(es), b, (" on the " + reg) if reg else ""))
        topo = sum(1 for e in run if e.get("topology_changed"))
        lines.append("%d stroke%s on %s: %s%s" % (
            len(run), "s" if len(run) > 1 else "", run[0]["object"], ", ".join(parts),
            ("; topology changed in %d" % topo) if topo else ""))
        run.clear()

    for e in evs:
        if e["kind"] == "stroke":
            if run and run[0]["object"] != e["object"]:
                flush()
            run.append(e)
            continue
        flush()
        k = e["kind"]
        if k == "operator":
            props = ", ".join("%s=%s" % kv for kv in list(e["props"].items())[:4])
            lines.append("%s%s" % (e["idname"], (" (" + props + ")") if props else ""))
        elif k == "mode":
            lines.append("mode %s -> %s" % (e["old"], e["new"]))
        elif k == "active":
            lines.append("active object %s -> %s" % (e["old"], e["new"]))
        elif k in ("undo", "redo"):
            lines.append(k)
        else:
            lines.append("%s %s" % (k, e.get("file", "")))
    flush()
    # Collapse repeated identical lines.
    out = []
    for ln in lines:
        if out and out[-1][0] == ln:
            out[-1][1] += 1
        else:
            out.append([ln, 1])
    return "\n".join(ln if n == 1 else "%s (x%d)" % (ln, n) for ln, n in out)


# ---------------------------------------------------------------- internals

def _context_mode():
    try:
        return bpy.context.mode
    except Exception:
        return None


def _active_name():
    try:
        ob = bpy.context.view_layer.objects.active
        return ob.name if ob else None
    except Exception:
        return None


def _prop_value(v):
    if isinstance(v, (bool, int, str)) or v is None:
        return v
    if isinstance(v, float):
        return round(v, 4)
    if hasattr(v, "name"):
        return v.name
    try:
        vals = list(v)
        if len(vals) <= 16:
            return [_prop_value(x) for x in vals]
        return "<%d items>" % len(vals)
    except TypeError:
        return str(v)[:60]


def _op_props(op):
    out = {}
    props = op.properties
    for p in props.bl_rna.properties:
        k = p.identifier
        if k == "rna_type" or not props.is_property_set(k):
            continue
        try:
            v = _prop_value(getattr(props, k))
        except Exception:
            continue
        # Transform-like operators mark every option as set; drop the ones left at default.
        try:
            dv = p.default_array if getattr(p, "is_array", False) else (
                p.default_flag if p.type == 'ENUM' and p.is_enum_flag else p.default)
            dv = _prop_value(list(dv) if not isinstance(dv, (str, set, bool, int, float)) else dv)
            if isinstance(dv, set) or isinstance(v, list) and isinstance(dv, list) and len(dv) != len(v):
                dv = sorted(dv) if isinstance(dv, set) else dv
            if v == dv or (isinstance(v, list) and isinstance(dv, list) and sorted(map(str, v)) == sorted(map(str, dv))):
                continue
        except Exception:
            pass
        out[k] = v
    return out


def _py_idname(idname):
    if "_OT_" in idname:
        a, b = idname.split("_OT_", 1)
        return a.lower() + "." + b
    return idname


def _poll():
    """Pick up new operators and mode / active-object changes."""
    mode, act = _context_mode(), _active_name()
    if mode != _state["mode"]:
        if _state["mode"] is not None:
            _emit("mode", old=_state["mode"], new=mode, object=act)
        _state["mode"] = mode
    if act != _state["active"]:
        if _state["active"] is not None or act is not None:
            _emit("active", old=_state["active"], new=act)
        _state["active"] = act
    try:
        ops = list(bpy.context.window_manager.operators)
    except Exception:
        return
    seen = _state["last_op"]
    ptrs = [op.as_pointer() for op in ops]
    start = ptrs.index(seen) + 1 if seen in ptrs else 0
    for op in ops[start:]:
        if op.bl_idname in _SKIP_OPS:
            continue
        _emit("operator", idname=_py_idname(op.bl_idname), name=op.name, props=_op_props(op), mode=mode, object=act)
    if ptrs:
        _state["last_op"] = ptrs[-1]


def _timer():
    if _on:
        try:
            _poll()
        except Exception:
            pass
    return 0.5


@persistent
def _on_depsgraph(scene, depsgraph=None):
    _poll()


@persistent
def _on_undo(*_a):
    _emit("undo", object=_active_name())
    _state["snap"] = None


@persistent
def _on_redo(*_a):
    _emit("redo", object=_active_name())
    _state["snap"] = None


@persistent
def _on_load(path, *_a):
    _state.update(mode=None, active=None, last_op=0, snap=None)
    _emit("load", file=bpy.path.basename(str(path)) or "(new)")
    _poll()


@persistent
def _on_save(path, *_a):
    _emit("save", file=bpy.path.basename(str(path)))


def _positions(ob):
    me = ob.data
    if not isinstance(me, bpy.types.Mesh):
        return None
    a = np.empty(len(me.vertices) * 3, np.float32)
    me.vertices.foreach_get("co", a)
    return a.reshape(-1, 3)


def _parse(s):
    d = {}
    for part in str(s).split(";"):
        if "=" in part:
            k, v = part.split("=", 1)
            d[k] = v
    return d


@persistent
def _on_stroke_pre(arg, *_a):
    d = _parse(arg)
    ob = bpy.data.objects.get(d.get("object", ""))
    _state["snap"], _state["snap_name"] = None, None
    if ob is not None and ob.type == 'MESH' and not ob.data.is_editmode:
        try:
            _state["snap"], _state["snap_name"] = _positions(ob), ob.name
        except Exception:
            pass


def _region(local, ob):
    """Rough words for where a local-space point sits on the object (-Y is front, +Z up)."""
    try:
        bb = np.array(ob.bound_box, np.float32)
        lo, hi = bb.min(0), bb.max(0)
        rel = (np.asarray(local, np.float32) - (lo + hi) / 2) / np.maximum((hi - lo) / 2, 1e-6)
    except Exception:
        return ""
    words = []
    if rel[2] > 0.33:
        words.append("upper")
    elif rel[2] < -0.33:
        words.append("lower")
    if rel[0] > 0.33:
        words.append("right")
    elif rel[0] < -0.33:
        words.append("left")
    if rel[1] > 0.33:
        words.append("back")
    elif rel[1] < -0.33:
        words.append("front")
    return " ".join(words) or "middle"


@persistent
def _on_stroke_post(arg, *_a):
    d = _parse(arg)
    ob = bpy.data.objects.get(d.get("object", ""))
    if ob is None:
        return
    mw = np.array(ob.matrix_world, np.float32)
    scale = float(np.cbrt(abs(np.linalg.det(mw[:3, :3])))) or 1.0

    def world(v):
        p = np.array([float(x) for x in v.split()], np.float32)
        return mw[:3, :3] @ p + mw[:3, 3], p

    start, start_l = world(d.get("start", "0 0 0"))
    end, _ = world(d.get("end", "0 0 0"))
    ts = bpy.context.scene.tool_settings
    br = ts.sculpt.brush if ts.sculpt else None
    try:
        ups = ts.unified_paint_settings
        strength = ups.strength if getattr(ups, "use_unified_strength", False) else br.strength
    except Exception:
        strength = getattr(br, "strength", None)
    dyntopo = d.get("dyntopo") == "1"
    ev = dict(
        object=ob.name, brush=br.name if br else None,
        brush_type=getattr(br, "sculpt_brush_type", None),
        radius=round(float(d.get("radius", 0)) * scale, 5),
        strength=round(float(strength), 4) if strength is not None else None,
        start=_r(start), end=_r(end), path=round(float(d.get("path", 0)) * scale, 5),
        steps=int(d.get("steps", 0)), cancelled=d.get("cancel") == "1", dyntopo=dyntopo,
        region=_region(start_l, ob),
        changed=None, bbox=None, max_disp=None, topology_changed=dyntopo,
    )
    before = _state["snap"] if _state["snap_name"] == ob.name else None
    _state["snap"] = None
    if before is not None and not dyntopo and ob.type == 'MESH':
        after = _positions(ob)
        if after is None or len(after) != len(before):
            ev["topology_changed"] = True
        else:
            disp = np.linalg.norm(after - before, axis=1)
            moved = disp > 1e-6
            ev["changed"] = int(moved.sum())
            ev["max_disp"] = round(float(disp.max()) * scale, 6) if len(disp) else 0.0
            if moved.any():
                pts = after[moved] @ mw[:3, :3].T + mw[:3, 3]
                ev["bbox"] = [_r(pts.min(0)), _r(pts.max(0))]
    _emit("stroke", **ev)


def register():
    listen(True)


def unregister():
    listen(False)
