# SPDX-License-Identifier: GPL-2.0-or-later
"""
bl_claude.proposals: Claude's mesh edits as proposals instead of overwrites.

Claude computes new vertex positions; the user sees a translucent ghost in the
viewport (orange where the surface moves out, blue where it moves in) and
decides in the sidebar tab "Claude": Accept, Reject, or dial the strength.

    from bl_claude import proposals as pr
    pid = pr.propose("Sphere", new_world_positions, label="inflate")
    pr.list()                 # pending proposals, short dicts
    pr.status(pid)            # {'state': 'pending'|'accepted'|'rejected'|'withdrawn', 'strength': .., 'stale': ..}
    pr.decisions(since=0)     # feed of user decisions: [{'seq','id','label','state','strength','time'}]
    pr.on_decision(fn)        # fn(event_dict) called when the user decides
    pr.withdraw(pid)

new_positions: (N, 3) world space for every vertex, or, with region=<index
array>, (len(region), 3) for just those vertices. region may also be a bool
mask of length N or a vertex group name; vertices outside it do not move.

Accepting applies  current + strength * (proposed - original)  so edits the
user made meanwhile are kept. Object/Edit Mode: one normal undo step. Sculpt
Mode: the operator leaves Sculpt Mode first (like Ctrl+Tab) and applies in
Object Mode as one undo step; the user re-enters Sculpt Mode themselves.
If the vertex count changed since proposing, the proposal is marked stale and
cannot be accepted.
"""

import time
import bpy
import numpy as np

_P = {}          # id -> proposal dict
_FEED = []       # decision events
_CALLBACKS = []
_NEXT = [1]
_HANDLE = [None]


# ---------------------------------------------------------------- mesh access

def _obj(ob):
    if isinstance(ob, str):
        o = bpy.data.objects.get(ob)
        if o is None:
            raise KeyError("no object %r" % ob)
        return o
    return ob


def _edit_bm(ob):
    import bmesh
    bm = bmesh.from_edit_mesh(ob.data)
    bm.verts.ensure_lookup_table()
    return bm


def _vcount(ob):
    if ob.mode == 'EDIT':
        return len(_edit_bm(ob).verts)
    return len(ob.data.vertices)


def _local_co(ob):
    if ob.mode == 'EDIT':
        bm = _edit_bm(ob)
        return np.array([v.co for v in bm.verts], np.float32).reshape(-1, 3)
    me = ob.data
    a = np.empty(len(me.vertices) * 3, np.float32)
    me.vertices.foreach_get("co", a)
    return a.reshape(-1, 3)


def _normals(ob):
    if ob.mode == 'EDIT':
        bm = _edit_bm(ob)
        return np.array([v.normal for v in bm.verts], np.float32).reshape(-1, 3)
    me = ob.data
    a = np.empty(len(me.vertices) * 3, np.float32)
    me.vertices.foreach_get("normal", a)
    return a.reshape(-1, 3)


def _tris(ob):
    if ob.mode == 'EDIT':
        bm = _edit_bm(ob)
        return np.array([[l.vert.index for l in t] for t in bm.calc_loop_triangles()], np.int32).reshape(-1, 3)
    me = ob.data
    me.calc_loop_triangles()
    a = np.empty(len(me.loop_triangles) * 3, np.int32)
    me.loop_triangles.foreach_get("vertices", a)
    return a.reshape(-1, 3)


def _set_local_co(ob, co):
    if ob.mode == 'EDIT':
        import bmesh
        bm = _edit_bm(ob)
        for v, c in zip(bm.verts, co):
            v.co = c
        bmesh.update_edit_mesh(ob.data, loop_triangles=True)
    else:
        me = ob.data
        me.vertices.foreach_set("co", np.ascontiguousarray(co, np.float32).ravel())
        me.update()


def _region_mask(ob, region, n):
    if region is None:
        return None
    if isinstance(region, str):
        vg = ob.vertex_groups.get(region)
        if vg is None:
            raise KeyError("no vertex group %r" % region)
        m = np.zeros(n, bool)
        for v in ob.data.vertices:
            for g in v.groups:
                if g.group == vg.index and g.weight > 0.0:
                    m[v.index] = True
        return m
    r = np.asarray(region)
    if r.dtype == bool:
        if len(r) != n:
            raise ValueError("region mask length %d != vertex count %d" % (len(r), n))
        return r.copy()
    m = np.zeros(n, bool)
    m[r.astype(np.int64)] = True
    return m


# ---------------------------------------------------------------- public API

def propose(ob, new_positions, label="", region=None):
    """Store a proposal (world-space positions). Returns its id (str). Does not touch the mesh."""
    ob = _obj(ob)
    if ob.type != 'MESH':
        raise TypeError("%s is not a mesh" % ob.name)
    base = _local_co(ob)
    n = len(base)
    pos = np.asarray(new_positions, np.float32).reshape(-1, 3)
    inv = np.array(ob.matrix_world.inverted(), np.float32)
    local = pos @ inv[:3, :3].T + inv[:3, 3]
    mask = _region_mask(ob, region, n)
    target = base.copy()
    if len(local) == n:
        if mask is None:
            target = local
        else:
            target[mask] = local[mask]
    elif region is not None and not isinstance(region, str) and np.asarray(region).dtype != bool \
            and len(local) == len(region):
        target[np.asarray(region, np.int64)] = local
    else:
        raise ValueError("got %d positions for %d vertices" % (len(local), n))
    delta = target - base
    disp = np.einsum("ij,ij->i", delta, _normals(ob))  # + out, - in
    pid = "p%d" % _NEXT[0]
    _NEXT[0] += 1
    moved = np.linalg.norm(delta, axis=1)
    _P[pid] = dict(id=pid, object=ob.name, label=label or pid, base=base, delta=delta, disp=disp,
                   tris=_tris(ob), nverts=n, state='pending', strength=1.0, stale=False,
                   created=time.time(), moved=int((moved > 1e-6).sum()), max_move=float(moved.max(initial=0)),
                   _batch=None)
    _sync_ui()
    _redraw()
    return pid


def _brief(p):
    return {k: p[k] for k in ("id", "object", "label", "state", "strength", "stale", "nverts", "moved")} | \
        {"max_move": round(p["max_move"], 5)}


def list(all=False):
    """Pending proposals (or every proposal with all=True) as short dicts."""
    for p in _P.values():
        _check_stale(p)
    return [_brief(p) for p in _P.values() if all or p["state"] == 'pending']


def status(pid):
    """{'id','state','strength','stale',...}; state is pending|accepted|rejected|withdrawn."""
    p = _P[pid]
    _check_stale(p)
    return _brief(p)


def withdraw(pid):
    """Remove a pending proposal from the viewport and panel."""
    p = _P[pid]
    if p["state"] == 'pending':
        p["state"] = 'withdrawn'
        p["_batch"] = None
    _sync_ui()
    _redraw()
    return _brief(p)


def decisions(since=0):
    """Decision events with seq > since: [{'seq','id','label','state','strength','time'}]."""
    return [e for e in _FEED if e["seq"] > since]


def on_decision(fn):
    """Call fn(event_dict) whenever the user accepts or rejects. Returns fn."""
    _CALLBACKS.append(fn)
    return fn


def clear():
    """Forget every proposal and the feed."""
    _P.clear()
    _FEED.clear()
    _sync_ui()
    _redraw()


def _decide(p, state, strength):
    p["state"] = state
    p["strength"] = float(strength)
    p["_batch"] = None
    ev = dict(seq=len(_FEED) + 1, id=p["id"], label=p["label"], object=p["object"],
              state=state, strength=round(float(strength), 4), time=time.time())
    _FEED.append(ev)
    for fn in _CALLBACKS:
        try:
            fn(ev)
        except Exception:
            import traceback
            traceback.print_exc()
    _sync_ui()
    _redraw()


def _check_stale(p):
    if p["state"] != 'pending':
        return p["stale"]
    ob = bpy.data.objects.get(p["object"])
    try:
        p["stale"] = ob is None or ob.type != 'MESH' or _vcount(ob) != p["nverts"]
    except Exception:
        p["stale"] = True
    return p["stale"]


# ---------------------------------------------------------------- UI state

def _ui_item(pid):
    wm = bpy.context.window_manager
    for it in getattr(wm, "claude_proposals", ()):
        if it.pid == pid:
            return it
    return None


def _strength(p):
    it = _ui_item(p["id"])
    return it.strength if it is not None else p["strength"]


def _sync_ui():
    wm = bpy.context.window_manager
    coll = getattr(wm, "claude_proposals", None)
    if coll is None:
        return
    pending = [pid for pid, p in _P.items() if p["state"] == 'pending']
    for i in range(len(coll) - 1, -1, -1):
        if coll[i].pid not in pending:
            coll.remove(i)
    have = {it.pid for it in coll}
    for pid in pending:
        if pid not in have:
            it = coll.add()
            it.pid = pid
            it.strength = _P[pid]["strength"]


def _redraw():
    wm = bpy.context.window_manager
    for win in wm.windows:
        for area in win.screen.areas:
            if area.type == 'VIEW_3D':
                area.tag_redraw()


def _on_strength(self, _context):
    p = _P.get(self.pid)
    if p:
        p["strength"] = self.strength
        p["_batch"] = None
    _redraw()


class CLAUDE_PG_proposal(bpy.types.PropertyGroup):
    pid: bpy.props.StringProperty()
    strength: bpy.props.FloatProperty(name="Strength", default=1.0, min=0.0, soft_max=1.0, max=2.0,
                                      subtype='FACTOR', update=_on_strength)


# ---------------------------------------------------------------- drawing

_SHADER = [None]


def _batch(p):
    s = _strength(p)
    if p["_batch"] is not None and p["_batch"][0] == s:
        return p["_batch"][1]
    import gpu
    from gpu_extras.batch import batch_for_shader
    if _SHADER[0] is None:
        _SHADER[0] = gpu.shader.from_builtin('SMOOTH_COLOR')
    d = p["disp"] * s
    m = max(float(np.abs(p["disp"]).max(initial=0)) * s, 1e-9)
    t = np.clip(d / m, -1, 1)[:, None]
    out = np.array([1.0, 0.45, 0.1, 0.55], np.float32)
    inn = np.array([0.15, 0.45, 1.0, 0.55], np.float32)
    calm = np.array([0.85, 0.85, 0.85, 0.18], np.float32)
    col = np.where(t > 0, calm + (out - calm) * t, calm + (inn - calm) * (-t)).astype(np.float32)
    pos = (p["base"] + p["delta"] * s).astype(np.float32)
    b = batch_for_shader(_SHADER[0], 'TRIS', {"pos": pos, "color": col}, indices=p["tris"])
    p["_batch"] = (s, b)
    return b


def _draw():
    import gpu
    pend = [p for p in _P.values() if p["state"] == 'pending']
    if not pend:
        return
    for p in pend:
        if _check_stale(p):
            continue
        ob = bpy.data.objects.get(p["object"])
        if ob is None or not ob.visible_get():
            continue
        b = _batch(p)
        gpu.state.blend_set('ALPHA')
        gpu.state.face_culling_set('NONE')
        gpu.matrix.push()
        gpu.matrix.multiply_matrix(ob.matrix_world)
        # Faint pass through everything (so inward moves still show), then a depth-tested pass.
        gpu.state.depth_mask_set(False)
        gpu.state.depth_test_set('NONE')
        _SHADER[0].bind()
        b.draw(_SHADER[0])
        gpu.state.depth_test_set('LESS_EQUAL')
        b.draw(_SHADER[0])
        gpu.matrix.pop()
    gpu.state.depth_test_set('NONE')
    gpu.state.blend_set('NONE')


# ---------------------------------------------------------------- operators / panel

class CLAUDE_OT_proposal_accept(bpy.types.Operator):
    """Apply Claude's proposed shape, blended by strength"""
    bl_idname = "claude.proposal_accept"
    bl_label = "Accept Proposal"
    bl_options = {'REGISTER', 'UNDO'}

    pid: bpy.props.StringProperty()
    strength: bpy.props.FloatProperty(default=-1.0, description="Negative: use the panel slider")

    def execute(self, context):
        p = _P.get(self.pid)
        if p is None or p["state"] != 'pending':
            self.report({'ERROR'}, "No pending proposal %s" % self.pid)
            return {'CANCELLED'}
        if _check_stale(p):
            self.report({'ERROR'}, "Proposal %s is stale (mesh changed); ask Claude to re-propose" % p["label"])
            _redraw()
            return {'CANCELLED'}
        ob = bpy.data.objects[p["object"]]
        s = self.strength if self.strength >= 0 else _strength(p)
        if ob.mode == 'SCULPT':
            # Sculpt undo steps cannot be made safely from Python. Leave Sculpt Mode (nested,
            # so no separate undo step) and apply in Object Mode, where the memfile step
            # pushed after this operator covers it, same as the user pressing Ctrl+Tab and editing.
            if context.view_layer.objects.active != ob:
                self.report({'ERROR'}, "Make %s active first" % ob.name)
                return {'CANCELLED'}
            bpy.ops.object.mode_set(mode='OBJECT')
            self.report({'INFO'}, "Left Sculpt Mode to apply; Ctrl+Tab to sculpt again")
        elif ob.mode not in {'OBJECT', 'EDIT'}:
            self.report({'ERROR'}, "Switch to Object or Edit Mode to accept (now %s)" % ob.mode)
            return {'CANCELLED'}
        cur = _local_co(ob)
        _set_local_co(ob, cur + p["delta"] * s)
        _decide(p, 'accepted', s)
        return {'FINISHED'}


class CLAUDE_OT_proposal_reject(bpy.types.Operator):
    """Reject Claude's proposed shape"""
    bl_idname = "claude.proposal_reject"
    bl_label = "Reject Proposal"
    bl_options = {'REGISTER'}

    pid: bpy.props.StringProperty()

    def execute(self, context):
        p = _P.get(self.pid)
        if p is None or p["state"] != 'pending':
            return {'CANCELLED'}
        _decide(p, 'rejected', _strength(p))
        return {'FINISHED'}


class CLAUDE_PT_proposals(bpy.types.Panel):
    bl_space_type = 'VIEW_3D'
    bl_region_type = 'UI'
    bl_category = "Claude"
    bl_label = "Proposals"

    def draw(self, context):
        col = self.layout.column()
        items = context.window_manager.claude_proposals
        if not len(items):
            col.label(text="No pending proposals")
            return
        for it in items:
            p = _P.get(it.pid)
            if p is None:
                continue
            box = col.box()
            stale = _check_stale(p)
            box.label(text="%s  (%s, %d verts)" % (p["label"], p["object"], p["moved"]),
                      icon='ERROR' if stale else 'MESH_DATA')
            if stale:
                box.label(text="Stale: mesh changed")
            box.prop(it, "strength", slider=True)
            row = box.row(align=True)
            sub = row.row(align=True)
            sub.enabled = not stale
            sub.operator("claude.proposal_accept", text="Accept", icon='CHECKMARK').pid = it.pid
            row.operator("claude.proposal_reject", text="Reject", icon='X').pid = it.pid


_CLASSES = (CLAUDE_PG_proposal, CLAUDE_OT_proposal_accept, CLAUDE_OT_proposal_reject, CLAUDE_PT_proposals)


def register():
    for c in _CLASSES:
        bpy.utils.register_class(c)
    bpy.types.WindowManager.claude_proposals = bpy.props.CollectionProperty(type=CLAUDE_PG_proposal)
    if _HANDLE[0] is None:
        _HANDLE[0] = bpy.types.SpaceView3D.draw_handler_add(_draw, (), 'WINDOW', 'POST_VIEW')


def unregister():
    if _HANDLE[0] is not None:
        bpy.types.SpaceView3D.draw_handler_remove(_HANDLE[0], 'WINDOW')
        _HANDLE[0] = None
    del bpy.types.WindowManager.claude_proposals
    for c in reversed(_CLASSES):
        bpy.utils.unregister_class(c)
