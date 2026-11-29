# SPDX-License-Identifier: GPL-2.0-or-later
"""
bl_claude.pointing: the user shows Claude "this bit here", and back.

User side: 3D View > Sidebar (N) > "Claude" tab > "Point for Claude", or
Alt+Shift+P over the viewport. Works in Object and Sculpt Mode. While active:
left click = one point, left drag = a scribble. Navigation (MMB, wheel,
trackpad) still works. Esc / Enter / right click ends it.

Claude side:
    import bl_claude
    P = bl_claude.pointing
    P.peek()                    # gestures so far, queue untouched
    P.read(clear=True)          # gestures, then empties the queue
    P.wait(timeout=60, n=1)     # block until n gestures (call from a thread, not main)
    P.clear()                   # empty the queue
    P.mark(points, "here")      # draw Claude's own marker (points: (N,3) world)
    P.unmark()                  # remove Claude's markers (or unmark("here"))
    P.hit((x, y), region=None)  # ray cast one region pixel -> sample dict or None

Each gesture is a dict: kind 'click'|'scribble', object, points (N,3 float32
world), normals (N,3), faces (N,), verts (N,) nearest vertex, regions
{name: hit count} from R_<name> float point attributes, face_sets, mask
(mean, if a mask exists), length (m), summary (one line of text).
"""

import threading
import time

import bpy
import numpy as np

_queue = []
_cond = threading.Condition()
_marks = []          # [(points (N,3), label, color)]
_live = []           # samples of the gesture being drawn right now
_handlers = []
_draw_recent = []    # last few finished user gestures, drawn faded


# ---------------------------------------------------------------- queue API

def peek():
    with _cond:
        return list(_queue)


def read(clear=True):
    with _cond:
        out = list(_queue)
        if clear:
            _queue.clear()
    return out


def clear():
    with _cond:
        _queue.clear()
    _draw_recent.clear()
    _redraw()


def wait(timeout=60.0, n=1):
    """Block until the queue holds n gestures or timeout. Returns peek().
    Blocking on Blender's main thread would freeze the UI so the user could
    never point; there it just returns what is queued."""
    if threading.current_thread() is threading.main_thread():
        return peek()
    end = time.time() + timeout
    with _cond:
        while len(_queue) < n:
            left = end - time.time()
            if left <= 0:
                break
            _cond.wait(left)
        return list(_queue)


def mark(points, label="", color=(1.0, 0.55, 0.0, 1.0)):
    """Draw Claude's marker in every 3D view: one point = a dot, more = a line."""
    pts = np.asarray(points, dtype=np.float32).reshape(-1, 3)
    _marks.append((pts, str(label), tuple(color)))
    _ensure_draw()
    _redraw()
    return {"marks": len(_marks)}


def unmark(label=None):
    if label is None:
        _marks.clear()
    else:
        _marks[:] = [m for m in _marks if m[1] != label]
    _redraw()


# ---------------------------------------------------------------- ray cast

def _obj(o):
    return bpy.data.objects[o] if isinstance(o, str) else o


def _find_view(context=None):
    context = context or bpy.context
    if context.area and context.area.type == 'VIEW_3D' and context.region and context.region.type == 'WINDOW':
        return context.region, context.space_data.region_3d
    for win in context.window_manager.windows:
        for area in win.screen.areas:
            if area.type == 'VIEW_3D':
                for r in area.regions:
                    if r.type == 'WINDOW':
                        return r, area.spaces.active.region_3d
    return None, None


def _attr_values(mesh, name, domain, idx):
    a = mesh.attributes.get(name)
    if a is None or a.domain != domain:
        return None
    try:
        return a.data[idx].value
    except Exception:
        return None


def hit(xy, region=None, rv3d=None, context=None):
    """Ray cast region pixel xy onto the surface. Returns a sample dict or None.
    In Sculpt Mode only the sculpted object is considered."""
    from bpy_extras import view3d_utils
    context = context or bpy.context
    if region is None or rv3d is None:
        region, rv3d = _find_view(context)
        if region is None:
            return None
    origin = view3d_utils.region_2d_to_origin_3d(region, rv3d, xy)
    direc = view3d_utils.region_2d_to_vector_3d(region, rv3d, xy)
    depsgraph = context.evaluated_depsgraph_get()
    active = context.active_object
    if active is not None and active.mode == 'SCULPT':
        ob_eval = active.evaluated_get(depsgraph)
        mw = ob_eval.matrix_world
        inv = mw.inverted()
        lo = inv @ origin
        ld = (inv.to_3x3() @ direc).normalized()
        ok, loc, nor, face = ob_eval.ray_cast(lo, ld)
        if not ok:
            return None
        ob, wloc = active, mw @ loc
        wnor = (inv.transposed().to_3x3() @ nor).normalized()
    else:
        ok, wloc, wnor, face, ob_eval, mw = context.scene.ray_cast(depsgraph, origin, direc)
        if not ok:
            return None
        ob = ob_eval.original
        ob_eval = ob.evaluated_get(depsgraph)
        inv = mw.inverted()
        loc = inv @ wloc
    # nearest vertex of the hit face, on the evaluated mesh
    me_eval = ob_eval.data if ob_eval.type == 'MESH' else None
    vert = -1
    out = {"object": ob.name, "location": np.array(wloc, np.float32),
           "normal": np.array(wnor, np.float32), "face": int(face),
           "vert": -1, "regions": [], "face_set": None, "mask": None}
    if me_eval is None or face < 0 or face >= len(me_eval.polygons):
        return out
    best = 1e30
    for vi in me_eval.polygons[face].vertices:
        d = (me_eval.vertices[vi].co - loc).length_squared
        if d < best:
            best, vert = d, vi
    out["vert"] = int(vert)
    # attributes: prefer original mesh when topology matches (sculpt data lives there)
    me = ob.data
    if len(me.vertices) != len(me_eval.vertices) or len(me.polygons) != len(me_eval.polygons):
        me = me_eval
    for a in me.attributes:
        if a.name.startswith("R_") and a.domain == 'POINT' and a.data_type == 'FLOAT':
            if a.data[vert].value > 0.5:
                out["regions"].append(a.name[2:])
    fs = _attr_values(me, ".sculpt_face_set", 'FACE', face)
    out["face_set"] = None if fs is None else int(fs)
    m = _attr_values(me, ".sculpt_mask", 'POINT', vert)
    out["mask"] = None if m is None else round(float(m), 3)
    return out


def _gesture(samples):
    pts = np.array([s["location"] for s in samples], np.float32).reshape(-1, 3)
    nors = np.array([s["normal"] for s in samples], np.float32).reshape(-1, 3)
    length = float(np.linalg.norm(np.diff(pts, axis=0), axis=1).sum()) if len(pts) > 1 else 0.0
    kind = "click" if len(pts) == 1 else "scribble"
    objs = {}
    regions = {}
    fsets = {}
    masks = []
    for s in samples:
        objs[s["object"]] = objs.get(s["object"], 0) + 1
        for r in s["regions"]:
            regions[r] = regions.get(r, 0) + 1
        if s["face_set"] is not None:
            fsets[s["face_set"]] = fsets.get(s["face_set"], 0) + 1
        if s["mask"] is not None:
            masks.append(s["mask"])
    obj = max(objs, key=objs.get)
    g = {"kind": kind, "object": obj, "objects": objs, "points": pts, "normals": nors,
         "faces": np.array([s["face"] for s in samples], np.int32),
         "verts": np.array([s["vert"] for s in samples], np.int32),
         "regions": regions, "face_sets": fsets,
         "mask": round(float(np.mean(masks)), 3) if masks else None,
         "length": round(length, 4), "time": time.time()}
    words = [kind]
    if kind == "scribble":
        words.append("%d pts" % len(pts))
    words.append("on '%s'" % obj + (" (+%d other)" % (len(objs) - 1) if len(objs) > 1 else ""))
    if regions:
        words.append("region " + ", ".join(sorted(regions, key=regions.get, reverse=True)))
    if fsets:
        words.append("face set " + ",".join(str(k) for k in sorted(fsets, key=fsets.get, reverse=True)[:3]))
    if g["mask"]:
        words.append("mask %.2f" % g["mask"])
    if kind == "scribble":
        words.append("~%.1f cm long" % (length * 100))
    else:
        p = pts[0]
        words.append("at (%.3f, %.3f, %.3f)" % (p[0], p[1], p[2]))
    g["summary"] = ", ".join(words)
    return g


def _push(samples):
    if not samples:
        return None
    g = _gesture(samples)
    with _cond:
        _queue.append(g)
        _cond.notify_all()
    _draw_recent.append(g["points"])
    del _draw_recent[:-5]
    return g


# ---------------------------------------------------------------- drawing

def _redraw():
    wm = bpy.context.window_manager if bpy.context else None
    if wm is None:
        return
    for win in wm.windows:
        for area in win.screen.areas:
            if area.type == 'VIEW_3D':
                area.tag_redraw()


def _draw_set(shader_name, pts, color, size, prim):
    import gpu
    from gpu_extras.batch import batch_for_shader
    sh = gpu.shader.from_builtin(shader_name)
    batch = batch_for_shader(sh, prim, {"pos": [tuple(p) for p in pts]})
    sh.bind()
    sh.uniform_float("color", color)
    if shader_name == 'POLYLINE_UNIFORM_COLOR':
        sh.uniform_float("viewportSize", gpu.state.viewport_get()[2:])
        sh.uniform_float("lineWidth", size)
    else:
        gpu.state.point_size_set(size)
    batch.draw(sh)


def _draw_3d():
    import gpu
    gpu.state.depth_test_set('NONE')
    gpu.state.blend_set('ALPHA')
    try:
        for pts in _draw_recent:
            col = (0.2, 0.8, 1.0, 0.55)
            if len(pts) > 1:
                _draw_set('POLYLINE_UNIFORM_COLOR', pts, col, 3.0, 'LINE_STRIP')
            _draw_set('POINT_UNIFORM_COLOR', pts[:1] if len(pts) > 1 else pts, col, 10.0, 'POINTS')
        if _live:
            pts = [s["location"] for s in _live]
            col = (0.1, 0.9, 1.0, 1.0)
            if len(pts) > 1:
                _draw_set('POLYLINE_UNIFORM_COLOR', pts, col, 4.0, 'LINE_STRIP')
            _draw_set('POINT_UNIFORM_COLOR', pts, col, 6.0, 'POINTS')
        for pts, _label, col in _marks:
            if len(pts) > 1:
                _draw_set('POLYLINE_UNIFORM_COLOR', pts, col, 4.0, 'LINE_STRIP')
            _draw_set('POINT_UNIFORM_COLOR', pts if len(pts) <= 1 else pts[:1], col, 14.0, 'POINTS')
    except Exception as e:
        print("bl_claude.pointing draw:", e)
    gpu.state.blend_set('NONE')


def _draw_2d():
    import blf
    from bpy_extras.view3d_utils import location_3d_to_region_2d
    region, rv3d = bpy.context.region, bpy.context.region_data
    if rv3d is None:
        return
    for pts, label, col in _marks:
        if not label or not len(pts):
            continue
        p = location_3d_to_region_2d(region, rv3d, pts[0])
        if p is None:
            continue
        blf.size(0, 14)
        blf.color(0, *col)
        blf.position(0, p.x + 10, p.y + 8, 0)
        blf.draw(0, "Claude: " + label)
    if _POINT_ACTIVE[0]:
        blf.size(0, 13)
        blf.color(0, 0.1, 0.9, 1.0, 1.0)
        blf.position(0, 20, 30, 0)
        blf.draw(0, "Pointing for Claude: click or drag on the model.  Esc/Enter = done  (%d queued)" % len(_queue))


def _ensure_draw():
    if _handlers:
        return
    S = bpy.types.SpaceView3D
    _handlers.append(S.draw_handler_add(_draw_3d, (), 'WINDOW', 'POST_VIEW'))
    _handlers.append(S.draw_handler_add(_draw_2d, (), 'WINDOW', 'POST_PIXEL'))


def _remove_draw():
    S = bpy.types.SpaceView3D
    while _handlers:
        try:
            S.draw_handler_remove(_handlers.pop(), 'WINDOW')
        except Exception:
            pass


# ---------------------------------------------------------------- operator / UI

_POINT_ACTIVE = [False]
_PASS = {'MIDDLEMOUSE', 'WHEELUPMOUSE', 'WHEELDOWNMOUSE', 'TRACKPADPAN', 'TRACKPADZOOM',
         'NDOF_MOTION', 'NUMPAD_0', 'NUMPAD_1', 'NUMPAD_2', 'NUMPAD_3', 'NUMPAD_4', 'NUMPAD_5',
         'NUMPAD_6', 'NUMPAD_7', 'NUMPAD_8', 'NUMPAD_9', 'NUMPAD_PERIOD', 'NUMPAD_PLUS', 'NUMPAD_MINUS'}


class CLAUDE_OT_point(bpy.types.Operator):
    """Click or scribble on the model to show Claude a spot (Esc/Enter to finish)"""
    bl_idname = "claude.point"
    bl_label = "Point for Claude"
    bl_options = {'REGISTER'}

    @classmethod
    def poll(cls, context):
        return context.area is not None and context.area.type == 'VIEW_3D'

    def invoke(self, context, event):
        if _POINT_ACTIVE[0]:
            return {'CANCELLED'}
        self._down = False
        self._last = None
        self._count = 0
        _live.clear()
        _POINT_ACTIVE[0] = True
        _ensure_draw()
        context.window.cursor_modal_set('CROSSHAIR')
        context.window_manager.modal_handler_add(self)
        context.area.tag_redraw()
        return {'RUNNING_MODAL'}

    def _sample(self, context, event):
        xy = (event.mouse_region_x, event.mouse_region_y)
        if self._last is not None and (xy[0] - self._last[0]) ** 2 + (xy[1] - self._last[1]) ** 2 < 16:
            return
        self._last = xy
        s = hit(xy, context.region, context.region_data, context)
        if s is not None:
            _live.append(s)

    def _finish_gesture(self):
        if _live:
            g = _push(list(_live))
            if g:
                self._count += 1
                self.report({'INFO'}, "Claude got: " + g["summary"])
        _live.clear()

    def _end(self, context):
        self._finish_gesture()
        _POINT_ACTIVE[0] = False
        context.window.cursor_modal_restore()
        _redraw()
        return {'FINISHED'}

    def modal(self, context, event):
        if context.area is None:
            _POINT_ACTIVE[0] = False
            return {'CANCELLED'}
        context.area.tag_redraw()
        if event.type in {'ESC', 'RET', 'NUMPAD_ENTER', 'RIGHTMOUSE'} and event.value == 'PRESS':
            return self._end(context)
        if event.type == 'LEFTMOUSE':
            if event.value == 'PRESS':
                r = context.region
                if not (0 <= event.mouse_region_x < r.width and 0 <= event.mouse_region_y < r.height):
                    return {'PASS_THROUGH'}  # sidebar / header clicks
                self._down = True
                self._last = None
                _live.clear()
                self._sample(context, event)
            elif event.value == 'RELEASE' and self._down:
                self._down = False
                # a tiny drag counts as a click: keep only the first sample
                if len(_live) > 1:
                    pts = np.array([s["location"] for s in _live])
                    if np.linalg.norm(np.diff(pts, axis=0), axis=1).sum() < 1e-4:
                        del _live[1:]
                self._finish_gesture()
            return {'RUNNING_MODAL'}
        if event.type in {'MOUSEMOVE', 'INBETWEEN_MOUSEMOVE'}:
            if self._down:
                self._sample(context, event)
                return {'RUNNING_MODAL'}
            return {'PASS_THROUGH'}
        if event.type in _PASS:
            return {'PASS_THROUGH'}
        return {'RUNNING_MODAL'}


class CLAUDE_OT_point_clear(bpy.types.Operator):
    """Clear the pointing queue and Claude's markers"""
    bl_idname = "claude.point_clear"
    bl_label = "Clear Pointing"

    def execute(self, context):
        clear()
        unmark()
        return {'FINISHED'}


class CLAUDE_PT_pointing(bpy.types.Panel):
    bl_idname = "CLAUDE_PT_pointing"
    bl_label = "Pointing"
    bl_space_type = 'VIEW_3D'
    bl_region_type = 'UI'
    bl_category = "Claude"

    def draw(self, context):
        col = self.layout.column(align=True)
        col.operator("claude.point", icon='RESTRICT_SELECT_OFF',
                     text="Pointing..." if _POINT_ACTIVE[0] else "Point for Claude")
        col.label(text="Alt+Shift+P. Click = point, drag = scribble")
        col.label(text="%d gesture(s) queued, %d Claude mark(s)" % (len(_queue), len(_marks)))
        if _queue:
            col.label(text=_queue[-1]["summary"][:60])
        col.operator("claude.point_clear", icon='X')


_classes = (CLAUDE_OT_point, CLAUDE_OT_point_clear, CLAUDE_PT_pointing)
_keymaps = []


def register():
    for c in _classes:
        bpy.utils.register_class(c)
    kc = bpy.context.window_manager.keyconfigs.addon if bpy.context.window_manager else None
    if kc:
        km = kc.keymaps.new(name="3D View", space_type='VIEW_3D')
        kmi = km.keymap_items.new("claude.point", 'P', 'PRESS', alt=True, shift=True)
        _keymaps.append((km, kmi))
    _ensure_draw()


def unregister():
    for km, kmi in _keymaps:
        try:
            km.keymap_items.remove(kmi)
        except Exception:
            pass
    _keymaps.clear()
    _remove_draw()
    for c in reversed(_classes):
        bpy.utils.unregister_class(c)
