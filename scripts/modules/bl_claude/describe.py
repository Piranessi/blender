# SPDX-License-Identifier: GPL-2.0-or-later
"""
Compact text descriptions of the scene and of Blender's own API, for a language model.

    from bl_claude import describe as d
    print(d.capabilities())          # bl_claude features in this build, one line each
    print(d.state())                 # file, mode, objects, tool, brush, frame; ends "token: N"
    print(d.changed("3"))            # what differs since the state() that printed token 3
    print(d.obj("Cube"))             # one object in depth (mesh, modifiers, attrs, sculpt state)
    print(d.api("voxel remesh"))     # ranked search over operators, RNA properties, bl_claude
    print(d.op("sculpt.brush_stroke"))      # full operator signature + poll in this context
    print(d.rna("scene.tool_settings.sculpt"))  # RNA type or live data path: props + functions
    print(d.brushes())               # essentials sculpt brushes + how to activate one

Everything returns short plain text with hard length caps ("…+N more").
Works in background mode (-b).
"""

import ast
import os

import bpy

__all__ = ("state", "obj", "api", "op", "rna", "brushes", "changed", "capabilities")

_SKIP_PROPS = {"rna_type", "name", "show_viewport", "show_render", "show_in_editmode",
               "show_on_cage", "show_expanded", "is_override_data", "persistent_uid",
               "use_pin_to_last", "is_active", "use_apply_on_spline", "execution_time"}


# ---------------------------------------------------------------- helpers

def _cap(lines, n):
    if len(lines) > n:
        return lines[:n] + ["…+%d more" % (len(lines) - n)]
    return lines


def _short(s, n=80):
    s = " ".join(str(s).split())
    return s if len(s) <= n else s[:n - 1] + "…"


def _fmt(v):
    if isinstance(v, float):
        return "%.4g" % v
    if isinstance(v, str):
        return repr(_short(v, 40))
    if isinstance(v, bpy.types.ID):
        return v.name
    try:
        seq = list(v)
    except TypeError:
        return _short(repr(v), 40)
    if len(seq) > 8:
        return "[%s …%d]" % (",".join(_fmt(x) for x in seq[:4]), len(seq))
    if isinstance(v, (set, frozenset)):
        return "{%s}" % ",".join(sorted(str(x) for x in seq))
    return "(%s)" % ",".join(_fmt(x) for x in seq)


def _resolve(ob):
    if isinstance(ob, str):
        found = bpy.data.objects.get(ob)
        if found is None:
            raise KeyError("no object named %r" % ob)
        return found
    return ob


def _alen(p):
    return getattr(p, "array_length", 0)


def _default(p):
    if p.type in {"INT", "FLOAT", "BOOLEAN"}:
        return tuple(p.default_array) if _alen(p) else p.default
    if p.type == "ENUM":
        return set(p.default_flag) if p.is_enum_flag else p.default
    if p.type == "STRING":
        return p.default
    return None


def _non_default(data, limit=8):
    """'key=value' for the properties of data that differ from their RNA default."""
    out = []
    for p in data.bl_rna.properties:
        if p.identifier in _SKIP_PROPS or p.type in {"POINTER", "COLLECTION"} or p.is_readonly:
            continue
        try:
            v = getattr(data, p.identifier)
        except Exception:
            continue
        d = _default(p)
        cmp = tuple(v) if _alen(p) else v
        if p.type == "FLOAT" and d is not None:
            same = (all(abs(a - b) < 1e-6 for a, b in zip(cmp, d)) if _alen(p)
                    else abs(cmp - d) < 1e-6)
        else:
            same = cmp == d
        if not same:
            out.append("%s=%s" % (p.identifier, _fmt(v)))
    return out[:limit] + (["…+%d" % (len(out) - limit)] if len(out) > limit else [])


def _prop_line(p, value=None, has_value=False):
    t = p.type.lower()
    if p.type == "POINTER":
        t = "->" + p.fixed_type.identifier
    elif p.type == "COLLECTION":
        t = "[" + p.fixed_type.identifier + "]"
    elif _alen(p):
        t += "[%d]" % _alen(p)
    if p.type in {"INT", "FLOAT"}:
        lo, hi = p.hard_min, p.hard_max
        if abs(lo) < 1e9 or abs(hi) < 1e9:
            t += " %s..%s" % (_fmt(lo) if abs(lo) < 1e9 else "", _fmt(hi) if abs(hi) < 1e9 else "")
        if p.subtype not in {"NONE", ""}:
            t += " " + p.subtype.lower()
    bits = [p.identifier + ":", t]
    if has_value:
        bits.append("= " + _fmt(value))
    elif p.type not in {"POINTER", "COLLECTION"}:
        bits.append("=" + _fmt(_default(p)))
    if p.type == "ENUM":
        items = [i.identifier for i in p.enum_items]
        if items:
            bits.append("{%s}" % ",".join(items[:12]) + ("…+%d" % (len(items) - 12) if len(items) > 12 else ""))
        else:
            bits.append("{dynamic}")
        if p.is_enum_flag:
            bits.append("(set)")
    if p.is_readonly:
        bits.append("RO")
    if p.description:
        bits.append("- " + _short(p.description, 70))
    return " ".join(bits)


# ---------------------------------------------------------------- state / changed

def _snapshot():
    C = bpy.context
    scene = C.scene
    s = {"file": bpy.path.basename(bpy.data.filepath) or "<unsaved>",
         "dirty": bool(bpy.data.is_dirty), "mode": C.mode, "frame": scene.frame_current,
         "unit": "%s x%g" % (scene.unit_settings.system, scene.unit_settings.scale_length)}
    act = C.view_layer.objects.active
    s["active"] = act.name if act else None
    s["selected"] = tuple(sorted(o.name for o in C.selected_objects))
    objs = {}
    for o in C.view_layer.objects:
        if not o.visible_get():
            continue
        d = "%s %s" % (o.type, "x".join("%.3g" % x for x in o.dimensions))
        if o.type == "MESH":
            m = o.data
            d += " v%d f%d" % (len(m.vertices), len(m.polygons))
        if o.modifiers:
            d += " mods:" + ",".join(md.type.lower() for md in o.modifiers)
        objs[o.name] = d
    s["objects"] = objs
    tool = None
    try:
        t = C.workspace.tools.from_space_view3d_mode(C.mode, create=False)
        tool = t.idname if t else None
    except Exception:
        pass
    s["tool"] = tool
    paint = None
    ts = scene.tool_settings
    for key, ps in (("SCULPT", ts.sculpt), ("PAINT_VERTEX", ts.vertex_paint),
                    ("PAINT_WEIGHT", ts.weight_paint), ("PAINT_TEXTURE", ts.image_paint)):
        if C.mode == key:
            paint = ps
    if paint is None and C.mode == "OBJECT":
        paint = None
    s["brush"] = _brush_line(paint.brush, paint) if paint and paint.brush else None
    return s


def _brush_line(b, paint=None):
    kind = getattr(b, "sculpt_brush_type", None) or getattr(b, "image_brush_type", "")
    if b.use_locked_size == "SCENE":
        size = "radius=%.4g(scene)" % b.unprojected_size
    else:
        size = "radius=%dpx" % b.size
    bits = [b.name, str(kind), size, "strength=%.3g" % b.strength]
    if getattr(b, "direction", None):
        bits.append("dir=" + b.direction)
    return " ".join(bits)


def _render(s):
    lines = ["file: %s%s  mode: %s  frame: %d  units: %s" % (
        s["file"], "*" if s["dirty"] else "", s["mode"], s["frame"], s["unit"])]
    lines.append("active: %s  selected: %s" % (s["active"], ",".join(s["selected"]) or "-"))
    lines.append("tool: %s  brush: %s" % (s["tool"], s["brush"] or "-"))
    obl = ["  %s: %s" % kv for kv in s["objects"].items()]
    lines.append("visible objects (%d):" % len(obl))
    lines += _cap(obl, 25)
    return lines


_snaps = {}


def state():
    """Scene overview in a few lines; last line is a token for changed()."""
    s = _snapshot()
    tok = str(len(_snaps) + 1)
    _snaps[tok] = s
    return "\n".join(_render(s) + ["token: " + tok])


def changed(since_token):
    """What differs in state() since the call that printed since_token."""
    old = _snaps.get(str(since_token))
    if old is None:
        return "unknown token %r; call state() first" % since_token
    new = _snapshot()
    tok = str(len(_snaps) + 1)
    _snaps[tok] = new
    out = []
    for k in ("file", "dirty", "mode", "frame", "unit", "active", "selected", "tool", "brush"):
        if old[k] != new[k]:
            out.append("%s: %s -> %s" % (k, _fmt(old[k]) if old[k] is not None else "-",
                                         _fmt(new[k]) if new[k] is not None else "-"))
    oo, no = old["objects"], new["objects"]
    for n in no:
        if n not in oo:
            out.append("+ %s: %s" % (n, no[n]))
        elif oo[n] != no[n]:
            out.append("~ %s: %s -> %s" % (n, oo[n], no[n]))
    for n in oo:
        if n not in no:
            out.append("- %s (gone or hidden)" % n)
    out = _cap(out, 40) or ["no change"]
    return "\n".join(out + ["token: " + tok])


# ---------------------------------------------------------------- obj

def obj(ob):
    """One object in depth."""
    ob = _resolve(ob)
    L = ["%s %s parent=%s loc=%s rot=%s scale=%s dims=%s" % (
        ob.name, ob.type, ob.parent.name if ob.parent else "-", _fmt(ob.location),
        _fmt(ob.rotation_euler), _fmt(ob.scale), _fmt(ob.dimensions))]
    if ob.modifiers:
        L.append("modifiers (stack order):")
        for md in ob.modifiers:
            on = "" if md.show_viewport else " (off)"
            L.append("  %s %s%s %s" % (md.name, md.type, on, " ".join(_non_default(md, 6))))
    mats = [s.material.name if s.material else "-" for s in ob.material_slots]
    if mats:
        L.append("materials: " + ",".join(mats))
    if ob.vertex_groups:
        vg = [g.name for g in ob.vertex_groups]
        L.append("vertex groups (%d): %s" % (len(vg), ",".join(vg[:15]) + (" …+%d" % (len(vg) - 15) if len(vg) > 15 else "")))
    data = ob.data
    if ob.type == "MESH":
        m = data
        L.append("mesh %s: v%d e%d f%d loops%d tris~%d users=%d" % (
            m.name, len(m.vertices), len(m.edges), len(m.polygons), len(m.loops),
            sum(len(p.vertices) - 2 for p in m.polygons) if len(m.polygons) < 200000 else -1,
            m.users))
        attrs = ["%s(%s,%s)" % (a.name, a.domain.lower(), a.data_type.lower())
                 for a in m.attributes if a.name != "position" and not a.name.startswith(".")]
        hidden = sum(1 for a in m.attributes if a.name.startswith("."))
        L.append("attributes: " + (", ".join(_cap(attrs, 20)) or "-") + "  (+%d internal '.' attrs)" % hidden)
        if m.uv_layers:
            L.append("uv: " + ",".join(u.name for u in m.uv_layers))
        L.append("remesh: voxel_size=%.4g" % m.remesh_voxel_size)
        names = {a.name for a in m.attributes}
        sc = ["mask=%s" % (".sculpt_mask" in names), "face_sets=%s" % (".sculpt_face_set" in names)]
        if ".sculpt_face_set" in names and len(m.polygons) < 500000:
            fs = m.attributes[".sculpt_face_set"]
            ids = set()
            for d in fs.data:
                ids.add(d.value)
            sc.append("face_set_ids=%d" % len(ids))
        dyn = getattr(ob, "use_dynamic_topology_sculpting", None)
        if dyn is None and bpy.context.mode == "SCULPT" and bpy.context.object == ob:
            dyn = bpy.context.sculpt_object.use_dynamic_topology_sculpting
        sc.append("dyntopo=%s" % bool(dyn))
        for md in ob.modifiers:
            if md.type == "MULTIRES":
                sc.append("multires levels=%d sculpt=%d render=%d total=%d" % (
                    md.levels, md.sculpt_levels, md.render_levels, md.total_levels))
        L.append("sculpt: " + " ".join(sc))
    keys = getattr(data, "shape_keys", None)
    if keys:
        kb = ["%s=%.2f" % (k.name, k.value) for k in keys.key_blocks]
        L.append("shape keys: " + ", ".join(_cap(kb, 15)))
    if ob.type in {"CURVE", "FONT", "SURFACE"}:
        L.append("splines=%d bevel=%.3g extrude=%.3g" % (len(data.splines), data.bevel_depth, data.extrude))
    return "\n".join(_cap(L, 60))


# ---------------------------------------------------------------- api search

_index = None


def _ops_iter():
    for mod in dir(bpy.ops):
        if mod.startswith("_"):
            continue
        group = getattr(bpy.ops, mod)
        for name in dir(group):
            if name.startswith("_"):
                continue
            yield mod, name, getattr(group, name)


def _pkg_dir():
    return os.path.dirname(__file__)


def _bl_claude_defs():
    """(module, func, first doc line) parsed from bl_claude/*.py without importing."""
    out = []
    for fn in sorted(os.listdir(_pkg_dir())):
        if not fn.endswith(".py") or fn.startswith("_"):
            continue
        try:
            with open(os.path.join(_pkg_dir(), fn), encoding="utf-8") as f:
                tree = ast.parse(f.read())
        except Exception:
            continue
        mod = fn[:-3]
        for node in tree.body:
            if isinstance(node, ast.FunctionDef) and not node.name.startswith("_") \
                    and node.name not in {"register", "unregister"}:
                args = ", ".join(a.arg for a in node.args.args)
                doc = (ast.get_docstring(node) or "").strip().split("\n")[0]
                out.append((mod, "%s(%s)" % (node.name, args), doc))
        out.append((mod, None, ((ast.get_docstring(tree) or "").strip().split("\n") or [""])[0]))
    return out


def _build_index():
    idx = []  # (identifier, haystack_id, description, kind)
    for mod, name, o in _ops_iter():
        try:
            t = o.get_rna_type()
            desc, label = t.description, t.name.lower()
        except Exception:
            desc, label = "", ""
        idx.append(("bpy.ops.%s.%s" % (mod, name), "%s %s %s" % (mod, name, label), desc, "op"))
    for tn in dir(bpy.types):
        cls = getattr(bpy.types, tn, None)
        rna = getattr(cls, "bl_rna", None)
        if rna is None or rna.identifier != tn or any(x in tn for x in ("_PT_", "_MT_", "_HT_", "_UL_", "_OT_")):
            continue
        idx.append((tn, tn.lower(), rna.description, "type"))
        base = rna.base
        bprops = set(base.properties.keys()) if base else set()
        for p in rna.properties:
            if p.identifier in bprops or p.identifier == "rna_type":
                continue
            idx.append(("%s.%s" % (tn, p.identifier),
                        "%s %s %s" % (tn.lower(), p.identifier, p.name.lower()), p.description, "prop"))
        bfuncs = set(base.functions.keys()) if base else set()
        for f in rna.functions:
            if f.identifier in bfuncs:
                continue
            idx.append(("%s.%s()" % (tn, f.identifier), "%s %s" % (tn.lower(), f.identifier),
                        f.description, "func"))
    for mod, fn, doc in _bl_claude_defs():
        ident = "bl_claude.%s.%s" % (mod, fn) if fn else "bl_claude.%s" % mod
        idx.append((ident, ident.lower(), doc, "bl_claude"))
    return [(i, h.replace("_", " ").replace(".", " ").lower(), (d or ""), k) for i, h, d, k in idx]


def api(query, limit=25):
    """Ranked keyword search across operators, RNA types/properties/functions and bl_claude."""
    global _index
    if _index is None:
        _index = _build_index()
    toks = [t for t in query.lower().replace("_", " ").replace(".", " ").split() if t]
    if not toks:
        return "empty query"
    scored = []
    for ident, hay, desc, kind in _index:
        dl = desc.lower()
        words = hay.split()
        s = 0.0
        for t in toks:
            if t in words:
                s += 3
            elif t in hay:
                s += 2
            elif t in dl:
                s += 1
            else:
                s -= 2.5
        if s <= 0:
            continue
        s += {"op": 0.6, "bl_claude": 0.8, "prop": 0.3, "func": 0.3, "type": 0.2}[kind]
        s -= len(words) * 0.05
        scored.append((-s, ident, desc, kind))
    scored.sort()
    out = ["%s [%s] %s" % (i, k, _short(d, 70)) for _, i, d, k in scored]
    return "\n".join(_cap(out, limit) or ["no match for %r" % query])


# ---------------------------------------------------------------- op

_MODE_HINT = {"sculpt": "Sculpt Mode", "mesh": "Edit Mode (mesh)", "paint": "a paint mode",
              "curves": "Sculpt Curves / edit curves", "armature": "Edit Mode (armature)",
              "pose": "Pose Mode", "grease_pencil": "Grease Pencil modes", "uv": "UV editing",
              "view3d": "a VIEW_3D area (temp_override in -b or from scripts)",
              "screen": "a window/screen context", "node": "a node editor", "image": "an Image editor",
              "sequencer": "the sequencer", "graph": "a Graph editor", "action": "a Dope Sheet"}


def op(idname):
    """Exact operator signature, properties and poll status in the current context."""
    idname = idname.replace("bpy.ops.", "")
    mod, _, name = idname.partition(".")
    if "_OT_" in idname.upper() and not name:
        m, _, n = idname.partition("_OT_")
        mod, name = m.lower(), n.lower()
    try:
        o = getattr(getattr(bpy.ops, mod), name)
        t = o.get_rna_type()
    except Exception:
        return "no operator %r; try api(%r)" % (idname, idname.replace(".", " ").replace("_", " "))
    L = ["bpy.ops.%s.%s  %r  flags=%s" % (mod, name, t.name, ",".join(sorted(o.bl_options)) or "-"),
         "  " + _short(t.description or "-", 200)]
    for p in t.properties:
        if p.identifier == "rna_type":
            continue
        L.append("  " + _prop_line(p))
        if p.type == "COLLECTION":
            sub = ["%s:%s" % (q.identifier, q.type.lower() + ("[%d]" % q.array_length if _alen(q) else ""))
                   for q in p.fixed_type.properties if q.identifier != "rna_type"]
            L.append("    item: " + " ".join(sub))
    try:
        ok = o.poll()
    except Exception as e:
        ok = "error " + _short(e, 60)
    L.append("poll now: %s (mode=%s, area=%s)" % (
        ok, bpy.context.mode, bpy.context.area.type if bpy.context.area else "none"))
    if ok is not True:
        hint = _MODE_HINT.get(mod)
        if hint:
            L.append("  likely needs " + hint)
        if bpy.context.area is None and mod in {"sculpt", "view3d", "paint", "mesh", "transform"}:
            L.append("  no area in this context: with bpy.context.temp_override(window=w, area=a, region=r) using a VIEW_3D area")
    return "\n".join(_cap(L, 60))


# ---------------------------------------------------------------- rna

def _get_target(type_or_path):
    if not isinstance(type_or_path, str):
        return type_or_path, True
    cls = getattr(bpy.types, type_or_path, None)
    if cls is not None and hasattr(cls, "bl_rna"):
        return cls.bl_rna, False
    path = type_or_path
    for pre in ("bpy.context.", "context.", "C."):
        if path.startswith(pre):
            path = path[len(pre):]
    ns = {"bpy": bpy, "C": bpy.context, "D": bpy.data}
    for expr in (path, "bpy.context." + path, "bpy.data." + path):
        try:
            return eval(expr, ns), True
        except Exception:
            continue
    raise KeyError("not an RNA type or data path: %r" % type_or_path)


def rna(type_or_path, limit=55):
    """Properties (with live values for a data path) and functions of an RNA type."""
    try:
        target, live = _get_target(type_or_path)
    except KeyError as e:
        return str(e)
    if target is None:
        return "%s is None" % type_or_path
    r = target.bl_rna if live else target
    base = r.base.identifier if r.base else "-"
    L = ["%s (base %s) - %s" % (r.identifier, base, _short(r.description or "", 90))]
    props = []
    for p in r.properties:
        if p.identifier == "rna_type":
            continue
        if live:
            try:
                v = getattr(target, p.identifier)
            except Exception:
                v = "?"
            if p.type == "COLLECTION":
                v = "len %d" % len(v)
            elif p.type == "POINTER":
                v = getattr(v, "name", None) or (type(v).__name__ if v is not None else None)
            props.append("  " + _prop_line(p, v, True))
        else:
            props.append("  " + _prop_line(p))
    funcs = []
    for f in r.functions:
        args = []
        ret = []
        for p in f.parameters:
            (ret if p.is_output else args).append(p.identifier + ("" if p.is_required else "=…"))
        funcs.append("  %s(%s)%s - %s" % (f.identifier, ", ".join(args),
                                          " -> " + ",".join(ret) if ret else "", _short(f.description, 60)))
    nf = min(len(funcs), 12)
    L += _cap(props, limit - nf - 2)
    if funcs:
        L.append("functions:")
        L += _cap(funcs, nf)
    return "\n".join(L)


# ---------------------------------------------------------------- brushes

_brush_cache = None


def brushes(limit=70):
    """Essentials sculpt brushes (assets) with type and key settings, plus how to activate."""
    global _brush_cache
    if _brush_cache is None:
        fname = "essentials_brushes-mesh_sculpt.blend"
        path = os.path.join(bpy.utils.system_resource("DATAFILES"), "assets", "brushes", fname)
        rows = []
        before = set(bpy.data.brushes)
        try:
            with bpy.data.libraries.load(path, link=True, assets_only=True) as (src, dst):
                dst.brushes = list(src.brushes)
            loaded = [b for b in dst.brushes if b is not None]
            for b in sorted(loaded, key=lambda b: b.name):
                bits = [b.sculpt_brush_type, "strength=%.3g" % b.strength]
                if b.direction not in {"", "DEFAULT", "ADD"}:
                    bits.append("dir=" + b.direction)
                if b.stroke_method != "SPACE":
                    bits.append("stroke=" + b.stroke_method.lower())
                if b.sculpt_brush_type == "CLOTH":
                    bits.append("cloth=" + b.cloth_deform_type.lower())
                rows.append("  %s: %s" % (b.name, " ".join(bits)))
            lib = loaded[0].library if loaded else None
            bpy.data.batch_remove([b for b in loaded if b not in before])
            if lib is not None:
                bpy.data.libraries.remove(lib)
        except Exception as e:
            rows.append("  (could not read %s: %s)" % (fname, _short(e, 80)))
        _brush_cache = (fname, rows)
    fname, rows = _brush_cache
    cur = None
    try:
        b = bpy.context.scene.tool_settings.sculpt.brush
        cur = _brush_line(b) if b else None
    except Exception:
        pass
    L = ["current sculpt brush: %s" % (cur or "-"),
         "activate (Sculpt Mode, VIEW_3D temp_override): bpy.ops.brush.asset_activate("
         "asset_library_type='ESSENTIALS', relative_asset_identifier='brushes/%s/Brush/<Name>')" % fname,
         "then: b = bpy.context.tool_settings.sculpt.brush; b.use_locked_size='SCENE'; b.unprojected_size=r",
         "essentials sculpt brushes (%d):" % len(rows)]
    return "\n".join(L + _cap(rows, limit))


# ---------------------------------------------------------------- capabilities

def capabilities():
    """bl_claude features in this build: name, first docstring line, public functions."""
    try:
        from . import FEATURES
    except Exception:
        FEATURES = ()
    defs = _bl_claude_defs()
    L = ["bl_claude (import bl_claude; bl_claude.<feature>.<func>):"]
    for name in FEATURES:
        if not os.path.exists(os.path.join(_pkg_dir(), name + ".py")):
            L.append("  %s: (not present)" % name)
            continue
        doc = next((d for m, f, d in defs if m == name and f is None), "")
        funcs = [f.split("(")[0] for m, f, d in defs if m == name and f]
        L.append("  %s: %s" % (name, _short(doc, 90) or "-"))
        if funcs:
            L.append("    " + ", ".join(_cap(funcs, 14)))
    L.append("start with describe.state(); search with describe.api('words'); signature with describe.op('mod.name')")
    return "\n".join(L)
