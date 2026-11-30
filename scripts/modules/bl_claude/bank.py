# SPDX-License-Identifier: GPL-2.0-or-later
"""
bl_claude.bank: reference pictures worth keeping, so each model does not start from nothing.

Two kinds of thing live here: whole-subject sheets (one elf) and anatomy pieces (a hand, a
head, a foot, a wing) drawn alone from several angles. A piece is general: a good hand serves
the elf, the dwarf and the next ten people. An entry starts untrusted. Mark it trusted only
after a model built from it came out right, and say what it was good for.

    find("hand")                      -> trusted entries whose subject, part, tags or note match
    find("hand", trusted_only=False)  -> everything, tried or not
    add(path, subject="human", part="hand", kind="piece", views=[...], prompt=...)
    trust(id, "fingers separate cleanly; used on Elf")      distrust(id, "thumb fused")

Look here before asking for a new picture. No bpy imports: usable outside Blender.
"""

import json
import os
import shutil
import time

DIR = os.path.expanduser("~/claudes-room/references/bank")
INDEX = os.path.join(DIR, "index.json")


def _load():
    try:
        with open(INDEX) as f:
            return json.load(f)
    except (OSError, ValueError):
        return []


def _save(items):
    os.makedirs(DIR, exist_ok=True)
    with open(INDEX, "w") as f:
        json.dump(items, f, indent=1)


def add(path, subject, part="whole", kind="sheet", views=(), prompt="", tags=(), source="gemini", note=""):
    """Copy a picture into the bank (untrusted). Returns its entry."""
    items = _load()
    n = 1 + max([int(i["id"].rsplit("-", 1)[1]) for i in items] + [0])
    slug = "".join(c if c.isalnum() else "_" for c in ("%s_%s" % (subject, part)).lower())
    ident = "%s-%d" % (slug, n)
    os.makedirs(DIR, exist_ok=True)
    kept = os.path.join(DIR, ident + os.path.splitext(path)[1])
    shutil.copyfile(path, kept)
    entry = dict(id=ident, path=kept, subject=subject, part=part, kind=kind, views=list(views), prompt=prompt,
                 tags=list(tags), source=source, trusted=False, note=note, date=time.strftime("%Y-%m-%d"))
    items.append(entry)
    _save(items)
    return entry


def find(*words, trusted_only=True):
    """Entries that mention every word. Newest first."""
    out = []
    for e in reversed(_load()):
        hay = " ".join([e["id"], e["subject"], e["part"], e["kind"], e["note"], " ".join(e["tags"])]).lower()
        if all(w.lower() in hay for w in words) and (e["trusted"] or not trusted_only):
            out.append(e)
    return out


def _mark(ident, trusted, note):
    items = _load()
    for e in items:
        if e["id"] == ident:
            e["trusted"], e["note"] = trusted, note
            _save(items)
            return e
    raise KeyError("no bank entry %r" % ident)


def trust(ident, note):
    """A model built from this came out right. note: what it was good for, and any limit."""
    return _mark(ident, True, note)


def distrust(ident, note):
    """It misled a build. note: what was wrong, so nobody tries it again."""
    return _mark(ident, False, "DO NOT USE: " + note)
