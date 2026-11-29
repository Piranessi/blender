# SPDX-License-Identifier: GPL-2.0-or-later
"""
bl_claude.notes: what worked, kept between sessions.

Every session otherwise rediscovers the same things: which settings made fur read as fur, that
photos need their saturation raised, that feet hidden in grass need a plain fill. Write those
down once and read them first next time. The notes live outside the scene, in one small file.

    recall("rabbit")                 -> notes whose topic or text mentions the word (no word: all)
    remember("rabbit coat", "side photo + face photo, then adjust", saturation=1.5)

Read before you start a kind of thing you have done before. Write when something took more than
one try to get right: the setting that worked, and what the wrong ones looked like.
"""

import json
import os
import time

FILE = os.path.expanduser("~/claudes-room/bl_claude_notes.json")


def _load():
    try:
        with open(FILE) as f:
            return json.load(f)
    except (OSError, ValueError):
        return []


def recall(*words):
    """Notes that mention every given word in their topic or text. Newest first."""
    out = []
    for n in reversed(_load()):
        hay = (n["topic"] + " " + n["note"] + " " + json.dumps(n.get("settings", {}))).lower()
        if all(w.lower() in hay for w in words):
            out.append(n)
    return out


def remember(topic, note, **settings):
    """Save one thing that worked (or a trap to avoid). Same topic and note again is not duplicated."""
    notes = _load()
    for n in notes:
        if n["topic"] == topic and n["note"] == note:
            n["settings"] = settings or n.get("settings", {})
            break
    else:
        notes.append(dict(topic=topic, note=note, settings=settings, date=time.strftime("%Y-%m-%d")))
    os.makedirs(os.path.dirname(FILE), exist_ok=True)
    with open(FILE, "w") as f:
        json.dump(notes, f, indent=1)
    return "%d notes" % len(notes)


def forget(topic, note=None):
    """Remove notes that turned out wrong."""
    notes = [n for n in _load() if not (n["topic"] == topic and (note is None or n["note"] == note))]
    with open(FILE, "w") as f:
        json.dump(notes, f, indent=1)
    return "%d notes" % len(notes)
