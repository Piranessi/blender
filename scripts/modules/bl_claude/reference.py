# SPDX-License-Identifier: GPL-2.0-or-later
"""
bl_claude.reference: work from reference photos.

Sculpting from memory makes cartoons; a photo fixes proportions and supplies the features
nobody invents. Only openly licensed photos are searched (CC0 and public domain by default),
and each saved photo keeps a note of its source, author and licence next to it.

    found = find("common frog side view", n=8)   -> list of candidates (nothing saved yet)
    sheet(found)                                 -> contact sheet picture of the candidates
    path = fetch(found[2])                       -> saves that photo into the reference folder
    use([path, other_path])                      -> bl_claude.loop now shows them in every picture
    use(None)                                    -> stop showing references
    library()                                    -> what is already saved

Several references at once is the normal case: side and front of one animal, or the head of
one animal and the body of another.

find(), sheet() and fetch() go online (Openverse, the Creative Commons search). use() and
library() do not.
"""

import json
import os
import re
import urllib.parse
import urllib.request

FOLDER = os.path.expanduser("~/claudes-room/references")
_API = "https://api.openverse.org/v1/images/"
_AGENT = "bl_claude-reference/1.0"


_MAX = 8 * 1024 * 1024


def _get(url, timeout=20):
    if not url.startswith("https://"):
        raise ValueError("only https sources are fetched")
    req = urllib.request.Request(url, headers={"User-Agent": _AGENT})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        data = r.read(_MAX + 1)
    if len(data) > _MAX:
        raise ValueError("response larger than 8 MB, not kept")
    return data


def _image(url):
    """Fetch something that must be a JPEG or PNG; anything else is refused, not saved."""
    data = _get(url)
    if not (data[:3] == b"\xff\xd8\xff" or data[:8] == b"\x89PNG\r\n\x1a\n"):
        raise ValueError("not a JPEG or PNG, refused")
    return data


def find(query, n=8, licenses="cc0,pdm"):
    """Search openly licensed photos. Returns candidates; saves nothing."""
    url = _API + "?" + urllib.parse.urlencode(
        {"q": query, "license": licenses, "page_size": n, "mature": "false"})
    out = []
    for i, r in enumerate(json.loads(_get(url)).get("results", [])):
        out.append(_Found(i=i, id=r.get("id") or "", title=(r.get("title") or "")[:80], author=r.get("creator") or "",
                        licence=("%s %s" % (r.get("license", ""), r.get("license_version") or "")).strip(),
                        page=r.get("foreign_landing_url") or "", thumb=r.get("thumbnail") or r.get("url"),
                        direct=r.get("url") or "",
                        size=(r.get("width"), r.get("height")), source=r.get("source") or "", query=query))
    return out


class _Found(dict):
    """A candidate photo. Prints as one short line; the full details are still in the dict."""

    def __repr__(self):
        return "#%d %s | %s | %s | %sx%s" % (self["i"], self["title"][:40], self["author"][:20],
                                             self["licence"], self["size"][0], self["size"][1])


def _photo(item):
    """The preview if the service can make one, else the original file."""
    try:
        return _image(item["thumb"])
    except Exception:
        if item.get("direct") and item["direct"] != item["thumb"]:
            return _image(item["direct"])
        raise


def _slug(text):
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")[:48] or "ref"


def fetch(item, folder=None):
    """Save one candidate's preview-size photo, with a .json note of where it came from."""
    folder = folder or FOLDER
    os.makedirs(folder, exist_ok=True)
    data = _photo(item)
    ext = ".png" if data[:4] == b"\x89PNG" else ".jpg"
    # The photo's own id is in the name: two photos with the same title must not share a file.
    base = os.path.join(folder, "%s-%s-%s" % (_slug(item["query"]), _slug(item["title"]),
                                              _slug(item.get("id") or str(item["i"]))[:8]))
    with open(base + ext, "wb") as f:
        f.write(data)
    with open(base + ".json", "w") as f:
        json.dump({k: item[k] for k in ("title", "author", "licence", "page", "source", "query")}, f, indent=1)
    return base + ext


def sheet(found, size=200, columns=4):
    """Contact sheet of candidates, numbered left to right, top to bottom. Returns the picture path."""
    import tempfile
    import numpy as np
    from . import loop
    if not found:
        raise ValueError("no candidates to show: the search found nothing, try fewer or broader words")
    tmp = tempfile.mkdtemp(prefix="bl_claude_ref_")
    keep = list(loop._refs)
    rows = []
    try:
        paths = []
        blank = np.full((size, size, 4), 0.08, np.float32)
        blank[..., 3] = 1.0
        panels = []
        for item in found:               # A photo that cannot be fetched keeps its slot, shown blank.
            try:
                data = _photo(item)
                p = os.path.join(tmp, "%d%s" % (item["i"], ".png" if data[:4] == b"\x89PNG" else ".jpg"))
                with open(p, "wb") as f:
                    f.write(data)
                loop.set_reference([p])
                panels += loop._ref_panels(size)
            except Exception:
                panels.append(blank)
    finally:
        loop._refs[:] = keep
    blank = np.full((size, size, 4), 0.08, np.float32)
    blank[..., 3] = 1.0
    while len(panels) % columns:
        panels.append(blank)
    gap = np.ones((size, 4, 4), np.float32)
    for r in range(0, len(panels), columns):
        row = [panels[r]]
        for p in panels[r + 1:r + columns]:
            row += [gap, p]
        rows.append(np.concatenate(row, axis=1))
    line = np.ones((4, rows[0].shape[1], 4), np.float32)
    grid = rows[-1]                      # Rows are bottom-up in image memory: last row first.
    for row in reversed(rows[:-1]):
        grid = np.concatenate([grid, line, row], axis=0)
    saved, loop._refs[:] = list(loop._refs), []
    try:
        return loop._save([grid])
    finally:
        loop._refs[:] = saved


def use(paths):
    """Show these saved photos at the left of every bl_claude.loop picture (None to stop)."""
    from . import loop
    return loop.set_reference(paths)


def library(folder=None):
    """Saved references: path, licence, author, source page."""
    folder = folder or FOLDER
    out = []
    if os.path.isdir(folder):
        for name in sorted(os.listdir(folder)):
            if name.endswith(".json"):
                with open(os.path.join(folder, name)) as f:
                    note = json.load(f)
                stem = os.path.join(folder, name[:-5])
                path = next((stem + e for e in (".jpg", ".png") if os.path.exists(stem + e)), None)
                out.append(dict(path=path, **note))
    return out
