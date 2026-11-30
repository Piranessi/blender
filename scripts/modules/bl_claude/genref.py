# SPDX-License-Identifier: GPL-2.0-or-later
"""
bl_claude.genref: reference sheets made to order, for things no photo exists of.

Asks the Gemini agent CLI (Antigravity's `agy`) for a modeller's turnaround sheet: the same
subject from front, side and back, straight on, flat light, plain grey background. That is
exactly what match.outline() and color.project() want: one box per view, nothing to cut away.

    sheet("elf", "wood elf ranger, slender, long pointed ears, green leather tunic")
    sheet("dragon", "european dragon, ...", kind="creature")
    -> {"path": ".../references/generated/elf-turnaround.jpg", "views": {"front": box, "side": box, "back": box}}

Takes about a minute and blocks while it waits, so it also runs outside Blender:
    python3 genref.py elf "wood elf ranger, ..." [humanoid|creature|long]
No bpy imports here on purpose.
"""

import glob
import os
import shutil
import subprocess
import sys
import time

AGY = os.path.expanduser("~/.gemini/bin/agy")
BRAIN = os.path.expanduser("~/.gemini/antigravity-cli/brain")
OUT = os.path.expanduser("~/claudes-room/references/generated")

# Every line here is a lesson from a model that came out wrong. The sheet is drawn to order, so ask
# for what the builder needs instead of repairing it afterwards.
_COMMON = ("Orthographic, no perspective, every view at exactly the same scale and standing on the same "
           "baseline. Leave a wide empty gap between the views: no view may touch or overlap another, and "
           "nothing may be cropped by the image edge (the whole tail, every wing tip and horn must be inside). "
           "Realistic proportions, realistic painted style with clear material colours. Flat even lighting, "
           "no cast shadows, no ground shadow, no ground line. The background is one flat pure magenta "
           "(#FF00FF) with no gradient, and magenta appears nowhere on the subject. A thin dark outline "
           "around the whole figure. No text, no labels, no props, no weapons, no scenery. Wide 16:9 image.")

KINDS = {
    # name: (views left to right, layout sentence)
    "humanoid": (("front", "side", "back"),
                 "Three full-body views side by side: FRONT view, exact SIDE profile facing left, BACK view. "
                 "Relaxed A-pose: arms straight, held about 35 degrees away from the body, palms toward the "
                 "thighs, fingers slightly apart; legs slightly apart; neutral face, mouth closed. "
                 "IMPORTANT, in the SIDE view only: leave both arms out entirely (do not draw them), so the "
                 "whole side of the chest, waist and hip, with its clothing, is fully visible. A tail, wings "
                 "or anything else growing from the back is drawn ONLY in the SIDE view, held clear of the "
                 "body, and left out of the FRONT and BACK views (there it would be painted onto the legs)."),
    "creature": (("side", "front", "top"),
                 "Three full-body views side by side: exact SIDE profile facing left, FRONT view, TOP view "
                 "looking straight down with the head toward the top of the image. Neutral standing pose on "
                 "all four legs, neck and tail held out fairly straight, mouth closed, wings (if any) half "
                 "open and held up and back in the side view, spread flat in the top view."),
    # One anatomy piece alone (a hand, a head, a foot, an ear, a wing), big, from five directions.
    "piece": (("front", "side", "back", "top", "threequarter"),
              "Five views of this ONE isolated piece in a single row, each large: FRONT, exact SIDE facing "
              "left, BACK, TOP looking straight down, and a THREE-QUARTER view. Only the piece: cut off "
              "cleanly and flat where it would join the rest of the body, nothing else attached. Neutral, "
              "relaxed, fully open pose so no part of it hides another (fingers spread, mouth closed)."),
    "long": (("side", "top", "front"),
             "Three views: on the left two thirds, an exact SIDE profile facing left stacked above a TOP view "
             "looking straight down, both with the whole body stretched out in one gentle shallow wave from "
             "head to tail tip, not coiled, nothing overlapping; on the right third a FRONT view of the head "
             "and chest. Mouth closed, legs straight down under the body."),
}


def _split(path, n):
    """Boxes (x0, y0, x1, y1 as fractions) of the n figures on the sheet, left to right, by background gaps."""
    try:
        import numpy as np
        from PIL import Image
        px = np.asarray(Image.open(path).convert("RGB"), np.float32) / 255.0
    except Exception:
        return [(i / n, 0.0, (i + 1) / n, 1.0) for i in range(n)]
    bg = np.median(px[:8].reshape(-1, 3), 0)
    fg = np.abs(px - bg).max(2) > 0.08
    cols = fg.mean(0) > 0.01
    runs, start = [], None
    for i, c in enumerate(list(cols) + [False]):
        if c and start is None:
            start = i
        elif not c and start is not None:
            runs.append([start, i])
            start = None
    gap = px.shape[1] * 0.02                      # Join runs split by a hair-thin gap (between arm and body).
    merged = []
    for r in runs:
        if merged and r[0] - merged[-1][1] < gap:
            merged[-1][1] = r[1]
        else:
            merged.append(r)
    merged = sorted(sorted(merged, key=lambda r: r[0] - r[1])[:n])
    if len(merged) != n:
        return [(i / n, 0.0, (i + 1) / n, 1.0) for i in range(n)]
    h, w = fg.shape
    out = []
    for a, b in merged:
        rows = np.where(fg[:, a:b].any(1))[0]
        out.append((round(a / w, 3), round(rows.min() / h, 3), round(b / w, 3), round((rows.max() + 1) / h, 3)))
    return out


def _why(began):
    """Say why nothing came back, from the agent's own log (most often: the image quota is used up)."""
    import re
    for log in glob.glob(os.path.join(BRAIN, "*", ".system_generated", "logs", "transcript.jsonl")):
        if os.path.getmtime(log) < began - 2:
            continue
        try:
            text = open(log, errors="ignore").read()
        except OSError:
            continue
        hit = re.search(r"quota will reset after ([0-9hms]+)", text)
        if hit or "RESOURCE_EXHAUSTED" in text:
            return "Gemini's image quota is used up%s. Do not retry until then; build from the bank meanwhile." % (
                ", resets in " + hit.group(1) if hit else "")
    return "run again, or check that `agy` is signed in"


def sheet(name, description, kind="humanoid", timeout=300, part=None):
    """Ask for a turnaround sheet. Returns its path and the box of each view (for match and color)."""
    views, layout = KINDS[kind]
    slug = "".join(c if c.isalnum() else "_" for c in name.lower())
    stem = "%s_turnaround_%d" % (slug, os.getpid())
    prompt = ("Generate exactly one image, named %s. Do not ask questions; reply with only the saved path. "
              "The image is a turnaround sheet for a 3D modeller of: %s. %s %s" % (stem, description, layout, _COMMON))
    os.makedirs(OUT, exist_ok=True)
    work = os.path.join(OUT, ".work_" + slug)
    os.makedirs(work, exist_ok=True)
    began = time.time()
    with open(os.devnull) as null:
        subprocess.run([AGY, "--mode", "accept-edits", "--print-timeout", "%ds" % timeout, "-p", prompt],
                       cwd=work, stdin=null, capture_output=True, text=True, timeout=timeout + 60)
    found = [p for p in glob.glob(os.path.join(BRAIN, "*", slug + "*turnaround*.*"))
             if os.path.getmtime(p) >= began - 2 and p.lower().endswith((".jpg", ".jpeg", ".png", ".webp"))]
    shutil.rmtree(work, ignore_errors=True)
    if not found:
        raise RuntimeError("no image came back for %r: %s" % (name, _why(began)))
    src = max(found, key=os.path.getmtime)        # A later one is the generator's own cleaned-up retry.
    path = os.path.join(OUT, "%s-turnaround%s" % (slug, os.path.splitext(src)[1]))
    shutil.copyfile(src, path)
    out = dict(path=path, kind=kind, views=list(views), conversation=os.path.basename(os.path.dirname(src)))
    try:                                            # Every sheet goes into the bank, untrusted until it proves itself.
        try:
            from . import bank
        except ImportError:
            import bank
        out["bank"] = bank.add(path, subject=name, part=part or "whole", kind="piece" if kind == "piece" else "sheet",
                               views=views, prompt=description)["id"]
    except Exception as ex:
        out["bank"] = "not banked: %s" % ex
    return out


def depth(sheet, timeout=300):
    """Ask for the depth picture of a sheet just made: same layout, white = nearest the viewer,
    black = farthest. `sheet` is what sheet() returned. Experimental: check it lines up before use."""
    slug = os.path.basename(sheet["path"]).split("-turnaround")[0]
    stem = "%s_depth_%d" % (slug, os.getpid())
    prompt = ("Generate exactly one more image, named %s. Take the turnaround sheet you just made and redraw "
              "it as a DEPTH MAP: exactly the same views, same positions, same outlines, pixel for pixel. "
              "Smooth greyscale only: for each view white is the surface nearest that view's camera and "
              "dark grey the farthest, changing smoothly with distance, no lighting, no texture, no "
              "outlines, no colour. Keep the same flat magenta background. Reply with only the saved path." % stem)
    began = time.time()
    with open(os.devnull) as null:
        subprocess.run([AGY, "--mode", "accept-edits", "--conversation", sheet["conversation"], "--print-timeout",
                        "%ds" % timeout, "-p", prompt], cwd=OUT, stdin=null, capture_output=True, text=True,
                       timeout=timeout + 60)
    found = [p for p in glob.glob(os.path.join(BRAIN, "*", slug + "*depth*.*"))
             if os.path.getmtime(p) >= began - 2 and p.lower().endswith((".jpg", ".jpeg", ".png", ".webp"))]
    if not found:
        raise RuntimeError("no depth image came back")
    src = max(found, key=os.path.getmtime)
    path = os.path.join(OUT, "%s-depth%s" % (slug, os.path.splitext(src)[1]))
    shutil.copyfile(src, path)
    return path


if __name__ == "__main__":
    import json
    made = sheet(sys.argv[1], sys.argv[2], *(sys.argv[3:4]), part=(sys.argv[4] if len(sys.argv) > 4 else None))
    if len(sys.argv) > 5 and sys.argv[5] == "depth":
        made["depth"] = depth(made)
    print(json.dumps(made))
