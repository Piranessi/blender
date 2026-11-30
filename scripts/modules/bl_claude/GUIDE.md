# Sculpting in Blender Claude: the working method

You sculpt the way a person does: one big action, a glance at a picture, keep or undo.
You never reason about vertices and you never judge from numbers. Pictures decide.

## Before anything else

`bl_claude.notes.recall()` holds what earlier sessions learned the hard way (settings that worked, traps). Read it, and `recall("rabbit")` or whatever you are making. When something takes you more than one try, `notes.remember(topic, what worked)` before you finish.

## Setup (once per session)

```python
import bl_claude
L, H, R, C = bl_claude.loop, bl_claude.hands, bl_claude.reference, bl_claude.color
```

- `cb.build({"parts": [...]}, "Name", voxel=0.0012)` makes the block-out (see BRIDGE.md). Every part becomes a named region you can zoom on and aim tools at.
- Everything is in metres, Z up, the animal faces -Y. A hand-sized animal is 0.08 to 0.15 long.
- Tools want the object in Object Mode between calls; brushes switch modes themselves.
- `L.parts(ob)` lists your part names. Those names, or a list of them, are what `focus=` and `region=` take.
- Never estimate coordinates by eye. `L.where(picture, x, y)` (x, y as fractions of the whole picture) gives the photo's own x, y for a spot on a reference photo, or the 3D point and part for a spot on the model.
- `L`, `H`, `R` are only suggestions; if you already use those names for something else, pick others.
- Brushes cannot make a mark finer than about 1.5 times the voxel size. At voxel 0.0012 the smallest useful radius is about 2 mm. Finer detail needs a finer voxel in the block-out.

## Made-up subjects (people, creatures): start from a sheet, not from capsules

For anything no photo exists of, do not block out by hand. Ask for a drawing and build from it:

```python
G, HU = bl_claude.genref, bl_claude.hull
sheet = G.sheet("elf", "wood elf ranger, slender, long pointed ears, green leather tunic")   # ~1 minute, run outside Blender if you can
v = HU.views(sheet["path"], kind="humanoid")           # one crop per view; LOOK at them once
HU.build("Elf", v["front"], v["side"], height=0.18)    # body with the sheet's exact outlines, ~10 s
HU.paint("Elf", v)                                     # front, side and back projected on, gaps healed
```

- kinds of sheet: `humanoid` (front, side, back), `creature` (side, front, top), `long` (side over top, for snake-like bodies). People build as `front+side` (the default); four-legged and long animals as `kind="side+top"` with `HU.build(name, v["side"], v["top"], kind="side+top", turn_second=1 if the top view is head-up)`.
- Keep figures about 0.1 to 0.3 m, like a tabletop miniature. Every tool default is tuned to that size.
- Whatever overlaps in the first picture cannot be separated: paired legs seen from the side, antlers, wings, a tail behind the legs. Blank those with `erase=[box]` / `erase_second=[box]` (fractions of that crop) and add them back: `HU.slab(ob, v["side"], keep_box, out=, tilt=, hinge=)` for flat things (wings, fins), mirrored `cb.add_part` capsules for legs, horns and tails. `HU.place(ob, picture, x, y)` turns a spot in the picture into model coordinates, so you trace the leg along the drawing.
- Look in the bank first: `bl_claude.bank.find("hand")` lists pictures that already produced a good model (`trusted_only=False` shows untried ones too). Every new sheet is banked automatically; after a build comes out right, `bank.trust(id, "what it was good for")`, and `bank.distrust(id, why)` when one misleads you. Anatomy pieces (`G.sheet("hand", "...", kind="piece", part="hand")`: one piece alone from five angles) are general: a trusted hand serves every character.
- Gemini's image quota is small (about nine sheets used it up on 2026-11-29, reset after ~4 hours). `genref` says so when it happens. Do not retry; work from the bank.
- The sheet is drawn to order, so fix problems in the request, not in the model. `genref` already asks for: a magenta backdrop (grey hid grey armour), gaps between views (touching figures got cut apart wrongly), the side view WITHOUT arms (so the trunk's side is really shown: then `HU.paint(ob, v, armless_side=True)`), and tails or wings only in the side view. When a model comes out wrong because of what the picture shows, add a line to `genref._COMMON` or `KINDS` and ask again; a new sheet costs a minute.
- Tails, wings, fins, crests: erase their box for `build`, then `HU.slab(ob, v["side"], same_box, thickness=...)` cuts the real shape from the picture (thick enough and it comes out round, like a tail; `mirror=False, out=0` for things on the middle line).
- Call `HU.paint` last: adding a part remakes the mesh. Hand-added capsule parts get `C.fill` + `C.speckle`.
- `pale=True` for see-through wings on a person (they are ignored for the body and for paint; add them as parts).
- Known limits: the trunk's sides are guessed colour (no picture shows them without the arm in front); faces are a profile ridge with painted features, with no eye sockets; hands are mittens.
After that, stages 3 and 4 below apply as usual (forms by brush, `C.check`, `C.texture`).

## The four stages. Do not skip ahead.

**1. Reference.** `found = R.find("barn owl")`, look at `R.sheet(found)`, `R.fetch()` two or three (side, front, a detail), then `R.use([paths])`. From now on every picture shows them on the left. Before building, write down five things the photo shows that you would have got wrong from memory.

**2. Block-out.** Proportions and pose only, from the photo. Compare with `L.glance(ob, views=(...))` from the photo's angle. Fix proportions by editing the recipe (`cb.edit_part`, `cb.rebuild`), not with brushes. Then `bl_claude.match.outline(ob, photo, box, view, pins=...)`: it lays the photo's outline over the model's. Red is the model sticking out, blue is the photo's animal reaching further. Fix the recipe until it is mostly grey. Stop when the silhouette alone says which animal it is.
Small separate shapes are recipe parts, not brushwork: toes (three or four small capsules per paw), claws, nose, eyeballs, eyelids. Brushes cannot make a toe; a capsule can. A part thinner than about two voxels will not appear. You can still add or move a part later: do it inside `L.attempt(ob, lambda o: cb.add_part(o, {...}))` and the sculpting and the paint carry over (then `C.texture(ob, redo=True)`, because the UVs do not).
Where two parts leave a hard ring or step at their join (tail segments, neck), raise their `blend` now. Smoothing it later wipes the fur.

**3. Forms.** The shapes that make it this animal and not a toy: muzzle planes, eye sockets and lids, ear cups, haunch and shoulder masses, paws with toes, where the tail joins. One feature per `L.attempt(...)`, zoomed with `focus="<part name>"` (before and after are both shown zoomed there). Anything you are unsure of goes on an `L.sheet({...})` of two or three variants.

**4. Colour, then surface.** Shape plus colour is what reads as real; carved texture adds much less, and heavy carving wrecks the UVs. So colour first, with `C = bl_claude.color`:
- Start with the photo itself: `C.project(ob, photo, box, view="right", pins={"eye": (x, y), "snout": (x, y), "tail": (x, y)})`. `box` is the animal's outline box in the photo (0..1 from the left and from the top); pins say where named parts are in the photo so features land on features. Look at `C.cutout(photo, box, pins)` first: it shows what counts as animal and what is thrown away as background.
- One photo covers one side. Use a second photo for the face (`view="front"`, `region=[head parts]`, `both_sides=False`, pin the midpoint between the eyes) and another for the back if you have one. The photos need not be the same individual, or even the same animal.
- Then tune and patch: `C.adjust(ob, saturation=1.5, brightness=1.1)` (photos are duller than they look), `C.fill` for parts no photo shows (feet in grass, inner ears), `C.dab` for eyes and nose, `C.gradient(..., by="facing")` for a pale belly, `C.speckle` to break up any flat area.
- `C.check(ob)` shows in magenta everything no photo reached and lists flat parts: that is your to-do list, and tells you which extra photo to look for.
- `C.palette(photo, box=...)` and `C.sample(photo, x, y)` read single colours off a photo.
- Colour goes through `L.attempt` and `L.sheet` like any other action, and `L.undo()` removes it.
- `C.texture(ob)` at the end gives UVs, a texture image and a material.
Then relief, lightly: `H.flow(...)` lays strokes that follow a direction. Pass a list of parts as `region=` for one continuous coat (one part at a time leaves seams), and `coverage=3` to let the tool pick the stroke count. Keep it shallow: it should catch the light, not look carved. A sculpt left in plain grey is not finished.

## Judging

- Keep only what you can see improved the picture. "Hardly visible" means undo and go bigger, or zoom in and look again. Keeping everything is not judging.
- Undoing is normal and free. A session with no undos means you were not really looking.
- When a brush surprises you, do not reason about why. Put two or three alternatives on a sheet and pick by eye.
- Small things need a zoom: `focus="<part name>"`, `focus=["skull", "snout"]`, or `focus=(x, y, z), radius=0.02`.
- Do all smoothing and seam fixing before stage 4. `Smooth` erases fur.

## Done means

Run `L.review(ob)`. It shows every side and a close-up of every part, each labelled with its name. You are done when, in that sheet:

1. the silhouette reads as the animal from front, side and back;
2. no part is still a plain block-out primitive (tube legs, ball paws, cone ears);
3. it is coloured from the photo everywhere, with a broken-up coat, not flat plastic;
4. left and right match where they should;
5. nothing looks worse zoomed in than it did zoomed out.

Say honestly which of the five fail.

## What works (learned the hard way)

| Want | Use |
|---|---|
| Raised patch or wart | `Clay`, two-point stroke on the spot |
| Clean line (mouth, crease) | `Crease Sharp`, small radius, strength 0.5 |
| Thin raised fold or rim | `Draw`, radius 1.5 to 3 mm, along `H.path(...)` |
| Broad mass (haunch, cheek) | `Draw` large radius, or `Inflate/Deflate` |
| Move a whole feature | `H.grab(ob, at, delta, radius)` |
| Hollow (eye socket, ear cup, nostril) | `Draw` with `invert=True` |
| Fur, feathers, wrinkles | `H.flow(...)` |

- Lines: always pass rough control points through `H.path(ob, pts)` first. Raw points give wobbly strokes.
- Mirror: pass `symmetry="X"`. The default is one side only.
- Avoid for form: `Layer` (spikes), `Clay Strips` at large radius (slabs), `Blob` at small radius (pimples).
- Brush names are exact; list them with `H.brushes()`.

## If a tool gets in your way

That is the tool's fault, not yours. Work around it, and report exactly what happened: what you called, what you expected, what you got. Those reports are how the tools get fixed.
