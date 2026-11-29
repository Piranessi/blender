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
