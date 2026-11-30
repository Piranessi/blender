# SPDX-License-Identifier: GPL-2.0-or-later
"""
bl_claude: Blender as used by Claude.

One submodule per capability. Each is imported on first use, so a broken or
missing one never stops Blender starting.

    import bl_claude
    bl_claude.hands.stroke(...)
"""

import importlib

FEATURES = (
    "hands",      # Real brushes and tools from 3D points.
    "senses",     # Offscreen depth / normal / silhouette views as arrays.
    "pointing",   # The user clicks or scribbles on a model; Claude gets the 3D spot.
    "proposals",  # Ghost preview of a proposed edit, accepted or rejected by the user.
    "branches",   # Try variants of a mesh in memory, keep the best.
    "hearing",    # Feed of what the user does, per stroke and per operator.
    "describe",   # Compact text descriptions of state and of Blender's own API.
    "loop",       # Act, glance at a small picture, keep or undo.
    "color",      # Colour from the photo onto the model, and a UV texture of it.
    "match",      # Compare the model's outline with the photo's, and pull it into line.
    "notes",      # What worked, kept between sessions.
    "reference",  # Find openly licensed reference photos and show them beside the sculpt.
    "body",       # A body grown from six rules on a bare frame: scaffold, core, muscle, fat, gravity, skin.
    "bank",       # Reference pictures worth keeping: whole subjects and anatomy pieces, trusted or not.
    "genref",     # Turnaround sheets made to order (Gemini), for things no photo exists of.
    "hull",       # A whole body straight from a turnaround sheet: outline, depth, colour.
)

_registered = []


def guide():
    """The working method for sculpting with these tools. Read this first, then notes.recall().

    CLIENTS.md beside it says how to test a tool on another model."""
    import os
    with open(os.path.join(os.path.dirname(__file__), "GUIDE.md")) as f:
        return f.read()


def __getattr__(name):
    if name in FEATURES:
        module = importlib.import_module("." + name, __name__)
        globals()[name] = module
        return module
    raise AttributeError(name)


def register():
    """Register every feature that has UI or handlers. Called at startup."""
    import traceback
    for name in FEATURES:
        try:
            module = importlib.import_module("." + name, __name__)
        except ModuleNotFoundError:
            continue
        except Exception:
            traceback.print_exc()
            continue
        if hasattr(module, "register"):
            try:
                module.register()
                _registered.append(module)
            except Exception:
                traceback.print_exc()


def unregister():
    import traceback
    while _registered:
        module = _registered.pop()
        if hasattr(module, "unregister"):
            try:
                module.unregister()
            except Exception:
                traceback.print_exc()
