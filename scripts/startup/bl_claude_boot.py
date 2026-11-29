# SPDX-License-Identifier: GPL-2.0-or-later
"""Loads bl_claude (Blender as used by Claude) at startup."""


def register():
    import bl_claude
    bl_claude.register()


def unregister():
    import bl_claude
    bl_claude.unregister()
