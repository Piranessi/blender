# Testing the tools on a client

A tool is not done until a model that did not write it has used it. The toolmaker (you) plays the
user; a fresh agent plays you. Its trouble is a bug in the tool or the guide, never its fault.

## Run one

1. Give it its own Blender window so nothing collides. A startup script sets the port:
   `import claude_bridge.server as s; s.PORT = 9879; s.start()`, then
   `~/claudes-room/build_claude/bin/Blender.app/Contents/MacOS/Blender --python that_script.py`.
   It talks to it with `python3 ~/claudes-room/blender-claude-bridge/cb.py --port 9879 '<code>'`.
2. Brief it the way a user briefs you: two or three sentences of what you want, not how.
   Tell it to read `bl_claude.guide()` and `bl_claude.notes.recall()` first, and nothing else about method.
3. Cap the looks (about 15) so it has to judge, and name the files to save its pictures to.
4. Ask for three things back, in this order:
   - the guide's "done" checks, each pass or fail, honestly;
   - a table of steps: tried, saw, decision;
   - **friction: the exact call, what it expected, what it got**, plus anything in the guide that was wrong or missing.
5. Different models catch different things. A weaker model shows where the guide is unclear;
   a stronger one finds the deeper tool faults.

## Afterwards

- Look at its pictures yourself before reading its opinion of them.
- Fix what tripped it, then send the same agent back (it keeps its memory) to see if the fix held.
- Anything it had to discover by trial goes into `bl_claude.notes.remember(...)` or the guide.
