# Design documents

Each area of loopmesh that needs more than its rustdoc gets a pair of files here.

- **`<AREA>.md`, the spec.** What the area is for and how it works, written as a living
  description of the system rather than a changelog. Its sections are `## Goal`, `## Scope`
  (what is in, and explicitly what is out), `## Requirements` (numbered, so other documents can
  cite them) and `## Current Design`. When a change lands, the spec is edited in place to
  describe the result, and git history keeps the record of how it got there. A spec may describe
  design that is settled but not yet built. When it does, it says so, and its status file shows
  which requirements the code meets.
- **`<AREA>_STATUS.md`, the status map.** Two things the spec deliberately leaves out:
  - `## Requirements status` lists each requirement in a `Requirement | Status | Notes` table.
    Status is `met`, `partial` or `not met`. Notes give the evidence or name the units of work
    serving the requirement.
  - `# Work in Progress` lists the open units for the area. It is generated from backlog queries,
    so it is never edited by hand.

Units of work belong to the bmesh-parity campaign's backlog. A unit is cited as
`` `parity#<id>` `` and never by path, and a unit's state lives only in its backlog file, so
neither file here repeats it.

Where an area implements BMesh behaviour, its spec cites the `bmesh-guides` section it follows
(for example `bmesh-guides/BMESH.md` §10.4). It never cites Blender's sources.

| Area | Spec | Status |
|---|---|---|
| Custom attributes | [ATTRIBUTES.md](ATTRIBUTES.md) | [ATTRIBUTES_STATUS.md](ATTRIBUTES_STATUS.md) |
