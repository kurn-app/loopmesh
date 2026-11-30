# Custom attributes

## Goal

Carry arbitrary per-element data through every topology edit with BMesh's semantics and at
BMesh's cost or better: values a caller attaches to vertices, edges, loops and faces survive
splits, merges, duplication and resampling exactly as they would in BMesh. That includes sparse
data such as skinning weights, where each vertex holds values for a few of many possible keys
and storage must scale with the values present, not with vertices × keys.

## Scope

In scope:

- Typed, named, runtime-registered layers on all four element domains.
- Each layer type's default, copy and interpolation behaviour, and the creation sites that apply
  them (`bmesh-guides/BMESH.md` §9, §10, §13).
- Sparse, optional-valued attribute families. Their `f32` form is how loopmesh provides BMesh's
  deform-weight (vertex group) layer (`bmesh-guides/BMESH.md` §10.4).

Out of scope:

- **Group-level editing.** Assigning weights by group name, normalising, cleaning out small
  weights, limiting groups per vertex, pairing left and right groups for a mirror, and weight
  painting. BMesh leaves all of these to the object and editor level (§10.4.4 to §10.4.6).
- **Weight-driven operator options.** Bevel and wireframe can read a group's weight only when a
  modifier passes a group index; the kernel operators never do (§10.4.5). Their operator status
  maps triage these options out.
- **Rows that repeat a member.** BMesh's row format forbids a group appearing twice in a row, and
  no kernel path creates such a row; only data built outside the kernel can hold one, and a copy
  would then keep it (§10.4.1, §10.4.2). loopmesh rows hold each member at most once, so such a
  row cannot be represented. This is a deliberate exclusion: matching it would mean giving up
  keyed rows for a state the format itself rules out.
- The multires displacement layer and shape-key coordinate layers (`bmesh-guides/BMESH.md` §10.2,
  §10.3).
- **The deform preset off the vertex domain.** BMesh's deform layer could be added to an edge,
  loop or face layer set, but nothing creates or reads it there (§10.4.1). loopmesh refuses the
  preset on those domains (*The deform preset*).

## Requirements

1. **Dense layers.** Each domain holds named layers of the fixed-size value types (`Bool`, `U8`,
   `I32`, `U32`, `F32`, `F64`, `Vec2`, `Vec3`, `Vec4`, `Vec4U8`) and `String`, which can be added
   at runtime, with one value per element.
2. **Mint defaults.** A newly created element, whether its slot is fresh or reused, reads every
   layer's default until something writes it (§13).
3. **Dense interpolation policies.** Each layer type has the policy §10.1.4 gives it (weighted
   sum, sum then round half away from zero, disjunction, or none), and a layer may override it.
4. **Creation sites.** Every element-creation site copies or blends every layer of each domain it
   creates elements in, as §10 prescribes for that site.
5. **In-place resample.** A blend whose destination is also one of its sources reads all sources
   before writing.
6. **Cross-mesh copy.** Copying elements into another mesh pairs layers by name and type. A layer
   only the destination has gets its default, and a layer only the source has is dropped.
7. **Vertex-pair blend at the ends.** The two-vertex blend used by edge split and the bridge-loops
   merge copies the first vertex at factor `t <= 0` and the second at `t >= 1`, and blends only
   strictly between them (§10.4.2).
8. **Sparse families.** A domain can hold sparse families. Each has a name, a value type and an
   interpolation policy, and holds members, each of which is an attribute in its own right. An
   element stores entries only for the members it holds.
9. **Optional values.** Reading a member gives `Option<T>`. `Some(0.0)` and `None` are distinct
   values: writing `0.0` makes or keeps the element a member, and only an explicit removal makes
   it a non-member.
10. **Member identity.** A member is identified by a `u32` index within its family. Names map to
    indices but are metadata: a row may hold an index the family has no name for, and every copy,
    within a mesh or into another, carries indices unchanged.
11. **Hot-path cost.** Minting, copying, blending and snapshotting cost O(sparse families +
    entries touched) per element, never O(members).
12. **The summing policy.** An `f32` sparse family can use the summing policy, optionally with an
    upper clamp. It reproduces §10.4.3 exactly: an entry whose product with its source's blend
    weight is exactly zero is skipped; the remaining products are summed per member, in source
    order, in `f32`; the clamp applies to each final sum and there is no lower clamp; and a blend
    with no surviving product leaves the destination with no entries.
13. **No copy shortcuts.** A sparse family is always blended where the creation site blends,
    including a weight vector with a single `1` (§10.1.3's on-corner case). Copies happen only
    where the site itself copies, which includes requirement 7.
14. **The deform preset.** A vertex-domain `f32` family preset that behaves as BMesh's
    deform-weight layer: it uses the summing policy with an upper clamp of `1.0`, a domain holds
    at most one, and registering it again returns the existing family (§10.4).
15. **Cost.** Blending or copying a vertex with up to four entries makes no heap allocation; BMesh
    makes one per non-empty row (§10.4.1). Per-vertex memory stays within a small constant factor
    of BMesh's: a 16-byte slot, plus, when the row is not empty, 8 bytes per entry and a separate
    allocation. `bench-allocs` and a memory benchmark report both.

## Current Design

The dense layers and their policies (requirements 1 to 6) are built and described as they are. Sparse
families, the deform preset and the vertex-pair blend are built as described, with the inline row
store. The status map records which requirements are met.

### Dense layers

`ElementAttributes` holds one domain's layers. A descriptor slab records each layer's key (its
name), value type, role and interpolation policy, plus where its values live. The values are
stored as one typed bucket per layer: a `Vec` of that type, indexed by element slot. A layer
costs exactly one value per slot whether or not anything has written it.

`AttrRole` (`Generic`, `Color`, `Uv`) tags what a layer means, so that operators such as the
colour and UV reversals can find their layers without guessing from the value type. A role is
checked against the value type when the layer is registered.

`mint_slot` grows every bucket to the slab's key watermark and writes each layer's default into
the new element's slot. It runs at every creation site, so a recycled slot never keeps the values
of the element that last used it.

### Interpolation policies

`InterpPolicy` is a property of the layer type (§10.1.4): `Linear` for the float family,
`RoundedLinear` for the 32-bit integers, `Disjunction` for `Bool`, and `NoInterp` for everything
else. `ElementAttributeDesc::with_interp` overrides it per layer, and `ElementAttributeDesc::color`
opts a `Vec4U8` colour into `Linear`.

`interpolate_into(dst, sources)` blends every layer of the domain into `dst` from weighted source
slots. A layer with `NoInterp` is skipped, so the destination keeps what it held. A source set
whose weights total zero leaves the summing policies' destinations untouched and makes
`Disjunction` write `false`; it empties a sparse family's row, as an empty `sources` slice does
(requirement 12). `snapshot_slots` and `interpolate_from_snapshot` cover the in-place
resample of requirement 5. `copy_into` copies every layer, and `build_remap_from` /
`apply_remap_from` handle cross-mesh copy.

The mean-value resample (§10.1) turns a query point into a weight vector, including its on-corner
and on-edge cases, and then blends with it, so a sparse family is blended even on a corner. That
satisfies requirement 13.

Edge split's new vertex and the bridge-loops merge both go through one vertex-pair helper,
`LoopMesh::interpolate_vertex_pair` (requirement 7). It copies the near vertex's whole vertex
block at `t <= 0` and the far vertex's at `t >= 1`, and blends only strictly between; a copy onto
the vertex itself does nothing. Edge split's new corners still blend at every factor. The copy
and the blend differ for a dense layer only when a value is non-finite, when a value is `-0.0`
(a `Linear` blend at weights `(1, 0)` gives `+0.0`, the copy keeps `-0.0`), or when the layer is
one a blend leaves untouched (`NoInterp`), which the copy writes. For a sparse family the copy keeps
zero entries that a blend drops.

### Sparse families

#### Model

A sparse family is a set of members that share one value type and one interpolation policy, and
whose values are stored per element, as a row of `(member index, value)` entries. Each member is
addressable as an attribute in its own right: a skinning rig's joints are the members of one
family, and code reading `arm_L` reads one member. Rows are what make the hot paths cheap.
Blending a new vertex merges its sources' rows in one pass, copying an element copies one row,
and exporting the top four joints per vertex reads one row. Storing each member as its own
column instead would make every blend and every element deletion touch every member.

The policy belongs to the family, not the member: members with different policies would split
one merge into several. A different policy means a different family.

A domain's sparse families sit beside its dense buckets in `ElementAttributes`. Minting, copying,
blending, snapshotting and cross-mesh copy visit each family once, alongside the dense layers, so
operators never need to know a layer is sparse (requirement 11).

A family is registered on one domain from a descriptor that gives its name, value type and policy.
Family names are unique among one domain's families: registering a second family under a name a
family already holds is an error. The families' names are a namespace separate from the dense
layers', so a family and a dense layer may share a name; cross-mesh copy pairs the two kinds
separately, and only a duplicate within one kind would make its pairing ambiguous. Dense
registration does not deduplicate names. The deform preset overrides the rule for itself:
registering it again returns the existing family (requirement 14). An ordinary family holding the
preset's name still blocks the preset, as the preset blocks it.

#### Optional values

A member's value at an element is `Option<T>`. `None` means the element is not a member and costs
nothing; `Some(v)` is one row entry. Only the entries are stored, never an `Option<T>`, which
would double an `f32`. This is exactly the distinction BMesh draws (§10.4.4): a copy keeps a
`Some(0.0)`, the summing policy drops a zero product, and a sum can come out as `Some(0.0)` or
negative.

For code that wants plain weights, reads offer an explicit fallback such as `get_or(member, slot,
0.0)`, which is BMesh's weight lookup (§10.4.6).

#### Member identity

A member is its family plus a `u32` index, and rows store the index. The family keeps a name table
mapping names to indices, but a name is metadata: rows may hold indices with no name, and nothing
renumbers or checks an index. This is what keeps requirement 10 true. BMesh copies group indices
verbatim between meshes and leaves reconciling the two group lists to its caller (§10.4.2), so a
copy that remapped members by name would diverge from it.

#### Storage

The first implementation stores a row as a `SmallVec<[(u32, T); 4]>` per element slot, kept sorted
by member index, with `smallvec`'s `union` layout (without it the row is 48 bytes). Up to four
entries live inline, so a typical skinned vertex costs one 40-byte row and no allocation, against
BMesh's 16-byte slot plus 32 bytes of entries plus a separate allocation. The trade-off is that an
empty row also costs 40 bytes, against BMesh's 16. A sorted row also gives binary-search lookup and
a deterministic stored order. `benches/storage_workloads.rs` reports the bytes per vertex for a
stated influence distribution beside BMesh's figure. Stored order is not part of BMesh's contract
(§10.4.3), so the A/B comparison treats a row as a set.

If `bench-allocs` or a memory benchmark shows the inline rows are too costly, the row store becomes
a pool of fixed-capacity chunks in size classes (2, 4, 8, 16, 32) with a free list per class, and
each slot keeps an 8-byte `(chunk, class, length)` handle. A row that outgrows its chunk moves to
the next class, and a freed slot returns its chunk. That gets close to 8 bytes per element plus 8
per entry, with no allocation per element once the pool is warm. The family's interface does not
change between the two.

#### Interpolation

Blending one family into a destination row:

1. Walk the sources in order and each source's row in stored order. For each entry, form its value
   times the source's blend weight in `f32`, skip it when the product is exactly zero (true for
   `-0.0` and for an underflow), and add it to the running sum for its member index in a
   stack-allocated scratch buffer, kept sorted by member index and inline up to 16 sums.
2. Apply the family's upper clamp, if it has one, to each sum.
3. Write the sums into the destination row in member order. With no sums, the row becomes empty.

A row holds each member once, so each member's products are added in source order whatever order
the row stores them in, which keeps the sums bit-identical to §10.4.3. Every source row is read
before the destination is written, which covers a destination that is also a source. The snapshot
path copies the rows it needs into scratch first, as it does for dense layers.

#### Copy, mint and cross-mesh copy

- **Mint.** A new element has an empty row in every family.
- **Copy.** Duplicates the row exactly.
- **Cross-mesh copy.** Pairs families by name and value type, copying rows with indices unchanged.
  The deform preset pairs only with a deform preset, never with an ordinary family of its name.
  A family only the destination has gives the new element an empty row; one only the source has is
  dropped. The copy never registers a family in the destination.

#### Interface sketch

Names are provisional:

```rust
let deform = mesh.register_vertex_sparse_family(SparseFamilyDesc::deform())?;
let arm_l = mesh.vertex_attribs_mut().sparse_member(deform, "arm_L"); // name -> index
let weight: Option<f32> = mesh.vertex_attribs().get_sparse(arm_l, slot);
mesh.vertex_attribs_mut().set_sparse(arm_l, slot, 0.5);
mesh.vertex_attribs_mut().remove_sparse(arm_l, slot); // stop being a member
let row: &[(u32, f32)] = mesh.vertex_attribs().sparse_row(deform, slot);
```

### The deform preset

`SparseFamilyDesc::deform()` is a vertex-domain `f32` family that uses the summing policy with an
upper clamp of `1.0`, registered under the fixed name `deform_weight`
(`SparseFamilyDesc::DEFORM_NAME`). Cross-mesh copy pairs families by name, so that name is what
pairs two meshes' deform weights. A domain holds at most one deform family, and registering it
again returns the one already there (§10.4.1). An ordinary family is never the preset, even with
the same name and policy: registering an ordinary family under `deform_weight` while the preset is
present is an error, and so is registering the preset while an ordinary family holds the name.

The preset registers on the vertex domain only; on the edge, loop and face domains registering it
is an error. This is deliberate. BMesh's layer type could sit in another domain's layer set, but
nothing creates or reads it there (§10.4.1), so loopmesh refuses it rather than support a layer
with no BMesh behaviour to match. Beyond the preset, BMesh's behaviour comes from requirements 7,
10, 12 and 13, which apply to every family, so nothing else about the layer needs special-casing.
The A/B scaffolds in `bmesh-compat-tests` (`tests/op_cd_interp_deform.rs`) pin BMesh's side of
each case: edge split, subdivide, inset's interpolation, poke on concave faces, and collapse. Each
becomes a real A/B test when the loopmesh call replaces its stub.

Membership depends on blend weights being exactly zero (§10.4.4), so a deform family is only as
exact as the weight vectors that feed it. The mean-value resample must give exactly zero where
BMesh does, not merely something within tolerance of zero.

### Deferred

These are decided against for now, not forgotten:

- **Other sparse value types.** Each one needs its own policy written down. A rounding rule for
  integers or a disjunction for booleans has no BMesh oracle and has to be designed. Until then,
  sparse families are `f32` only.
- **Dense optional layers.** A dense `Option<T>` layer would store values plus a presence bitset,
  making dense versus sparse purely a storage choice behind one interface. No requirement needs it
  yet.
- **Removing a member.** BMesh has no kernel operation for this. Its object-level library deletes a
  group's entries everywhere and renumbers higher indices (§10.4.6). loopmesh offers no member
  removal until a use case decides between that and leaving the index unused.
- **The chunk-pool row store,** pending the benchmark described under Storage.
