use super::*;

/// One element's entries in a sparse family: `(member index, value)` pairs,
/// sorted by member index, each member at most once. Four entries fit inline.
pub(crate) type SparseRow = SmallVec<[(u32, f32); 4]>;

/// How a sparse family is blended when a creation site resamples its rows.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum SparsePolicy {
    /// Unnormalised weighted sum per member, dropping exactly-zero products,
    /// with an optional cap on each final sum and no lower bound.
    Summing { upper_clamp: Option<f32> },
}

/// Describes a sparse family at registration: its name, its value type and
/// its interpolation policy. `f32` is the only supported value type.
#[derive(Clone, Debug, PartialEq)]
pub struct SparseFamilyDesc {
    pub key: AttributeKey,
    pub ty: AttrType,
    pub policy: SparsePolicy,
    deform_preset: bool,
}

impl SparseFamilyDesc {
    /// The name the deform preset registers under. Cross-mesh copy pairs
    /// families by name, so this is what pairs two meshes' deform weights.
    pub const DEFORM_NAME: &'static str = "deform_weight";

    /// An `f32` family under the summing policy, with no clamp.
    pub fn summing(key: impl Into<AttributeKey>) -> Self {
        Self {
            key: key.into(),
            ty: AttrType::F32,
            policy: SparsePolicy::Summing { upper_clamp: None },
            deform_preset: false,
        }
    }

    /// The deform-weight preset: a vertex-domain `f32` family under the
    /// summing policy, clamped at `1.0` from above, named
    /// [`DEFORM_NAME`](Self::DEFORM_NAME). A vertex domain holds at most one,
    /// and registering it again returns the one already there.
    pub fn deform() -> Self {
        let mut desc = Self::summing(Self::DEFORM_NAME).with_upper_clamp(1.0);
        desc.deform_preset = true;
        desc
    }

    /// Whether this descriptor came from [`deform`](Self::deform). An
    /// ordinary family with the same name and policy is not the preset.
    pub fn is_deform_preset(&self) -> bool {
        self.deform_preset
    }

    /// Cap each blended sum at `clamp`.
    pub fn with_upper_clamp(mut self, clamp: f32) -> Self {
        match &mut self.policy {
            SparsePolicy::Summing { upper_clamp } => *upper_clamp = Some(clamp),
        }
        self
    }
}

/// A sparse family registered on one domain.
#[derive(PartialEq, Eq, Clone, Copy, Debug, Hash)]
pub struct SparseFamilyKey(pub(crate) u32);

impl SparseFamilyKey {
    pub(crate) fn as_usize(self) -> usize {
        self.0 as usize
    }
}

/// One member of a sparse family: the family plus the member's `u32` index.
/// The index is what rows store; a member needs no name.
#[derive(PartialEq, Eq, Clone, Copy, Debug, Hash)]
pub struct SparseMember {
    family: SparseFamilyKey,
    index: u32,
}

impl SparseMember {
    pub fn new(family: SparseFamilyKey, index: u32) -> Self {
        Self { family, index }
    }

    pub fn family(self) -> SparseFamilyKey {
        self.family
    }

    pub fn index(self) -> u32 {
        self.index
    }
}

pub(crate) struct SparseFamily {
    pub(crate) desc: SparseFamilyDesc,
    /// Position is the member index the name maps to.
    member_names: Vec<String>,
    /// One row per element slot.
    pub(crate) rows: Vec<SparseRow>,
}

impl SparseFamily {
    fn member_position(&self, name: &str) -> Option<u32> {
        self.member_names
            .iter()
            .position(|existing| existing == name)
            .and_then(|position| u32::try_from(position).ok())
    }
}

/// Per-member sums of one family's blend, sorted by member index. Inline up
/// to 16 entries, so merging a few typical rows stays on the stack.
type SparseBlendScratch = SmallVec<[(u32, f32); 16]>;

/// The summing policy over `(blend weight, row)` sources, in order. A product
/// that is exactly zero is skipped (a zero weight, a `±0.0` entry or an
/// underflow), so it neither adds to a sum nor makes a member. Each member's
/// products are added in source order, which a row holding each member once
/// guarantees whatever order the scratch keeps. The clamp caps final sums only.
fn sum_sparse_rows<'a>(
    sources: impl Iterator<Item = (f32, &'a [(u32, f32)])>,
    policy: SparsePolicy,
) -> SparseBlendScratch {
    let mut sums = SparseBlendScratch::new();
    for (weight, row) in sources {
        for &(member, value) in row {
            let product = value * weight;
            if product == 0.0 {
                continue;
            }
            match sums.binary_search_by_key(&member, |&(index, _)| index) {
                Ok(position) => sums[position].1 += product,
                Err(position) => sums.insert(position, (member, product)),
            }
        }
    }
    let SparsePolicy::Summing { upper_clamp } = policy;
    if let Some(clamp) = upper_clamp {
        for (_, sum) in &mut sums {
            // Written so that a NaN sum fails the test and stays NaN.
            if clamp < *sum {
                *sum = clamp;
            }
        }
    }
    sums
}

fn write_sums(row: &mut SparseRow, sums: &[(u32, f32)]) {
    row.clear();
    row.extend_from_slice(sums);
}

/// Copy `rows[src]` over `rows[dst]` exactly, reusing `dst`'s heap buffer when
/// it has one.
pub(crate) fn copy_row_within(rows: &mut [SparseRow], dst: usize, src: usize) {
    if dst == src || dst >= rows.len() || src >= rows.len() {
        return;
    }
    let (source, destination) = if src < dst {
        let (low, high) = rows.split_at_mut(dst);
        (&low[src], &mut high[0])
    } else {
        let (low, high) = rows.split_at_mut(src);
        (&high[0], &mut low[dst])
    };
    destination.clone_from(source);
}

impl ElementAttributes {
    /// Register a sparse family, giving every existing slot an empty row.
    /// Family names are unique among this domain's families, a namespace
    /// separate from the dense layers'. The deform preset is the exception to
    /// the duplicate-name error: registering it again returns the preset
    /// family already there. Which domains accept the preset is the caller's
    /// rule.
    pub(crate) fn insert_sparse_family(
        &mut self,
        desc: SparseFamilyDesc,
        key_watermark: usize,
    ) -> Result<SparseFamilyKey> {
        if desc.deform_preset {
            if desc != SparseFamilyDesc::deform() {
                return Err(anyhow!(
                    "a deform preset descriptor must not be altered from SparseFamilyDesc::deform()"
                ));
            }
            if let Some(existing) = self.find_sparse_family(&desc.key) {
                if self.sparse_families[existing.as_usize()].desc.deform_preset {
                    return Ok(existing);
                }
                return Err(anyhow!(
                    "an ordinary sparse family already holds the deform preset's name {:?}",
                    desc.key.name()
                ));
            }
        }
        if desc.ty != AttrType::F32 {
            return Err(anyhow!(
                "sparse families support only f32 values, not {:?}",
                desc.ty
            ));
        }
        if self.find_sparse_family(&desc.key).is_some() {
            return Err(anyhow!(
                "a sparse family named {:?} is already registered on this domain",
                desc.key.name()
            ));
        }
        let index = u32::try_from(self.sparse_families.len())
            .map_err(|_| anyhow!("too many sparse families on one domain"))?;
        let mut rows = Vec::with_capacity(key_watermark);
        rows.resize_with(key_watermark, SparseRow::new);
        self.sparse_families.push(SparseFamily {
            desc,
            member_names: Vec::new(),
            rows,
        });
        Ok(SparseFamilyKey(index))
    }

    /// Blend every family into `dst_slot` from weighted live slots. The
    /// sums are formed before the row is written, so `dst_slot` may be a
    /// source. No sources means no product, which empties the row.
    pub(super) fn blend_sparse_families(&mut self, dst_slot: usize, sources: &[(f32, usize)]) {
        for family in &mut self.sparse_families {
            if dst_slot >= family.rows.len() {
                continue;
            }
            let rows = &family.rows;
            let sums = sum_sparse_rows(
                sources.iter().filter_map(|&(weight, slot)| {
                    rows.get(slot).map(|row| (weight, row.as_slice()))
                }),
                family.desc.policy,
            );
            write_sums(&mut family.rows[dst_slot], &sums);
        }
    }

    /// [`blend_sparse_families`](Self::blend_sparse_families) over rows a
    /// snapshot captured, one weight per captured slot.
    pub(super) fn blend_sparse_families_from_snapshot(
        &mut self,
        dst_slot: usize,
        captured: &[Vec<SparseRow>],
        weights: &[f32],
    ) {
        for (family, rows) in self.sparse_families.iter_mut().zip(captured) {
            if dst_slot >= family.rows.len() {
                continue;
            }
            let sums = sum_sparse_rows(
                weights
                    .iter()
                    .zip(rows)
                    .map(|(&weight, row)| (weight, row.as_slice())),
                family.desc.policy,
            );
            write_sums(&mut family.rows[dst_slot], &sums);
        }
    }

    pub fn find_sparse_family(&self, key: &AttributeKey) -> Option<SparseFamilyKey> {
        self.sparse_families
            .iter()
            .position(|family| &family.desc.key == key)
            .map(|position| SparseFamilyKey(position as u32))
    }

    pub fn sparse_family_descriptor(&self, family: SparseFamilyKey) -> Option<&SparseFamilyDesc> {
        self.sparse_families
            .get(family.as_usize())
            .map(|family| &family.desc)
    }

    pub fn iter_sparse_families(
        &self,
    ) -> impl Iterator<Item = (SparseFamilyKey, &SparseFamilyDesc)> {
        self.sparse_families
            .iter()
            .enumerate()
            .map(|(position, family)| (SparseFamilyKey(position as u32), &family.desc))
    }

    /// The member named `name`, registering the name under the next unused
    /// index on first use. `None` for an unknown family, or when a new name
    /// would need an index past `u32::MAX`.
    pub fn sparse_member(&mut self, family: SparseFamilyKey, name: &str) -> Option<SparseMember> {
        let entry = self.sparse_families.get_mut(family.as_usize())?;
        let index = match entry.member_position(name) {
            Some(index) => index,
            None => {
                let index = u32::try_from(entry.member_names.len()).ok()?;
                entry.member_names.push(name.to_owned());
                index
            }
        };
        Some(SparseMember::new(family, index))
    }

    /// The member named `name`, without registering it.
    pub fn find_sparse_member(&self, family: SparseFamilyKey, name: &str) -> Option<SparseMember> {
        let entry = self.sparse_families.get(family.as_usize())?;
        entry
            .member_position(name)
            .map(|index| SparseMember::new(family, index))
    }

    /// The name a member's index maps to, if any.
    pub fn sparse_member_name(&self, member: SparseMember) -> Option<&str> {
        self.sparse_families
            .get(member.family.as_usize())?
            .member_names
            .get(member.index as usize)
            .map(String::as_str)
    }

    /// The family's name table; position is member index. Empty for an
    /// unknown family.
    pub fn sparse_member_names(&self, family: SparseFamilyKey) -> &[String] {
        self.sparse_families
            .get(family.as_usize())
            .map_or(&[], |family| family.member_names.as_slice())
    }

    fn sparse_row_of(&self, family: SparseFamilyKey, slot: usize) -> Option<&SparseRow> {
        self.sparse_families.get(family.as_usize())?.rows.get(slot)
    }

    fn sparse_row_of_mut(
        &mut self,
        family: SparseFamilyKey,
        slot: usize,
    ) -> Option<&mut SparseRow> {
        self.sparse_families
            .get_mut(family.as_usize())?
            .rows
            .get_mut(slot)
    }

    /// The element's entries in `family`, sorted by member index. Empty for an
    /// unknown family or slot.
    pub fn sparse_row(&self, family: SparseFamilyKey, slot: usize) -> &[(u32, f32)] {
        self.sparse_row_of(family, slot)
            .map_or(&[], |row| row.as_slice())
    }

    /// The member's value at `slot`, or `None` when the element is not a
    /// member. `Some(0.0)` is a member at zero.
    pub fn get_sparse(&self, member: SparseMember, slot: usize) -> Option<f32> {
        let row = self.sparse_row_of(member.family, slot)?;
        let position = row
            .binary_search_by_key(&member.index, |&(index, _)| index)
            .ok()?;
        Some(row[position].1)
    }

    /// The member's value at `slot`, or `fallback` when it is not a member.
    pub fn get_sparse_or(&self, member: SparseMember, slot: usize, fallback: f32) -> f32 {
        self.get_sparse(member, slot).unwrap_or(fallback)
    }

    /// Make the element a member at `value`, replacing any value it held.
    /// `false` for an unknown family or slot.
    pub fn set_sparse(&mut self, member: SparseMember, slot: usize, value: f32) -> bool {
        let Some(row) = self.sparse_row_of_mut(member.family, slot) else {
            return false;
        };
        match row.binary_search_by_key(&member.index, |&(index, _)| index) {
            Ok(position) => row[position].1 = value,
            Err(position) => row.insert(position, (member.index, value)),
        }
        true
    }

    /// Stop the element being a member, returning the value it held.
    pub fn remove_sparse(&mut self, member: SparseMember, slot: usize) -> Option<f32> {
        let row = self.sparse_row_of_mut(member.family, slot)?;
        let position = row
            .binary_search_by_key(&member.index, |&(index, _)| index)
            .ok()?;
        Some(row.remove(position).1)
    }
}

/// What one sparse family's rows occupy.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SparseFamilyFootprint {
    /// Element slots holding a row, live or vacant.
    pub slots: usize,
    /// Bytes of the per-slot rows themselves, inline entries included.
    pub slot_bytes: usize,
    /// Rows whose entries outgrew the inline capacity and live on the heap.
    pub heap_rows: usize,
    /// Heap bytes those rows reserve.
    pub heap_bytes: usize,
    /// Entries held across all rows.
    pub entries: usize,
}

impl ElementAttributes {
    /// The memory `family`'s rows occupy. Walks every slot, so it is for
    /// reporting, not for hot paths.
    pub fn sparse_family_footprint(
        &self,
        family: SparseFamilyKey,
    ) -> Option<SparseFamilyFootprint> {
        let family = self.sparse_families.get(family.as_usize())?;
        let mut footprint = SparseFamilyFootprint {
            slots: family.rows.len(),
            slot_bytes: family.rows.len() * std::mem::size_of::<SparseRow>(),
            ..SparseFamilyFootprint::default()
        };
        for row in &family.rows {
            footprint.entries += row.len();
            if row.spilled() {
                footprint.heap_rows += 1;
                footprint.heap_bytes += row.capacity() * std::mem::size_of::<(u32, f32)>();
            }
        }
        Some(footprint)
    }
}

impl LoopMesh {
    pub fn register_vertex_sparse_family(
        &mut self,
        desc: SparseFamilyDesc,
    ) -> Result<SparseFamilyKey> {
        let watermark = self.vertices.key_watermark();
        self.vertex_attribs.insert_sparse_family(desc, watermark)
    }

    pub fn register_edge_sparse_family(
        &mut self,
        desc: SparseFamilyDesc,
    ) -> Result<SparseFamilyKey> {
        refuse_deform_off_vertices(&desc)?;
        let watermark = self.edges.key_watermark();
        self.edge_attribs.insert_sparse_family(desc, watermark)
    }

    pub fn register_loop_sparse_family(
        &mut self,
        desc: SparseFamilyDesc,
    ) -> Result<SparseFamilyKey> {
        refuse_deform_off_vertices(&desc)?;
        let watermark = self.loops.key_watermark();
        self.loop_attribs.insert_sparse_family(desc, watermark)
    }

    pub fn register_face_sparse_family(
        &mut self,
        desc: SparseFamilyDesc,
    ) -> Result<SparseFamilyKey> {
        refuse_deform_off_vertices(&desc)?;
        let watermark = self.faces.key_watermark();
        self.face_attribs.insert_sparse_family(desc, watermark)
    }
}

/// Deform weights are vertex data: no operator creates or reads them on
/// another domain, so the preset is refused there rather than half-supported.
fn refuse_deform_off_vertices(desc: &SparseFamilyDesc) -> Result<()> {
    if desc.deform_preset {
        return Err(anyhow!(
            "the deform preset registers on the vertex domain only"
        ));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn triangle(mesh: &mut LoopMesh) -> ([VertexKey; 3], EdgeKey, FaceKey) {
        let v0 = mesh.create_vertex(Vec3::ZERO);
        let v1 = mesh.create_vertex(Vec3::X);
        let v2 = mesh.create_vertex(Vec3::Y);
        let e0 = mesh.create_edge([v0, v1], EdgeCreateFlags::NONE);
        let e1 = mesh.create_edge([v1, v2], EdgeCreateFlags::NONE);
        let e2 = mesh.create_edge([v2, v0], EdgeCreateFlags::NONE);
        let face = mesh.face_create(&[v0, v1, v2], &[e0, e1, e2], FaceCreateFlags::NONE);
        ([v0, v1, v2], e0, face)
    }

    fn weights_family(mesh: &mut LoopMesh) -> SparseFamilyKey {
        mesh.register_vertex_sparse_family(SparseFamilyDesc::summing("weights"))
            .unwrap()
    }

    // ---- Families (requirement 8) ----

    #[test]
    fn sparse_families_register_on_every_domain_with_unique_names() {
        let mut mesh = LoopMesh::new();
        let (verts, edge, face) = triangle(&mut mesh);
        let corner = mesh.iter_face_loops(face).next().unwrap();

        // A dense layer of the same name does not hold the family name.
        mesh.register_vertex_attribute(ElementAttributeDesc::numeric("deform", AttrType::F32))
            .unwrap();
        let clamped = SparseFamilyDesc::summing("deform").with_upper_clamp(1.0);
        let vertex_family = mesh.register_vertex_sparse_family(clamped.clone()).unwrap();
        let edge_family = mesh
            .register_edge_sparse_family(SparseFamilyDesc::summing("deform"))
            .unwrap();
        let loop_family = mesh
            .register_loop_sparse_family(SparseFamilyDesc::summing("deform"))
            .unwrap();
        let face_family = mesh
            .register_face_sparse_family(SparseFamilyDesc::summing("deform"))
            .unwrap();

        assert_eq!(
            mesh.vertex_attribs()
                .sparse_family_descriptor(vertex_family),
            Some(&clamped)
        );
        assert_eq!(
            clamped.policy,
            SparsePolicy::Summing {
                upper_clamp: Some(1.0)
            }
        );
        assert_eq!(
            mesh.edge_attribs()
                .sparse_family_descriptor(edge_family)
                .unwrap()
                .policy,
            SparsePolicy::Summing { upper_clamp: None }
        );

        // Each domain's rows cover the elements that existed before
        // registration.
        fn round_trip(domain: &mut ElementAttributes, family: SparseFamilyKey, slot: usize) {
            let member = domain.sparse_member(family, "joint").unwrap();
            assert!(domain.set_sparse(member, slot, 0.25));
            assert_eq!(domain.get_sparse(member, slot), Some(0.25));
        }
        round_trip(
            mesh.vertex_attribs_mut(),
            vertex_family,
            verts[2].as_usize(),
        );
        round_trip(mesh.edge_attribs_mut(), edge_family, edge.as_usize());
        round_trip(mesh.loop_attribs_mut(), loop_family, corner.as_usize());
        round_trip(mesh.face_attribs_mut(), face_family, face.as_usize());

        let duplicate = mesh.register_vertex_sparse_family(SparseFamilyDesc::summing("deform"));
        assert!(duplicate.is_err(), "a held family name must be refused");
        assert_eq!(mesh.vertex_attribs().iter_sparse_families().count(), 1);

        let mut not_f32 = SparseFamilyDesc::summing("ids");
        not_f32.ty = AttrType::I32;
        assert!(mesh.register_face_sparse_family(not_f32).is_err());
    }

    #[test]
    fn clear_drops_sparse_families_with_layers() {
        let mut mesh = LoopMesh::new();
        let family = weights_family(&mut mesh);
        mesh.register_face_sparse_family(SparseFamilyDesc::summing("weights"))
            .unwrap();
        assert!(!mesh.vertex_attribs().is_empty());

        mesh.clear();

        assert!(mesh.vertex_attribs().is_empty());
        assert!(mesh.face_attribs().is_empty());
        assert_eq!(mesh.vertex_attribs().iter_sparse_families().count(), 0);
        assert_eq!(mesh.vertex_attribs().sparse_family_descriptor(family), None);
        // The name is free again.
        assert!(mesh
            .register_vertex_sparse_family(SparseFamilyDesc::summing("weights"))
            .is_ok());
    }

    #[test]
    fn family_only_domain_mints_and_copies_rows() {
        let mut mesh = LoopMesh::new();
        let family = weights_family(&mut mesh);
        assert!(
            !mesh.vertex_attribs().is_empty(),
            "a domain holding a family is not empty"
        );
        let member = mesh
            .vertex_attribs_mut()
            .sparse_member(family, "joint")
            .unwrap();

        // Vertices created after registration get rows through the mint.
        let source = mesh.create_vertex(Vec3::ZERO);
        assert!(mesh
            .vertex_attribs_mut()
            .set_sparse(member, source.as_usize(), 0.75));

        let copied = mesh.create_vertex(Vec3::X);
        mesh.vertex_attribs_mut()
            .copy_into(copied.as_usize(), source.as_usize());
        assert_eq!(
            mesh.vertex_attribs().get_sparse(member, copied.as_usize()),
            Some(0.75)
        );

        let from_example = mesh.create_vertex_from_example(Vec3::Y, source);
        assert_eq!(
            mesh.vertex_attribs()
                .sparse_row(family, from_example.as_usize()),
            &[(0, 0.75)]
        );

        mesh.vertex_kill(copied);
        let recycled = mesh.create_vertex(Vec3::Z);
        assert_eq!(recycled, copied, "the mint must recycle the freed slab key");
        assert!(mesh
            .vertex_attribs()
            .sparse_row(family, recycled.as_usize())
            .is_empty());
    }

    // ---- The deform preset (requirement 14) ----

    #[test]
    fn deform_preset_is_a_clamped_summing_f32_family() {
        let desc = SparseFamilyDesc::deform();
        assert!(desc.is_deform_preset());
        assert_eq!(desc.key.name(), SparseFamilyDesc::DEFORM_NAME);
        assert_eq!(desc.ty, AttrType::F32);
        assert_eq!(
            desc.policy,
            SparsePolicy::Summing {
                upper_clamp: Some(1.0)
            }
        );
        let lookalike =
            SparseFamilyDesc::summing(SparseFamilyDesc::DEFORM_NAME).with_upper_clamp(1.0);
        assert!(!lookalike.is_deform_preset());
    }

    #[test]
    fn deform_preset_registers_once_per_vertex_domain() {
        let mut mesh = LoopMesh::new();
        let deform = mesh
            .register_vertex_sparse_family(SparseFamilyDesc::deform())
            .unwrap();
        let other = weights_family(&mut mesh);
        assert_ne!(other, deform);

        let again = mesh.register_vertex_sparse_family(SparseFamilyDesc::deform());
        assert_eq!(again.ok(), Some(deform));
        assert_eq!(mesh.vertex_attribs().iter_sparse_families().count(), 2);
        assert!(mesh
            .vertex_attribs()
            .sparse_family_descriptor(deform)
            .unwrap()
            .is_deform_preset());
    }

    #[test]
    fn deform_preset_name_clashes_are_errors() {
        let name = SparseFamilyDesc::DEFORM_NAME;

        // The preset holds the name: an ordinary family under it is refused,
        // even one with the preset's policy.
        let mut mesh = LoopMesh::new();
        mesh.register_vertex_sparse_family(SparseFamilyDesc::deform())
            .unwrap();
        assert!(mesh
            .register_vertex_sparse_family(SparseFamilyDesc::summing(name))
            .is_err());
        assert!(mesh
            .register_vertex_sparse_family(SparseFamilyDesc::summing(name).with_upper_clamp(1.0))
            .is_err());
        assert_eq!(mesh.vertex_attribs().iter_sparse_families().count(), 1);

        // An ordinary family holds the name: the preset is refused, never
        // handed that family.
        for ordinary in [
            SparseFamilyDesc::summing(name),
            SparseFamilyDesc::summing(name).with_upper_clamp(0.5),
            SparseFamilyDesc::summing(name).with_upper_clamp(1.0),
        ] {
            let mut mesh = LoopMesh::new();
            mesh.register_vertex_sparse_family(ordinary).unwrap();
            assert!(mesh
                .register_vertex_sparse_family(SparseFamilyDesc::deform())
                .is_err());
            assert_eq!(mesh.vertex_attribs().iter_sparse_families().count(), 1);
        }
    }

    #[test]
    fn altered_deform_preset_is_refused() {
        let mut mesh = LoopMesh::new();
        let loose_clamp = SparseFamilyDesc::deform().with_upper_clamp(0.5);
        assert!(loose_clamp.is_deform_preset());
        assert!(mesh.register_vertex_sparse_family(loose_clamp).is_err());
        let mut renamed = SparseFamilyDesc::deform();
        renamed.key = AttributeKey::custom("renamed");
        assert!(mesh.register_vertex_sparse_family(renamed).is_err());
        assert_eq!(mesh.vertex_attribs().iter_sparse_families().count(), 0);
    }

    #[test]
    fn cross_mesh_copy_pairs_the_deform_preset_only_with_the_preset() {
        let mut source_mesh = LoopMesh::new();
        let source_deform = source_mesh
            .register_vertex_sparse_family(SparseFamilyDesc::deform())
            .unwrap();
        let vertex = source_mesh.create_vertex(Vec3::ZERO);
        assert!(source_mesh.vertex_attribs_mut().set_sparse(
            SparseMember::new(source_deform, 1),
            vertex.as_usize(),
            0.5
        ));

        let mut ordinary_dest = LoopMesh::new();
        let ordinary = ordinary_dest
            .register_vertex_sparse_family(SparseFamilyDesc::summing(SparseFamilyDesc::DEFORM_NAME))
            .unwrap();
        let result =
            source_mesh.duplicate_into(&[GeomKey::Vert(vertex)], false, &mut ordinary_dest);
        let clone = result.vert_map[&vertex];
        assert!(ordinary_dest
            .vertex_attribs()
            .sparse_row(ordinary, clone.as_usize())
            .is_empty());

        let mut preset_dest = LoopMesh::new();
        let preset = preset_dest
            .register_vertex_sparse_family(SparseFamilyDesc::deform())
            .unwrap();
        let result = source_mesh.duplicate_into(&[GeomKey::Vert(vertex)], false, &mut preset_dest);
        let clone = result.vert_map[&vertex];
        assert_eq!(
            preset_dest
                .vertex_attribs()
                .sparse_row(preset, clone.as_usize()),
            &[(1, 0.5)]
        );
    }

    #[test]
    fn deform_preset_is_refused_off_the_vertex_domain() {
        let mut mesh = LoopMesh::new();
        assert!(mesh
            .register_edge_sparse_family(SparseFamilyDesc::deform())
            .is_err());
        assert!(mesh
            .register_loop_sparse_family(SparseFamilyDesc::deform())
            .is_err());
        assert!(mesh
            .register_face_sparse_family(SparseFamilyDesc::deform())
            .is_err());
        assert_eq!(mesh.edge_attribs().iter_sparse_families().count(), 0);
        assert_eq!(mesh.loop_attribs().iter_sparse_families().count(), 0);
        assert_eq!(mesh.face_attribs().iter_sparse_families().count(), 0);
    }

    // ---- Optional values (requirement 9) ----

    #[test]
    fn sparse_member_values_are_optional() {
        let mut mesh = LoopMesh::new();
        let family = weights_family(&mut mesh);
        let vertex = mesh.create_vertex(Vec3::ZERO);
        let slot = vertex.as_usize();
        let attribs = mesh.vertex_attribs_mut();
        let member = attribs.sparse_member(family, "joint").unwrap();

        assert_eq!(attribs.get_sparse(member, slot), None);
        assert_eq!(attribs.get_sparse_or(member, slot, 7.0), 7.0);

        assert!(attribs.set_sparse(member, slot, 0.0));
        assert_eq!(attribs.get_sparse(member, slot), Some(0.0));
        assert_eq!(attribs.get_sparse_or(member, slot, 7.0), 0.0);
        assert_eq!(attribs.sparse_row(family, slot).len(), 1);

        assert!(attribs.set_sparse(member, slot, 0.5));
        assert_eq!(attribs.get_sparse(member, slot), Some(0.5));
        assert_eq!(attribs.sparse_row(family, slot).len(), 1);

        assert_eq!(attribs.remove_sparse(member, slot), Some(0.5));
        assert_eq!(attribs.get_sparse(member, slot), None);
        assert!(attribs.sparse_row(family, slot).is_empty());
        assert_eq!(attribs.get_sparse_or(member, slot, 7.0), 7.0);
        assert_eq!(attribs.remove_sparse(member, slot), None);
    }

    // ---- Member identity (requirement 10) ----

    #[test]
    fn sparse_member_indices_are_stable_and_rows_stay_sorted() {
        let mut mesh = LoopMesh::new();
        let family = weights_family(&mut mesh);
        let vertex = mesh.create_vertex(Vec3::ZERO);
        let slot = vertex.as_usize();
        let attribs = mesh.vertex_attribs_mut();

        let arm = attribs.sparse_member(family, "arm_L").unwrap();
        let leg = attribs.sparse_member(family, "leg_L").unwrap();
        assert_eq!((arm.index(), leg.index()), (0, 1));
        assert_eq!(attribs.sparse_member(family, "arm_L"), Some(arm));
        let spine = attribs.sparse_member(family, "spine").unwrap();
        assert_eq!(spine.index(), 2);
        assert_eq!(attribs.sparse_member(family, "arm_L"), Some(arm));
        assert_eq!(attribs.sparse_member(family, "leg_L"), Some(leg));
        assert_eq!(attribs.find_sparse_member(family, "spine"), Some(spine));
        assert_eq!(attribs.find_sparse_member(family, "head"), None);
        assert_eq!(attribs.sparse_member_names(family).len(), 3);

        let unnamed = SparseMember::new(family, 40);
        assert_eq!(attribs.sparse_member_name(unnamed), None);
        assert!(attribs.set_sparse(unnamed, slot, 0.125));
        assert_eq!(attribs.get_sparse(unnamed, slot), Some(0.125));
        assert_eq!(attribs.sparse_member_name(leg), Some("leg_L"));

        for (index, value) in [(7, 0.7), (1, 0.1), (5, 0.5), (0, 0.0), (3, 0.3)] {
            assert!(attribs.set_sparse(SparseMember::new(family, index), slot, value));
        }
        let stored: Vec<u32> = attribs
            .sparse_row(family, slot)
            .iter()
            .map(|&(index, _)| index)
            .collect();
        assert_eq!(stored, [0, 1, 3, 5, 7, 40]);
        assert_eq!(attribs.get_sparse(spine, slot), None);
    }

    // ---- Copy paths (requirement 11) ----

    /// A row of six entries, past the inline capacity, with a zero entry.
    fn populate(attribs: &mut ElementAttributes, family: SparseFamilyKey, slot: usize) {
        for (index, value) in [(9, 0.9), (0, 0.0), (4, -0.25), (2, 1.5), (6, 0.6), (1, 0.1)] {
            assert!(attribs.set_sparse(SparseMember::new(family, index), slot, value));
        }
    }

    const POPULATED: [(u32, f32); 6] =
        [(0, 0.0), (1, 0.1), (2, 1.5), (4, -0.25), (6, 0.6), (9, 0.9)];

    #[test]
    fn minted_slots_have_empty_sparse_rows() {
        let mut mesh = LoopMesh::new();
        mesh.register_vertex_attribute(ElementAttributeDesc::numeric("mask", AttrType::F32))
            .unwrap();
        let family = weights_family(&mut mesh);
        let other = mesh
            .register_vertex_sparse_family(SparseFamilyDesc::summing("other"))
            .unwrap();

        let fresh = mesh.create_vertex(Vec3::ZERO);
        assert!(mesh
            .vertex_attribs()
            .sparse_row(family, fresh.as_usize())
            .is_empty());
        assert!(mesh
            .vertex_attribs()
            .sparse_row(other, fresh.as_usize())
            .is_empty());

        populate(mesh.vertex_attribs_mut(), family, fresh.as_usize());
        assert!(mesh.vertex_attribs_mut().set_sparse(
            SparseMember::new(other, 3),
            fresh.as_usize(),
            0.0
        ));
        mesh.vertex_kill(fresh);

        let recycled = mesh.create_vertex(Vec3::X);
        assert_eq!(recycled, fresh, "the mint must recycle the freed slab key");
        assert!(mesh
            .vertex_attribs()
            .sparse_row(family, recycled.as_usize())
            .is_empty());
        assert!(mesh
            .vertex_attribs()
            .sparse_row(other, recycled.as_usize())
            .is_empty());

        // clear_slot is the mint's reset.
        populate(mesh.vertex_attribs_mut(), family, recycled.as_usize());
        mesh.vertex_attribs_mut().clear_slot(recycled.as_usize());
        assert!(mesh
            .vertex_attribs()
            .sparse_row(family, recycled.as_usize())
            .is_empty());
    }

    #[test]
    fn copy_into_duplicates_sparse_rows_exactly() {
        let mut mesh = LoopMesh::new();
        let family = weights_family(&mut mesh);
        let low = mesh.create_vertex(Vec3::ZERO);
        let high = mesh.create_vertex(Vec3::X);
        let short = mesh.create_vertex(Vec3::Y);
        populate(mesh.vertex_attribs_mut(), family, low.as_usize());
        assert!(mesh.vertex_attribs_mut().set_sparse(
            SparseMember::new(family, 3),
            short.as_usize(),
            0.0
        ));
        let attribs = mesh.vertex_attribs_mut();

        attribs.copy_into(high.as_usize(), low.as_usize());
        assert_eq!(attribs.sparse_row(family, high.as_usize()), &POPULATED);

        // Copying a short row over a long one, toward a lower slot.
        attribs.copy_into(low.as_usize(), short.as_usize());
        assert_eq!(attribs.sparse_row(family, low.as_usize()), &[(3, 0.0)]);
        assert_eq!(
            attribs.get_sparse(SparseMember::new(family, 3), low.as_usize()),
            Some(0.0)
        );
        assert_eq!(attribs.sparse_row(family, high.as_usize()), &POPULATED);
    }

    #[test]
    fn restore_slot_duplicates_sparse_rows() {
        let mut mesh = LoopMesh::new();
        let family = weights_family(&mut mesh);
        let source = mesh.create_vertex(Vec3::ZERO);
        let target = mesh.create_vertex(Vec3::X);
        populate(mesh.vertex_attribs_mut(), family, source.as_usize());
        let attribs = mesh.vertex_attribs_mut();
        assert!(attribs.set_sparse(SparseMember::new(family, 8), target.as_usize(), 0.8));

        let snapshot = attribs.snapshot_slots(&[target.as_usize(), source.as_usize()]);
        assert_eq!(
            snapshot.len(),
            2,
            "a family-only snapshot still counts its slots"
        );
        attribs.clear_slot(source.as_usize());

        attribs.restore_slot(target.as_usize(), &snapshot, 1);
        assert_eq!(attribs.sparse_row(family, target.as_usize()), &POPULATED);
        attribs.restore_slot(source.as_usize(), &snapshot, 0);
        assert_eq!(attribs.sparse_row(family, source.as_usize()), &[(8, 0.8)]);
    }

    // ---- The summing policy (requirement 12) ----

    /// A mesh with a dense `mask` layer and a `weights` family, one vertex per
    /// row filled with its entries, and a last vertex as a populated
    /// destination. Returns the row slots followed by the destination slot.
    fn rows_mesh(
        clamp: Option<f32>,
        rows: &[&[(u32, f32)]],
    ) -> (LoopMesh, ElementAttributeKey, SparseFamilyKey, Vec<usize>) {
        let mut mesh = LoopMesh::new();
        let mask = mesh
            .register_vertex_attribute(ElementAttributeDesc::numeric("mask", AttrType::F32))
            .unwrap();
        let mut desc = SparseFamilyDesc::summing("weights");
        if let Some(clamp) = clamp {
            desc = desc.with_upper_clamp(clamp);
        }
        let family = mesh.register_vertex_sparse_family(desc).unwrap();
        let mut slots = Vec::new();
        for row in rows.iter().copied().chain([&[(7, 0.7)][..]]) {
            let slot = mesh.create_vertex(Vec3::ZERO).as_usize();
            fill(mesh.vertex_attribs_mut(), family, slot, row);
            slots.push(slot);
        }
        (mesh, mask, family, slots)
    }

    /// Replace the row at `slot` with `entries`.
    fn fill(
        attribs: &mut ElementAttributes,
        family: SparseFamilyKey,
        slot: usize,
        entries: &[(u32, f32)],
    ) {
        let held: Vec<u32> = attribs
            .sparse_row(family, slot)
            .iter()
            .map(|&(index, _)| index)
            .collect();
        for index in held {
            attribs.remove_sparse(SparseMember::new(family, index), slot);
        }
        for &(index, value) in entries {
            assert!(attribs.set_sparse(SparseMember::new(family, index), slot, value));
        }
    }

    fn bits(row: &[(u32, f32)]) -> Vec<(u32, u32)> {
        row.iter()
            .map(|&(index, value)| (index, value.to_bits()))
            .collect()
    }

    /// Blend through a snapshot of the sources and through the live slots,
    /// starting from the same destination, assert the two rows agree bit for
    /// bit, and return the row.
    fn blend(
        attribs: &mut ElementAttributes,
        family: SparseFamilyKey,
        dst: usize,
        sources: &[(f32, usize)],
    ) -> Vec<(u32, f32)> {
        let slots: Vec<usize> = sources.iter().map(|&(_, slot)| slot).collect();
        let weights: Vec<f32> = sources.iter().map(|&(weight, _)| weight).collect();
        let captured = attribs.snapshot_slots(&slots);
        let before = attribs.snapshot_slots(&[dst]);
        attribs.interpolate_from_snapshot(dst, &captured, &weights);
        let from_snapshot = bits(attribs.sparse_row(family, dst));
        attribs.restore_slot(dst, &before, 0);
        attribs.interpolate_into(dst, sources);
        let live = attribs.sparse_row(family, dst).to_vec();
        assert_eq!(
            bits(&live),
            from_snapshot,
            "the snapshot blend must match the live blend"
        );
        live
    }

    #[test]
    fn summing_blend_uses_raw_weights_and_skips_zero_products() {
        let (mut mesh, mask, family, slots) = rows_mesh(
            None,
            &[
                &[(0, 0.6), (4, 0.0)],
                &[(1, 0.6), (5, -0.0)],
                &[(2, 1.0e-30)],
                &[(3, 0.9)],
            ],
        );
        let attribs = mesh.vertex_attribs_mut();
        for &slot in &slots[..4] {
            attribs.set_f32(mask, slot, 0.6);
        }
        let dst = slots[4];
        let sources = [
            (0.5, slots[0]),
            (0.25, slots[1]),
            (1.0e-30, slots[2]),
            (0.0, slots[3]),
        ];

        let row = blend(attribs, family, dst, &sources);

        // Unnormalised: the weights total 0.75, and normalising would give 0.4
        // and 0.2. The zero entries, the underflowing product and the
        // zero-weight source all drop out, as does the destination's own entry.
        assert_eq!(bits(&row), bits(&[(0, 0.6 * 0.5), (1, 0.6 * 0.25)]));
        let dense = attribs.get_f32(mask, dst).unwrap();
        assert!(
            (dense - 0.6).abs() < 1.0e-6,
            "the dense layer normalises: {dense}"
        );
    }

    #[test]
    fn summing_blend_sums_each_member_in_source_order() {
        let (mut mesh, _, family, slots) = rows_mesh(
            None,
            &[
                &[(0, 1.0), (1, 0.1)],
                &[(0, 1.0e8), (1, 0.2), (2, 0.5)],
                &[(0, -1.0e8), (1, 0.3), (2, -0.5)],
            ],
        );
        let attribs = mesh.vertex_attribs_mut();
        let sources = [(0.25, slots[0]), (0.5, slots[1]), (0.5, slots[2])];

        let row = blend(attribs, family, slots[3], &sources);

        let member_0 = (1.0_f32 * 0.25 + 1.0e8_f32 * 0.5) + -1.0e8_f32 * 0.5;
        let member_0_reversed = (-1.0e8_f32 * 0.5 + 1.0e8_f32 * 0.5) + 1.0_f32 * 0.25;
        assert_eq!(member_0, 0.0);
        assert_ne!(
            member_0, member_0_reversed,
            "the witness must be order-sensitive"
        );
        let member_1 = (0.1_f32 * 0.25 + 0.2_f32 * 0.5) + 0.3_f32 * 0.5;
        // Member 2 cancels to exactly zero and stays a member.
        assert_eq!(bits(&row), bits(&[(0, member_0), (1, member_1), (2, 0.0)]));
        assert_eq!(
            attribs.get_sparse(SparseMember::new(family, 2), slots[3]),
            Some(0.0)
        );
    }

    #[test]
    fn summing_blend_clamps_only_the_final_sum() {
        let (mut mesh, _, family, slots) = rows_mesh(
            Some(1.0),
            &[
                &[
                    (0, 0.9),
                    (1, 1.5),
                    (2, -0.5),
                    (3, 0.9),
                    (4, f32::INFINITY),
                    (5, f32::NAN),
                ],
                &[(0, 0.9), (3, 0.9)],
                &[(3, -0.9)],
            ],
        );
        let attribs = mesh.vertex_attribs_mut();
        let dst = slots[3];

        let row = blend(
            attribs,
            family,
            dst,
            &[(1.0, slots[0]), (1.0, slots[1]), (1.0, slots[2])],
        );
        // Member 3 would end at 0.1 if the running sum were clamped.
        let member_3 = (0.9_f32 + 0.9) + -0.9;
        assert_eq!(
            bits(&row),
            bits(&[
                (0, 1.0),
                (1, 1.0),
                (2, -0.5),
                (3, member_3),
                (4, 1.0),
                (5, f32::NAN),
            ])
        );

        // The clamp reads the sum, not the stored entry.
        let row = blend(attribs, family, dst, &[(0.2, slots[0])]);
        assert_eq!(row[1], (1, 1.5_f32 * 0.2));
    }

    #[test]
    fn summing_blend_with_no_surviving_product_empties_the_row() {
        let (mut mesh, mask, family, slots) = rows_mesh(None, &[&[(0, 0.5)], &[(1, 0.0)]]);
        let attribs = mesh.vertex_attribs_mut();
        let dst = slots[2];
        attribs.set_f32(mask, slots[0], 1.0);
        attribs.set_f32(mask, slots[1], 1.0);
        attribs.set_f32(mask, dst, 0.42);
        let populated: &[(u32, f32)] = &[(7, 0.7)];

        // Weights totalling zero: the dense summing layer is left untouched.
        fill(attribs, family, dst, populated);
        assert!(blend(attribs, family, dst, &[(0.0, slots[0]), (0.0, slots[1])]).is_empty());
        assert_eq!(attribs.get_f32(mask, dst), Some(0.42));

        // No sources at all: still a no-op for the dense layer.
        fill(attribs, family, dst, populated);
        assert!(blend(attribs, family, dst, &[]).is_empty());
        assert_eq!(attribs.get_f32(mask, dst), Some(0.42));

        // Sources holding only zero entries.
        fill(attribs, family, dst, populated);
        assert!(blend(attribs, family, dst, &[(1.0, slots[1])]).is_empty());

        // Opposite weights still contribute products, which cancel to a member
        // at zero.
        fill(attribs, family, dst, populated);
        let row = blend(attribs, family, dst, &[(1.0, slots[0]), (-1.0, slots[0])]);
        assert_eq!(bits(&row), bits(&[(0, 0.0)]));
    }

    #[test]
    fn summing_blend_reads_a_destination_source_before_writing() {
        let (mut mesh, _, family, slots) =
            rows_mesh(None, &[&[(0, 0.5), (1, 0.25)], &[(1, 0.5), (2, 1.0)]]);
        let attribs = mesh.vertex_attribs_mut();
        let dst = slots[0];

        let row = blend(attribs, family, dst, &[(0.5, slots[1]), (0.5, dst)]);

        let member_1 = 0.5_f32 * 0.5 + 0.25_f32 * 0.5;
        assert_eq!(bits(&row), bits(&[(0, 0.25), (1, member_1), (2, 0.5)]));
    }

    // ---- No copy shortcuts (requirement 13) ----

    #[test]
    fn single_unit_weight_blend_drops_a_zero_entry_that_copy_keeps() {
        let (mut mesh, mask, family, slots) = rows_mesh(None, &[&[(0, 0.0), (3, 0.3)], &[]]);
        let attribs = mesh.vertex_attribs_mut();
        let (source, copied, blended) = (slots[0], slots[1], slots[2]);
        attribs.set_f32(mask, source, 0.3);

        attribs.copy_into(copied, source);
        assert_eq!(attribs.sparse_row(family, copied), &[(0, 0.0), (3, 0.3)]);

        let row = blend(attribs, family, blended, &[(1.0, source)]);
        assert_eq!(bits(&row), bits(&[(3, 0.3)]));
        assert_eq!(attribs.get_f32(mask, blended), Some(0.3));
    }

    // ---- Cost (requirement 15) ----

    /// The 40 bytes are a 64-bit layout: a pointer-sized length beside four
    /// inline 8-byte entries.
    #[test]
    #[cfg(target_pointer_width = "64")]
    fn sparse_row_slot_is_forty_bytes() {
        assert_eq!(std::mem::size_of::<SparseRow>(), 40);

        let (mesh, _, family, slots) = rows_mesh(
            None,
            &[
                &[(0, 0.1), (1, 0.1), (2, 0.1), (3, 0.1)],
                &[(0, 0.1), (1, 0.1), (2, 0.1), (3, 0.1), (4, 0.1), (5, 0.1)],
            ],
        );
        let footprint = mesh
            .vertex_attribs()
            .sparse_family_footprint(family)
            .unwrap();
        assert_eq!(
            footprint,
            SparseFamilyFootprint {
                slots: slots.len(),
                slot_bytes: slots.len() * 40,
                heap_rows: 1,
                heap_bytes: 8 * 8,
                entries: 11,
            }
        );
    }

    // ---- Export fingerprint ----

    #[test]
    fn fingerprint_tells_sparse_rows_apart_by_membership_and_family() {
        let mut mesh = LoopMesh::new();
        let first = weights_family(&mut mesh);
        let second = mesh
            .register_vertex_sparse_family(SparseFamilyDesc::summing("second"))
            .unwrap();
        let slots: Vec<usize> = (0..6)
            .map(|_| mesh.create_vertex(Vec3::ZERO).as_usize())
            .collect();
        let attribs = mesh.vertex_attribs_mut();
        let fingerprint = |attribs: &ElementAttributes, slot: usize| {
            let mut out = Vec::new();
            attribs.write_fingerprint(slot, &mut out);
            out
        };

        // A member at zero against a non-member.
        fill(attribs, first, slots[0], &[(0, 0.0)]);
        assert_ne!(
            fingerprint(attribs, slots[0]),
            fingerprint(attribs, slots[1])
        );

        // The same entries set in different orders.
        fill(attribs, first, slots[2], &[(3, 0.3), (1, 0.1)]);
        fill(attribs, first, slots[3], &[(1, 0.1), (3, 0.3)]);
        assert_eq!(
            fingerprint(attribs, slots[2]),
            fingerprint(attribs, slots[3])
        );

        // One entry in the first family against the same entry in the second.
        fill(attribs, first, slots[4], &[(2, 0.2)]);
        fill(attribs, second, slots[5], &[(2, 0.2)]);
        assert_ne!(
            fingerprint(attribs, slots[4]),
            fingerprint(attribs, slots[5])
        );
    }

    #[test]
    fn cross_mesh_copy_pairs_families_by_name_and_keeps_indices() {
        let mut source_mesh = LoopMesh::new();
        let shared = source_mesh
            .register_vertex_sparse_family(SparseFamilyDesc::summing("deform"))
            .unwrap();
        let source_only = source_mesh
            .register_vertex_sparse_family(SparseFamilyDesc::summing("source_only"))
            .unwrap();
        let vertex = source_mesh.create_vertex(Vec3::ZERO);
        let source_attribs = source_mesh.vertex_attribs_mut();
        let arm = source_attribs.sparse_member(shared, "arm").unwrap();
        let leg = source_attribs.sparse_member(shared, "leg").unwrap();
        assert!(source_attribs.set_sparse(arm, vertex.as_usize(), 0.0));
        assert!(source_attribs.set_sparse(leg, vertex.as_usize(), 0.5));
        assert!(source_attribs.set_sparse(
            SparseMember::new(source_only, 2),
            vertex.as_usize(),
            0.2
        ));

        // The destination declares families in another order, and maps "leg"
        // to index 0.
        let mut dest = LoopMesh::new();
        let dest_only = dest
            .register_vertex_sparse_family(SparseFamilyDesc::summing("dest_only"))
            .unwrap();
        let dest_shared = dest
            .register_vertex_sparse_family(SparseFamilyDesc::summing("deform"))
            .unwrap();
        let dest_leg = dest
            .vertex_attribs_mut()
            .sparse_member(dest_shared, "leg")
            .unwrap();
        assert_eq!(dest_leg.index(), 0);
        // A recycled destination slot that held entries.
        let doomed = dest.create_vertex(Vec3::X);
        assert!(dest.vertex_attribs_mut().set_sparse(
            SparseMember::new(dest_only, 1),
            doomed.as_usize(),
            1.0
        ));
        dest.vertex_kill(doomed);

        let result = source_mesh.duplicate_into(&[GeomKey::Vert(vertex)], false, &mut dest);
        let clone = result.vert_map[&vertex];
        assert_eq!(clone, doomed, "the clone must recycle the freed slab key");

        let dest_attribs = dest.vertex_attribs();
        assert_eq!(
            dest_attribs.sparse_row(dest_shared, clone.as_usize()),
            &[(0, 0.0), (1, 0.5)]
        );
        // Index 0 is "leg" in the destination, and the copy does not remap.
        assert_eq!(
            dest_attribs.get_sparse(dest_leg, clone.as_usize()),
            Some(0.0)
        );
        assert!(dest_attribs
            .sparse_row(dest_only, clone.as_usize())
            .is_empty());
        let families: Vec<&str> = dest_attribs
            .iter_sparse_families()
            .map(|(_, desc)| desc.key.name())
            .collect();
        assert_eq!(families, ["dest_only", "deform"]);
        assert_eq!(dest_attribs.sparse_member_names(dest_shared), ["leg"]);
        assert!(dest_attribs.sparse_member_names(dest_only).is_empty());

        // The plan also overwrites a destination row that already holds entries.
        let target = dest.create_vertex(Vec3::Y);
        assert!(dest.vertex_attribs_mut().set_sparse(
            SparseMember::new(dest_only, 5),
            target.as_usize(),
            0.5
        ));
        assert!(dest.vertex_attribs_mut().set_sparse(
            SparseMember::new(dest_shared, 5),
            target.as_usize(),
            0.5
        ));
        let plan = dest
            .vertex_attribs
            .build_remap_from(&source_mesh.vertex_attribs);
        dest.vertex_attribs.apply_remap_from(
            &plan,
            target.as_usize(),
            &source_mesh.vertex_attribs,
            vertex.as_usize(),
        );
        assert!(dest
            .vertex_attribs()
            .sparse_row(dest_only, target.as_usize())
            .is_empty());
        assert_eq!(
            dest.vertex_attribs()
                .sparse_row(dest_shared, target.as_usize()),
            &[(0, 0.0), (1, 0.5)]
        );
    }
}
