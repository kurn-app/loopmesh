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
}

impl SparseFamilyDesc {
    /// An `f32` family under the summing policy, with no clamp.
    pub fn summing(key: impl Into<AttributeKey>) -> Self {
        Self {
            key: key.into(),
            ty: AttrType::F32,
            policy: SparsePolicy::Summing { upper_clamp: None },
        }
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
    /// separate from the dense layers'.
    pub(crate) fn insert_sparse_family(
        &mut self,
        desc: SparseFamilyDesc,
        key_watermark: usize,
    ) -> Result<SparseFamilyKey> {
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
        let watermark = self.edges.key_watermark();
        self.edge_attribs.insert_sparse_family(desc, watermark)
    }

    pub fn register_loop_sparse_family(
        &mut self,
        desc: SparseFamilyDesc,
    ) -> Result<SparseFamilyKey> {
        let watermark = self.loops.key_watermark();
        self.loop_attribs.insert_sparse_family(desc, watermark)
    }

    pub fn register_face_sparse_family(
        &mut self,
        desc: SparseFamilyDesc,
    ) -> Result<SparseFamilyKey> {
        let watermark = self.faces.key_watermark();
        self.face_attribs.insert_sparse_family(desc, watermark)
    }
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

    #[test]
    fn interpolation_leaves_sparse_rows_untouched() {
        let mut mesh = LoopMesh::new();
        let mask = mesh
            .register_vertex_attribute(ElementAttributeDesc::numeric("mask", AttrType::F32))
            .unwrap();
        let family = weights_family(&mut mesh);
        let source = mesh.create_vertex(Vec3::ZERO);
        let target = mesh.create_vertex(Vec3::X);
        let attribs = mesh.vertex_attribs_mut();
        populate(attribs, family, source.as_usize());
        attribs.set_f32(mask, source.as_usize(), 1.0);
        assert!(attribs.set_sparse(SparseMember::new(family, 8), target.as_usize(), 0.8));

        attribs.interpolate_into(target.as_usize(), &[(1.0, source.as_usize())]);
        assert_eq!(attribs.get_f32(mask, target.as_usize()), Some(1.0));
        assert_eq!(attribs.sparse_row(family, target.as_usize()), &[(8, 0.8)]);

        let snapshot = attribs.snapshot_slots(&[source.as_usize()]);
        attribs.set_f32(mask, target.as_usize(), 0.0);
        attribs.interpolate_from_snapshot(target.as_usize(), &snapshot, &[1.0]);
        assert_eq!(attribs.get_f32(mask, target.as_usize()), Some(1.0));
        assert_eq!(attribs.sparse_row(family, target.as_usize()), &[(8, 0.8)]);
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
