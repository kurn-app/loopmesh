//! Heap allocations made by copying and blending sparse family rows.
//!
//! Built only with `--features bench-allocs`, and kept to a single test so
//! nothing else in the process allocates while a reading is taken.

use glam::Vec3;
use loopmesh::bench_alloc::{alloc_count, CountingAllocator};
use loopmesh::loopmesh::{
    AttrType, ElementAttributeDesc, ElementAttributes, ElementKey, LoopMesh, SparseFamilyDesc,
    SparseMember,
};

#[global_allocator]
static ALLOCATOR: CountingAllocator = CountingAllocator;

fn allocations_during(work: impl FnOnce()) -> usize {
    let before = alloc_count();
    work();
    alloc_count() - before
}

#[test]
fn copying_and_blending_four_entry_rows_does_not_allocate() {
    let counter_live = allocations_during(|| {
        std::hint::black_box(Vec::<u8>::with_capacity(1));
    });
    assert!(
        counter_live >= 1,
        "the counting allocator must be installed"
    );

    let mut mesh = LoopMesh::new();
    mesh.register_vertex_attribute(ElementAttributeDesc::numeric("mask", AttrType::F32))
        .unwrap();
    mesh.register_vertex_attribute(ElementAttributeDesc::uv("uv"))
        .unwrap();
    let family = mesh
        .register_vertex_sparse_family(SparseFamilyDesc::summing("deform").with_upper_clamp(1.0))
        .unwrap();
    let [source_a, source_b, copied, blended] =
        [0.0, 1.0, 2.0, 3.0].map(|x| mesh.create_vertex(Vec3::new(x, 0.0, 0.0)).as_usize());
    let attribs: &mut ElementAttributes = mesh.vertex_attribs_mut();
    for (index, value) in [(0, 0.4), (2, 0.3), (5, 0.2), (9, 0.1)] {
        assert!(attribs.set_sparse(SparseMember::new(family, index), source_a, value));
    }
    for (index, value) in [(2, 0.5), (9, 0.5)] {
        assert!(attribs.set_sparse(SparseMember::new(family, index), source_b, value));
    }
    let sources = [(0.5, source_a), (0.5, source_b)];

    // Warm-up: the destination rows reach their final shape.
    attribs.copy_into(copied, source_a);
    attribs.interpolate_into(blended, &sources);

    let copy_allocations = allocations_during(|| attribs.copy_into(copied, source_a));
    let blend_allocations = allocations_during(|| attribs.interpolate_into(blended, &sources));

    eprintln!(
        "[sparse-allocs] counter live: {counter_live}; copy_into of a 4-entry row: \
         {copy_allocations}; interpolate_into of 2 sources merging to 4 entries: \
         {blend_allocations}"
    );
    assert_eq!(attribs.sparse_row(family, copied).len(), 4);
    assert_eq!(attribs.sparse_row(family, blended).len(), 4);
    assert_eq!(copy_allocations, 0);
    assert_eq!(blend_allocations, 0);
}
