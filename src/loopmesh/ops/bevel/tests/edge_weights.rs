//! BEVEL.md §8.7 in edge mode (§8.7.7): each beveled edge's weight scales its per-side
//! offsets, the junction chords and a `PERCENT` `loop_slide` slide read it directly, and a
//! zero weight bevels the edge at zero width.

use super::junction_meet::irregular_apex_junction;
use super::*;

fn assert_near(actual: Vec3, expected: Vec3, what: &str) {
    assert!(
        (actual - expected).length() < 1.0e-5,
        "{what}: expected {expected:?}, got {actual:?}",
    );
}

/// A cube scaled by `half` per axis, its corner `(1, −1, −1) · half`, and that corner's three
/// edges running along `−x`, `+y` and `+z`.
fn box_corner(half: Vec3) -> (LoopMesh, Vec3, [EdgeKey; 3]) {
    let mut mesh = LoopMesh::new();
    mesh_add_cube(&mut mesh);
    for vert in mesh.vert_keys() {
        let position = mesh.vertex_position(vert);
        mesh.set_vertex_position(vert, position * half);
    }
    let corner = Vec3::new(1.0, -1.0, -1.0) * half;
    let edges = [
        cube_edge(&mesh, corner, Vec3::new(-1.0, -1.0, -1.0) * half),
        cube_edge(&mesh, corner, Vec3::new(1.0, 1.0, -1.0) * half),
        cube_edge(&mesh, corner, Vec3::new(1.0, -1.0, 1.0) * half),
    ];
    (mesh, corner, edges)
}

fn edge_bevel_options<'a>(offset: f32, edge_weights: &'a [(EdgeKey, f32)]) -> BevelOptions<'a> {
    BevelOptions {
        offset,
        affect: BevelAffect::Edges,
        use_weights: true,
        edge_weights,
        ..Default::default()
    }
}

/// §8.7.2's three cases: gate off reads `1.0` whatever the slice holds; gate on reads the
/// stored weight, or `0.0` for an edge the slice leaves out. An edge listed twice keeps its
/// first weight.
#[test]
fn edge_weight_gate_reads_one_stored_or_zero() {
    let (mesh, _, [along_x, along_y, along_z]) = box_corner(Vec3::ONE);
    let listed = [(along_x, 0.5), (along_y, 1.5), (along_x, 0.9)];

    let gate_off = BevelOptions {
        use_weights: false,
        ..edge_bevel_options(0.3, &listed)
    };
    assert!(
        edge_weight_index(&gate_off).is_none(),
        "gate off indexes nothing"
    );
    let measure = EdgeMeasure::plain(0.3);
    assert_eq!(measure.weight(along_x), 1.0);
    assert!(!measure.reads_weights());

    let index = edge_weight_index(&edge_bevel_options(0.3, &listed)).expect("gate on");
    let measure = EdgeMeasure::plain(0.3).with_edge_weights(Some(&index));
    assert_eq!(measure.weight(along_x), 0.5, "first listing wins");
    assert_eq!(measure.weight(along_y), 1.5, "stored, unclamped");
    assert_eq!(measure.weight(along_z), 0.0, "unlisted edge under the gate");

    let [endpoint, _] = mesh.edge_vert_keys(along_y);
    assert_eq!(
        mesh.edge_end_offsets(along_y, endpoint, along_x, along_z, measure),
        SideOffsets::both(0.3 * 1.5),
        "both sides scale by the weight",
    );
}

/// §8.7.7.1 on one isolated cube edge: gate off ignores the slice, a stored `0.5` halves the
/// strip, and an unlisted edge under the gate is still beveled — same counts — with every
/// strip vert on the endpoint it replaces.
#[test]
fn edge_weight_isolated_edge_gate_cases() {
    let edge_of = |mesh: &LoopMesh| {
        cube_edge(
            mesh,
            Vec3::new(1.0, -1.0, -1.0),
            Vec3::new(-1.0, -1.0, -1.0),
        )
    };
    let bevel = |use_weights: bool, weight: Option<f32>| {
        let mut mesh = LoopMesh::new();
        mesh_add_cube(&mut mesh);
        let edge = edge_of(&mesh);
        let weights: Vec<(EdgeKey, f32)> = weight.map(|w| (edge, w)).into_iter().collect();
        let result = mesh.bevel(
            &[edge.into()],
            BevelOptions {
                use_weights,
                ..edge_bevel_options(0.5, &weights)
            },
        );
        mesh.validate_topology();
        let distances: Vec<f32> = result
            .verts
            .iter()
            .map(|&vert| {
                let position = mesh.vertex_position(vert);
                Vec2::new(position.y + 1.0, position.z + 1.0).length()
            })
            .collect();
        (counts(&mesh), distances)
    };

    let (full_counts, full) = bevel(true, Some(1.0));
    assert_eq!(full.len(), 4);
    assert!(full.iter().all(|&d| (d - 0.5).abs() < 1.0e-5));

    let (_, off) = bevel(false, Some(0.5));
    assert!(
        off.iter().all(|&d| (d - 0.5).abs() < 1.0e-5),
        "gate off: {off:?}"
    );

    let (_, half) = bevel(true, Some(0.5));
    assert!(
        half.iter().all(|&d| (d - 0.25).abs() < 1.0e-5),
        "stored 0.5: {half:?}"
    );

    let (zero_counts, zero) = bevel(true, None);
    assert_eq!(
        zero_counts, full_counts,
        "a zero-weight edge keeps the topology"
    );
    assert_eq!(zero.len(), 4);
    assert!(zero.iter().all(|&d| d == 0.0), "zero-width strip: {zero:?}");
}

/// §8.7.7.2 / §8.7.7.3 at a box corner whose three edges carry distinct weights: in each
/// rectangular sector the boundvert is `v + o · (w_b · unit(a) + w_a · unit(b))` under
/// `OFFSET`, and `v + (offset/100) · (w_b · vec(a) + w_a · vec(b))` under `PERCENT` — each
/// edge's vector scaled by the *other* edge's weight.
#[test]
fn edge_weight_distinct_junction_scales_each_edge_by_the_other_weight() {
    let half = Vec3::new(2.0, 1.5, 1.0);
    let vectors = [
        Vec3::new(-4.0, 0.0, 0.0),
        Vec3::new(0.0, 3.0, 0.0),
        Vec3::new(0.0, 0.0, 2.0),
    ];
    let weight_values = [1.0, 0.6, 0.3];
    for (offset_type, offset) in [
        (BevelOffsetType::Offset, 0.3),
        (BevelOffsetType::Percent, 20.0),
    ] {
        let (mut mesh, corner, edges) = box_corner(half);
        let weights: Vec<(EdgeKey, f32)> = edges.into_iter().zip(weight_values).collect();
        let geom: Vec<GeomKey> = edges.iter().map(|&edge| edge.into()).collect();
        let result = mesh.bevel(
            &geom,
            BevelOptions {
                offset_type,
                ..edge_bevel_options(offset, &weights)
            },
        );
        mesh.validate_topology();
        for (a, b) in [(0, 1), (1, 2), (2, 0)] {
            let step = |index: usize| match offset_type {
                BevelOffsetType::Percent => vectors[index] * (offset / 100.0),
                _ => vectors[index].normalize() * offset,
            };
            let boundvert = corner + step(a) * weight_values[b] + step(b) * weight_values[a];
            assert_eq!(
                result_has_vert_near(&mesh, &result, boundvert),
                1,
                "{offset_type:?}: boundvert at {boundvert:?}",
            );
        }
    }
}

/// §8.7.7.5's worked guard: on the `(1, 1, 0.25)` cuboid with corner `0`'s edges at `1.0`,
/// `0.5` and `0.0` (the short `+z` edge), the meet beside `{0,1}` runs past vertex `4` and
/// snaps onto it, the meet beside `{0,3}` stands on `{0,4}`, and the zero-width terminal at
/// `4` puts two more verts there. The counts are the all-`1.0` bevel's.
#[test]
fn edge_weight_zero_edge_snaps_junction_meet_onto_its_far_end() {
    let half = Vec3::new(1.0, 1.0, 0.25);
    let bevel = |weight_values: [f32; 3]| {
        let (mut mesh, _, edges) = box_corner(half);
        let weights: Vec<(EdgeKey, f32)> = edges.into_iter().zip(weight_values).collect();
        let geom: Vec<GeomKey> = edges.iter().map(|&edge| edge.into()).collect();
        let result = mesh.bevel(&geom, edge_bevel_options(0.6, &weights));
        mesh.validate_topology();
        (mesh, result)
    };

    let (mesh, result) = bevel([1.0, 0.5, 0.0]);
    let vertex_4 = Vec3::new(1.0, -1.0, 0.25);
    assert_eq!(
        result_has_vert_near(&mesh, &result, vertex_4),
        3,
        "snapped meet plus the zero-width terminal's two verts",
    );
    assert_eq!(
        result_has_vert_near(&mesh, &result, Vec3::new(1.0, -1.0, 0.05)),
        1,
        "the meet beside {{0,3}} stands on {{0,4}}",
    );
    assert_eq!(
        result_has_vert_near(&mesh, &result, Vec3::new(0.7, -0.4, -0.25)),
        1,
        "the meet between the two weighted edges",
    );

    let (full, _) = bevel([1.0, 1.0, 1.0]);
    assert_eq!(counts(&mesh), counts(&full));
}

/// §8.7.7.5 at `segments = 2`: zero-weight edges collapse their profiles onto points
/// without dropping the edge or producing a non-finite position.
#[test]
fn edge_weight_zero_edges_multisegment_stay_finite() {
    for (weight_values, vmesh_method) in [
        ([1.0, 0.5, 0.0], BevelVmeshMethod::Adj),
        ([1.0, 0.5, 0.0], BevelVmeshMethod::Cutoff),
        ([0.0, 0.0, 0.0], BevelVmeshMethod::Adj),
    ] {
        let (mut mesh, _, edges) = box_corner(Vec3::new(1.0, 1.0, 0.25));
        let weights: Vec<(EdgeKey, f32)> = edges.into_iter().zip(weight_values).collect();
        let geom: Vec<GeomKey> = edges.iter().map(|&edge| edge.into()).collect();
        let result = mesh.bevel(
            &geom,
            BevelOptions {
                segments: 2,
                vmesh_method,
                ..edge_bevel_options(0.2, &weights)
            },
        );
        mesh.validate_topology();
        assert!(!result.faces.is_empty(), "{weight_values:?}: still beveled");
        for vert in mesh.vert_keys() {
            assert!(
                mesh.vertex_position(vert).is_finite(),
                "{weight_values:?} {vmesh_method:?}: non-finite vertex",
            );
        }
    }
}

/// §8.7.7.7: one weight `w` on every beveled edge is the unweighted bevel at `offset · w`, at
/// one segment and at two.
#[test]
fn edge_weight_uniform_equals_scaled_offset() {
    let half = Vec3::new(2.0, 1.5, 1.0);
    for segments in [1, 2] {
        let (mut weighted, _, edges) = box_corner(half);
        let weights: Vec<(EdgeKey, f32)> = edges.iter().map(|&edge| (edge, 0.6)).collect();
        let geom: Vec<GeomKey> = edges.iter().map(|&edge| edge.into()).collect();
        weighted.bevel(
            &geom,
            BevelOptions {
                segments,
                ..edge_bevel_options(0.2, &weights)
            },
        );

        let (mut scaled, _, edges) = box_corner(half);
        let geom: Vec<GeomKey> = edges.iter().map(|&edge| edge.into()).collect();
        scaled.bevel(
            &geom,
            BevelOptions {
                offset: 0.12,
                segments,
                affect: BevelAffect::Edges,
                ..Default::default()
            },
        );
        assert_eq!(counts(&weighted), counts(&scaled), "segments = {segments}");
        assert!(
            positions_multiset_eq(&weighted, &scaled, 1.0e-5),
            "segments = {segments}: weight 0.6 at 0.2 equals 0.12",
        );
    }
}

/// §8.7.7.6: the tri-corner clause compares weighted left offsets, so distinct weights fail
/// it even under `OFFSET`, while one shared weight keeps it.
#[test]
fn edge_weight_distinct_weights_fail_the_tri_corner_clause() {
    let (mesh, corner_position, edges) = box_corner(Vec3::ONE);
    let corner = vert_at(&mesh, corner_position);
    let is_beveled = |edge: EdgeKey| edges.contains(&edge);
    let corners = mesh.vertex_bevel_corner_ring(corner, &is_beveled);
    let sectors = sector_split(&corners, &is_beveled);

    let agree = |weight_values: [f32; 3]| {
        let index: HashMap<EdgeKey, f32> = edges.into_iter().zip(weight_values).collect();
        let measure = EdgeMeasure::plain(0.3).with_edge_weights(Some(&index));
        mesh.junction_left_offsets_agree(corner, &corners, &sectors, measure)
    };
    assert!(agree([0.7, 0.7, 0.7]));
    assert!(!agree([1.0, 0.7, 0.7]));
}

/// §8.7.7.4 on the irregular apex: where `loop_slide` fires, `PERCENT` slides each boundvert
/// `w̄ · offset / 100` of its leg, `w̄` the mean of the two flanking weights, while
/// `ABSOLUTE` slides the raw `offset` whatever the weights.
#[test]
fn edge_weight_loop_slide_percent_takes_the_mean_and_absolute_ignores_it() {
    for (offset_type, offset) in [
        (BevelOffsetType::Percent, 15.0),
        (BevelOffsetType::Absolute, 0.3),
    ] {
        let (mut mesh, apex, spokes, [e01, e03]) = irregular_apex_junction();
        let apex_position = mesh.vertex_position(apex);
        let legs = [spokes[1], spokes[3]].map(|leg| mesh.vertex_position(leg) - apex_position);
        let weights = [(e01, 1.0), (e03, 0.4)];
        let result = mesh.bevel(
            &[e01.into(), e03.into()],
            BevelOptions {
                offset_type,
                loop_slide: true,
                ..edge_bevel_options(offset, &weights)
            },
        );
        mesh.validate_topology();
        for leg in legs {
            let slid = match offset_type {
                BevelOffsetType::Percent => apex_position + leg * (0.7 * offset / 100.0),
                _ => apex_position + leg.normalize() * offset,
            };
            assert_eq!(
                result_has_vert_near(&mesh, &result, slid),
                1,
                "{offset_type:?}: slid boundvert at {slid:?}",
            );
        }
    }
}

/// §8.7.1: the vertex layer is inert in edge mode.
#[test]
fn edge_weight_vertex_weights_are_inert_in_edge_mode() {
    let half = Vec3::new(2.0, 1.5, 1.0);
    let bevel = |with_vertex_weights: bool| {
        let (mut mesh, _, edges) = box_corner(half);
        let edge_weights: Vec<(EdgeKey, f32)> = edges.into_iter().zip([1.0, 0.6, 0.3]).collect();
        let vert_weights: Vec<(VertexKey, f32)> = if with_vertex_weights {
            mesh.vert_keys()
                .into_iter()
                .map(|vert| (vert, 0.1))
                .collect()
        } else {
            Vec::new()
        };
        let geom: Vec<GeomKey> = edges.iter().map(|&edge| edge.into()).collect();
        mesh.bevel(
            &geom,
            BevelOptions {
                vert_weights: &vert_weights,
                ..edge_bevel_options(0.3, &edge_weights)
            },
        );
        mesh
    };
    let with = bevel(true);
    let without = bevel(false);
    assert!(positions_multiset_eq(&with, &without, f32::MIN_POSITIVE));
}
