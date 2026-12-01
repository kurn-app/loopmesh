//! BEVEL.md §7.9: `offset_type` in edge mode — the per-side offsets each mode gives a
//! beveled edge, and the placements that read them.

use super::*;

const SQRT_2: f32 = std::f32::consts::SQRT_2;
const PI: f32 = std::f32::consts::PI;

fn assert_near(actual: f32, expected: f32, what: &str) {
    assert!(
        (actual - expected).abs() < 1.0e-5,
        "{what}: expected {expected}, got {actual}",
    );
}

fn never() -> f32 {
    panic!("this mode does not read that quantity")
}

/// §7.9.1's table: `WIDTH` divides by `2·sin(θ/2)`, `DEPTH` by `cos(θ/2)`, and each takes
/// `0.01·offset` where its divisor falls under `1e-6` — `WIDTH` on antiparallel normals,
/// `DEPTH` on a flat edge, whose single-precision `π` leaves `cos(θ/2)` at about `−4e-8`.
#[test]
fn edge_offset_type_dihedral_modes_follow_the_table_and_fall_back() {
    let offset = 0.5;
    let width = |theta: f32| dihedral_edge_offset(BevelOffsetType::Width, offset, theta);
    let depth = |theta: f32| dihedral_edge_offset(BevelOffsetType::Depth, offset, theta);

    assert_near(width(PI), offset / 2.0, "WIDTH, flat");
    assert_near(width(PI / 2.0), offset / SQRT_2, "WIDTH, cube edge");
    assert_near(
        width(PI / 3.0),
        offset,
        "WIDTH, 60° fold coincides with OFFSET",
    );
    assert_eq!(
        width(0.0),
        0.01 * offset,
        "WIDTH falls back on antiparallel normals"
    );

    assert_eq!(depth(PI), 0.01 * offset, "DEPTH falls back on a flat edge");
    assert_near(depth(PI / 2.0), offset * SQRT_2, "DEPTH, cube edge");
    assert_near(
        depth(PI / 3.0),
        2.0 * offset / 3.0_f32.sqrt(),
        "DEPTH, 60° fold",
    );
    assert_eq!(
        depth(0.0),
        offset,
        "DEPTH on antiparallel normals coincides with OFFSET"
    );

    // The worked sheared-cuboid edge: `θ_E = 78.690°` at `offset = 0.2`.
    let theta = 78.690_f32.to_radians();
    assert_near(
        dihedral_edge_offset(BevelOffsetType::Width, 0.2, theta),
        0.157731,
        "WIDTH, sheared edge",
    );
    assert_near(
        dihedral_edge_offset(BevelOffsetType::Depth, 0.2, theta),
        0.258618,
        "DEPTH, sheared edge",
    );
}

/// §7.9.1: only `PERCENT` splits the sides — left reads the spoke before the edge, right the
/// spoke after it — and each mode asks for only the quantity it measures.
#[test]
fn edge_offset_type_side_offsets_per_mode() {
    let measure = |offset_type| EdgeMeasure::new(offset_type, 20.0);

    let percent = edge_end_side_offsets(measure(BevelOffsetType::Percent), never, || 1.5, || 1.0);
    assert_near(percent.left, 0.3, "PERCENT left reads the spoke before");
    assert_near(percent.right, 0.2, "PERCENT right reads the spoke after");

    for offset_type in [BevelOffsetType::Offset, BevelOffsetType::Absolute] {
        let sides = edge_end_side_offsets(measure(offset_type), never, never, never);
        assert_eq!(
            sides,
            SideOffsets::both(20.0),
            "{offset_type:?} carries the raw offset"
        );
    }

    let width = edge_end_side_offsets(measure(BevelOffsetType::Width), || PI / 2.0, never, never);
    assert_eq!(width.left, width.right, "WIDTH gives one number per edge");
    assert_near(width.left, 20.0 / SQRT_2, "WIDTH at a right-angled edge");
}

/// §7.9.1's dihedral, read off the mesh: a cube edge is `π/2`, the shared edge of two flat
/// quads `π` (so `DEPTH` falls back there), and the same pair wound against each other `0`
/// (so `WIDTH` falls back and `DEPTH` coincides with `OFFSET`).
#[test]
fn edge_offset_type_dihedral_from_the_mesh() {
    let mut cube = LoopMesh::new();
    mesh_add_cube(&mut cube);
    let cube_edge = cube_edge(
        &cube,
        Vec3::new(1.0, -1.0, -1.0),
        Vec3::new(-1.0, -1.0, -1.0),
    );
    assert_near(cube.edge_dihedral(cube_edge), PI / 2.0, "cube edge");

    let (flat, shared) = two_quad_strip();
    assert_eq!(
        flat.edge_dihedral(shared),
        PI,
        "flat edge reads single-precision π"
    );
    let [endpoint, _] = flat.edge_vert_keys(shared);
    let depth = flat.edge_end_offsets(
        shared,
        endpoint,
        shared,
        shared,
        EdgeMeasure::new(BevelOffsetType::Depth, 0.4),
    );
    assert_eq!(
        depth,
        SideOffsets::both(0.01 * 0.4),
        "DEPTH fallback on the flat edge"
    );

    let mut folded = LoopMesh::new();
    let corner = |x: f32, y: f32| Vec3::new(x, y, 0.0);
    let a = folded.create_vertex(corner(-2.0, -1.0));
    let b = folded.create_vertex(corner(0.0, -1.0));
    let c = folded.create_vertex(corner(2.0, -1.0));
    let d = folded.create_vertex(corner(2.0, 1.0));
    let e = folded.create_vertex(corner(0.0, 1.0));
    let f = folded.create_vertex(corner(-2.0, 1.0));
    folded.face_create_verts(&[a, b, e, f], FaceCreateFlags::NONE);
    folded.face_create_verts(&[b, e, d, c], FaceCreateFlags::NONE);
    let against = folded.query_edge_exists(b, e).expect("the shared edge");
    assert_eq!(folded.edge_dihedral(against), 0.0, "antiparallel normals");
    let sides = |offset_type| {
        folded.edge_end_offsets(
            against,
            b,
            against,
            against,
            EdgeMeasure::new(offset_type, 0.4),
        )
    };
    assert_eq!(sides(BevelOffsetType::Width), SideOffsets::both(0.01 * 0.4));
    assert_eq!(sides(BevelOffsetType::Depth), SideOffsets::both(0.4));
}

/// §7.9.1's cube-edge example: at `offset = 0.5` the strip verts of edge `{0, 1}` sit
/// `0.35355` from the edge under `WIDTH` and `0.70711` under `DEPTH`.
#[test]
fn edge_offset_type_width_and_depth_rescale_the_cube_edge_strip() {
    for (offset_type, expected) in [
        (BevelOffsetType::Offset, 0.5),
        (BevelOffsetType::Width, 0.5 / SQRT_2),
        (BevelOffsetType::Depth, 0.5 * SQRT_2),
    ] {
        let mut mesh = LoopMesh::new();
        mesh_add_cube(&mut mesh);
        let edge = cube_edge(
            &mesh,
            Vec3::new(1.0, -1.0, -1.0),
            Vec3::new(-1.0, -1.0, -1.0),
        );
        let result = mesh.bevel(
            &[edge.into()],
            BevelOptions {
                offset: 0.5,
                offset_type,
                affect: BevelAffect::Edges,
                ..Default::default()
            },
        );
        assert_eq!(result.verts.len(), 4, "{offset_type:?}: four strip verts");
        for &vert in &result.verts {
            let position = mesh.vertex_position(vert);
            // Distance from the edge's line, the x axis through (·, −1, −1).
            let distance = Vec2::new(position.y + 1.0, position.z + 1.0).length();
            assert_near(distance, expected, &format!("{offset_type:?} strip vert"));
        }
        mesh.validate_topology();
    }
}

/// §7.9.3 at a terminal: under `PERCENT` each strip vert slides the same fraction along its
/// own leg, and under `ABSOLUTE` the raw offset along it — on a flat terminal whose two legs
/// differ in length, where the `OFFSET` leg meet would put both one offset off the edge.
#[test]
fn edge_offset_type_length_modes_slide_terminal_strip_verts_along_their_legs() {
    let corner = |x: f32, y: f32| Vec3::new(x, y, 0.0);
    let build = || {
        let mut mesh = LoopMesh::new();
        let a = mesh.create_vertex(corner(-1.0, -1.0));
        let b = mesh.create_vertex(corner(0.0, -1.0));
        let c = mesh.create_vertex(corner(3.0, -1.0));
        let d = mesh.create_vertex(corner(3.0, 1.0));
        let e = mesh.create_vertex(corner(0.0, 1.0));
        let f = mesh.create_vertex(corner(-1.0, 1.0));
        mesh.face_create_verts(&[a, b, e, f], FaceCreateFlags::NONE);
        mesh.face_create_verts(&[b, c, d, e], FaceCreateFlags::NONE);
        let shared = mesh.query_edge_exists(b, e).expect("the shared edge");
        (mesh, shared)
    };

    for (offset_type, offset, expected) in [
        (
            BevelOffsetType::Percent,
            20.0,
            [
                corner(-0.2, -1.0),
                corner(0.6, -1.0),
                corner(-0.2, 1.0),
                corner(0.6, 1.0),
            ],
        ),
        (
            BevelOffsetType::Absolute,
            0.5,
            [
                corner(-0.5, -1.0),
                corner(0.5, -1.0),
                corner(-0.5, 1.0),
                corner(0.5, 1.0),
            ],
        ),
    ] {
        let (mut mesh, shared) = build();
        let result = mesh.bevel(
            &[shared.into()],
            BevelOptions {
                offset,
                offset_type,
                affect: BevelAffect::Edges,
                ..Default::default()
            },
        );
        for position in expected {
            assert_eq!(
                result_has_vert_near(&mesh, &result, position),
                1,
                "{offset_type:?}: a strip vert at {position:?}",
            );
        }
        mesh.validate_topology();
    }
}

/// §7.9.3 at a junction: on a box corner every sector is one rectangle, so the chords meet at
/// `v + (offset/100)·(vec(g) + vec(h))` under `PERCENT` — a fraction of each edge's own length,
/// unlike `OFFSET`. Under `ABSOLUTE` every slid edge leaves square in a planar face, so the
/// corner coincides with `OFFSET` (§7.9.1).
#[test]
fn edge_offset_type_length_modes_meet_sliding_chords_at_a_box_corner() {
    let half = Vec3::new(2.0, 1.5, 1.0);
    let build = || {
        let mut mesh = LoopMesh::new();
        mesh_add_cube(&mut mesh);
        for vert in mesh.vert_keys() {
            let position = mesh.vertex_position(vert);
            mesh.set_vertex_position(vert, position * half);
        }
        let corner = Vec3::new(1.0, -1.0, -1.0) * half;
        let corner_vert = vert_at(&mesh, corner);
        let edges: Vec<GeomKey> = mesh
            .iter_disk_edges(corner_vert)
            .collect::<Vec<_>>()
            .into_iter()
            .map(GeomKey::from)
            .collect();
        (mesh, edges, corner)
    };
    let bevel = |offset_type, offset| {
        let (mut mesh, edges, corner) = build();
        let result = mesh.bevel(
            &edges,
            BevelOptions {
                offset,
                offset_type,
                affect: BevelAffect::Edges,
                ..Default::default()
            },
        );
        mesh.validate_topology();
        (mesh, result, corner)
    };

    let (mesh, result, corner) = bevel(BevelOffsetType::Percent, 20.0);
    let along_x = Vec3::new(-4.0, 0.0, 0.0);
    let along_y = Vec3::new(0.0, 3.0, 0.0);
    let along_z = Vec3::new(0.0, 0.0, 2.0);
    for (g, h) in [(along_x, along_y), (along_y, along_z), (along_z, along_x)] {
        let boundvert = corner + 0.2 * (g + h);
        assert_eq!(
            result_has_vert_near(&mesh, &result, boundvert),
            1,
            "PERCENT boundvert at {boundvert:?}",
        );
    }

    let (absolute, _, _) = bevel(BevelOffsetType::Absolute, 0.3);
    let (offset, _, _) = bevel(BevelOffsetType::Offset, 0.3);
    assert!(
        positions_multiset_eq(&absolute, &offset, 1.0e-6),
        "ABSOLUTE coincides with OFFSET on a box",
    );
}

/// §7.9.4: under `WIDTH` the box corner's three edges keep their right-angled dihedrals, so
/// the equal-offset clause holds; `PERCENT` reads predecessor spokes of three lengths, so it
/// fails and the corner leaves the tri-corner family.
#[test]
fn edge_offset_type_tri_corner_clause_compares_left_offsets() {
    let mut mesh = LoopMesh::new();
    mesh_add_cube(&mut mesh);
    let half = Vec3::new(2.0, 1.5, 1.0);
    for vert in mesh.vert_keys() {
        let position = mesh.vertex_position(vert);
        mesh.set_vertex_position(vert, position * half);
    }
    let corner = vert_at(&mesh, Vec3::new(1.0, -1.0, -1.0) * half);
    let spokes: Vec<EdgeKey> = mesh.iter_disk_edges(corner).collect();
    let is_beveled = |edge: EdgeKey| spokes.contains(&edge);
    let corners = mesh.vertex_bevel_corner_ring(corner, &is_beveled);
    let sectors = sector_split(&corners, &is_beveled);
    assert_eq!(sectors.len(), 3);

    let agree = |offset_type, offset| {
        mesh.junction_left_offsets_agree(
            corner,
            &corners,
            &sectors,
            EdgeMeasure::new(offset_type, offset),
        )
    };
    assert!(agree(BevelOffsetType::Offset, 0.3));
    assert!(
        agree(BevelOffsetType::Width, 0.3),
        "three right-angled dihedrals"
    );
    assert!(
        !agree(BevelOffsetType::Percent, 20.0),
        "spokes of length 4, 3 and 2"
    );
}

/// §7.6.4.3 with per-edge specs (§7.9.2): the apex offsets reduce to the uniform closed form
/// when the specs agree, and otherwise zero the least-squares gradient of §7.6.4.2's chain.
#[test]
fn edge_offset_type_reconciled_apex_offsets_generalise_the_closed_form() {
    let r = 1.3_f32;
    let (o1, o2) = reconciled_apex_offsets(0.5, 0.5, r);
    assert_near(o1, 0.5 * (1.0 + r) / (1.0 + r * r), "uniform o1");
    assert_near(o2, r * o1, "uniform o2");

    let (spec_g, spec_h) = (0.4_f32, 0.7_f32);
    let (o1, o2) = reconciled_apex_offsets(spec_g, spec_h, r);
    assert_near(o2, r * o1, "o2 is slaved to o1");
    // With each far end at its damped optimum, the remaining gradient in `o1` is
    // proportional to `r·(r·o1 − spec_h) + (o1 − spec_g)`.
    assert_near(
        r * (r * o1 - spec_h) + (o1 - spec_g),
        0.0,
        "normal equation",
    );
}

/// The per-call dihedral table: built only under `WIDTH` / `DEPTH`, and read by
/// `edge_end_offsets` in place of measuring the edge again.
#[test]
fn edge_offset_type_dihedral_table_is_measured_once_and_only_for_angle_modes() {
    let mut mesh = LoopMesh::new();
    mesh_add_cube(&mut mesh);
    let edge = cube_edge(
        &mesh,
        Vec3::new(1.0, -1.0, -1.0),
        Vec3::new(-1.0, -1.0, -1.0),
    );
    for offset_type in [
        BevelOffsetType::Offset,
        BevelOffsetType::Percent,
        BevelOffsetType::Absolute,
    ] {
        assert!(
            mesh.dihedral_edge_offsets(&[edge], offset_type, 0.5)
                .is_empty(),
            "{offset_type:?} measures no dihedral",
        );
    }
    let table = mesh.dihedral_edge_offsets(&[edge], BevelOffsetType::Width, 0.5);
    assert_near(table[&edge], 0.5 / SQRT_2, "WIDTH table entry");

    // A planted entry proves the table, not a fresh measurement, answers.
    let planted: HashMap<EdgeKey, f32> = [(edge, 0.123)].into_iter().collect();
    let measure = EdgeMeasure::with_edge_offsets(BevelOffsetType::Width, 0.5, &planted);
    let [endpoint, _] = mesh.edge_vert_keys(edge);
    assert_eq!(
        mesh.edge_end_offsets(edge, endpoint, edge, edge, measure),
        SideOffsets::both(0.123),
    );
}
