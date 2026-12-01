//! BEVEL.md §7.10: `clamp_overlap` in edge mode — one global limit from the visits of every
//! face-bearing spoke around the beveled edges' endpoints, and the bevel built at it.

use super::*;

/// The cube's corner `index`, in `mesh_add_cube`'s numbering, on the sheared cuboid of
/// BEVEL.md §7.10.5: half-extents `[1, 0.75, 0.5]`, the `+z` corners shifted by `(0.3, 0.2)`.
fn sheared_corner(index: usize) -> Vec3 {
    const CUBE: [[f32; 3]; 8] = [
        [1.0, -1.0, -1.0],
        [-1.0, -1.0, -1.0],
        [-1.0, 1.0, -1.0],
        [1.0, 1.0, -1.0],
        [1.0, -1.0, 1.0],
        [-1.0, -1.0, 1.0],
        [-1.0, 1.0, 1.0],
        [1.0, 1.0, 1.0],
    ];
    sheared(Vec3::from(CUBE[index]))
}

fn sheared(cube_position: Vec3) -> Vec3 {
    let shear = if cube_position.z > 0.0 {
        Vec3::new(0.3, 0.2, 0.0)
    } else {
        Vec3::ZERO
    };
    cube_position * Vec3::new(1.0, 0.75, 0.5) + shear
}

fn sheared_cuboid() -> LoopMesh {
    let mut mesh = LoopMesh::new();
    mesh_add_cube(&mut mesh);
    for vert in mesh.vert_keys() {
        let position = mesh.vertex_position(vert);
        mesh.set_vertex_position(vert, sheared(position));
    }
    mesh
}

fn sheared_edges(mesh: &LoopMesh, pairs: &[(usize, usize)]) -> Vec<GeomKey> {
    pairs
        .iter()
        .map(|&(a, b)| cube_edge(mesh, sheared_corner(a), sheared_corner(b)).into())
        .collect()
}

const ISOLATED_EDGE: [(usize, usize); 1] = [(6, 7)];
const CORNER_ZERO: [(usize, usize); 3] = [(0, 1), (0, 3), (0, 4)];
const MINUS_Z_LOOP: [(usize, usize); 4] = [(0, 1), (1, 2), (2, 3), (3, 0)];
const OPPOSITE_PAIR: [(usize, usize); 2] = [(0, 4), (1, 5)];

fn clamped(offset: f32, offset_type: BevelOffsetType) -> BevelOptions<'static> {
    BevelOptions {
        offset,
        offset_type,
        affect: BevelAffect::Edges,
        clamp_overlap: true,
        ..Default::default()
    }
}

fn sheared_limit(pairs: &[(usize, usize)], options: BevelOptions) -> f32 {
    let mesh = sheared_cuboid();
    let geom = sheared_edges(&mesh, pairs);
    mesh.edge_overlap_limit(&geom, &options)
}

fn assert_limit(actual: f32, expected: f32, what: &str) {
    assert!(
        (actual - expected).abs() < 1.0e-5,
        "{what}: expected limit {expected}, got {actual}",
    );
}

fn beveled_sheared(pairs: &[(usize, usize)], options: BevelOptions) -> LoopMesh {
    let mut mesh = sheared_cuboid();
    let geom = sheared_edges(&mesh, pairs);
    mesh.bevel(&geom, options);
    mesh
}

/// §7.10.5: the isolated edge `{6, 7}` is a terminal at both ends, limited by its slide along
/// the unbeveled leg `{2, 6}` to `2`'s distance from its line. The limit follows the mode's
/// per-edge offset (§7.10.4) and the weight inside it.
#[test]
fn edge_clamp_terminal_limit_is_the_leg_far_end_distance() {
    assert_limit(
        sheared_limit(&ISOLATED_EDGE, clamped(1.2, BevelOffsetType::Offset)),
        1.019804,
        "OFFSET",
    );
    assert_limit(
        sheared_limit(&ISOLATED_EDGE, clamped(1.4, BevelOffsetType::Width)),
        1.293090,
        "WIDTH",
    );
    assert_limit(
        sheared_limit(&ISOLATED_EDGE, clamped(0.9, BevelOffsetType::Depth)),
        0.788658,
        "DEPTH",
    );
    assert_eq!(
        sheared_limit(&ISOLATED_EDGE, clamped(1.15, BevelOffsetType::Width)),
        1.15,
        "WIDTH at 1.15 is unclamped where OFFSET clamps",
    );

    let mesh = sheared_cuboid();
    let edge = cube_edge(&mesh, sheared_corner(6), sheared_corner(7));
    let weights = [(edge, 0.5)];
    let weighted = BevelOptions {
        use_weights: true,
        edge_weights: &weights,
        ..clamped(2.5, BevelOffsetType::Offset)
    };
    assert_limit(
        mesh.edge_overlap_limit(&[edge.into()], &weighted),
        2.039610,
        "weight 0.5 doubles the limit",
    );
}

/// §7.10.5: corner `0`'s three-edge junction limits at its terminals' slides, the `−z` face
/// loop at `{1, 2}`'s corner reach between two beveled neighbours, and the opposite pair at the
/// corner reach of the unbeveled `{4, 5}` between them.
#[test]
fn edge_clamp_junction_limits() {
    assert_limit(
        sheared_limit(&CORNER_ZERO, clamped(1.2, BevelOffsetType::Offset)),
        1.019804,
        "corner 0",
    );
    assert_limit(
        sheared_limit(&MINUS_Z_LOOP, clamped(0.9, BevelOffsetType::Offset)),
        0.75,
        "−z face loop",
    );
    assert_limit(
        sheared_limit(&OPPOSITE_PAIR, clamped(1.2, BevelOffsetType::Offset)),
        0.959355,
        "opposite pair",
    );
}

/// §7.10.3: `PERCENT` and `ABSOLUTE` limit only a spoke between two beveled face neighbours,
/// at `50` and half its length, reading no weight. Corner `0`'s junction has no such spoke and
/// never clamps.
#[test]
fn edge_clamp_length_modes_limit_only_between_beveled_neighbours() {
    assert_eq!(
        sheared_limit(&CORNER_ZERO, clamped(90.0, BevelOffsetType::Percent)),
        90.0,
        "PERCENT junction",
    );
    assert_eq!(
        sheared_limit(&CORNER_ZERO, clamped(2.0, BevelOffsetType::Absolute)),
        2.0,
        "ABSOLUTE junction",
    );
    assert_limit(
        sheared_limit(&OPPOSITE_PAIR, clamped(1.2, BevelOffsetType::Absolute)),
        1.0,
        "ABSOLUTE opposite pair",
    );
    assert_eq!(
        sheared_limit(&OPPOSITE_PAIR, clamped(0.98, BevelOffsetType::Absolute)),
        0.98,
        "ABSOLUTE at 0.98 is unclamped where OFFSET clamps",
    );
    assert_eq!(
        sheared_limit(&MINUS_Z_LOOP, clamped(60.0, BevelOffsetType::Percent)),
        50.0,
        "PERCENT face loop",
    );

    let mesh = sheared_cuboid();
    let geom = sheared_edges(&mesh, &OPPOSITE_PAIR);
    let weights: Vec<(EdgeKey, f32)> = geom
        .iter()
        .map(|&entry| match entry {
            GeomKey::Edge(edge) => (edge, 0.5),
            _ => unreachable!(),
        })
        .collect();
    let weighted = BevelOptions {
        use_weights: true,
        edge_weights: &weights,
        ..clamped(60.0, BevelOffsetType::Percent)
    };
    assert_eq!(
        mesh.edge_overlap_limit(&geom, &weighted),
        50.0,
        "weighted PERCENT clamps on the raw offset",
    );
}

/// §7.10.2: a clamped bevel is the unclamped one at the limit, at either segment count; below
/// the limit the flag changes nothing.
#[test]
fn edge_clamp_builds_the_unclamped_bevel_at_the_limit() {
    for (pairs, offset, limit) in [
        (&ISOLATED_EDGE[..], 1.2, 1.019804),
        (&MINUS_Z_LOOP[..], 0.9, 0.75),
        (&CORNER_ZERO[..], 1.2, 1.019804),
    ] {
        for segments in [1, 2] {
            let with_segments = |options: BevelOptions<'static>| BevelOptions {
                segments,
                ..options
            };
            let clamped_mesh = beveled_sheared(
                pairs,
                with_segments(clamped(offset, BevelOffsetType::Offset)),
            );
            let unclamped = |offset| {
                beveled_sheared(
                    pairs,
                    with_segments(BevelOptions {
                        clamp_overlap: false,
                        ..clamped(offset, BevelOffsetType::Offset)
                    }),
                )
            };
            let case = format!("{pairs:?} at {offset}, segments {segments}");
            assert!(
                faces_match(&clamped_mesh, &unclamped(limit), 1.0e-4),
                "{case}: clamped differs from the bevel at the limit",
            );
            assert!(
                !faces_match(&clamped_mesh, &unclamped(offset), 1.0e-4),
                "{case}: the clamp did not change the bevel",
            );
        }
    }

    let small = clamped(0.2, BevelOffsetType::Offset);
    let unclamped_small = BevelOptions {
        clamp_overlap: false,
        ..small
    };
    assert!(
        faces_match(
            &beveled_sheared(&CORNER_ZERO, small),
            &beveled_sheared(&CORNER_ZERO, unclamped_small),
            1.0e-7,
        ),
        "below the limit the clamp changes nothing",
    );
}

/// Two quads sharing the beveled edge `{0, 1}`, one leg at `1` running on from it with a turn
/// of `turn` radians, in the quad on the side of the leg before the edge in `1`'s disk walk
/// (`leg_before`) or after it. Returns the mesh and the beveled edge.
fn shallow_leg_quad_pair(turn: f32, leg_before: bool) -> (LoopMesh, EdgeKey) {
    let mut mesh = LoopMesh::new();
    let side = if leg_before { 1.0 } else { -1.0 };
    let start = mesh.create_vertex(Vec3::ZERO);
    let end = mesh.create_vertex(Vec3::X);
    let shallow = mesh.create_vertex(Vec3::new(1.0 + turn.cos(), side * turn.sin(), 0.0));
    let shallow_back = mesh.create_vertex(Vec3::new(0.0, side, 0.0));
    let square = mesh.create_vertex(Vec3::new(1.0, -side, 0.0));
    let square_back = mesh.create_vertex(Vec3::new(0.0, -side, 0.0));
    if leg_before {
        mesh.face_create_verts(&[start, end, shallow, shallow_back], FaceCreateFlags::NONE);
        mesh.face_create_verts(&[end, start, square_back, square], FaceCreateFlags::NONE);
    } else {
        mesh.face_create_verts(&[start, end, square, square_back], FaceCreateFlags::NONE);
        mesh.face_create_verts(&[end, start, shallow_back, shallow], FaceCreateFlags::NONE);
    }
    let edge = mesh.query_edge_exists(start, end).expect("shared edge");
    (mesh, edge)
}

/// §7.10.1 / §7.10.5: a leg before the edge sets its limit by its own corner reach,
/// `|leg|·sin(turn)`, with no walk; the same leg after the edge is bounded only by the edge's
/// slide, which walks past a turn under `1e-4` rad to the next corner (here `1` from the
/// edge's line) and stops at the leg above it.
#[test]
fn edge_clamp_nearly_straight_leg_depends_on_its_side() {
    let limit = |turn: f32, leg_before: bool| {
        let (mesh, edge) = shallow_leg_quad_pair(turn, leg_before);
        mesh.edge_overlap_limit(&[edge.into()], &clamped(2.0, BevelOffsetType::Offset))
    };
    let assert_relative = |actual: f32, expected: f32, what: &str| {
        assert!(
            ((actual - expected) / expected).abs() < 0.02,
            "{what}: expected about {expected}, got {actual}",
        );
    };
    let slight = 0.003_f32.to_radians();
    let past_walk = 0.02_f32.to_radians();

    assert_relative(limit(slight, true), slight.sin(), "leg before, 0.003°");
    assert_relative(limit(slight, false), 1.0, "leg after, 0.003°: walked past");
    assert_relative(
        limit(past_walk, false),
        past_walk.sin(),
        "leg after, 0.02°: the walk stops at the leg",
    );
}

fn new_vert_positions(pairs: &[(usize, usize)], options: BevelOptions) -> Vec<Vec3> {
    let mut mesh = sheared_cuboid();
    let geom = sheared_edges(&mesh, pairs);
    let result = mesh.bevel(&geom, options);
    mesh.validate_topology();
    result
        .verts
        .iter()
        .map(|&vertex| mesh.vertex_position(vertex))
        .collect()
}

fn same_positions(mut first: Vec<Vec3>, second: &[Vec3], tolerance: f32) -> bool {
    second.len() == first.len()
        && second.iter().all(|&target| {
            match first
                .iter()
                .position(|&position| (position - target).length() <= tolerance)
            {
                Some(index) => {
                    first.swap_remove(index);
                    true
                }
                None => false,
            }
        })
}

/// BEVEL.md §7.5 / §7.9.1: the opposite pair `{0, 4}`, `{1, 5}` are two isolated edges sharing
/// the legs `{0, 1}` and `{4, 5}`. Every placement reads the pristine legs, so the pair places
/// exactly the verts each edge places alone — under `PERCENT`, whose offset is a percent of the
/// leg, and under `ABSOLUTE`, up to the two slides meeting at the leg's midpoint.
#[test]
fn isolated_edges_sharing_a_leg_measure_it_pristine() {
    for (offset_type, offset) in [
        (BevelOffsetType::Percent, 40.0),
        (BevelOffsetType::Percent, 50.0),
        (BevelOffsetType::Absolute, 0.8),
        (BevelOffsetType::Absolute, 1.0),
    ] {
        for segments in [1, 2] {
            let options = BevelOptions {
                offset,
                offset_type,
                segments,
                affect: BevelAffect::Edges,
                ..Default::default()
            };
            let pair = new_vert_positions(&OPPOSITE_PAIR, options);
            let mut alone = new_vert_positions(&OPPOSITE_PAIR[..1], options);
            alone.extend(new_vert_positions(&OPPOSITE_PAIR[1..], options));
            assert!(
                same_positions(pair.clone(), &alone, 1.0e-6),
                "{offset_type:?} {offset}, segments {segments}: the pair placed {pair:?}, \
                 each edge alone {alone:?}",
            );
        }
    }
}
