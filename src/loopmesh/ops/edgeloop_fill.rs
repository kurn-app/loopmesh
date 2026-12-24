use std::collections::HashMap;

use smallvec::SmallVec;

use crate::loopmesh::*;

/// Parameters for [`LoopMesh::edgeloop_fill`], mirroring the operator's BMOP
/// slot knobs.
///
/// Algorithm in
/// [`EDGELOOP_FILL.md`](../../../../bmesh-guides/operators/EDGELOOP_FILL.md)
/// §1.
#[derive(Copy, Clone, Debug, Default)]
pub struct EdgeloopFillParams {
    /// Material index stamped onto every face the operator creates (§1/§5).
    pub mat_nr: i32,
    /// When set, each created face is flagged smooth-shaded (§1/§5). A per-face
    /// attribute only; it does not change topology.
    pub use_smooth: bool,
}

/// The `faces.out` of [`LoopMesh::edgeloop_fill`]: every **new** n-gon the
/// operator created — one per closed loop it capped (§1). A loop whose face
/// already existed (§6) contributes nothing.
#[derive(Clone, Debug, Default)]
pub struct EdgeloopFillResult {
    faces: Vec<FaceKey>,
}

impl EdgeloopFillResult {
    pub fn faces(&self) -> &[FaceKey] {
        &self.faces
    }
    pub fn is_empty(&self) -> bool {
        self.faces.is_empty()
    }
}

impl LoopMesh {
    /// Cap each simple closed loop in the edge buffer `edges` with a single
    /// n-gon (§1). The operator creates no vertices and no edges — every side of
    /// every face is an edge that already exists — and performs no
    /// triangulation.
    ///
    /// Algorithm in
    /// [`EDGELOOP_FILL.md`](../../../../bmesh-guides/operators/EDGELOOP_FILL.md):
    /// the §3 vertex-collection + count gate (`#verts == #edges`, all-or-nothing
    /// rejection), the §4 valence gate (every loop vertex touches exactly two
    /// input edges; branch points and dangling ends are rejected), the §5.1 walk
    /// that orders each loop, the §6 already-faced idempotence skip, and the
    /// §5.2 winding vote that fixes the n-gon's direction and loop head.
    ///
    /// The cap depends on the buffer's order and on orders the mesh stores (§5).
    /// A loop is walked from the first endpoint of its earliest buffer edge,
    /// leaving by whichever of that vertex's two loop edges its disk cycle
    /// reaches first. Each side that carries a face then casts one vote, read
    /// from its radial-entry loop, and the n-gon runs against the walk only when
    /// more of those loops run with the walk than against it. A tie keeps walk
    /// order, and a free wire loop, where no side votes, is always such a tie.
    ///
    /// Several disjoint loops in one buffer are each walked, voted on and capped
    /// independently (§5.2/§7). Malformed input — an open chain, a branched net,
    /// or a sub-three-edge set — fills **nothing** (§3/§4/§7).
    pub fn edgeloop_fill(
        &mut self,
        edges: &[EdgeKey],
        params: &EdgeloopFillParams,
    ) -> EdgeloopFillResult {
        self.run_operator_refreshing_normals(|mesh| mesh.edgeloop_fill_body(edges, params))
    }

    fn edgeloop_fill_body(
        &mut self,
        edges: &[EdgeKey],
        params: &EdgeloopFillParams,
    ) -> EdgeloopFillResult {
        let mut result = EdgeloopFillResult::default();

        // §7 — fewer than three edges can bound no loop.
        let edge_count = edges.len();
        if edge_count < 3 {
            return result;
        }

        // §3 — collect loop vertices from the input edge buffer, in buffer order
        // and each edge's first endpoint before its second (the §5.1 walk draws
        // its start vertices from this array), building the per-vertex
        // adjacency over only those edges. The count gate is enforced as we go:
        // a vertex collected once the array is already full means more distinct
        // verts than edges (an open chain), so the whole operation is rejected.
        let mut adjacency: HashMap<VertexKey, SmallVec<[(VertexKey, EdgeKey); 2]>> = HashMap::new();
        let mut verts: Vec<VertexKey> = Vec::with_capacity(edge_count);
        for &edge in edges {
            let [a, b] = self.edge_vert_keys(edge);
            if a == b {
                return EdgeloopFillResult::default();
            }
            for vertex in [a, b] {
                if !adjacency.contains_key(&vertex) {
                    if verts.len() == edge_count {
                        return EdgeloopFillResult::default();
                    }
                    verts.push(vertex);
                    adjacency.insert(vertex, SmallVec::new());
                }
            }
            adjacency.get_mut(&a).unwrap().push((b, edge));
            adjacency.get_mut(&b).unwrap().push((a, edge));
        }
        // Fewer distinct verts than edges → degenerate / multi-edge input.
        if verts.len() != edge_count {
            return EdgeloopFillResult::default();
        }

        // §4 — valence gate: every collected vertex must touch exactly two of
        // the input edges. A valence ≠ 2 vertex is a dangling end (1) or a
        // branch / non-manifold junction (3+); either rejects the whole input.
        for vertex in &verts {
            if adjacency[vertex].len() != 2 {
                return EdgeloopFillResult::default();
            }
        }

        // §5.1 — walk each disjoint closed cycle and cap it with one n-gon.
        // Taking the starts in collection order walks the loops in the order of
        // their earliest buffer edges, each from that edge's first endpoint.
        let mut consumed: HashMap<VertexKey, ()> = HashMap::with_capacity(verts.len());
        for &start in &verts {
            if consumed.contains_key(&start) {
                continue;
            }
            let mut walk: Vec<VertexKey> = Vec::new();
            let mut current = start;
            let mut arrived_on: Option<EdgeKey> = None;
            loop {
                let neighbors = &adjacency[&current];
                let (next_vertex, next_edge) = match arrived_on {
                    // With the valence-2 guarantee every later vertex has one
                    // way on: the loop edge the walk did not arrive on.
                    Some(arrival_edge) if neighbors[0].1 == arrival_edge => neighbors[1],
                    Some(_) => neighbors[0],
                    // The start has both loop edges to choose from, and leaves
                    // by the one its disk cycle reaches first from the anchor.
                    // That need not be the buffer edge that chose the start.
                    None => {
                        let first_in_disk = self
                            .iter_disk_edges(current)
                            .find(|&edge| edge == neighbors[0].1 || edge == neighbors[1].1);
                        if first_in_disk == Some(neighbors[1].1) {
                            neighbors[1]
                        } else {
                            neighbors[0]
                        }
                    }
                };
                walk.push(current);
                consumed.insert(current, ());
                current = next_vertex;
                arrived_on = Some(next_edge);
                if current == start {
                    break;
                }
            }
            self.edgeloop_fill_cap_cycle(walk, params, &mut result);
        }

        result
    }

    /// Cap one walked loop (§5): skip it when a face already runs its vertex
    /// cycle (§6), otherwise build the single n-gon in the direction, and from
    /// the loop head, that the §5.2 winding vote gives.
    fn edgeloop_fill_cap_cycle(
        &mut self,
        walk: Vec<VertexKey>,
        params: &EdgeloopFillParams,
        result: &mut EdgeloopFillResult,
    ) {
        // A loop needs at least three corners to bound a face (§7).
        if walk.len() < 3 {
            return;
        }

        // §6 — idempotence: a loop whose face already exists is left untouched.
        if self.face_exists(&walk).is_some() {
            return;
        }

        // §5.2 — the vote fixes the cap's direction and with it the loop head.
        // For the walk w[0..n], a reversed cap is listed w[0], w[n−1], …, w[1]
        // and a kept one w[n−1], w[0], …, w[n−2]; the face's first listed
        // vertex seats its loop head.
        let reverse_walk = self.edgeloop_fill_winding_flip(&walk);
        let mut cap = walk;
        if reverse_walk {
            cap[1..].reverse();
        } else {
            cap.rotate_right(1);
        }
        let face = self.face_create_verts(&cap, FaceCreateFlags::NO_DUPLICATE);

        if params.mat_nr != 0 {
            self.set_face_material_index(face, params.mat_nr);
        }
        // §5 — stamp the per-face smooth flag when requested; flat otherwise.
        if params.use_smooth {
            self.set_face_smooth(face, true);
        }

        result.faces.push(face);
    }

    /// §5.2 winding vote over the sides of one walked loop: returns true when
    /// the loop's n-gon must run against the walk. Every side that carries a
    /// face, one or several, casts exactly one vote, read from its radial-entry
    /// loop alone: `with` (+1) when that loop runs the side in walk direction,
    /// `against` (−1) otherwise. The n-gon is reversed only when the `with`
    /// votes strictly outnumber the `against` votes; a tie keeps walk order, and
    /// a free wire loop, with no vote cast, is such a tie.
    fn edgeloop_fill_winding_flip(&self, walk: &[VertexKey]) -> bool {
        let n = walk.len();
        let mut tally: i32 = 0;
        for i in 0..n {
            let from_vertex = walk[i];
            let to_vertex = walk[(i + 1) % n];
            let Some(edge) = self.query_edge_exists(from_vertex, to_vertex) else {
                continue;
            };
            let Some(radial_entry) = self.edge_radial_entry(edge) else {
                continue;
            };
            // Two coherent faces sharing an edge traverse it in opposite senses.
            // An entry that runs from_vertex→to_vertex the way the walk does
            // marks a side where a walk-order n-gon would clash with that face.
            if self.loop_vertex(radial_entry) == from_vertex {
                tally += 1;
            } else {
                tally -= 1;
            }
        }
        tally > 0
    }
}

#[cfg(test)]
mod tests {
    use std::f32::consts::TAU;

    use glam::Vec3;

    use super::EdgeloopFillParams;
    use crate::loopmesh::*;

    /// Build a free wire ring of `n` verts on a unit circle in the z=0 plane,
    /// returning the ring edges in creation order.
    fn convex_wire_ring(mesh: &mut LoopMesh, n: usize, radius: f32, center: Vec3) -> Vec<EdgeKey> {
        let verts: Vec<VertexKey> = (0..n)
            .map(|i| {
                let theta = (i as f32) * TAU / (n as f32);
                mesh.create_vertex(
                    center + Vec3::new(radius * theta.cos(), radius * theta.sin(), 0.0),
                )
            })
            .collect();
        (0..n)
            .map(|i| {
                mesh.create_edge(
                    [verts[i], verts[(i + 1) % n]],
                    EdgeCreateFlags::NO_DUPLICATE,
                )
            })
            .collect()
    }

    #[test]
    fn convex_quad_pentagon_hexagon_each_cap_to_single_ngon() {
        for n in [4usize, 5, 6] {
            let mut mesh = LoopMesh::new();
            let edges = convex_wire_ring(&mut mesh, n, 1.0, Vec3::ZERO);
            let result = mesh.edgeloop_fill(&edges, &EdgeloopFillParams::default());

            assert_eq!(mesh.vertex_count(), n, "no vertex created (n={n})");
            assert_eq!(mesh.edge_count(), n, "no edge created (n={n})");
            assert_eq!(mesh.face_count(), 1, "one n-gon (n={n})");
            assert_eq!(
                result.faces().len(),
                1,
                "faces.out reports the new n-gon (n={n})"
            );
            let face = mesh.face_keys()[0];
            assert_eq!(
                mesh.face_len(face),
                n,
                "the n-gon spans all corners (n={n})"
            );
            mesh.validate_topology();
        }
    }

    #[test]
    fn concave_reflex_loop_caps_to_single_ngon() {
        // An L-shaped hexagon ring with one reflex corner — no convexity is
        // assumed; the n-gon is built straight from the cycle.
        let mut mesh = LoopMesh::new();
        let positions = [
            Vec3::new(0.0, 0.0, 0.0),
            Vec3::new(2.0, 0.0, 0.0),
            Vec3::new(2.0, 1.0, 0.0),
            Vec3::new(1.0, 1.0, 0.0), // reflex corner
            Vec3::new(1.0, 2.0, 0.0),
            Vec3::new(0.0, 2.0, 0.0),
        ];
        let verts: Vec<VertexKey> = positions.iter().map(|&p| mesh.create_vertex(p)).collect();
        let n = verts.len();
        let edges: Vec<EdgeKey> = (0..n)
            .map(|i| {
                mesh.create_edge(
                    [verts[i], verts[(i + 1) % n]],
                    EdgeCreateFlags::NO_DUPLICATE,
                )
            })
            .collect();

        let result = mesh.edgeloop_fill(&edges, &EdgeloopFillParams::default());

        assert_eq!(mesh.vertex_count(), n, "no vertex created");
        assert_eq!(mesh.edge_count(), n, "no edge created");
        assert_eq!(mesh.face_count(), 1, "concave loop caps to one n-gon");
        assert_eq!(result.faces().len(), 1);
        assert_eq!(
            mesh.face_len(mesh.face_keys()[0]),
            n,
            "all six corners present"
        );
        mesh.validate_topology();
    }

    #[test]
    fn two_disjoint_loops_cap_to_two_ngons_in_one_call() {
        let mut mesh = LoopMesh::new();
        let mut edges = convex_wire_ring(&mut mesh, 4, 1.0, Vec3::new(-5.0, 0.0, 0.0));
        edges.extend(convex_wire_ring(
            &mut mesh,
            5,
            1.0,
            Vec3::new(5.0, 0.0, 0.0),
        ));

        let result = mesh.edgeloop_fill(&edges, &EdgeloopFillParams::default());

        assert_eq!(mesh.vertex_count(), 9, "no vertex created (4 + 5)");
        assert_eq!(mesh.edge_count(), 9, "no edge created (4 + 5)");
        assert_eq!(mesh.face_count(), 2, "one n-gon per loop");
        assert_eq!(result.faces().len(), 2, "faces.out reports both new n-gons");
        let mut arities: Vec<usize> = mesh.face_keys().iter().map(|&f| mesh.face_len(f)).collect();
        arities.sort_unstable();
        assert_eq!(
            arities,
            vec![4, 5],
            "the quad and the pentagon were each capped"
        );
        mesh.validate_topology();
    }

    #[test]
    fn already_faced_loop_is_idempotent() {
        let mut mesh = LoopMesh::new();
        let edges = convex_wire_ring(&mut mesh, 5, 1.0, Vec3::ZERO);
        let first = mesh.edgeloop_fill(&edges, &EdgeloopFillParams::default());
        assert_eq!(first.faces().len(), 1, "first call caps the loop");
        assert_eq!(mesh.face_count(), 1);

        let second = mesh.edgeloop_fill(&edges, &EdgeloopFillParams::default());
        assert!(second.is_empty(), "second call is a no-op (already faced)");
        assert_eq!(mesh.face_count(), 1, "no duplicate face created");
        mesh.validate_topology();
    }

    #[test]
    fn open_chain_creates_nothing() {
        // Four edges, five verts (an open chain) → §3 count gate rejects.
        let mut mesh = LoopMesh::new();
        let verts: Vec<VertexKey> = (0..5)
            .map(|i| mesh.create_vertex(Vec3::new(i as f32, 0.0, 0.0)))
            .collect();
        let edges: Vec<EdgeKey> = (0..4)
            .map(|i| mesh.create_edge([verts[i], verts[i + 1]], EdgeCreateFlags::NO_DUPLICATE))
            .collect();

        let result = mesh.edgeloop_fill(&edges, &EdgeloopFillParams::default());

        assert!(result.is_empty(), "open chain fills nothing");
        assert_eq!(mesh.face_count(), 0, "no face created");
        mesh.validate_topology();
    }

    #[test]
    fn branch_point_creates_nothing() {
        // A closed quad ring plus one spoke edge to a fifth vertex: the spoke's
        // ring endpoint has valence 3 → §4 valence gate rejects all-or-nothing.
        let mut mesh = LoopMesh::new();
        let ring = convex_wire_ring(&mut mesh, 4, 1.0, Vec3::ZERO);
        let ring_vertex = mesh.edge_vert_keys(ring[0])[0];
        let spoke_tip = mesh.create_vertex(Vec3::new(3.0, 3.0, 0.0));
        let spoke = mesh.create_edge([ring_vertex, spoke_tip], EdgeCreateFlags::NO_DUPLICATE);

        let mut edges = ring.clone();
        edges.push(spoke);
        let result = mesh.edgeloop_fill(&edges, &EdgeloopFillParams::default());

        assert!(result.is_empty(), "branched net fills nothing");
        assert_eq!(mesh.face_count(), 0, "no face created");
        mesh.validate_topology();
    }

    #[test]
    fn use_smooth_stamps_smooth_flag_on_cap() {
        let mut mesh = LoopMesh::new();
        let edges = convex_wire_ring(&mut mesh, 6, 1.0, Vec3::ZERO);
        let params = EdgeloopFillParams {
            use_smooth: true,
            ..Default::default()
        };
        let result = mesh.edgeloop_fill(&edges, &params);

        assert_eq!(result.faces().len(), 1, "one n-gon capped");
        let face = result.faces()[0];
        assert!(mesh.is_face_smooth(face), "use_smooth flags the cap smooth");
        assert!(
            mesh.face_flags(face).contains(ElementFlags::SMOOTH),
            "face_flags reports the SMOOTH bit",
        );
        mesh.validate_topology();
    }

    #[test]
    fn default_use_smooth_leaves_cap_flat() {
        let mut mesh = LoopMesh::new();
        let edges = convex_wire_ring(&mut mesh, 6, 1.0, Vec3::ZERO);
        let result = mesh.edgeloop_fill(&edges, &EdgeloopFillParams::default());

        assert_eq!(result.faces().len(), 1, "one n-gon capped");
        let face = result.faces()[0];
        assert!(!mesh.is_face_smooth(face), "default cap is flat");
        assert!(
            !mesh.face_flags(face).contains(ElementFlags::SMOOTH),
            "face_flags reports no SMOOTH bit by default",
        );
        mesh.validate_topology();
    }

    #[test]
    fn under_edged_input_creates_nothing() {
        // Two edges (a single open segment doubled back) — fewer than three
        // edges can bound no loop (§7).
        let mut mesh = LoopMesh::new();
        let a = mesh.create_vertex(Vec3::new(0.0, 0.0, 0.0));
        let b = mesh.create_vertex(Vec3::new(1.0, 0.0, 0.0));
        let c = mesh.create_vertex(Vec3::new(0.5, 1.0, 0.0));
        let e0 = mesh.create_edge([a, b], EdgeCreateFlags::NO_DUPLICATE);
        let e1 = mesh.create_edge([b, c], EdgeCreateFlags::NO_DUPLICATE);

        let result = mesh.edgeloop_fill(&[e0, e1], &EdgeloopFillParams::default());

        assert!(result.is_empty(), "sub-three-edge set fills nothing");
        assert_eq!(mesh.face_count(), 0);
        mesh.validate_topology();
    }

    /// Build a mesh the way §5.3 states its examples: the vertices, then each
    /// face from its vertices in the order listed, then each wire edge with the
    /// first of its pair as its first endpoint.
    fn build_mesh(
        positions: &[[f32; 3]],
        faces: &[Vec<usize>],
        wire_edges: &[(usize, usize)],
    ) -> (LoopMesh, Vec<VertexKey>) {
        let mut mesh = LoopMesh::new();
        let verts: Vec<VertexKey> = positions
            .iter()
            .map(|&position| mesh.create_vertex(Vec3::from(position)))
            .collect();
        for face in faces {
            let ring: Vec<VertexKey> = face.iter().map(|&index| verts[index]).collect();
            mesh.face_create_verts(&ring, FaceCreateFlags::NO_DUPLICATE);
        }
        for &(first, second) in wire_edges {
            mesh.create_edge([verts[first], verts[second]], EdgeCreateFlags::NO_DUPLICATE);
        }
        (mesh, verts)
    }

    /// Fill the loops of `buffer`, whose pairs name existing edges in buffer
    /// order, and list each new cap's vertices from its loop head, as indices
    /// into `verts`. The caps come in the order they were built.
    fn caps_from_loop_head(
        mesh: &mut LoopMesh,
        verts: &[VertexKey],
        buffer: &[(usize, usize)],
    ) -> Vec<Vec<usize>> {
        let edges: Vec<EdgeKey> = buffer
            .iter()
            .map(|&(a, b)| {
                mesh.query_edge_exists(verts[a], verts[b])
                    .expect("the buffer names an existing edge")
            })
            .collect();
        let result = mesh.edgeloop_fill(&edges, &EdgeloopFillParams::default());
        mesh.validate_topology();
        result
            .faces()
            .iter()
            .map(|&cap| {
                mesh.face_vert_keys(cap)
                    .iter()
                    .map(|corner| verts.iter().position(|vertex| vertex == corner).unwrap())
                    .collect()
            })
            .collect()
    }

    /// §5.3's free quad: vertices 0 to 3 counter-clockwise seen from +z.
    const FREE_QUAD: [[f32; 3]; 4] = [
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [-1.0, 0.0, 0.0],
        [0.0, -1.0, 0.0],
    ];

    /// The free quad's baseline: its wire edges in creation order, and the same
    /// list as an edge buffer.
    const QUAD_RING: [(usize, usize); 4] = [(0, 1), (1, 2), (2, 3), (3, 0)];

    /// §5.3's rim fixture: a 3×3 grid of quads without its centre quad, the
    /// vertices numbered `4y + x` and the quads built row by row, each listed
    /// counter-clockwise from its lower-left vertex. The rim runs over 5, 6,
    /// 10, 9, and the ring quads run it 6 → 5, 5 → 9, 9 → 10, 10 → 6.
    fn grid_3x3_center_hole() -> (Vec<[f32; 3]>, Vec<Vec<usize>>) {
        let positions = (0..16)
            .map(|index| [(index % 4) as f32, (index / 4) as f32, 0.0])
            .collect();
        let quads = (0..9)
            .filter(|&cell| cell != 4)
            .map(|cell| {
                let lower_left = 4 * (cell / 3) + cell % 3;
                vec![lower_left, lower_left + 1, lower_left + 5, lower_left + 4]
            })
            .collect();
        (positions, quads)
    }

    #[test]
    fn free_quad_baseline_walk() {
        // §5.3 free quad, row 1 — the walk starts at 0, the first endpoint of
        // the first buffer edge, and leaves by (0,1), which 0's disk reaches
        // first: w = 0,1,2,3. No side votes, so the cap keeps walk order, its
        // loop head at w[n−1].
        let (mut mesh, verts) = build_mesh(&FREE_QUAD, &[], &QUAD_RING);
        let caps = caps_from_loop_head(&mut mesh, &verts, &QUAD_RING);
        assert_eq!(caps, [[3, 0, 1, 2]]);
    }

    #[test]
    fn free_quad_first_buffer_edge_turns_walk() {
        // §5.3 free quad, row 2 — listing (1,2) first starts the walk at 1,
        // whose disk reaches (0,1) before (1,2): w = 1,0,3,2.
        let (mut mesh, verts) = build_mesh(&FREE_QUAD, &[], &QUAD_RING);
        let caps = caps_from_loop_head(&mut mesh, &verts, &[(1, 2), (2, 3), (3, 0), (0, 1)]);
        assert_eq!(caps, [[2, 1, 0, 3]]);
    }

    #[test]
    fn free_quad_endpoint_order_turns_walk() {
        // §5.3 free quad, row 3 — the first buffer edge stored as (1,0) starts
        // the walk at 1, its first endpoint: w = 1,0,3,2.
        let (mut mesh, verts) = build_mesh(&FREE_QUAD, &[], &[(1, 0), (1, 2), (2, 3), (3, 0)]);
        let caps = caps_from_loop_head(&mut mesh, &verts, &QUAD_RING);
        assert_eq!(caps, [[2, 1, 0, 3]]);
    }

    #[test]
    fn free_quad_disk_order_turns_walk() {
        // §5.3 free quad, row 4 — with (3,0) created first, 0's disk reaches it
        // before (0,1) and the walk leaves by it, though (0,1) is still the
        // first buffer edge: w = 0,3,2,1.
        let (mut mesh, verts) = build_mesh(&FREE_QUAD, &[], &[(3, 0), (0, 1), (1, 2), (2, 3)]);
        let caps = caps_from_loop_head(&mut mesh, &verts, &QUAD_RING);
        assert_eq!(caps, [[1, 0, 3, 2]]);
    }

    #[test]
    fn free_quad_later_buffer_order_leaves_walk() {
        // §5.3 free quad, row 5 — permuting the buffer behind its first edge
        // moves neither the start nor the departure: w = 0,1,2,3.
        let (mut mesh, verts) = build_mesh(&FREE_QUAD, &[], &QUAD_RING);
        let caps = caps_from_loop_head(&mut mesh, &verts, &[(0, 1), (3, 0), (2, 3), (1, 2)]);
        assert_eq!(caps, [[3, 0, 1, 2]]);
    }

    #[test]
    fn rim_of_hole_walk_with_faces_reverses_walk_order() {
        // §5.3 rim, row 1 — {5,6} is stored (6,5), so the walk starts at 6 and
        // leaves by that edge: w = 6,5,9,10, each side in its ring quad's
        // direction. 4 `with` to 0 reverses the cap, its loop head at w[0].
        let (positions, quads) = grid_3x3_center_hole();
        let (mut mesh, verts) = build_mesh(&positions, &quads, &[]);
        let caps = caps_from_loop_head(&mut mesh, &verts, &[(5, 6), (6, 10), (10, 9), (9, 5)]);
        assert_eq!(caps, [[6, 10, 9, 5]]);
    }

    #[test]
    fn rim_of_hole_walk_against_faces_keeps_walk_order() {
        // §5.3 rim, row 2 — {9,5} is stored (5,9), so the walk starts at 5,
        // whose disk reaches {5,6} before {5,9}: w = 5,6,10,9, each side
        // against its ring quad. 0 to 4 keeps walk order.
        let (positions, quads) = grid_3x3_center_hole();
        let (mut mesh, verts) = build_mesh(&positions, &quads, &[]);
        let caps = caps_from_loop_head(&mut mesh, &verts, &[(9, 5), (10, 9), (6, 10), (5, 6)]);
        assert_eq!(caps, [[9, 5, 6, 10]]);
    }

    #[test]
    fn tied_vote_keeps_walk_order() {
        // §5.3 tied vote — w = 1,2,5,4. The quad's loop on {1,2} sits at 1,
        // where side 1 → 2 starts: `with`. The triangle's loop on {1,4} also
        // sits at 1, where side 4 → 1 ends: `against`. 1 to 1 keeps walk order.
        let positions = [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [1.0, 1.0, 0.0],
            [0.0, 1.0, 0.0],
            [2.0, 0.0, 0.0],
            [2.0, 1.0, 0.0],
            [1.5, -1.0, 0.0],
        ];
        let (mut mesh, verts) = build_mesh(
            &positions,
            &[vec![0, 1, 2, 3], vec![1, 4, 6]],
            &[(2, 5), (5, 4)],
        );
        let caps = caps_from_loop_head(&mut mesh, &verts, &[(1, 2), (2, 5), (5, 4), (4, 1)]);
        assert_eq!(caps, [[4, 1, 2, 5]]);
    }

    #[test]
    fn side_with_two_faces_votes_from_radial_entry() {
        // §5.3 side with two faces — w = 4,1,0, and only side 1 → 0 has a
        // face. The second triangle holds that edge's radial entry and runs it
        // 1 → 0: 1 `with` to 0 reverses the cap. Passing over the edge, reading
        // the first triangle or counting both would keep walk order: 0,4,1.
        let positions = [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.5, 1.0, 0.0],
            [0.5, -1.0, 0.0],
            [0.5, 0.0, 1.0],
        ];
        let (mut mesh, verts) = build_mesh(
            &positions,
            &[vec![0, 1, 2], vec![1, 0, 3]],
            &[(4, 1), (0, 4)],
        );
        let caps = caps_from_loop_head(&mut mesh, &verts, &[(4, 1), (0, 4), (0, 1)]);
        assert_eq!(caps, [[4, 0, 1]]);
    }

    #[test]
    fn two_loops_tally_votes_per_loop() {
        // §5.2 rule 4 — the rim, first in the buffer, scores 4 to 0 and is
        // reversed. The free quad on 16 to 19 scores 0 to 0 by its own tally
        // and keeps walk order; a tally shared across the call would reverse
        // it to 16,19,18,17.
        let (mut positions, quads) = grid_3x3_center_hole();
        positions.extend([
            [5.0, 0.0, 0.0],
            [6.0, 0.0, 0.0],
            [6.0, 1.0, 0.0],
            [5.0, 1.0, 0.0],
        ]);
        let free_quad = [(16, 17), (17, 18), (18, 19), (19, 16)];
        let (mut mesh, verts) = build_mesh(&positions, &quads, &free_quad);
        let buffer: Vec<(usize, usize)> = [(5, 6), (6, 10), (10, 9), (9, 5)]
            .into_iter()
            .chain(free_quad)
            .collect();
        let caps = caps_from_loop_head(&mut mesh, &verts, &buffer);
        assert_eq!(caps, [[6, 10, 9, 5], [19, 16, 17, 18]]);
    }
}
