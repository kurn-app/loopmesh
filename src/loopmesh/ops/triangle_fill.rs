use std::collections::{
    hash_map::{Entry, HashMap},
    HashSet,
};

use glam::{Vec2, Vec3};

use super::triangle_fill_sweep::fill_net;
use crate::loopmesh::*;
use crate::triangulate::axis_dominant_basis_negated;

/// §3.2 step 4: a fill normal, supplied or derived, whose squared length is not
/// above this, NaN included, is replaced by +Z.
const MIN_FILL_NORMAL_LEN_SQ: f32 = 1e-35;

/// The zero guard of §3.2 step 4, for a supplied vector and a derived sum
/// alike. The components are multiplied by the reciprocal of the length and not
/// divided by it: the last bit can order vertices that are level (§3.4).
fn normalize_or_plus_z(vector: Vec3) -> Vec3 {
    let length_squared = vector.length_squared();
    // Tested with `>` so that a NaN length falls to +Z as well.
    if length_squared > MIN_FILL_NORMAL_LEN_SQ {
        vector * (1.0 / length_squared.sqrt())
    } else {
        Vec3::Z
    }
}

/// Sort keys into storage order and drop repeats.
fn put_in_storage_order<K: ElementKey + PartialEq>(keys: &mut Vec<K>) {
    keys.sort_unstable_by_key(ElementKey::as_usize);
    keys.dedup();
}

/// The input edges met so far at one vertex while the corners of §3.1 are
/// gathered.
struct InputEdgesAtVertex {
    /// Distinct input edges at the vertex, saturating at three: a corner asks
    /// only whether there are exactly two.
    edge_count: u8,
    /// The first two of them in buffer order, each with its far end.
    first_two: [(EdgeKey, VertexKey); 2],
}

impl InputEdgesAtVertex {
    fn with_first(edge: EdgeKey, far_end: VertexKey) -> Self {
        Self {
            edge_count: 1,
            first_two: [(edge, far_end); 2],
        }
    }

    /// Count `edge` unless the buffer has named it before: a corner counts
    /// members of the input set, not buffer entries.
    fn record(&mut self, edge: EdgeKey, far_end: VertexKey) {
        let already_counted = self
            .first_two
            .iter()
            .take(self.edge_count as usize)
            .any(|&(counted_edge, _)| counted_edge == edge);
        if already_counted {
            return;
        }
        if let Some(slot) = self.first_two.get_mut(self.edge_count as usize) {
            *slot = (edge, far_end);
        }
        self.edge_count = (self.edge_count + 1).min(3);
    }
}

/// Parameters for [`LoopMesh::triangle_fill`], mirroring the operator's BMOP
/// slot knobs.
///
/// Algorithm in
/// [`TRIANGLE_FILL.md`](../../../../bmesh-guides/operators/TRIANGLE_FILL.md)
/// §1.
#[derive(Copy, Clone, Debug, Default)]
pub struct TriangleFillParams {
    /// When set, run [`LoopMesh::beautify_fill`] on the raw fill, with
    /// [`BeautifyMethod::Area`], before any dissolve (§6).
    ///
    /// An edge with two faces, both fill faces, can rotate unless it is an input
    /// edge. A rotation replaces the edge and both faces, even ones that were in
    /// the mesh before the call. Their keys are then dead, or name another fill
    /// edge or face.
    pub use_beauty: bool,
    /// When set, join the fill's faces across its fill edges into larger n-gons
    /// after the fill (§7).
    pub use_dissolve: bool,
    /// Projection-plane normal, which is also the side the fill faces (§1/§3).
    /// It need not be unit length.
    ///
    /// `None` (the default) and an exactly zero vector (every component `0.0`
    /// or `-0.0`) both derive the normal from the input geometry (§3), and the
    /// §4 winding vote may then flip the fill. Any other vector counts as
    /// supplied and skips the vote, however small it is. A supplied vector is
    /// normalised when its squared length, computed in `f32`, is above `1e-35`;
    /// a shorter one, or one with a NaN component, is replaced by +Z (§3.2
    /// step 4).
    pub normal: Option<Vec3>,
}

/// The `geom.out` of [`LoopMesh::triangle_fill`]: the fill faces and the edges
/// they lie on that are not input edges, whether the fill created them or found
/// them in the mesh (§5). A beauty pass puts the edges and faces it makes in place
/// of those it removes (§6). After a dissolve pass, the joined faces and the fill
/// edges left. Both lists are in storage order.
#[derive(Clone, Debug, Default)]
pub struct TriangleFillResult {
    edges: Vec<EdgeKey>,
    faces: Vec<FaceKey>,
}

impl TriangleFillResult {
    pub fn edges(&self) -> &[EdgeKey] {
        &self.edges
    }
    pub fn faces(&self) -> &[FaceKey] {
        &self.faces
    }
    pub fn is_empty(&self) -> bool {
        self.edges.is_empty() && self.faces.is_empty()
    }
}

impl LoopMesh {
    /// Span the regions bounded by an undirected set of `edges` with triangles.
    /// No vertex is created or removed, and no input edge is removed (§2).
    ///
    /// Algorithm in
    /// [`TRIANGLE_FILL.md`](../../../../bmesh-guides/operators/TRIANGLE_FILL.md):
    ///
    /// - The fill plane and its facing come from `params.normal`, or from the
    ///   input edges when that is absent or zero (§3).
    /// - A loose end that touches an edge of its own connected component in the
    ///   plane is joined to it for the fill, which leaves the mesh's own edges as
    ///   they are (§1.2.2). Dangling chains are then trimmed, and components whose
    ///   bounding boxes in the plane share a point are filled together (§1.2.3).
    /// - Each such region is swept from top to bottom into triangles (§1.2.4). A
    ///   loop inside another is a hole and stays empty, and so does the gap
    ///   between loops side by side. If a vertex of the region still has
    ///   three or more edges after the joining and trimming, its holes are usually
    ///   filled as well.
    /// - The faces already on the input edges vote once on the winding of the
    ///   whole call, unless the normal was supplied (§4).
    /// - `params.use_beauty` and `params.use_dissolve` refine the fill (§6, §7).
    ///   Beauty can replace an edge or a face that was in the mesh before the call,
    ///   if the fill uses it and it is not an input edge. The old key is then dead,
    ///   or names another fill edge or face.
    ///   Of the edges and vertices, a dissolve removes only fill edges. A face
    ///   already on a fill edge is joined like the fill's own, and a refused join
    ///   can leave it reversed.
    ///
    /// Faces are created in the order the sweep emits the triangles, and each
    /// one's closing side before its other two. The result lists edges and faces
    /// in storage order, which differs from that when the mesh has free slots or
    /// the fill uses an edge or face that was already there (§5).
    ///
    /// Nothing is filled when the edges bound no region even with their loose ends
    /// joined, or when one vertex has 252 or more input edges (§1.2.2). An edge
    /// that `edges` names more than once counts once.
    pub fn triangle_fill(
        &mut self,
        edges: &[EdgeKey],
        params: &TriangleFillParams,
    ) -> TriangleFillResult {
        self.run_operator_refreshing_normals(|mesh| mesh.triangle_fill_body(edges, params))
    }

    fn triangle_fill_body(
        &mut self,
        edges: &[EdgeKey],
        params: &TriangleFillParams,
    ) -> TriangleFillResult {
        let mut result = TriangleFillResult::default();

        // §8: fewer than three edges can bound no region.
        if edges.len() < 3 {
            return result;
        }

        // §3 — one fill normal for the whole call, supplied or derived from
        // every input edge, so disjoint regions share a projection and a
        // default facing.
        let (fill_normal, normal_was_derived) = match params.normal {
            // Compared by component: the squared length of a tiny non-zero
            // vector underflows to zero.
            Some(supplied) if supplied != Vec3::ZERO => (normalize_or_plus_z(supplied), false),
            _ => (self.triangle_fill_derive_normal(edges), true),
        };

        // The input edges alone while the net is read and the vote is taken. The
        // fill edges join them below, so that each is listed once.
        let mut accounted_edges: HashSet<EdgeKey> = HashSet::with_capacity(3 * edges.len());

        // Every region is triangulated before any face is created: the §4 vote
        // is over all of them and must see only the faces the call started with.
        let mut fill_triangles =
            self.triangle_fill_triangulate(edges, fill_normal, &mut accounted_edges);

        // §4 — one decision for the call, and only for a derived normal.
        if normal_was_derived && self.triangle_fill_winding_vote(&accounted_edges, &fill_triangles)
        {
            for triangle in &mut fill_triangles {
                triangle.swap(1, 2);
            }
        }

        let mut interior_edges: Vec<EdgeKey> = Vec::with_capacity(fill_triangles.len());
        let mut fill_faces: Vec<FaceKey> = Vec::with_capacity(fill_triangles.len());
        for &[first, second, third] in &fill_triangles {
            // The closing side comes first, which fixes the storage order of new
            // edges and their place on the disk cycles (§5).
            let [closing, leading, trailing] = [[third, first], [first, second], [second, third]]
                .map(|ends| self.create_edge(ends, EdgeCreateFlags::NO_DUPLICATE));
            let fill_face = self.face_create(
                &[first, second, third],
                &[leading, trailing, closing],
                FaceCreateFlags::NO_DUPLICATE,
            );
            // Read back from the face: one that was already there can lie on an
            // edge parallel to the side looked up (§5).
            for face_loop in self.iter_face_loops(fill_face) {
                let edge = self.loop_edge(face_loop);
                if accounted_edges.insert(edge) {
                    interior_edges.push(edge);
                }
            }
            fill_faces.push(fill_face);
        }

        interior_edges.sort_unstable_by_key(|edge| edge.as_usize());
        if params.use_beauty {
            self.triangle_fill_beautify(&mut interior_edges, &mut fill_faces);
        }
        if params.use_dissolve {
            fill_faces = self.triangle_fill_dissolve(&interior_edges, fill_faces);
            // No edge is created while faces are joined, so a key that is still
            // live names the same fill edge.
            interior_edges.retain(|&edge| self.edges.try_get(edge).is_some());
        }
        // Two triangles on the same three vertices share one face.
        put_in_storage_order(&mut fill_faces);
        result.edges = interior_edges;
        result.faces = fill_faces;
        result
    }

    /// The fill's triangles in creation order, each wound to face `fill_normal`,
    /// before the §4 vote. Collects the distinct input edges in `input_edges`.
    fn triangle_fill_triangulate(
        &self,
        edges: &[EdgeKey],
        fill_normal: Vec3,
        input_edges: &mut HashSet<EdgeKey>,
    ) -> Vec<[VertexKey; 3]> {
        // §3.4 normalises the fill normal once more than §3.2 does. The frame's
        // third axis is `-fill_normal`, so the sweep's clockwise triangles face
        // `+fill_normal`.
        let (x_axis, y_axis) = axis_dominant_basis_negated(normalize_or_plus_z(fill_normal));

        // The net in visit order (§3.1), its vertices numbered from zero.
        let mut vertices: Vec<VertexKey> = Vec::with_capacity(edges.len());
        let mut positions: Vec<Vec2> = Vec::with_capacity(edges.len());
        let mut index_of: HashMap<VertexKey, u32> = HashMap::with_capacity(edges.len());
        let mut net: Vec<[u32; 2]> = Vec::with_capacity(edges.len());
        for &edge in edges {
            let ends = self.edge_vert_keys(edge);
            if !input_edges.insert(edge) || ends[0] == ends[1] {
                continue;
            }
            net.push(ends.map(|vertex| {
                *index_of.entry(vertex).or_insert_with(|| {
                    let position = self.vertex_position(vertex);
                    vertices.push(vertex);
                    positions.push(Vec2::new(x_axis.dot(position), y_axis.dot(position)));
                    vertices.len() as u32 - 1
                })
            }));
        }

        fill_net(&positions, &net)
            .into_iter()
            .map(|triangle| triangle.map(|corner| vertices[corner as usize]))
            .collect()
    }

    /// Derive the fill normal `n` of §3 from the input edges: the corner
    /// normals of §3.1, summed as §3.2 lays out and normalised under step 4's
    /// guard. `+n` is the side the fill faces before any §4 vote (§3.3).
    fn triangle_fill_derive_normal(&self, edges: &[EdgeKey]) -> Vec3 {
        let (sum, sums_corners) = self.triangle_fill_normal_sum(edges);
        // §3.4: a sum of corner normals is also normalised before step 4, which
        // can move its last bit. Stored normals are not.
        if sums_corners {
            normalize_or_plus_z(normalize_or_plus_z(sum))
        } else {
            normalize_or_plus_z(sum)
        }
    }

    /// The vector §3.2 steps 1 to 3 arrive at, before step 4 normalises it, and
    /// whether it is a sum of corner normals rather than of stored ones.
    fn triangle_fill_normal_sum(&self, edges: &[EdgeKey]) -> (Vec3, bool) {
        // §3.1 visit order: vertices as the buffer first names them, each edge
        // giving its first stored endpoint and then its second.
        let mut visit_order: Vec<VertexKey> = Vec::with_capacity(edges.len());
        let mut input_edges_at: HashMap<VertexKey, InputEdgesAtVertex> =
            HashMap::with_capacity(edges.len());
        for &edge in edges {
            let [first_endpoint, second_endpoint] = self.edge_vert_keys(edge);
            if first_endpoint == second_endpoint {
                continue;
            }
            for (vertex, far_end) in [
                (first_endpoint, second_endpoint),
                (second_endpoint, first_endpoint),
            ] {
                match input_edges_at.entry(vertex) {
                    Entry::Vacant(unseen) => {
                        visit_order.push(vertex);
                        unseen.insert(InputEdgesAtVertex::with_first(edge, far_end));
                    }
                    Entry::Occupied(mut seen) => seen.get_mut().record(edge, far_end),
                }
            }
        }

        // §3.1: a corner is a vertex where exactly two input edges meet,
        // counted before any dangling chain is trimmed.
        let mut corners: Vec<(f32, Vec3)> = Vec::with_capacity(visit_order.len());
        for &vertex in &visit_order {
            let input_edges = &input_edges_at[&vertex];
            if input_edges.edge_count != 2 {
                continue;
            }
            // Order the pair by the vertex's disk cycle, not by the buffer: an
            // exact length tie below takes its sign from that order.
            let [(buffer_first_edge, buffer_first_far), (buffer_second_edge, buffer_second_far)] =
                input_edges.first_two;
            let first_in_disk = self
                .iter_disk_edges(vertex)
                .find(|&edge| edge == buffer_first_edge || edge == buffer_second_edge);
            let (first_far, second_far) = if first_in_disk == Some(buffer_second_edge) {
                (buffer_second_far, buffer_first_far)
            } else {
                (buffer_first_far, buffer_second_far)
            };
            let position = self.vertex_position(vertex);
            let first_direction = self.vertex_position(first_far) - position;
            let second_direction = self.vertex_position(second_far) - position;
            // Shorter × longer. A tie fails the comparison and keeps disk order.
            let corner_normal =
                if first_direction.length_squared() > second_direction.length_squared() {
                    second_direction.cross(first_direction)
                } else {
                    first_direction.cross(second_direction)
                };
            corners.push((corner_normal.length_squared(), corner_normal));
        }

        // §3.2 step 3: stored vertex normals stand in only for a net with no
        // corner at all. Corners that all have zero magnitude keep a zero sum.
        if corners.is_empty() {
            let stored_normals = visit_order.iter().map(|&vertex| self.vertex_normal(vertex));
            return (stored_normals.sum(), false);
        }

        // §3.2 steps 1 and 2: the seed is the corner of largest magnitude, the
        // first visited among equals (the sort is stable). The sum starts on
        // the seed and the walk then adds every corner, the seed included, so
        // the seed is counted twice.
        corners.sort_by(|(left_magnitude, _), (right_magnitude, _)| {
            right_magnitude.total_cmp(left_magnitude)
        });
        let (_, seed_normal) = corners[0];
        let mut normal_sum = seed_normal;
        for &(_, corner_normal) in &corners {
            normal_sum += if normal_sum.dot(corner_normal) < 0.0 {
                -corner_normal
            } else {
                corner_normal
            };
        }
        (normal_sum, true)
    }

    /// §4 winding vote over every triangle of the call, before any fill face
    /// exists: returns true if the whole fill should be flipped to agree with
    /// the existing faces across the input boundary edges.
    ///
    /// A side votes through the edge a lookup by its endpoints finds, and only
    /// if that edge is in the input and has exactly one face. If parallel edges
    /// join the endpoints, which one is found can depend on the order they are
    /// passed in ([`BMESH_API.md`](../../../../bmesh-guides/BMESH_API.md) §6), so
    /// the side's end goes first (§4).
    fn triangle_fill_winding_vote(
        &self,
        input_edges: &HashSet<EdgeKey>,
        fill_triangles: &[[VertexKey; 3]],
    ) -> bool {
        let only_loop = |edge: EdgeKey| {
            let mut radial_loops = self.iter_radial_loops(edge);
            match (radial_loops.next(), radial_loops.next()) {
                (Some(neighbour_loop), None) => Some(neighbour_loop),
                _ => None,
            }
        };
        if !input_edges.iter().any(|&edge| only_loop(edge).is_some()) {
            return false;
        }

        let mut total: i32 = 0;
        for &[first, second, third] in fill_triangles {
            for (start, end) in [(first, second), (second, third), (third, first)] {
                let voter = self
                    .query_edge_exists(end, start)
                    .filter(|edge| input_edges.contains(edge))
                    .and_then(only_loop);
                if let Some(neighbour_loop) = voter {
                    // Coherent normals need the two faces to run their shared
                    // edge in opposite directions.
                    total += if self.loop_vertex(neighbour_loop) == start {
                        -1
                    } else {
                        1
                    };
                }
            }
        }
        total < 0
    }

    /// §6 beauty pass: rotate fill edges between two fill faces, and bring both
    /// lists up to date. `fill_edges` comes in storage order and is left in it,
    /// which settles ties; `fill_faces` is left in no particular order.
    /// `fill_edges` stands for all the mesh's edges but the input ones, as no other
    /// edge can rotate.
    fn triangle_fill_beautify(
        &mut self,
        fill_edges: &mut Vec<EdgeKey>,
        fill_faces: &mut Vec<FaceKey>,
    ) {
        let rotated = self.beautify_fill(
            fill_faces,
            fill_edges,
            BeautifyFillOptions {
                use_restrict_tag: false,
                method: BeautifyMethod::Area,
            },
        );
        if rotated.is_empty() {
            return;
        }
        // Whatever the pass creates belongs to the fill and is reported if it is
        // still there. So a listed key that is live names a fill edge or face, but
        // it may have been reissued, and is then reported as well.
        fill_edges.retain(|&edge| self.edges.try_get(edge).is_some());
        fill_edges.extend(rotated.edges());
        put_in_storage_order(fill_edges);
        fill_faces.retain(|&face| self.faces.try_get(face).is_some());
        fill_faces.extend(rotated.faces());
    }

    /// §7 dissolve pass: walk the fill edges, which the caller lists in storage
    /// order, join the two faces on each one that has exactly two, and kill the
    /// edges joined across and those with no face. A join that swallows other edges
    /// or vertices leaves them, so a fill edge among them dies only if the walk is
    /// yet to reach it. Returns the fill faces left, in no particular order.
    fn triangle_fill_dissolve(
        &mut self,
        fill_edges: &[EdgeKey],
        fill_faces: Vec<FaceKey>,
    ) -> Vec<FaceKey> {
        let mut surviving_faces: HashSet<FaceKey> = fill_faces.into_iter().collect();
        for &edge in fill_edges {
            let mut radial = self.radial_loops(edge);
            let Some(first_loop) = radial.next(self) else {
                self.edge_kill(edge);
                continue;
            };
            let (Some(second_loop), None) = (radial.next(self), radial.next(self)) else {
                continue;
            };
            let first_face = self.loop_face(first_loop);
            let second_face = self.loop_face(second_loop);
            if first_face == second_face {
                continue;
            }
            // The reversal comes before the join is tried, and a refusal does not
            // undo it.
            if self.loop_vertex(first_loop) == self.loop_vertex(second_loop) {
                self.euler_loop_reverse(second_face);
            }
            // The reporting form keeps a union that repeats a face already there,
            // where `faces_join_ex` would return that face instead.
            if let Some(outcome) =
                self.faces_join_report_double_ex(&[first_face, second_face], FacesJoinDelete::No)
            {
                surviving_faces.remove(&first_face);
                surviving_faces.remove(&second_face);
                surviving_faces.insert(outcome.union);
                self.edge_kill(edge);
            }
        }
        surviving_faces.into_iter().collect()
    }
}

#[cfg(test)]
mod tests {
    use std::f32::consts::TAU;

    use glam::{Vec2, Vec3};

    use super::{TriangleFillParams, TriangleFillResult};
    use crate::loopmesh::*;

    impl LoopMesh {
        fn triangle_fill_corner_normal_sum(&self, edges: &[EdgeKey]) -> Vec3 {
            self.triangle_fill_normal_sum(edges).0
        }
    }

    /// Build a free wire ring of `n` verts on a unit circle in the z=0 plane,
    /// returning the ring edges in arbitrary (set) order.
    fn convex_wire_ring(mesh: &mut LoopMesh, n: usize) -> Vec<EdgeKey> {
        let verts: Vec<VertexKey> = (0..n)
            .map(|i| {
                let theta = (i as f32) * TAU / (n as f32);
                mesh.create_vertex(Vec3::new(theta.cos(), theta.sin(), 0.0))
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
    fn convex_hexagon_dissolve_to_single_ngon() {
        let mut mesh = LoopMesh::new();
        let edges = convex_wire_ring(&mut mesh, 6);
        let result = mesh.triangle_fill(
            &edges,
            &TriangleFillParams {
                use_beauty: false,
                use_dissolve: true,
                normal: None,
            },
        );
        assert_eq!(mesh.vertex_count(), 6, "no vertex created");
        assert_eq!(mesh.edge_count(), 6, "only boundary edges survive");
        assert_eq!(mesh.face_count(), 1, "convex loop dissolves to 1 n-gon");
        let face = mesh.face_keys()[0];
        assert_eq!(mesh.face_len(face), 6, "the n-gon spans all six corners");
        assert_eq!(
            result.faces().len(),
            1,
            "geom.out reports the single surviving dissolved n-gon"
        );
        mesh.validate_topology();
    }

    #[test]
    fn triangle_loop_dissolve_reports_single_fill_face() {
        // A 3-edge loop fills to one triangle and has *zero* interior
        // diagonals, so the dissolve pass joins nothing — the lone fill face
        // must still be reported in geom.out.
        let mut mesh = LoopMesh::new();
        let edges = convex_wire_ring(&mut mesh, 3);
        let result = mesh.triangle_fill(
            &edges,
            &TriangleFillParams {
                use_beauty: false,
                use_dissolve: true,
                normal: None,
            },
        );
        assert_eq!(mesh.vertex_count(), 3, "no vertex created");
        assert_eq!(mesh.edge_count(), 3, "only the three boundary edges");
        assert_eq!(mesh.face_count(), 1, "one fill triangle, live in the mesh");
        assert_eq!(
            result.faces().len(),
            1,
            "geom.out must report the lone fill triangle (no interior edges to join)"
        );
        mesh.validate_topology();
    }

    #[test]
    fn use_beauty_does_not_panic_and_fills() {
        // use_beauty is a caller-settable input: it must not abort, and the
        // beautified fill must still be a valid triangulation with the boundary
        // preserved.
        let mut mesh = LoopMesh::new();
        let edges = convex_wire_ring(&mut mesh, 6);
        let result = mesh.triangle_fill(
            &edges,
            &TriangleFillParams {
                use_beauty: true,
                use_dissolve: false,
                normal: None,
            },
        );
        assert_eq!(mesh.vertex_count(), 6, "no vertex created");
        assert_eq!(mesh.face_count(), 4, "hexagon → n-2 = 4 triangles");
        assert_eq!(result.faces().len(), 4);
        for face in mesh.face_keys() {
            assert_eq!(mesh.face_len(face), 3, "every fill face is a triangle");
        }
        // All six boundary edges survive (the beautify pass only re-routes
        // interior diagonals, never boundary edges).
        for &boundary in &edges {
            assert!(
                mesh.edges.try_get(boundary).is_some(),
                "boundary edge {boundary:?} must survive beautify"
            );
        }
        mesh.validate_topology();
    }

    /// The corners of a thin rhombus in ring order. 0 and 2 are close together
    /// on the y axis (the short diagonal), 1 and 3 far apart on the x axis (the
    /// long one).
    fn thin_quad_ring(mesh: &mut LoopMesh) -> [VertexKey; 4] {
        [(0.0, -0.2), (-3.0, 0.0), (0.0, 0.2), (3.0, 0.0)]
            .map(|(x, y)| mesh.create_vertex(Vec3::new(x, y, 0.0)))
    }

    /// Fill the thin rhombus and return the ends of its one fill edge as
    /// positions in the ring, lower first.
    fn thin_quad_fill_diagonal(use_beauty: bool) -> [usize; 2] {
        let mut mesh = LoopMesh::new();
        let quad = thin_quad_ring(&mut mesh);
        let ring = [[1, 2], [2, 3], [3, 0], [0, 1]].map(|[start, end]| {
            mesh.create_edge([quad[start], quad[end]], EdgeCreateFlags::NO_DUPLICATE)
        });
        let result = mesh.triangle_fill(
            &ring,
            &TriangleFillParams {
                use_beauty,
                use_dissolve: false,
                normal: None,
            },
        );
        assert_eq!(result.faces().len(), 2, "quad → 2 triangles");
        assert_eq!(result.edges().len(), 1, "quad fill has one fill edge");
        mesh.validate_topology();
        let mut ends = mesh
            .edge_vert_keys(result.edges()[0])
            .map(|end| quad.iter().position(|&corner| corner == end).unwrap());
        ends.sort_unstable();
        ends
    }

    #[test]
    fn use_beauty_rotates_interior_diagonal() {
        // §1.2.4: the sweep starts at the rhombus's top corner and joins the two
        // ends level with its centre, which is the long diagonal. Landing on the
        // short one shows that the beautify pass rotated it.
        assert_eq!(
            [false, true].map(thin_quad_fill_diagonal),
            [[1, 3], [0, 2]],
            "the raw diagonal, then the beautified one"
        );
    }

    /// Fill a fresh n-gon ring with the supplied projection normal and return
    /// each fill face's normal projected onto the supplied axis. The ring is
    /// rebuilt each call so vertex/edge ordering is identical across calls —
    /// only the supplied normal differs.
    fn ring_fill_face_dots(n: usize, supplied: Vec3) -> Vec<f32> {
        let mut mesh = LoopMesh::new();
        let edges = convex_wire_ring(&mut mesh, n);
        let result = mesh.triangle_fill(
            &edges,
            &TriangleFillParams {
                use_beauty: false,
                use_dissolve: false,
                normal: Some(supplied),
            },
        );
        assert_eq!(result.faces().len(), n - 2, "n-gon → n-2 triangles");
        mesh.validate_topology();
        result
            .faces()
            .iter()
            .map(|&face| {
                mesh.face_normal_update(face);
                mesh.face_normal(face).dot(supplied.normalize())
            })
            .collect()
    }

    #[test]
    fn explicit_normal_supplied_projects_and_winds_consistently() {
        // A supplied normal is authoritative (§3/§4): this one is long enough to
        // normalise, so it sets the projection plane, the §4 winding vote is
        // skipped, and §3 fixes the default orientation so the fill *faces the
        // supplied normal* (wound CCW seen from +normal). Every fill face's
        // normal must therefore agree with the supplied normal (positive dot),
        // and the fill must be consistently wound.
        let dots = ring_fill_face_dots(5, Vec3::new(0.0, 0.3, 1.0));
        assert!(
            dots.iter().all(|d| *d > 0.0),
            "fill must face the supplied normal (positive dot): {dots:?}"
        );
    }

    #[test]
    fn explicit_normal_sign_flips_fill_orientation() {
        // §3: the supplied normal's sign drives the fill orientation. A +Z
        // normal yields fill faces pointing +Z; a −Z normal yields faces
        // pointing −Z. Flipping the supplied normal flips the fill.
        for &n in &[5usize, 6] {
            let plus = ring_fill_face_dots(n, Vec3::Z);
            assert!(
                plus.iter().all(|d| *d > 0.0),
                "+Z supplied normal must make fill faces point +Z: {plus:?}"
            );

            let minus = ring_fill_face_dots(n, -Vec3::Z);
            assert!(
                minus.iter().all(|d| *d > 0.0),
                "−Z supplied normal must make fill faces point −Z: {minus:?}"
            );

            // Cross-check the raw (un-projected) Z component flips sign with the
            // supplied normal: +Z fill faces have positive Z, −Z negative Z.
            let mut mesh_plus = LoopMesh::new();
            let edges_plus = convex_wire_ring(&mut mesh_plus, n);
            let res_plus = mesh_plus.triangle_fill(
                &edges_plus,
                &TriangleFillParams {
                    use_beauty: false,
                    use_dissolve: false,
                    normal: Some(Vec3::Z),
                },
            );
            let mut mesh_minus = LoopMesh::new();
            let edges_minus = convex_wire_ring(&mut mesh_minus, n);
            let res_minus = mesh_minus.triangle_fill(
                &edges_minus,
                &TriangleFillParams {
                    use_beauty: false,
                    use_dissolve: false,
                    normal: Some(-Vec3::Z),
                },
            );
            for &face in res_plus.faces() {
                mesh_plus.face_normal_update(face);
                assert!(mesh_plus.face_normal(face).z > 0.0, "+Z fill face faces +Z");
            }
            for &face in res_minus.faces() {
                mesh_minus.face_normal_update(face);
                assert!(
                    mesh_minus.face_normal(face).z < 0.0,
                    "−Z fill face faces −Z"
                );
            }
        }
    }

    #[test]
    fn convex_pentagon_dissolve_to_single_ngon() {
        let mut mesh = LoopMesh::new();
        let edges = convex_wire_ring(&mut mesh, 5);
        mesh.triangle_fill(
            &edges,
            &TriangleFillParams {
                use_beauty: false,
                use_dissolve: true,
                normal: None,
            },
        );
        assert_eq!(mesh.vertex_count(), 5, "no vertex created");
        assert_eq!(mesh.edge_count(), 5, "only boundary edges survive");
        assert_eq!(mesh.face_count(), 1, "odd-arity loop dissolves to 1 n-gon");
        assert_eq!(mesh.face_len(mesh.face_keys()[0]), 5);
        mesh.validate_topology();
    }

    #[test]
    fn raw_fill_emits_n_minus_two_triangles() {
        let mut mesh = LoopMesh::new();
        let n = 7;
        let edges = convex_wire_ring(&mut mesh, n);
        let result = mesh.triangle_fill(
            &edges,
            &TriangleFillParams {
                use_beauty: false,
                use_dissolve: false,
                normal: None,
            },
        );
        assert_eq!(mesh.vertex_count(), n, "no vertex created");
        assert_eq!(mesh.face_count(), n - 2, "simple n-gon → n-2 triangles");
        for face in mesh.face_keys() {
            assert_eq!(mesh.face_len(face), 3, "every fill face is a triangle");
        }
        // n boundary edges survive; the raw fill adds n-3 interior diagonals.
        assert_eq!(mesh.edge_count(), n + (n - 3));
        assert_eq!(
            result.edges().len(),
            n - 3,
            "geom.out reports only the new interior diagonals"
        );
        assert_eq!(result.faces().len(), n - 2);
        mesh.validate_topology();
    }

    #[test]
    fn fewer_than_three_edges_fills_nothing() {
        let mut mesh = LoopMesh::new();
        let v0 = mesh.create_vertex(Vec3::ZERO);
        let v1 = mesh.create_vertex(Vec3::X);
        let v2 = mesh.create_vertex(Vec3::Y);
        let e0 = mesh.create_edge([v0, v1], EdgeCreateFlags::NO_DUPLICATE);
        let e1 = mesh.create_edge([v1, v2], EdgeCreateFlags::NO_DUPLICATE);
        let result = mesh.triangle_fill(&[e0, e1], &TriangleFillParams::default());
        assert!(result.is_empty());
        assert_eq!(mesh.face_count(), 0);
    }

    /// Build a free wire ring of `n` verts on a circle of the given `radius`,
    /// centred at `center` in the z=0 plane, returning the ring edges.
    fn wire_ring_at(mesh: &mut LoopMesh, n: usize, center: Vec3, radius: f32) -> Vec<EdgeKey> {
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

    fn face_normal_z_signs(mesh: &mut LoopMesh) -> Vec<bool> {
        mesh.face_keys()
            .into_iter()
            .map(|face| {
                mesh.face_normal_update(face);
                mesh.face_normal(face).z > 0.0
            })
            .collect()
    }

    #[test]
    fn derived_winding_is_deterministic_and_shared_across_regions() {
        // §3: the derived normal is a function of the mesh and the input
        // buffer, never of hash order, so refilling the same input on fresh
        // meshes must wind identically every time, and every region of one
        // call shares it. An axis-aligned square has exactly equal edge
        // lengths at every corner, where the sign rests on §3.1's tie rule.
        let square = |mesh: &mut LoopMesh, offset: f32| -> Vec<EdgeKey> {
            let corners = [(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)];
            let verts: Vec<VertexKey> = corners
                .iter()
                .map(|&(x, y)| mesh.create_vertex(Vec3::new(x + offset, y, 0.0)))
                .collect();
            (0..4)
                .map(|i| {
                    mesh.create_edge(
                        [verts[i], verts[(i + 1) % 4]],
                        EdgeCreateFlags::NO_DUPLICATE,
                    )
                })
                .collect()
        };
        let params = TriangleFillParams::default();

        let mut first_signs: Option<Vec<bool>> = None;
        for _ in 0..16 {
            let mut mesh = LoopMesh::new();
            let mut edges = square(&mut mesh, 0.0);
            edges.extend(wire_ring_at(&mut mesh, 5, Vec3::new(5.0, 0.0, 0.0), 1.0));
            mesh.triangle_fill(&edges, &params);
            assert_eq!(mesh.face_count(), 2 + 3);
            let signs = face_normal_z_signs(&mut mesh);
            assert!(
                signs.iter().all(|&up| up == signs[0]),
                "both regions share one derived normal: {signs:?}"
            );
            match &first_signs {
                None => first_signs = Some(signs),
                Some(expected) => assert_eq!(&signs, expected, "winding varies run to run"),
            }
        }
    }

    #[test]
    fn two_disjoint_loops_both_fill_independently() {
        // §1.2.1 / §8: two disjoint closed loops in one edge set — each is a
        // connected component (boxes do not overlap) and fills independently.
        let mut mesh = LoopMesh::new();
        let mut edges = wire_ring_at(&mut mesh, 4, Vec3::new(-5.0, 0.0, 0.0), 1.0);
        edges.extend(wire_ring_at(&mut mesh, 5, Vec3::new(5.0, 0.0, 0.0), 1.0));

        let result = mesh.triangle_fill(&edges, &TriangleFillParams::default());

        // quad → 2 tris, pentagon → 3 tris.
        assert_eq!(mesh.face_count(), 2 + 3, "both regions filled");
        assert_eq!(mesh.vertex_count(), 9, "no vertex created");
        assert_eq!(result.faces().len(), 5);
        for face in mesh.face_keys() {
            assert_eq!(mesh.face_len(face), 3, "every fill face is a triangle");
        }
        mesh.validate_topology();
    }

    #[test]
    fn annulus_fills_band_and_leaves_hole_empty() {
        // §1.2.3 / §1.2.4 / §8: an outer loop enclosing an inner loop. The two
        // loops coalesce (inner box ⊂ outer box) into one region; the band is
        // tiled and the inner loop is left empty (no face covers the hole).
        let mut mesh = LoopMesh::new();
        let outer = wire_ring_at(&mut mesh, 4, Vec3::ZERO, 4.0);
        let inner = wire_ring_at(&mut mesh, 4, Vec3::ZERO, 1.0);
        let mut edges = outer.clone();
        edges.extend(inner.iter().copied());

        let result = mesh.triangle_fill(&edges, &TriangleFillParams::default());

        assert_eq!(mesh.vertex_count(), 8, "no vertex created");
        assert!(!result.faces().is_empty(), "band must be filled");
        for face in mesh.face_keys() {
            assert_eq!(mesh.face_len(face), 3, "every band face is a triangle");
        }
        // The four inner edges still bound the empty hole: each carries exactly
        // one fill face (the band side), never two (which would mean the hole
        // got covered).
        for &inner_edge in &inner {
            let face_count = mesh.edge_loop_keys(inner_edge).len();
            assert_eq!(
                face_count, 1,
                "inner edge {inner_edge:?} must have the band on one side only (hole empty)"
            );
        }
        // No fill triangle may have all three corners on the inner loop — that
        // would be a triangle inside the hole.
        let inner_verts: std::collections::HashSet<VertexKey> =
            inner.iter().flat_map(|&e| mesh.edge_vert_keys(e)).collect();
        for face in mesh.face_keys() {
            let all_inner = mesh
                .face_vert_keys(face)
                .iter()
                .all(|v| inner_verts.contains(v));
            assert!(!all_inner, "no triangle may fill the hole interior");
        }
        mesh.validate_topology();
    }

    #[test]
    fn annulus_dissolve_keeps_hole_empty() {
        // §7 and §8: a dissolved annulus keeps its hole empty. The pass joins the
        // band's triangles into n-gons across the fill edges, but refuses a join
        // whose rim would pass a vertex twice. The last join around the hole is
        // always one of those, so the annulus keeps χ = 0.
        let mut mesh = LoopMesh::new();
        let outer = wire_ring_at(&mut mesh, 4, Vec3::ZERO, 4.0);
        let inner = wire_ring_at(&mut mesh, 4, Vec3::ZERO, 1.0);
        let mut edges = outer.clone();
        edges.extend(inner.iter().copied());

        let result = mesh.triangle_fill(
            &edges,
            &TriangleFillParams {
                use_beauty: false,
                use_dissolve: true,
                normal: None,
            },
        );

        assert_eq!(mesh.vertex_count(), 8, "no vertex created");
        assert!(!result.faces().is_empty(), "dissolved band must survive");

        // The four inner edges still bound the empty hole: each carries exactly
        // one face (the band side), never two — the hole stays empty after the
        // dissolve.
        for &inner_edge in &inner {
            let face_count = mesh.edge_loop_keys(inner_edge).len();
            assert_eq!(
                face_count, 1,
                "inner edge {inner_edge:?} keeps the band on one side only (hole empty)"
            );
        }
        // The four outer edges likewise survive verbatim (input edges are never
        // dissolved, §7).
        for &outer_edge in &outer {
            assert!(
                mesh.edges.try_get(outer_edge).is_some(),
                "outer boundary edge {outer_edge:?} must survive the dissolve"
            );
        }

        // No surviving face may have all corners on the inner loop — that would
        // mean the hole got covered.
        let inner_verts: std::collections::HashSet<VertexKey> =
            inner.iter().flat_map(|&e| mesh.edge_vert_keys(e)).collect();
        for face in mesh.face_keys() {
            let all_inner = mesh
                .face_vert_keys(face)
                .iter()
                .all(|v| inner_verts.contains(v));
            assert!(!all_inner, "no surviving face may fill the hole interior");
        }

        // χ = V − E + F = 0 for a topological annulus (one face per side of the
        // band's loop, two boundary loops, hole empty). A filled hole would push
        // χ to 1.
        let chi = mesh.vertex_count() as i64 - mesh.edge_count() as i64 + mesh.face_count() as i64;
        assert_eq!(
            chi, 0,
            "dissolved annulus has Euler characteristic 0 (hole empty)"
        );

        // The band dissolves as far as the join rule allows (§7), to two faces
        // that meet along two fill edges, which no join can take. 8 verts, 8
        // boundary + 2 surviving fill edges = 10 edges, 2 faces (χ = 8 − 10 + 2
        // = 0).
        assert_eq!(
            mesh.edge_count(),
            10,
            "8 boundary edges + the 2 fill edges between the faces"
        );
        assert_eq!(
            mesh.face_count(),
            2,
            "the band dissolves to two large n-gons, not one ring"
        );

        mesh.validate_topology();
    }

    /// Build an axis-aligned rectangular annulus: an outer rectangle ring and a
    /// concentric inner rectangle ring (the hole), returning `(outer, inner)`
    /// edge sets. The four corners of each ring are placed explicitly so the
    /// band quads can be made elongated (driving the beautify contrast).
    fn rect_annulus(
        mesh: &mut LoopMesh,
        outer_half: Vec2,
        inner_half: Vec2,
    ) -> (Vec<EdgeKey>, Vec<EdgeKey>) {
        let ring = |mesh: &mut LoopMesh, h: Vec2| {
            let corners = [
                Vec3::new(-h.x, -h.y, 0.0),
                Vec3::new(h.x, -h.y, 0.0),
                Vec3::new(h.x, h.y, 0.0),
                Vec3::new(-h.x, h.y, 0.0),
            ];
            let verts: Vec<VertexKey> = corners.iter().map(|&c| mesh.create_vertex(c)).collect();
            (0..4)
                .map(|i| {
                    mesh.create_edge(
                        [verts[i], verts[(i + 1) % 4]],
                        EdgeCreateFlags::NO_DUPLICATE,
                    )
                })
                .collect::<Vec<_>>()
        };
        let outer = ring(mesh, outer_half);
        let inner = ring(mesh, inner_half);
        (outer, inner)
    }

    /// Like [`rect_annulus`] but the two rectangles are given by explicit
    /// lo/hi corners, so the hole can be placed off-centre. That skews the
    /// band, and the raw fill then has a long diagonal for beautify to rotate.
    fn rect_annulus_box(
        mesh: &mut LoopMesh,
        outer_lo: Vec2,
        outer_hi: Vec2,
        inner_lo: Vec2,
        inner_hi: Vec2,
    ) -> (Vec<EdgeKey>, Vec<EdgeKey>) {
        let ring = |mesh: &mut LoopMesh, lo: Vec2, hi: Vec2| {
            let corners = [
                Vec3::new(lo.x, lo.y, 0.0),
                Vec3::new(hi.x, lo.y, 0.0),
                Vec3::new(hi.x, hi.y, 0.0),
                Vec3::new(lo.x, hi.y, 0.0),
            ];
            let verts: Vec<VertexKey> = corners.iter().map(|&c| mesh.create_vertex(c)).collect();
            (0..4)
                .map(|i| {
                    mesh.create_edge(
                        [verts[i], verts[(i + 1) % 4]],
                        EdgeCreateFlags::NO_DUPLICATE,
                    )
                })
                .collect::<Vec<_>>()
        };
        let outer = ring(mesh, outer_lo, outer_hi);
        let inner = ring(mesh, inner_lo, inner_hi);
        (outer, inner)
    }

    /// The set of interior-diagonal endpoint pairs of a fill, keyed by rounded
    /// position so it is comparable across separate meshes. A diagonal is an
    /// edge of the live mesh that is *not* one of the supplied boundary edges.
    fn interior_diagonal_positions(
        mesh: &LoopMesh,
        boundary: &[EdgeKey],
    ) -> std::collections::HashSet<((i32, i32), (i32, i32))> {
        let boundary_set: std::collections::HashSet<EdgeKey> = boundary.iter().copied().collect();
        let key = |p: Vec3| ((p.x * 1000.0) as i32, (p.y * 1000.0) as i32);
        let mut out = std::collections::HashSet::new();
        for edge in mesh.edge_keys() {
            if boundary_set.contains(&edge) {
                continue;
            }
            let [a, b] = mesh.edge_vert_keys(edge);
            let ka = key(mesh.vertex_position(a));
            let kb = key(mesh.vertex_position(b));
            out.insert(if ka <= kb { (ka, kb) } else { (kb, ka) });
        }
        out
    }

    #[test]
    fn beauty_on_annulus_preserves_hole_and_boundary() {
        // §6 over a with-holes fill (§1.2.4): beautify must rotate only genuine
        // interior diagonals — never a loop edge or hole rim —
        // so the hole stays empty, every boundary/hole-rim edge survives, and
        // the band is still a valid all-triangle fill.
        let mut mesh = LoopMesh::new();
        let (outer, inner) = rect_annulus(&mut mesh, Vec2::new(4.0, 4.0), Vec2::new(1.0, 1.0));
        let mut edges = outer.clone();
        edges.extend(inner.iter().copied());

        let result = mesh.triangle_fill(
            &edges,
            &TriangleFillParams {
                use_beauty: true,
                use_dissolve: false,
                normal: None,
            },
        );

        assert_eq!(mesh.vertex_count(), 8, "beautify creates no vertex");
        assert!(!result.faces().is_empty(), "band must be filled");
        for face in mesh.face_keys() {
            assert_eq!(mesh.face_len(face), 3, "every band face is a triangle");
        }
        // Every outer-loop and hole-rim edge survives beautify untouched.
        for &boundary_edge in outer.iter().chain(inner.iter()) {
            assert!(
                mesh.edges.try_get(boundary_edge).is_some(),
                "boundary edge {boundary_edge:?} must survive beautify"
            );
        }
        // The hole stays empty: each inner edge carries exactly the band face on
        // one side, never two.
        for &inner_edge in &inner {
            assert_eq!(
                mesh.edge_loop_keys(inner_edge).len(),
                1,
                "inner edge {inner_edge:?} must keep the hole empty after beautify"
            );
        }
        // No triangle has all three corners on the inner loop (a hole-covering
        // triangle), and no fill edge connects two inner-loop vertices that are
        // not an original hole rim — that would be a diagonal rotated across the
        // hole.
        let inner_verts: std::collections::HashSet<VertexKey> =
            inner.iter().flat_map(|&e| mesh.edge_vert_keys(e)).collect();
        for face in mesh.face_keys() {
            let all_inner = mesh
                .face_vert_keys(face)
                .iter()
                .all(|v| inner_verts.contains(v));
            assert!(!all_inner, "beautify must not fill the hole interior");
        }
        let inner_rim: std::collections::HashSet<EdgeKey> = inner.iter().copied().collect();
        for edge in mesh.edge_keys() {
            let [a, b] = mesh.edge_vert_keys(edge);
            if inner_verts.contains(&a) && inner_verts.contains(&b) && !inner_rim.contains(&edge) {
                panic!("beautify rotated a diagonal across the hole: {edge:?}");
            }
        }
        mesh.validate_topology();
    }

    #[test]
    fn beauty_changes_annulus_raw_fill() {
        // Contrast: an annulus with a strongly *off-centre* hole (hugging the
        // left of a wide outer rectangle). The skewed band makes the raw
        // fill pick a long across-the-band diagonal; beautify must
        // rotate at least one such diagonal toward the shorter, Delaunay-like
        // choice — so the two interior-diagonal sets must differ.
        let outer_lo = Vec2::new(-10.0, -3.0);
        let outer_hi = Vec2::new(10.0, 3.0);
        let inner_lo = Vec2::new(-9.0, -2.0);
        let inner_hi = Vec2::new(-2.0, 2.0);

        let mut raw_mesh = LoopMesh::new();
        let (raw_outer, raw_inner) =
            rect_annulus_box(&mut raw_mesh, outer_lo, outer_hi, inner_lo, inner_hi);
        let mut raw_edges = raw_outer.clone();
        raw_edges.extend(raw_inner.iter().copied());
        raw_mesh.triangle_fill(
            &raw_edges,
            &TriangleFillParams {
                use_beauty: false,
                use_dissolve: false,
                normal: None,
            },
        );
        let raw_boundary: Vec<EdgeKey> =
            raw_outer.iter().chain(raw_inner.iter()).copied().collect();
        let raw_diagonals = interior_diagonal_positions(&raw_mesh, &raw_boundary);
        raw_mesh.validate_topology();

        let mut beauty_mesh = LoopMesh::new();
        let (beauty_outer, beauty_inner) =
            rect_annulus_box(&mut beauty_mesh, outer_lo, outer_hi, inner_lo, inner_hi);
        let mut beauty_edges = beauty_outer.clone();
        beauty_edges.extend(beauty_inner.iter().copied());
        beauty_mesh.triangle_fill(
            &beauty_edges,
            &TriangleFillParams {
                use_beauty: true,
                use_dissolve: false,
                normal: None,
            },
        );
        let beauty_boundary: Vec<EdgeKey> = beauty_outer
            .iter()
            .chain(beauty_inner.iter())
            .copied()
            .collect();
        let beauty_diagonals = interior_diagonal_positions(&beauty_mesh, &beauty_boundary);
        beauty_mesh.validate_topology();

        assert_ne!(
            raw_diagonals, beauty_diagonals,
            "beautify must change the with-holes interior triangulation"
        );
        // The beautified fill is still a valid all-triangle annulus with an
        // empty hole (sanity, so "changed" can't mean "corrupted").
        for face in beauty_mesh.face_keys() {
            assert_eq!(beauty_mesh.face_len(face), 3);
        }
        for &inner_edge in &beauty_inner {
            assert_eq!(
                beauty_mesh.edge_loop_keys(inner_edge).len(),
                1,
                "hole stays empty in the beautified off-centre annulus"
            );
        }
    }

    #[test]
    fn loose_dangling_edges_create_nothing() {
        // §1.2.2: a closed triangle with a dangling tail. The tail is trimmed
        // by the leaf-trim pass; only the triangle fills. A *purely* dangling
        // chain (no cycle) fills nothing.
        let mut mesh = LoopMesh::new();

        // Pure dangling chain: a 3-edge open path off to one side.
        let p0 = mesh.create_vertex(Vec3::new(10.0, 0.0, 0.0));
        let p1 = mesh.create_vertex(Vec3::new(11.0, 0.0, 0.0));
        let p2 = mesh.create_vertex(Vec3::new(12.0, 0.0, 0.0));
        let p3 = mesh.create_vertex(Vec3::new(13.0, 0.5, 0.0));
        let d0 = mesh.create_edge([p0, p1], EdgeCreateFlags::NO_DUPLICATE);
        let d1 = mesh.create_edge([p1, p2], EdgeCreateFlags::NO_DUPLICATE);
        let d2 = mesh.create_edge([p2, p3], EdgeCreateFlags::NO_DUPLICATE);

        let result = mesh.triangle_fill(&[d0, d1, d2], &TriangleFillParams::default());
        assert!(result.is_empty(), "a pure dangling chain bounds no region");
        assert_eq!(mesh.face_count(), 0);

        // A closed loop plus a dangling spur off one of its vertices: the spur
        // is trimmed, the loop fills.
        let mut mesh2 = LoopMesh::new();
        let ring = wire_ring_at(&mut mesh2, 4, Vec3::ZERO, 1.0);
        let spur_tip = mesh2.create_vertex(Vec3::new(3.0, 0.0, 0.0));
        let ring_v = mesh2.edge_vert_keys(ring[0])[0];
        let spur = mesh2.create_edge([ring_v, spur_tip], EdgeCreateFlags::NO_DUPLICATE);
        let mut edges = ring.clone();
        edges.push(spur);

        let result2 = mesh2.triangle_fill(&edges, &TriangleFillParams::default());
        assert_eq!(mesh2.face_count(), 2, "the quad fills (spur trimmed)");
        assert_eq!(result2.faces().len(), 2);
        // The spur edge survives untouched (the op never deletes input edges).
        assert!(mesh2.edges.try_get(spur).is_some(), "spur edge untouched");
        mesh2.validate_topology();
    }

    #[test]
    fn open_chain_fills_nothing() {
        // Three edges that form an open path, not a closed loop.
        let mut mesh = LoopMesh::new();
        let v0 = mesh.create_vertex(Vec3::new(0.0, 0.0, 0.0));
        let v1 = mesh.create_vertex(Vec3::new(1.0, 0.0, 0.0));
        let v2 = mesh.create_vertex(Vec3::new(2.0, 0.0, 0.0));
        let v3 = mesh.create_vertex(Vec3::new(3.0, 0.0, 0.0));
        let e0 = mesh.create_edge([v0, v1], EdgeCreateFlags::NO_DUPLICATE);
        let e1 = mesh.create_edge([v1, v2], EdgeCreateFlags::NO_DUPLICATE);
        let e2 = mesh.create_edge([v2, v3], EdgeCreateFlags::NO_DUPLICATE);
        let result = mesh.triangle_fill(&[e0, e1, e2], &TriangleFillParams::default());
        assert!(result.is_empty(), "open chain bounds no region");
        assert_eq!(mesh.face_count(), 0);
    }

    /// How the faces of a fill sit against a direction.
    #[derive(Clone, Copy, Debug, PartialEq)]
    enum Facing {
        /// Every face runs counter-clockwise seen from the direction's tip.
        Along,
        /// Every face runs clockwise seen from the direction's tip.
        Against,
        /// No face at all, faces on both sides, or a face edge-on to it.
        Mixed,
    }

    /// Twice the area vector of `face`, which points to the side its corners
    /// run counter-clockwise from.
    fn face_area_vector(mesh: &LoopMesh, face: FaceKey) -> Vec3 {
        let corners = mesh.face_vert_keys(face);
        let origin = mesh.vertex_position(corners[0]);
        corners[1..]
            .windows(2)
            .map(|pair| {
                (mesh.vertex_position(pair[0]) - origin)
                    .cross(mesh.vertex_position(pair[1]) - origin)
            })
            .sum()
    }

    fn fill_facing(mesh: &LoopMesh, faces: &[FaceKey], direction: Vec3) -> Facing {
        let dots: Vec<f32> = faces
            .iter()
            .map(|&face| face_area_vector(mesh, face).dot(direction))
            .collect();
        if !dots.is_empty() && dots.iter().all(|&dot| dot > 0.0) {
            Facing::Along
        } else if !dots.is_empty() && dots.iter().all(|&dot| dot < 0.0) {
            Facing::Against
        } else {
            Facing::Mixed
        }
    }

    /// A wire mesh with one vertex per position and one edge per endpoint
    /// pair, created in the order listed and stored with its endpoints as
    /// listed.
    fn wire_mesh(
        positions: &[Vec3],
        edge_endpoints: &[[usize; 2]],
    ) -> (LoopMesh, Vec<VertexKey>, Vec<EdgeKey>) {
        let mut mesh = LoopMesh::new();
        let verts: Vec<VertexKey> = positions
            .iter()
            .map(|&position| mesh.create_vertex(position))
            .collect();
        let edges = edge_endpoints
            .iter()
            .map(|&[first, second]| {
                mesh.create_edge([verts[first], verts[second]], EdgeCreateFlags::NO_DUPLICATE)
            })
            .collect();
        (mesh, verts, edges)
    }

    /// Fill `buffer` with a derived normal and no post-pass, returning the
    /// fill's triangles.
    fn derived_raw_fill(mesh: &mut LoopMesh, buffer: &[EdgeKey]) -> Vec<FaceKey> {
        let result = mesh.triangle_fill(buffer, &TriangleFillParams::default());
        mesh.validate_topology();
        result.faces().to_vec()
    }

    /// Corners of the axis-aligned `width` × 1 rectangle in the plane z = 0,
    /// from the origin and counter-clockwise seen from +Z.
    fn rectangle_corners(width: f32) -> [Vec3; 4] {
        [
            Vec3::new(0.0, 0.0, 0.0),
            Vec3::new(width, 0.0, 0.0),
            Vec3::new(width, 1.0, 0.0),
            Vec3::new(0.0, 1.0, 0.0),
        ]
    }

    /// The four edges of a quad ring, each stored from a corner to the next.
    const QUAD_RING: [[usize; 2]; 4] = [[0, 1], [1, 2], [2, 3], [3, 0]];

    /// A square ring in the plane z = `height` whose four vertices each carry
    /// a straight chain of `chain_length` more input edges, running outward
    /// in that plane. Vertices 0..4 are the ring, and the buffer lists the
    /// ring's edges and then the chains, nearest link first. The leaf trim
    /// (§1.2.2) strips the chains, so the fill is the ring's two triangles.
    ///
    /// Every vertex stores a normal whose z has the sign of `height`:
    /// (0, 0, ±1) on the ring and (1.5, 0, ±1) along the chains.
    fn ring_with_dangling_chains(
        height: f32,
        chain_length: usize,
    ) -> (LoopMesh, Vec<VertexKey>, Vec<EdgeKey>) {
        let ring = [(-1.0, -1.0), (1.0, -1.0), (1.0, 1.0), (-1.0, 1.0)];
        let mut positions = Vec::new();
        let mut edge_endpoints = Vec::new();
        for link in 0..=chain_length {
            for (corner, &(x, y)) in ring.iter().enumerate() {
                let reach = (link + 1) as f32;
                positions.push(Vec3::new(x * reach, y * reach, height));
                edge_endpoints.push(if link == 0 {
                    [corner, (corner + 1) % 4]
                } else {
                    [4 * (link - 1) + corner, 4 * link + corner]
                });
            }
        }
        let (mut mesh, verts, edges) = wire_mesh(&positions, &edge_endpoints);
        for (index, &vertex) in verts.iter().enumerate() {
            let tilt = if index < 4 { 0.0 } else { 1.5 };
            mesh.set_vertex_normal(vertex, Vec3::new(tilt, 0.0, height.signum()));
        }
        (mesh, verts, edges)
    }

    #[test]
    fn tied_corner_edges_are_crossed_in_disk_order() {
        // §3.1: the unit square's corners tie on magnitude, so the seed is
        // vertex 0, the first the buffer names, and its two edges tie on
        // length. Its corner normal is then (first − v) × (second − v) in the
        // order vertex 0's disk cycle reaches the two edges, which is the
        // order they were attached in, whatever the buffer leads with.
        let square = rectangle_corners(1.0);
        // Each presentation: the edges in creation order, then the buffer as
        // indices into that list.
        let presentations: [([[usize; 2]; 4], [usize; 4]); 3] = [
            // (0,1) attached first and leading the buffer: (1 − 0) × (3 − 0) = +Z.
            ([[0, 1], [1, 2], [2, 3], [0, 3]], [0, 1, 2, 3]),
            // The same mesh, (0,3) leading the buffer: still vertex 0, still +Z.
            ([[0, 1], [1, 2], [2, 3], [0, 3]], [3, 0, 1, 2]),
            // (0,3) attached first, the first buffer again: (3 − 0) × (1 − 0) = −Z.
            ([[0, 3], [0, 1], [1, 2], [2, 3]], [1, 2, 3, 0]),
        ];
        let facings = presentations.map(|(created, buffer_order)| {
            let (mut mesh, _, edges) = wire_mesh(&square, &created);
            let faces = derived_raw_fill(&mut mesh, &buffer_order.map(|index| edges[index]));
            assert_eq!(faces.len(), 2, "a quad fills with two triangles");
            fill_facing(&mesh, &faces, Vec3::Z)
        });
        assert_eq!(
            facings,
            [Facing::Along, Facing::Along, Facing::Against],
            "each presentation's facing relative to +Z"
        );
    }

    #[test]
    fn seed_corner_is_counted_twice() {
        // §3.2 step 2 on a ring in no plane whose corner magnitudes and edge
        // lengths are all distinct, so only the seed's weight is in play. The
        // running sum that starts on the seed's corner normal (vertex 1) and
        // then adds it again ends on one side of the ring's area vector; the
        // same walk started from zero ends on the other, because the third
        // corner then aligns the opposite way. Every coordinate is dyadic, so
        // both sums are exact.
        let ring = [
            Vec3::new(0.25, 2.0, -1.25),
            Vec3::new(-1.0, 0.5, -0.75),
            Vec3::new(-0.5, -0.5, 1.5),
            Vec3::new(0.5, -1.0, 0.75),
            Vec3::new(1.0, 0.0, -1.0),
        ];
        let seed_counted_twice = Vec3::new(4.875, -9.375, -7.875);
        let seed_counted_once = Vec3::new(10.25, 3.0625, 5.375);
        let area_vector: Vec3 = (0..5).map(|i| ring[i].cross(ring[(i + 1) % 5])).sum();
        assert!(
            area_vector.dot(seed_counted_twice) < 0.0 && area_vector.dot(seed_counted_once) > 0.0,
            "the two weights must fill the ring opposite ways"
        );

        let (mut mesh, _, edges) = wire_mesh(&ring, &[[0, 1], [1, 2], [2, 3], [3, 4], [4, 0]]);
        let derived = mesh.triangle_fill_derive_normal(&edges);
        let faces = derived_raw_fill(&mut mesh, &edges);
        assert_eq!(faces.len(), 3, "a pentagon fills with three triangles");
        assert_eq!(
            fill_facing(&mesh, &faces, seed_counted_twice),
            Facing::Along,
            "the fill faces the sum that counts the seed twice"
        );
        let expected = seed_counted_twice / seed_counted_twice.length();
        assert!(
            derived.abs_diff_eq(expected, 1e-6),
            "derived {derived}, expected {expected}"
        );
    }

    #[test]
    fn small_corners_decide_the_normal_whatever_the_stored_normals() {
        // §3.2: the 2 × 1 rectangle scaled by 2⁻¹² has corner magnitudes of
        // 2⁻⁴⁶ (about 1.4e-14) and a summed normal of squared length about
        // 3.6e-13, both far above step 4's 1e-35. Its corners therefore decide
        // the normal exactly as at full size: −Z from the buffer that leads
        // with (0,1) (seed vertex 0) and +Z from the one that leads with (1,2)
        // (seed vertex 1). Stored vertex normals belong to a net with no
        // corner at all (step 3), so neither sign of them may steer a fill.
        let scale = 1.0 / 4096.0;
        let rectangle = rectangle_corners(2.0).map(|corner| corner * scale + Vec3::Z);
        let mut facings = Vec::new();
        for buffer_order in [[0, 1, 2, 3], [1, 2, 3, 0]] {
            for stored_normal in [Vec3::Z, Vec3::NEG_Z] {
                let (mut mesh, verts, edges) = wire_mesh(&rectangle, &QUAD_RING);
                for &vertex in &verts {
                    mesh.set_vertex_normal(vertex, stored_normal);
                }
                let faces = derived_raw_fill(&mut mesh, &buffer_order.map(|index| edges[index]));
                assert_eq!(faces.len(), 2, "a quad fills with two triangles");
                facings.push(fill_facing(&mesh, &faces, Vec3::Z));
            }
        }
        assert_eq!(
            facings,
            [
                Facing::Against,
                Facing::Against,
                Facing::Along,
                Facing::Along
            ],
            "facing relative to +Z: each buffer under stored normals of +Z, then −Z"
        );
    }

    #[test]
    fn without_corners_the_fill_faces_the_stored_normal_sum() {
        // §3.2 step 3: three input edges meet at every ring vertex and one at
        // every tip, so no vertex is a corner and the normal is the sum of the
        // stored normals of every visited vertex, tips included. That sum is
        // oblique to the ring: (6, 0, 8) at z = 2 and (6, 0, −8) at z = −2.
        // §3.3: the fill faces it, so it turns over between the two heights.
        let mut facings = Vec::new();
        let mut derived_normals = Vec::new();
        let mut expected_normals = Vec::new();
        for height in [2.0f32, -2.0] {
            let (mut mesh, _, edges) = ring_with_dangling_chains(height, 1);
            let expected = Vec3::new(0.6, 0.0, 0.8 * height.signum());
            derived_normals.push(mesh.triangle_fill_derive_normal(&edges));
            let faces = derived_raw_fill(&mut mesh, &edges);
            assert_eq!(faces.len(), 2, "the trimmed ring fills with two triangles");
            facings.push(fill_facing(&mesh, &faces, expected));
            expected_normals.push(expected);
        }
        assert_eq!(
            facings,
            [Facing::Along, Facing::Along],
            "facing relative to the stored-normal sum, at z = 2 then z = −2"
        );
        for (derived, expected) in derived_normals.iter().zip(&expected_normals) {
            assert!(
                derived.abs_diff_eq(*expected, 1e-6),
                "derived {derived}, expected {expected}"
            );
        }
    }

    #[test]
    fn zero_magnitude_corners_give_plus_z_and_leave_stored_normals_unread() {
        // §3.1 counts input edges before the trim, so the middle vertex of
        // each two-edge chain is a corner, and a straight one: its magnitude
        // is exactly zero. The corner list is then not empty, so the stored
        // normals of §3.2 step 3 stay unread although they sum to
        // (12, 0, ±12); the sum stays zero and step 4 gives +Z at both heights.
        let mut facings = Vec::new();
        let mut derived_normals = Vec::new();
        for height in [2.0f32, -2.0] {
            let (mut mesh, _, edges) = ring_with_dangling_chains(height, 2);
            derived_normals.push(mesh.triangle_fill_derive_normal(&edges));
            let faces = derived_raw_fill(&mut mesh, &edges);
            assert_eq!(faces.len(), 2, "the trimmed ring fills with two triangles");
            facings.push(fill_facing(&mesh, &faces, Vec3::Z));
        }
        assert_eq!(
            facings,
            [Facing::Along, Facing::Along],
            "facing relative to +Z, at z = 2 then z = −2"
        );
        assert_eq!(derived_normals, [Vec3::Z, Vec3::Z]);
    }

    #[test]
    fn nan_in_the_summed_normal_falls_to_plus_z() {
        // §3.2 step 4: a NaN squared length fails the guard's comparison, so a
        // net whose corner normals carry a NaN derives +Z, as a zero sum does.
        let mut square = rectangle_corners(1.0);
        square[2].y = f32::NAN;
        let (mesh, _, edges) = wire_mesh(&square, &QUAD_RING);
        assert_eq!(mesh.triangle_fill_derive_normal(&edges), Vec3::Z);
    }

    #[test]
    fn derived_normal_is_the_side_the_fill_faces() {
        // §3.3: the derived normal is the side the fill faces, so the n-gon
        // `use_dissolve` leaves runs counter-clockwise seen from its tip. The
        // first two rows are that section's worked examples, which share a
        // vertex order and an edge order and still fill opposite ways. The
        // last two move the rectangle's seed from vertex 0 to vertex 1, by
        // rotating the buffer and by storing the first edge as (1,0) (§3.1's
        // visit order), and the shorter × longer corner normal turns with it.
        let in_order = [0, 1, 2, 3];
        let rotated = [1, 2, 3, 0];
        let first_edge_reversed = [[1, 0], [1, 2], [2, 3], [3, 0]];
        // Each row: width, edges as stored, buffer order, then the expected
        // normal and outline.
        let rows = [
            (1.0, QUAD_RING, in_order, Vec3::Z, [0, 1, 2, 3]),
            (2.0, QUAD_RING, in_order, Vec3::NEG_Z, [0, 3, 2, 1]),
            (2.0, QUAD_RING, rotated, Vec3::Z, [0, 1, 2, 3]),
            (2.0, first_edge_reversed, in_order, Vec3::Z, [0, 1, 2, 3]),
        ];
        let mut observed = Vec::new();
        let mut expected = Vec::new();
        for (width, stored_edges, buffer_order, expected_normal, expected_outline) in rows {
            let (mut mesh, verts, edges) = wire_mesh(&rectangle_corners(width), &stored_edges);
            let buffer = buffer_order.map(|index| edges[index]);
            let derived = mesh.triangle_fill_derive_normal(&buffer);
            let result = mesh.triangle_fill(
                &buffer,
                &TriangleFillParams {
                    use_beauty: false,
                    use_dissolve: true,
                    normal: None,
                },
            );
            assert_eq!(
                result.faces().len(),
                1,
                "a convex loop dissolves to one n-gon"
            );
            let mut outline: Vec<usize> = mesh
                .face_vert_keys(result.faces()[0])
                .iter()
                .map(|corner| verts.iter().position(|vertex| vertex == corner).unwrap())
                .collect();
            let start = outline.iter().position(|&index| index == 0).unwrap();
            outline.rotate_left(start);
            observed.push((derived, outline));
            expected.push((expected_normal, expected_outline.to_vec()));
        }
        assert_eq!(observed, expected);
    }

    #[test]
    fn repeated_buffer_edge_counts_once_at_its_endpoints() {
        // §3.1 counts the edges of the input *set* that meet at a vertex, so a
        // buffer naming edge (3,0) twice leaves vertices 3 and 0 the corners
        // they were. Counted per buffer entry they would each reach three and
        // drop out, moving the seed from vertex 0 to vertex 1, whose corner
        // normal has the opposite sign.
        let (mesh, _, edges) = wire_mesh(&rectangle_corners(2.0), &QUAD_RING);
        let repeated = [edges[0], edges[1], edges[2], edges[3], edges[3]];
        assert_eq!(
            [
                mesh.triangle_fill_derive_normal(&edges),
                mesh.triangle_fill_derive_normal(&repeated)
            ],
            [Vec3::NEG_Z, Vec3::NEG_Z]
        );
    }

    /// Fill `buffer` with `normal` as the parameter, returning the fill's
    /// triangles.
    fn supplied_normal_fill(
        mesh: &mut LoopMesh,
        buffer: &[EdgeKey],
        normal: Vec3,
        use_beauty: bool,
    ) -> Vec<FaceKey> {
        let result = mesh.triangle_fill(
            buffer,
            &TriangleFillParams {
                use_beauty,
                use_dissolve: false,
                normal: Some(normal),
            },
        );
        mesh.validate_topology();
        result.faces().to_vec()
    }

    /// The edges of a 3-vertex loop, each stored from a corner to the next.
    const TRIANGLE_RING: [[usize; 2]; 3] = [[0, 1], [1, 2], [2, 0]];

    /// An 8 × 4 rectangle (vertices 0..4) around a triangular hole (vertices
    /// 4..7) in the plane z = 0, both stored counter-clockwise seen from +Z,
    /// the rectangle's four edges first. No three vertices are collinear, and
    /// the band between the loops takes seven triangles.
    fn rectangle_with_triangular_hole() -> (LoopMesh, Vec<VertexKey>, Vec<EdgeKey>) {
        wire_mesh(
            &[
                Vec3::new(0.0, 0.0, 0.0),
                Vec3::new(8.0, 0.0, 0.0),
                Vec3::new(8.0, 4.0, 0.0),
                Vec3::new(0.0, 4.0, 0.0),
                Vec3::new(3.0, 1.0, 0.0),
                Vec3::new(5.0, 1.0, 0.0),
                Vec3::new(4.0, 3.0, 0.0),
            ],
            &[[0, 1], [1, 2], [2, 3], [3, 0], [4, 5], [5, 6], [6, 4]],
        )
    }

    #[test]
    fn three_vertex_loop_faces_a_supplied_normal() {
        // §3.3 and §4.1: a lone triangle faces the fill normal like any other
        // fill, whichever way its loop is walked.
        let triangle = [
            Vec3::new(0.0, 0.0, 0.0),
            Vec3::new(4.0, 0.0, 0.0),
            Vec3::new(1.0, 2.0, 0.0),
        ];
        let facings = [Vec3::Z, Vec3::NEG_Z].map(|normal| {
            let (mut mesh, _, edges) = wire_mesh(&triangle, &TRIANGLE_RING);
            let faces = supplied_normal_fill(&mut mesh, &edges, normal, false);
            assert_eq!(faces.len(), 1, "a 3-vertex loop fills with one triangle");
            fill_facing(&mesh, &faces, normal)
        });
        assert_eq!(
            facings,
            [Facing::Along, Facing::Along],
            "facing relative to the supplied normal, +Z then −Z"
        );
    }

    /// The corners of each face as indices into `verts`, from its first corner.
    fn face_corners(mesh: &LoopMesh, verts: &[VertexKey], faces: &[FaceKey]) -> Vec<Vec<usize>> {
        faces
            .iter()
            .map(|&face| vertex_indices(verts, &mesh.face_vert_keys(face)))
            .collect()
    }

    fn vertex_indices(verts: &[VertexKey], corners: &[VertexKey]) -> Vec<usize> {
        corners
            .iter()
            .map(|corner| verts.iter().position(|vertex| vertex == corner).unwrap())
            .collect()
    }

    /// The raw fill of a closed ring of level points at the given `x`, as
    /// triangles read from their first corners in creation order.
    fn level_ring_fill(ring_x: &[f32], normal: Vec3) -> Vec<Vec<usize>> {
        let positions: Vec<Vec3> = ring_x.iter().map(|&x| Vec3::X * x).collect();
        let ring: Vec<[usize; 2]> = (0..ring_x.len())
            .map(|start| [start, (start + 1) % ring_x.len()])
            .collect();
        let (mut mesh, verts, edges) = wire_mesh(&positions, &ring);
        let faces = supplied_normal_fill(&mut mesh, &edges, normal, false);
        face_corners(&mesh, &verts, &faces)
    }

    #[test]
    fn collinear_three_vertex_loop_puts_the_nearer_neighbour_first() {
        // §8: a level loop is swept from its leftmost vertex, whose nearer
        // neighbour is the left corner and whose farther one is the right. The
        // 2D x axis is −X under +Z and +X under −Z (§3.4), so the two normals
        // start from opposite ends.
        let fills = [Vec3::Z, Vec3::NEG_Z].map(|normal| level_ring_fill(&[0.0, 1.0, 3.0], normal));
        assert_eq!(fills, [[[1, 2, 0]], [[1, 0, 2]]], "under +Z, then −Z");
    }

    #[test]
    fn collinear_four_vertex_loop_puts_the_nearer_neighbour_first() {
        // As above; the edge that closes the first triangle gives the next
        // vertex along its second neighbour.
        let fills =
            [Vec3::Z, Vec3::NEG_Z].map(|normal| level_ring_fill(&[0.0, 1.0, 3.0, 7.0], normal));
        assert_eq!(
            fills,
            [[[2, 3, 0], [1, 2, 0]], [[1, 0, 3], [2, 1, 3]]],
            "under +Z, then −Z"
        );
    }

    #[test]
    fn collinear_five_vertex_loop_matches_the_worked_example() {
        // §8's figures, at 2D x = 0, -1, -3, -4, -2.
        assert_eq!(
            level_ring_fill(&[0.0, -1.0, -3.0, -4.0, -2.0], Vec3::NEG_Z),
            [[2, 3, 4], [4, 2, 1], [1, 4, 0]]
        );
    }

    const WORKED_EXAMPLE_NAMES: [&str; 6] = ["A", "B", "C", "p", "q", "r"];

    /// §1.2.4's worked example at (x, y, 0), whose 2D position under −Z is
    /// (x, y). `older_edge` is created first and left out of the returned input
    /// edges.
    fn worked_example(older_edge: Option<[usize; 2]>) -> (LoopMesh, Vec<VertexKey>, Vec<EdgeKey>) {
        let positions = [
            (0.0, 6.0),
            (6.0, -4.0),
            (-5.0, -5.0),
            (-1.0, 1.0),
            (1.0, -1.0),
            (-2.0, -2.0),
        ]
        .map(|(x, y)| Vec3::new(x, y, 0.0));
        let input = [[0, 1], [1, 2], [2, 0], [3, 4], [4, 5], [5, 3]];
        let endpoints: Vec<[usize; 2]> = older_edge.into_iter().chain(input).collect();
        let (mesh, verts, edges) = wire_mesh(&positions, &endpoints);
        let input_edges = edges[endpoints.len() - input.len()..].to_vec();
        (mesh, verts, input_edges)
    }

    /// Fill the worked example and name each listed face from its first corner
    /// and each listed edge by its stored ends.
    fn worked_example_fill(
        mesh: &mut LoopMesh,
        verts: &[VertexKey],
        edges: &[EdgeKey],
        [use_beauty, use_dissolve]: [bool; 2],
    ) -> (Vec<String>, Vec<String>) {
        let result = mesh.triangle_fill(
            edges,
            &TriangleFillParams {
                use_beauty,
                use_dissolve,
                normal: Some(Vec3::NEG_Z),
            },
        );
        mesh.validate_topology();
        let mut fill_faces = mesh.face_keys();
        fill_faces.retain(|face| result.faces().contains(face));
        assert_eq!(result.faces(), fill_faces, "faces in storage order");
        let name = |corners: &[VertexKey]| -> String {
            vertex_indices(verts, corners)
                .into_iter()
                .map(|index| WORKED_EXAMPLE_NAMES[index])
                .collect()
        };
        (
            result
                .faces()
                .iter()
                .map(|&face| name(&mesh.face_vert_keys(face)))
                .collect(),
            result
                .edges()
                .iter()
                .map(|&edge| name(&mesh.edge_vert_keys(edge)))
                .collect(),
        )
    }

    #[test]
    fn worked_example_creates_faces_and_edges_in_order() {
        // §1.2.4 gives the faces, and §5 the fill edges and their stored ends.
        let (mut mesh, verts, edges) = worked_example(None);
        let (faces, fill_edges) = worked_example_fill(&mut mesh, &verts, &edges, [false; 2]);
        assert_eq!(faces, ["CAp", "pAB", "Cpr", "qpB", "rqB", "CrB"]);
        assert_eq!(fill_edges, ["pC", "Ap", "Bp", "rC", "Bq", "Br"]);
    }

    #[test]
    fn a_fill_is_listed_in_storage_order() {
        // §5: the older edge C–r comes first although the third triangle is the
        // first to use it. Two freed face slots are taken last-freed first, so
        // the second triangle is stored ahead of the first.
        let (mut mesh, verts, edges) = worked_example(Some([2, 5]));
        let scrap = [0.0, 1.0].map(|x| {
            let corners = [(x, 20.0), (x + 0.5, 20.0), (x, 21.0)]
                .map(|(x, y)| mesh.create_vertex(Vec3::new(x, y, 0.0)));
            mesh.face_create_verts(&corners, FaceCreateFlags::NO_DUPLICATE)
        });
        for face in scrap {
            mesh.face_kill(face);
        }
        let (faces, fill_edges) = worked_example_fill(&mut mesh, &verts, &edges, [false; 2]);
        assert_eq!(faces, ["pAB", "CAp", "Cpr", "qpB", "rqB", "CrB"]);
        assert_eq!(fill_edges, ["Cr", "pC", "Ap", "Bp", "Bq", "Br"]);
    }

    #[test]
    fn dissolve_walks_the_fill_edges_in_storage_order() {
        // §7. With new edges only, the walk is pC Ap Bp rC Bq Br, and refuses rC
        // and Bq as in the section's example. With C–r older than the rest it is
        // Cr pC Ap Bp Bq Br: Cr and pC join three triangles into p r B C A, Ap
        // would pass B twice, Bp and Bq join the other three into A B r q p, and
        // Br would leave two separate rims.
        let observed = [None, Some([2, 5])].map(|older_edge| {
            let (mut mesh, verts, edges) = worked_example(older_edge);
            let (faces, fill_edges) = worked_example_fill(&mut mesh, &verts, &edges, [false, true]);
            let mut corner_sets: Vec<String> = faces
                .iter()
                .map(|face| {
                    let mut corners: Vec<char> = face.chars().collect();
                    corners.sort_unstable();
                    corners.into_iter().collect()
                })
                .collect();
            corner_sets.sort_unstable();
            (corner_sets, fill_edges)
        });
        assert_eq!(observed[0].0, ["ABCpqr", "BCqr"]);
        assert_eq!(observed[0].1, ["rC", "Bq"]);
        assert_eq!(observed[1].0, ["ABCpr", "ABpqr"]);
        assert_eq!(observed[1].1, ["Ap", "Br"]);
    }

    #[test]
    fn a_dissolve_walks_the_edges_beauty_leaves() {
        // §6: only B–p rotates, onto a new edge q–A stored after the rest. §7 then
        // walks pC Ap rC Bq Br qA. The first three joins make C A q p r B, Bq the
        // quad q A B r, and the last two edges, which these share, are refused.
        let (mut mesh, verts, edges) = worked_example(None);
        let (faces, fill_edges) = worked_example_fill(&mut mesh, &verts, &edges, [true, false]);
        assert_eq!(faces, ["CAp", "BqA", "Cpr", "rqB", "CrB", "qpA"]);
        assert_eq!(fill_edges, ["pC", "Ap", "rC", "Bq", "Br", "qA"]);

        let (mut mesh, verts, edges) = worked_example(None);
        let (faces, fill_edges) = worked_example_fill(&mut mesh, &verts, &edges, [true; 2]);
        let mut side_counts: Vec<usize> = faces.iter().map(String::len).collect();
        side_counts.sort_unstable();
        assert_eq!(side_counts, [4, 6]);
        assert_eq!(fill_edges, ["Br", "qA"]);
    }

    /// The edges of `mesh` that are not in `input`, in storage order.
    fn edges_outside(mesh: &LoopMesh, input: &[EdgeKey]) -> Vec<EdgeKey> {
        let mut edges = mesh.edge_keys();
        edges.retain(|edge| !input.contains(edge));
        edges
    }

    #[test]
    fn beauty_rotates_tied_edges_in_storage_order() {
        // §6: the raw fill is (3,2,1) (3,1,0) (4,3,0) (4,0,5). Its edges 1-3 and
        // 0-4 tie, and of two tied edges the later one in storage rotates first.
        // The second rotation then puts its edge and one face where the first left
        // room, so the order shows. An older wire 0-4 is stored ahead of 1-3.
        let ring = [
            (2.0, 0.0),
            (4.0, 2.0),
            (2.0, 4.0),
            (-2.0, 0.0),
            (-4.0, -2.0),
            (-2.0, -4.0),
        ]
        .map(|(x, y)| Vec3::new(x, y, 0.0));
        let sides = [[0, 1], [1, 2], [2, 3], [3, 4], [4, 5], [5, 0]];
        let beautified = [None, Some([0, 4])].map(|wire| {
            let endpoints: Vec<[usize; 2]> = sides.into_iter().chain(wire).collect();
            let (mut mesh, verts, edges) = wire_mesh(&ring, &endpoints);
            let input = &edges[..sides.len()];
            let result = mesh.triangle_fill(
                input,
                &TriangleFillParams {
                    use_beauty: true,
                    normal: Some(Vec3::NEG_Z),
                    ..Default::default()
                },
            );
            mesh.validate_topology();
            assert_eq!(result.faces(), mesh.face_keys());
            assert_eq!(result.edges(), edges_outside(&mesh, input));
            let edge_ends: Vec<Vec<usize>> = result
                .edges()
                .iter()
                .map(|&edge| vertex_indices(&verts, &mesh.edge_vert_keys(edge)))
                .collect();
            (face_corners(&mesh, &verts, result.faces()), edge_ends)
        });
        assert_eq!(
            beautified[0].0,
            [[1, 0, 2], [0, 5, 3], [0, 3, 2], [5, 4, 3]]
        );
        assert_eq!(beautified[0].1, [[0, 3], [0, 2], [5, 3]]);
        assert_eq!(
            beautified[1].0,
            [[1, 0, 2], [5, 4, 3], [0, 5, 3], [0, 3, 2]]
        );
        assert_eq!(beautified[1].1, [[5, 3], [0, 3], [0, 2]]);
    }

    #[test]
    fn beauty_keeps_an_input_edge_between_two_fill_faces() {
        // §6: the long diagonal rotates when it is a fill edge
        // (`use_beauty_rotates_interior_diagonal`). Here it is an input edge.
        let mut mesh = LoopMesh::new();
        let quad = thin_quad_ring(&mut mesh);
        let edges = [[1, 3], [0, 1], [1, 2], [2, 3], [3, 0]].map(|[start, end]| {
            mesh.create_edge([quad[start], quad[end]], EdgeCreateFlags::NO_DUPLICATE)
        });
        let result = mesh.triangle_fill(
            &edges,
            &TriangleFillParams {
                use_beauty: true,
                normal: Some(Vec3::NEG_Z),
                ..Default::default()
            },
        );
        mesh.validate_topology();
        assert_eq!(
            mesh.query_edge_exists(quad[1], quad[3]),
            Some(edges[0]),
            "the input diagonal stays"
        );
        assert_eq!(mesh.edge_loop_keys(edges[0]).len(), 2);
        assert!(result.edges().is_empty());
        assert_eq!(result.faces().len(), 2);
    }

    #[test]
    fn beauty_replaces_an_edge_and_a_face_that_were_already_there() {
        // §6: a diagonal and a face the fill finds rotate like its own. The face it
        // creates is on the diagonal's radial entry, so both new faces take that
        // one's data, and one of them takes the found face's key.
        let mut mesh = LoopMesh::new();
        let quad = thin_quad_ring(&mut mesh);
        let found_edge = mesh.create_edge([quad[1], quad[3]], EdgeCreateFlags::NO_DUPLICATE);
        let ring = QUAD_RING.map(|[start, end]| {
            mesh.create_edge([quad[start], quad[end]], EdgeCreateFlags::NO_DUPLICATE)
        });
        let found_face =
            mesh.face_create_verts(&[quad[3], quad[1], quad[2]], FaceCreateFlags::NO_DUPLICATE);
        mesh.set_face_material_index(found_face, 3);

        let result = mesh.triangle_fill(
            &ring,
            &TriangleFillParams {
                use_beauty: true,
                normal: Some(Vec3::NEG_Z),
                ..Default::default()
            },
        );
        mesh.validate_topology();

        assert!(mesh.edges.try_get(found_edge).is_none());
        assert_eq!(result.edges(), edges_outside(&mesh, &ring));
        assert_eq!(
            result
                .edges()
                .iter()
                .map(|&edge| mesh.edge_vert_keys(edge))
                .collect::<Vec<_>>(),
            [[quad[0], quad[2]]]
        );
        assert_eq!(result.faces(), mesh.face_keys());
        assert_eq!(result.faces()[0], found_face);
        assert_eq!(
            face_corners(&mesh, &quad, result.faces()),
            [[3, 0, 2], [0, 1, 2]]
        );
        for &face in result.faces() {
            assert_eq!(mesh.face_material_index(face), 0);
        }
    }

    #[test]
    fn beauty_rotates_the_faces_the_vote_has_turned() {
        // §6: the pass sees the faces after the §4 vote. The derived normal is −Z,
        // and the four side faces run their edges as that fill would, so the raw
        // fill is (1,3,2) (1,0,3) and its one diagonal rotates from there.
        let kite =
            [(0.0, -1.0), (-3.0, 0.0), (0.0, 0.5), (3.0, 0.0)].map(|(x, y)| Vec3::new(x, y, 0.0));
        let (mut mesh, verts, edges) = wire_mesh(&kite, &QUAD_RING);
        for [start, end] in QUAD_RING {
            raise_side_face(&mut mesh, verts[start], verts[end]);
        }
        assert_eq!(mesh.triangle_fill_derive_normal(&edges), Vec3::NEG_Z);
        let result = mesh.triangle_fill(
            &edges,
            &TriangleFillParams {
                use_beauty: true,
                ..Default::default()
            },
        );
        mesh.validate_topology();
        assert_eq!(
            face_corners(&mesh, &verts, result.faces()),
            [[1, 0, 2], [0, 3, 2]]
        );
        assert_eq!(fill_facing(&mesh, result.faces(), Vec3::Z), Facing::Along);
    }

    /// A fill whose sides find older edges. An edge listed in `older` is created
    /// first and is not an input edge, so where it is parallel to an input edge
    /// the fill uses it instead, as a fill edge (§5). A face on such an edge is
    /// then joined to the fill by the dissolve pass.
    struct FillOverOlderEdges {
        mesh: LoopMesh,
        verts: Vec<VertexKey>,
        older: Vec<EdgeKey>,
        input: Vec<EdgeKey>,
    }

    impl FillOverOlderEdges {
        fn new(positions: &[(f32, f32)], older: &[[usize; 2]], input: &[[usize; 2]]) -> Self {
            let mut mesh = LoopMesh::new();
            let verts: Vec<VertexKey> = positions
                .iter()
                .map(|&(x, y)| mesh.create_vertex(Vec3::new(x, y, 0.0)))
                .collect();
            let [older, input] = [older, input].map(|endpoints| {
                endpoints
                    .iter()
                    .map(|&ends| {
                        mesh.create_edge(ends.map(|end| verts[end]), EdgeCreateFlags::NONE)
                    })
                    .collect()
            });
            Self {
                mesh,
                verts,
                older,
                input,
            }
        }

        /// A face on the first edge found between each pair of `corners`, which is
        /// the older one of two that are parallel.
        fn add_face(&mut self, corners: &[usize]) -> FaceKey {
            let corners: Vec<VertexKey> = corners.iter().map(|&index| self.verts[index]).collect();
            self.mesh.face_create_verts(&corners, FaceCreateFlags::NONE)
        }

        fn dissolved_fill(&mut self) -> TriangleFillResult {
            let result = self.mesh.triangle_fill(
                &self.input,
                &TriangleFillParams {
                    use_dissolve: true,
                    normal: Some(Vec3::NEG_Z),
                    ..Default::default()
                },
            );
            self.mesh.validate_topology();
            result
        }

        fn corners(&self, face: FaceKey) -> Vec<usize> {
            vertex_indices(&self.verts, &self.mesh.face_vert_keys(face))
        }

        /// How many faces the edge has, or `None` if it is gone.
        fn face_count_on(&self, edge: EdgeKey) -> Option<usize> {
            self.mesh.edges.try_get(edge)?;
            Some(self.mesh.edge_loop_keys(edge).len())
        }
    }

    /// Vertices 0 to 2 make a triangle that a fill facing −Z runs 2 → 0 → 1. The
    /// rest are corners for faces beside it.
    const TRIANGLE_AND_SPARES: [(f32, f32); 5] = [
        (0.0, 2.0),
        (2.0, 0.0),
        (-2.0, -1.0),
        (3.0, -3.0),
        (-3.0, 3.0),
    ];

    /// Vertices 0 to 3 make a quad whose fill facing −Z is 1 → 0 → 3 and
    /// 2 → 1 → 3. Vertex 4 is a corner for a face beside it.
    const QUAD_AND_SPARE: [(f32, f32); 5] =
        [(0.0, 2.0), (-2.0, 0.0), (0.0, -2.0), (2.0, 0.0), (3.0, 3.0)];

    #[test]
    fn dissolve_keeps_an_input_edge_two_joined_faces_share() {
        // §7: the fill triangle and the quad share the run 0-1-2. They join at the
        // older 0-1, which is killed, and the input edge 1-2 stays as a wire. The
        // union runs as the triangle does and takes its data, whichever way the
        // quad runs, since the triangle is on the edge's radial entry.
        for quad in [[1, 0, 3, 2], [0, 1, 2, 3]] {
            let mut fill = FillOverOlderEdges::new(&TRIANGLE_AND_SPARES, &[[0, 1]], &TRIANGLE_RING);
            let quad_face = fill.add_face(&quad);
            fill.mesh.set_face_material_index(quad_face, 3);
            let result = fill.dissolved_fill();

            assert_eq!(fill.mesh.face_keys(), result.faces(), "quad {quad:?}");
            assert_eq!(result.faces().len(), 1, "quad {quad:?}");
            assert_eq!(fill.corners(result.faces()[0]), [2, 0, 3], "quad {quad:?}");
            assert_eq!(fill.mesh.face_material_index(result.faces()[0]), 0);
            assert!(result.edges().is_empty());
            assert_eq!(fill.face_count_on(fill.older[0]), None);
            assert_eq!(
                [0, 1, 2].map(|side| fill.face_count_on(fill.input[side])),
                [Some(0), Some(0), Some(1)],
                "faces on the input edges, quad {quad:?}"
            );
        }
    }

    #[test]
    fn dissolve_keeps_a_vertex_two_joined_faces_enclose() {
        // §7: the two triangles join at the older 1-3, and the quad they make
        // shares the run 0-1-2-3 with the pentagon. Only that run meets vertex 2,
        // which stays with its two input edges.
        let mut fill = FillOverOlderEdges::new(&QUAD_AND_SPARE, &[[1, 3], [0, 1]], &QUAD_RING);
        fill.add_face(&[0, 1, 2, 3, 4]);
        let result = fill.dissolved_fill();

        assert_eq!(fill.mesh.vertex_count(), 5, "no vertex is removed");
        assert_eq!(fill.mesh.face_keys(), result.faces());
        assert_eq!(result.faces().len(), 1);
        assert_eq!(fill.corners(result.faces()[0]), [0, 3, 4]);
        assert!(result.edges().is_empty());
        assert_eq!(
            [0, 1, 2, 3].map(|side| fill.face_count_on(fill.input[side])),
            [Some(0), Some(0), Some(0), Some(1)],
            "faces on the input edges"
        );
    }

    #[test]
    fn dissolve_keeps_a_fill_edge_it_has_passed() {
        // §7: at the older 0-1 the triangle 1 → 0 → 3 and the pentagon also meet
        // at vertex 3, so the join is refused. The triangles then join at 1-3, and
        // their quad joins the pentagon at the older 2-3. The run they share takes
        // in 0-1, which is not tried again and stays as a wire fill edge.
        let mut fill =
            FillOverOlderEdges::new(&QUAD_AND_SPARE, &[[0, 1], [1, 3], [2, 3]], &QUAD_RING);
        fill.add_face(&[0, 1, 2, 3, 4]);
        let result = fill.dissolved_fill();

        assert_eq!(fill.mesh.face_keys(), result.faces());
        assert_eq!(result.faces().len(), 1);
        assert_eq!(fill.corners(result.faces()[0]), [0, 3, 4]);
        assert_eq!(result.edges(), [fill.older[0]]);
        assert_eq!(
            [0, 1, 2].map(|index| fill.face_count_on(fill.older[index])),
            [Some(0), None, None],
            "faces on the older edges"
        );
    }

    #[test]
    fn dissolve_keeps_a_union_that_repeats_a_face() {
        // §7: the triangles join into a quad on the corners of a face that is
        // there already. Both stay, and only the union is a fill face.
        let mut fill = FillOverOlderEdges::new(&QUAD_AND_SPARE, &[], &QUAD_RING);
        let quad_face = fill.add_face(&[0, 1, 2, 3]);
        let result = fill.dissolved_fill();

        assert_eq!(fill.mesh.face_count(), 2, "the old face and the union");
        assert_eq!(result.faces().len(), 1);
        assert_ne!(result.faces()[0], quad_face);
        assert_eq!(fill.corners(result.faces()[0]), [2, 1, 0, 3]);
        assert_eq!(fill.corners(quad_face), [0, 1, 2, 3]);
        assert!(result.edges().is_empty());
        assert_eq!(fill.mesh.edge_count(), 4);
    }

    #[test]
    fn a_refused_join_leaves_the_second_face_reversed() {
        // §7: the triangle and the pentagon both run the older edge 0 → 1, so the
        // pentagon, second on the edge, is turned round first. They also meet at
        // vertex 2, away from that edge, so the join is refused and nothing else
        // changes. A pentagon that runs 1 → 0 is left alone.
        for (pentagon, expected) in [
            ([0, 1, 3, 2, 4], [0, 4, 2, 3, 1]),
            ([1, 0, 4, 2, 3], [1, 0, 4, 2, 3]),
        ] {
            let mut fill = FillOverOlderEdges::new(&TRIANGLE_AND_SPARES, &[[0, 1]], &TRIANGLE_RING);
            let pentagon_face = fill.add_face(&pentagon);
            let result = fill.dissolved_fill();

            assert_eq!(fill.corners(pentagon_face), expected);
            assert_eq!(fill.mesh.face_count(), 2);
            assert_eq!(result.faces().len(), 1);
            assert_eq!(fill.corners(result.faces()[0]), [2, 0, 1]);
            assert_eq!(result.edges(), fill.older);
        }
    }

    #[test]
    fn square_in_a_square_fills_only_the_band() {
        // §1.2.4 worked by hand: half-widths 4 (vertices 0 to 3) and 1 (4 to 7).
        // The first three triangles come from splices to 7 and 6.
        let square = |half: f32| {
            [(-half, -half), (half, -half), (half, half), (-half, half)]
                .map(|(x, y)| Vec3::new(x, y, 0.0))
        };
        let inner_ring = QUAD_RING.map(|ends| ends.map(|end| end + 4));
        let (mut mesh, verts, edges) = wire_mesh(
            &[square(4.0), square(1.0)].concat(),
            &[QUAD_RING, inner_ring].concat(),
        );
        let faces = supplied_normal_fill(&mut mesh, &edges, Vec3::NEG_Z, false);
        assert_eq!(
            face_corners(&mesh, &verts, &faces),
            [
                [0, 3, 7],
                [7, 3, 2],
                [7, 2, 6],
                [6, 2, 1],
                [0, 7, 4],
                [5, 6, 1],
                [0, 4, 5],
                [0, 5, 1]
            ]
        );
    }

    #[test]
    fn vertex_on_a_candidate_border_counts_as_inside() {
        // §1.2.4's interior test: vertex 1 lies on the side 3 → 0 of the
        // candidate (2, 3, 0), so the sweep splices to it instead of emitting.
        let ring = [(0.0, 1.0), (1.0, 1.0), (1.0, 0.0), (4.0, 1.0), (3.0, 4.0)]
            .map(|(x, y)| Vec3::new(x, y, 0.0));
        let (mut mesh, verts, edges) = wire_mesh(&ring, &[[0, 1], [1, 2], [2, 3], [3, 4], [4, 0]]);
        let faces = supplied_normal_fill(&mut mesh, &edges, Vec3::Z, false);
        assert_eq!(
            face_corners(&mesh, &verts, &faces),
            [[3, 4, 0], [2, 3, 1], [1, 3, 0]]
        );
    }

    #[test]
    fn a_vertex_with_252_input_edges_fills_nothing() {
        // §1.2.2's limit, on blades that share only a hub: each brings two edges
        // to it, and each loose spoke one. The limit is on input edges, so a spoke
        // counts although the trim removes it. A free triangle in the same call is
        // not filled either.
        let filled = [(125, 0), (125, 1), (125, 2), (126, 0)].map(|(blades, spokes)| {
            let mut positions = vec![Vec3::ZERO];
            let mut endpoints = Vec::new();
            for blade in 0..blades {
                let first = positions.len();
                for side in 0..2 {
                    let turn = (2 * blade + side) as f32 / (2 * blades) as f32;
                    let (sin, cos) = (turn * TAU).sin_cos();
                    positions.push(Vec3::new(cos, sin, 0.0));
                }
                endpoints.extend([[0, first], [first, first + 1], [first + 1, 0]]);
            }
            for spoke in 0..spokes {
                endpoints.push([0, positions.len()]);
                positions.push(Vec3::new(2.0, spoke as f32, 0.0));
            }
            let free = positions.len();
            positions
                .extend([(5.0, 0.0), (6.0, 0.0), (5.0, 1.0)].map(|(x, y)| Vec3::new(x, y, 0.0)));
            endpoints.extend([[free, free + 1], [free + 1, free + 2], [free + 2, free]]);
            let (mut mesh, _, edges) = wire_mesh(&positions, &endpoints);
            let result = mesh.triangle_fill(
                &edges,
                &TriangleFillParams {
                    normal: Some(Vec3::Z),
                    ..Default::default()
                },
            );
            assert_eq!(mesh.face_count(), result.faces().len());
            !result.is_empty()
        });
        assert_eq!(
            filled,
            [true, true, false, false],
            "at 250, 251, 252 and 252 input edges"
        );
    }

    #[test]
    fn a_repeated_buffer_edge_changes_nothing() {
        // `edges` is a set (§1): naming a side twice must not make its ends
        // junctions, which would fill the hole.
        let fills = [false, true].map(|repeat| {
            let (mut mesh, verts, mut edges) = rectangle_with_triangular_hole();
            if repeat {
                edges.extend([edges[0], edges[4]]);
            }
            let faces = supplied_normal_fill(&mut mesh, &edges, Vec3::Z, false);
            face_corners(&mesh, &verts, &faces)
        });
        assert_eq!(fills[0].len(), 7, "the band takes seven triangles");
        assert_eq!(fills[0], fills[1]);
    }

    #[test]
    fn non_finite_positions_do_not_panic() {
        for bad in [f32::NAN, -f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            for vertex in 0..7 {
                for use_beauty in [false, true] {
                    let (mut mesh, verts, edges) = rectangle_with_triangular_hole();
                    let position = mesh.vertex_position(verts[vertex]);
                    mesh.set_vertex_position(verts[vertex], Vec3::new(position.x, bad, 0.0));
                    supplied_normal_fill(&mut mesh, &edges, Vec3::Z, use_beauty);
                }
            }
        }
    }

    #[test]
    fn crowded_nets_finish_with_a_valid_mesh() {
        // Random nets on a 4 × 4 grid: junctions, crossings, vertices in line and
        // vertices at one position, which the sweep's stop and tie rules bound.
        let mut state = 0x2545_f491_u32;
        let mut next = |limit: u32| {
            state ^= state << 13;
            state ^= state >> 17;
            state ^= state << 5;
            state % limit
        };
        for _ in 0..400 {
            let positions: Vec<Vec3> = (0..10)
                .map(|_| Vec3::new(next(4) as f32, next(4) as f32, 0.0))
                .collect();
            let endpoints: Vec<[usize; 2]> = (0..16)
                .map(|_| {
                    let start = next(10);
                    [start as usize, ((start + 1 + next(9)) % 10) as usize]
                })
                .collect();
            for use_beauty in [false, true] {
                let (mut mesh, _, edges) = wire_mesh(&positions, &endpoints);
                let result = mesh.triangle_fill(
                    &edges,
                    &TriangleFillParams {
                        use_beauty,
                        use_dissolve: false,
                        normal: Some(Vec3::Z),
                    },
                );
                mesh.validate_topology();
                let faces = result.faces();
                let distinct: std::collections::HashSet<FaceKey> = faces.iter().copied().collect();
                assert_eq!(distinct.len(), faces.len(), "each fill face is listed once");
                assert_eq!(mesh.face_count(), faces.len());
                if use_beauty {
                    assert_eq!(result.edges(), edges_outside(&mesh, &edges));
                }
            }
        }
    }

    #[test]
    fn raw_concave_loop_tiles_its_outline_facing_a_supplied_normal() {
        // §1.1 and §3.3: an L of area 3 with one reflex corner. Each outline edge
        // borders one triangle and each diagonal two, so four triangles that all
        // face the normal tile the L, with no overlap and none outside it.
        let l_shape = [
            Vec3::new(0.0, 0.0, 0.0),
            Vec3::new(2.0, 0.0, 0.0),
            Vec3::new(2.0, 1.0, 0.0),
            Vec3::new(1.0, 1.0, 0.0),
            Vec3::new(1.0, 2.0, 0.0),
            Vec3::new(0.0, 2.0, 0.0),
        ];
        let ring = [[0, 1], [1, 2], [2, 3], [3, 4], [4, 5], [5, 0]];
        let observed = [Vec3::Z, Vec3::NEG_Z].map(|normal| {
            let (mut mesh, _, edges) = wire_mesh(&l_shape, &ring);
            let faces = supplied_normal_fill(&mut mesh, &edges, normal, false);
            let area: f32 = faces
                .iter()
                .map(|&face| face_area_vector(&mesh, face).length() / 2.0)
                .sum();
            for edge in mesh.edge_keys() {
                let expected = if edges.contains(&edge) { 1 } else { 2 };
                assert_eq!(
                    mesh.edge_loop_keys(edge).len(),
                    expected,
                    "triangles on edge {:?} under {normal}",
                    mesh.edge_vert_keys(edge)
                );
            }
            (faces.len(), area, fill_facing(&mesh, &faces, normal))
        });
        assert_eq!(
            observed,
            [(4, 3.0, Facing::Along); 2],
            "triangles, total area and facing, under +Z then −Z"
        );
    }

    #[test]
    fn holed_region_faces_a_supplied_normal() {
        // §3.3: a region with a hole faces the fill normal, with and without
        // the beautify pass, and a supplied normal reaches it through region
        // discovery and coalescing.
        let mut facings = Vec::new();
        for normal in [Vec3::Z, Vec3::NEG_Z] {
            for use_beauty in [false, true] {
                let (mut mesh, _, edges) = rectangle_with_triangular_hole();
                let faces = supplied_normal_fill(&mut mesh, &edges, normal, use_beauty);
                assert_eq!(faces.len(), 7, "the band takes seven triangles");
                facings.push(fill_facing(&mesh, &faces, normal));
            }
        }
        assert_eq!(
            facings,
            [Facing::Along; 4],
            "facing relative to the supplied normal: +Z raw, +Z beautified, then −Z"
        );
    }

    #[test]
    fn hole_far_from_the_origin_stays_empty_whichever_way_it_is_listed() {
        // §1.2.4: the hole stays empty whichever way its edges run. Its area of
        // 0.5 is lost in products of whole coordinates near 10^8, so the interior
        // test has to work from the vertices' offsets from each other.
        let hole_listings = [[[4, 5], [5, 6], [6, 4]], [[4, 6], [6, 5], [5, 4]]];
        let observed = hole_listings.map(|hole_ring| {
            let positions = [
                (0.0, 0.0),
                (4.0, 0.0),
                (4.0, 4.0),
                (0.0, 4.0),
                (1.0, 1.0),
                (2.0, 1.0),
                (1.0, 2.0),
            ]
            .map(|(x, y)| Vec3::new(10000.0 + x, 10000.0 + y, 0.0));
            let (mut mesh, verts, edges) =
                wire_mesh(&positions, &[&QUAD_RING[..], &hole_ring[..]].concat());
            let faces = supplied_normal_fill(&mut mesh, &edges, Vec3::Z, false);
            let area: f32 = faces
                .iter()
                .map(|&face| face_area_vector(&mesh, face).length() / 2.0)
                .sum();
            let hole_filled = faces.iter().any(|&face| {
                mesh.face_vert_keys(face)
                    .iter()
                    .all(|corner| verts[4..].contains(corner))
            });
            let facing = fill_facing(&mesh, &faces, Vec3::Z);
            (faces.len(), mesh.edge_count(), area, hole_filled, facing)
        });
        assert_eq!(
            observed,
            [(7, 14, 15.5, false, Facing::Along); 2],
            "triangles, edges, area, hole filled and facing, with the hole listed \
             along the outer loop and then against it"
        );
    }

    /// A triangle that runs `start` → `end` and then to a new apex above the
    /// side's midpoint, on the edge that already joins the two.
    fn raise_side_face(mesh: &mut LoopMesh, start: VertexKey, end: VertexKey) {
        let midpoint = (mesh.vertex_position(start) + mesh.vertex_position(end)) * 0.5;
        let apex = mesh.create_vertex(midpoint + Vec3::Z);
        mesh.face_create_verts(&[start, end, apex], FaceCreateFlags::NO_DUPLICATE);
    }

    #[test]
    fn neighbouring_faces_turn_a_holed_region_over() {
        // §4 over a region with a hole. Vertex 1 leads the buffer, so it is
        // the seed and the derived normal is +Z. A face on each rectangle side
        // runs it 0 → 1 → 2 → 3 → 0, the way a fill facing +Z runs it, so all
        // four sides vote −1 and the whole fill turns to −Z.
        let (mut mesh, verts, edges) = rectangle_with_triangular_hole();
        for [start, end] in QUAD_RING {
            raise_side_face(&mut mesh, verts[start], verts[end]);
        }
        let buffer = [1, 2, 3, 0, 4, 5, 6].map(|index| edges[index]);
        assert_eq!(mesh.triangle_fill_derive_normal(&buffer), Vec3::Z);
        let faces = derived_raw_fill(&mut mesh, &buffer);
        assert_eq!(faces.len(), 7, "the band takes seven triangles");
        assert_eq!(fill_facing(&mesh, &faces, Vec3::Z), Facing::Against);
    }

    #[test]
    fn corners_decide_the_normal_down_to_the_length_floor() {
        // §3.2 step 4 at its 1e-35 floor. The 2 × 1 rectangle's corners give
        // −Z from this buffer. Scaled by 2⁻³⁰ the sum's squared length is
        // about 7.5e-35 and the corners still decide; by 2⁻³¹ it is about
        // 4.7e-36 and the normal falls to +Z.
        let mut above_floor = Vec::new();
        let mut derived_normals = Vec::new();
        let mut facings = Vec::new();
        for halvings in [30, 31] {
            let scale = 0.5f32.powi(halvings);
            let rectangle = rectangle_corners(2.0).map(|corner| corner * scale);
            let (mut mesh, _, edges) = wire_mesh(&rectangle, &QUAD_RING);
            let length_squared = mesh
                .triangle_fill_corner_normal_sum(&edges)
                .length_squared();
            above_floor.push(length_squared > 1e-35);
            derived_normals.push(mesh.triangle_fill_derive_normal(&edges));
            let faces = derived_raw_fill(&mut mesh, &edges);
            assert_eq!(faces.len(), 2, "a quad fills with two triangles");
            facings.push(fill_facing(&mesh, &faces, Vec3::Z));
        }
        assert_eq!(above_floor, [true, false], "the two scales bracket 1e-35");
        assert_eq!(derived_normals, [Vec3::NEG_Z, Vec3::Z]);
        assert_eq!(facings, [Facing::Against, Facing::Along]);
    }

    #[test]
    fn opposed_rims_share_one_vote() {
        // §4: one tally and one decision per call. Two disjoint 3-vertex rims
        // vote opposite ways, the first with two faces and the second with
        // three, so the second decides for both whichever is listed first.
        let positions = [
            Vec3::new(0.0, 0.0, 0.0),
            Vec3::new(4.0, 0.0, 0.0),
            Vec3::new(1.0, 2.0, 0.0),
            Vec3::new(8.0, 0.0, 0.0),
            Vec3::new(12.0, 0.0, 0.0),
            Vec3::new(9.0, 2.0, 0.0),
        ];
        let stored = [[2, 1], [2, 0], [1, 0], [3, 4], [4, 5], [5, 3]];
        // Each row: the buffer, the derived normal, and the facing relative to
        // +Z that both triangles take.
        let rows = [
            // Seed vertex 2. Votes +2 and −3: both turn over.
            ([0, 1, 2, 3, 4, 5], Vec3::Z, Facing::Against),
            // Seed vertex 3. Votes −2 and +3: both keep the derived normal.
            ([3, 4, 5, 0, 1, 2], Vec3::NEG_Z, Facing::Against),
        ];
        let mut observed = Vec::new();
        for (buffer_order, expected_normal, _) in rows {
            let (mut mesh, verts, edges) = wire_mesh(&positions, &stored);
            for [start, end] in [[2, 1], [1, 0], [3, 4], [4, 5], [5, 3]] {
                raise_side_face(&mut mesh, verts[start], verts[end]);
            }
            let buffer = buffer_order.map(|index| edges[index]);
            assert_eq!(mesh.triangle_fill_derive_normal(&buffer), expected_normal);
            let faces = derived_raw_fill(&mut mesh, &buffer);
            assert_eq!(faces.len(), 2, "each rim fills with one triangle");
            observed.push(fill_facing(&mesh, &faces, Vec3::Z));
        }
        assert_eq!(observed, rows.map(|(_, _, facing)| facing));
    }

    #[test]
    fn a_side_votes_only_through_the_edge_a_lookup_finds() {
        // §4: a side looks up the edge between its ends and votes only if that
        // edge is in the input set and has exactly one face. Two parallel edges
        // join vertices 0 and 1, the lookup finds the older, and one of them
        // carries a face running 0 → 1, a vote of −1 against the derived +Z.
        // The fill turns over only when the older edge has the face and the
        // buffer names it. A face on the newer edge casts no vote even when
        // the buffer names that edge.
        let triangle = [
            Vec3::new(0.0, 0.0, 0.0),
            Vec3::new(4.0, 0.0, 0.0),
            Vec3::new(1.0, 2.0, 0.0),
        ];
        let mut facings = Vec::new();
        for face_on_older in [true, false] {
            for older_in_buffer in [true, false] {
                let (mut mesh, verts, edges) = wire_mesh(&triangle, &TRIANGLE_RING);
                let older = edges[0];
                let newer = mesh.create_edge([verts[0], verts[1]], EdgeCreateFlags::NONE);
                assert_eq!(mesh.query_edge_exists(verts[0], verts[1]), Some(older));

                let apex = mesh.create_vertex(Vec3::new(2.0, 0.0, 1.0));
                let sides = [
                    if face_on_older { older } else { newer },
                    mesh.create_edge([verts[1], apex], EdgeCreateFlags::NONE),
                    mesh.create_edge([apex, verts[0]], EdgeCreateFlags::NONE),
                ];
                mesh.face_create(&[verts[0], verts[1], apex], &sides, FaceCreateFlags::NONE);

                let input = if older_in_buffer { older } else { newer };
                let buffer = [edges[1], edges[2], input];
                assert_eq!(mesh.triangle_fill_derive_normal(&buffer), Vec3::Z);
                let faces = derived_raw_fill(&mut mesh, &buffer);
                assert_eq!(faces.len(), 1, "a 3-vertex loop fills with one triangle");
                facings.push(fill_facing(&mesh, &faces, Vec3::Z));
            }
        }
        assert_eq!(
            facings,
            [Facing::Against, Facing::Along, Facing::Along, Facing::Along],
            "face on the older edge, then the newer; buffer naming the older, then the newer"
        );
    }

    #[test]
    fn a_side_looks_its_edge_up_from_its_end() {
        // §4: with parallel edges on a side, the direction of the lookup can decide
        // which one votes. The derived fill faces +Z and runs 0 → 1. A splice puts
        // one of the two edges there last at vertex 1, though it is first at vertex
        // 0. The input names one edge, whose face runs 0 → 1, a vote of −1.
        let facings = [true, false].map(|input_is_found_from_end| {
            let mut mesh = LoopMesh::new();
            let [start, end, third, spliced] = [(0.0, 0.0), (4.0, 0.0), (1.0, 2.0), (4.0, 0.0)]
                .map(|(x, y)| mesh.create_vertex(Vec3::new(x, y, 0.0)));
            let [found_from_start, found_from_end, leading, trailing] =
                [[start, spliced], [start, end], [end, third], [third, start]]
                    .map(|ends| mesh.create_edge(ends, EdgeCreateFlags::NONE));
            mesh.euler_vert_splice(end, spliced);
            assert_eq!(mesh.query_edge_exists(start, end), Some(found_from_start));
            assert_eq!(mesh.query_edge_exists(end, start), Some(found_from_end));

            let input = if input_is_found_from_end {
                found_from_end
            } else {
                found_from_start
            };
            let apex = mesh.create_vertex(Vec3::new(2.0, 0.0, 1.0));
            let sides = [
                input,
                mesh.create_edge([end, apex], EdgeCreateFlags::NONE),
                mesh.create_edge([apex, start], EdgeCreateFlags::NONE),
            ];
            mesh.face_create(&[start, end, apex], &sides, FaceCreateFlags::NONE);

            let buffer = [leading, trailing, input];
            assert_eq!(mesh.triangle_fill_derive_normal(&buffer), Vec3::Z);
            let faces = derived_raw_fill(&mut mesh, &buffer);
            assert_eq!(faces.len(), 1, "a 3-vertex loop fills with one triangle");
            fill_facing(&mesh, &faces, Vec3::Z)
        });
        assert_eq!(
            facings,
            [Facing::Against, Facing::Along],
            "the input edge found from the side's end, then from its start"
        );
    }

    #[test]
    fn supplied_normal_outranks_the_neighbouring_faces() {
        // §4: a supplied normal is final. The rim's three faces run it the way
        // a fill facing +Z does, a vote of −3 that would turn a derived fill
        // over.
        let triangle = [
            Vec3::new(0.0, 0.0, 0.0),
            Vec3::new(4.0, 0.0, 0.0),
            Vec3::new(1.0, 2.0, 0.0),
        ];
        let (mut mesh, verts, edges) = wire_mesh(&triangle, &TRIANGLE_RING);
        for [start, end] in TRIANGLE_RING {
            raise_side_face(&mut mesh, verts[start], verts[end]);
        }
        let faces = supplied_normal_fill(&mut mesh, &edges, Vec3::Z, false);
        assert_eq!(faces.len(), 1, "a 3-vertex loop fills with one triangle");
        assert_eq!(fill_facing(&mesh, &faces, Vec3::Z), Facing::Along);
    }

    #[test]
    fn only_an_exactly_zero_normal_is_derived() {
        // §3.2 step 4: any non-zero component, NaN included, makes a normal
        // supplied, so the §4 vote is skipped and the 1e-35 floor alone picks
        // between the vector's direction and +Z. The side quads of an open
        // unit tube run 0 → 1 along the bottom rim and 5 → 4 along the top
        // one, so the vote always turns a bottom cap to −Z and a top cap to
        // +Z. Each of the first four rows expects the opposite facing.
        let (bottom_rim, top_rim) = (0, 4);
        let rows = [
            // The squared length underflows to zero, though the vector is not
            // zero.
            (bottom_rim, Vec3::new(0.0, 0.0, -1e-23), Facing::Along),
            // Squared length 1e-34, just above the floor.
            (top_rim, Vec3::new(0.0, 0.0, -1e-17), Facing::Against),
            // Squared length 1e-36, below the floor.
            (bottom_rim, Vec3::new(0.0, 0.0, -1e-18), Facing::Along),
            (bottom_rim, Vec3::new(f32::NAN, 0.0, 0.0), Facing::Along),
            // Exactly zero whatever the sign: derived, and the vote runs.
            (bottom_rim, Vec3::new(-0.0, 0.0, 0.0), Facing::Against),
        ];
        let observed = rows.map(|(rim_start, normal, _)| {
            let bottom = rectangle_corners(1.0);
            let mut mesh = LoopMesh::new();
            let verts: Vec<VertexKey> = bottom
                .iter()
                .copied()
                .chain(bottom.map(|corner| corner + Vec3::Z))
                .map(|position| mesh.create_vertex(position))
                .collect();
            for [start, end] in QUAD_RING {
                mesh.face_create_verts(
                    &[verts[start], verts[end], verts[end + 4], verts[start + 4]],
                    FaceCreateFlags::NO_DUPLICATE,
                );
            }
            let rim = QUAD_RING.map(|[start, end]| {
                mesh.query_edge_exists(verts[rim_start + start], verts[rim_start + end])
                    .expect("a side quad runs along every rim edge")
            });
            let faces = supplied_normal_fill(&mut mesh, &rim, normal, false);
            assert_eq!(faces.len(), 2, "a quad fills with two triangles");
            fill_facing(&mesh, &faces, Vec3::Z)
        });
        assert_eq!(
            observed,
            rows.map(|(_, _, facing)| facing),
            "facing relative to +Z: underflowing, above the floor, below it, NaN, negative zero"
        );
    }

    /// The rhombus of the §5 example with two edges on its long diagonal, 1-3.
    struct RhombusWithTwoDiagonals {
        mesh: LoopMesh,
        verts: Vec<VertexKey>,
        sides: Vec<EdgeKey>,
        /// The diagonal a lookup finds, then the other one.
        diagonals: [EdgeKey; 2],
    }

    impl RhombusWithTwoDiagonals {
        fn new() -> Self {
            let corners = [(0.0, 1.0), (-3.0, 0.0), (0.0, -1.0), (3.0, 0.0)]
                .map(|(x, y)| Vec3::new(x, y, 0.0));
            let (mut mesh, verts, sides) = wire_mesh(&corners, &QUAD_RING);
            let diagonals =
                [(); 2].map(|()| mesh.create_edge([verts[1], verts[3]], EdgeCreateFlags::NONE));
            assert_eq!(
                mesh.query_edge_exists(verts[1], verts[3]),
                Some(diagonals[0])
            );
            Self {
                mesh,
                verts,
                sides,
                diagonals,
            }
        }

        /// The face 3-0-1, or 2-3-1 if `lower`, on the given diagonal.
        fn add_face(&mut self, lower: bool, diagonal: usize) -> FaceKey {
            let diagonal = self.diagonals[diagonal];
            let (corners, edges) = if lower {
                ([2, 3, 1], [self.sides[2], diagonal, self.sides[1]])
            } else {
                ([3, 0, 1], [self.sides[3], self.sides[0], diagonal])
            };
            self.mesh.face_create(
                &corners.map(|corner| self.verts[corner]),
                &edges,
                FaceCreateFlags::NONE,
            )
        }

        fn fill(
            &mut self,
            input_diagonal: Option<usize>,
            use_beauty: bool,
            use_dissolve: bool,
        ) -> TriangleFillResult {
            let mut input = self.sides.clone();
            input.extend(input_diagonal.map(|diagonal| self.diagonals[diagonal]));
            let result = self.mesh.triangle_fill(
                &input,
                &TriangleFillParams {
                    use_beauty,
                    use_dissolve,
                    normal: Some(Vec3::Z),
                },
            );
            self.mesh.validate_topology();
            result
        }
    }

    #[test]
    fn fill_edges_are_the_edges_the_fill_faces_lie_on() {
        // §5 step 4: a found face can lie on another edge than the one a lookup
        // between its corners finds. Each row is the diagonal under the upper face,
        // the one under the lower face, the one in the input, and the diagonals
        // listed. A face without a diagonal is left for the fill to create.
        let rows: [(usize, Option<usize>, Option<usize>, &[usize]); 7] = [
            (1, Some(1), None, &[1]),
            (1, Some(1), Some(0), &[1]),
            (1, Some(1), Some(1), &[]),
            (0, Some(0), None, &[0]),
            (0, Some(0), Some(1), &[0]),
            (0, Some(0), Some(0), &[]),
            (1, None, None, &[0, 1]),
        ];
        let listed = rows.map(|(upper, lower, input_diagonal, _)| {
            let mut rhombus = RhombusWithTwoDiagonals::new();
            let mut found = vec![rhombus.add_face(false, upper)];
            found.extend(lower.map(|diagonal| rhombus.add_face(true, diagonal)));
            let result = rhombus.fill(input_diagonal, false, false);
            assert_eq!(result.faces().len(), 2);
            assert!(found.iter().all(|face| result.faces().contains(face)));
            result
                .edges()
                .iter()
                .map(|edge| rhombus.diagonals.iter().position(|d| d == edge).unwrap())
                .collect::<Vec<_>>()
        });
        assert_eq!(listed, rows.map(|(.., expected)| expected.to_vec()));
    }

    #[test]
    fn post_passes_work_on_the_diagonal_the_found_faces_lie_on() {
        // §6, §7: both faces are on the diagonal a lookup does not find. Beauty
        // rotates that one and dissolve joins across it. The other diagonal has no
        // face, so it is no fill edge and stays as a wire.
        let outcomes = [(true, false), (false, true)].map(|(use_beauty, use_dissolve)| {
            let mut rhombus = RhombusWithTwoDiagonals::new();
            rhombus.add_face(false, 1);
            rhombus.add_face(true, 1);
            let result = rhombus.fill(None, use_beauty, use_dissolve);
            let RhombusWithTwoDiagonals {
                mesh,
                verts,
                diagonals,
                ..
            } = rhombus;
            assert_eq!(result.faces(), mesh.face_keys());
            let mut fill_edge_ends: Vec<Vec<usize>> = result
                .edges()
                .iter()
                .map(|&edge| vertex_indices(&verts, &mesh.edge_vert_keys(edge)))
                .collect();
            fill_edge_ends.iter_mut().for_each(|ends| ends.sort());
            // By its ends, as a rotation can give a dead key to its new edge.
            let long_diagonals: Vec<(EdgeKey, usize)> = mesh
                .edge_keys()
                .into_iter()
                .filter(|&edge| {
                    let ends = mesh.edge_vert_keys(edge);
                    ends.contains(&verts[1]) && ends.contains(&verts[3])
                })
                .map(|edge| (edge, mesh.edge_loop_keys(edge).len()))
                .collect();
            (
                result.faces().len(),
                fill_edge_ends,
                long_diagonals == [(diagonals[0], 0)],
            )
        });
        assert_eq!(
            outcomes,
            [(2, vec![vec![0, 2]], true), (1, vec![], true)],
            "beauty, then dissolve: faces, ends of the fill edges, and whether the \
             looked-up diagonal is the one left on 1-3, as a wire"
        );
    }
}
