//! The standalone **beautify-fill** operator: given a triangle patch and a set
//! of rotatable interior edges, repeatedly rotate the shared diagonals toward a
//! better-shaped (more Delaunay-like) triangulation until no rotation improves
//! the patch under the chosen beauty metric.
//!
//! It creates and destroys no geometry — the vertex set, the patch boundary,
//! and the triangle *count* are invariant; only *which* interior diagonal is
//! present at each shared edge changes
//! (`bmesh-guides/operators/BEAUTIFY_FILL.md`).
//!
//! This layer sits on top of the single-edge [`LoopMesh::edge_rotate`] primitive
//! (the §2 rotation surgery, documented in
//! `bmesh-guides/operators/ROTATE_EDGES.md` §2) and the existing AREA cost
//! kernel ([`crate::triangulate::beautify_quad_cost`], BEAUTIFY_FILL.md §1.1 /
//! §4.2). What beautify-fill adds is:
//!
//! - the §3 candidate list: the `edges` between two different patch triangles,
//!   chosen before the first rotation and fixed from then on,
//! - the §4 costs, with the always-on degenerate lock and the seam restriction,
//! - the §5.1 greedy min-cost worklist that drains most-beneficial first, equal
//!   costs in the order of the [`PriorityHeap`]. An edge whose other diagonal
//!   already exists is scored and queued like any other; only
//!   [`LoopMesh::edge_rotate`] refuses it,
//! - the §5.2 per-edge guard, which closes each state an edge has rotated into,
//! - the §5.3 local four-edge re-score after each rotation, and
//! - the §1 / §7 `geom.out` slot (rotated edges + their two flanking faces).

use std::collections::{HashMap, HashSet};

use glam::Vec3;

use super::priority_heap::PriorityHeap;
use crate::loopmesh::*;
use crate::triangulate::beautify_quad_cost;

/// The "never rotate" cost sentinel shared by both metrics (BEAUTIFY_FILL.md §4):
/// a degenerate / flip-producing candidate scores this so the descent never
/// enqueues it. Matches the AREA kernel's `f32::MAX` (`beautify_quad_cost`).
const NEVER_ROTATE: f32 = f32::MAX;

/// The §4.1 ANGLE cost of rotating the cyclic quad `(v0, v1, v2, v3)` from its
/// current diagonal `v0-v2` to the candidate diagonal `v1-v3`. The metric
/// measures the dihedral angle between the two flanking triangles' normals and
/// prefers the diagonal that folds the pair *flatter*; the cost is therefore
/// `angle_after − angle_before`, negative when the candidate is the flatter
/// choice. Computed on the true 3D triangle normals — there is no axis-dominant
/// 2D projection here (unlike the AREA kernel).
///
/// A candidate triangle whose raw normal is NaN or too short to normalise scores
/// [`NEVER_ROTATE`], so a rotation *into* a sliver is never enqueued (§3 gate 5).
/// One too large to normalise is not rejected, although its normal is zero as
/// well. It is scored by the angle [`dihedral_between`] reads for a zero normal,
/// as is a current triangle of either kind.
///
/// A raw normal with an infinite component normalises to NaN and makes the cost
/// NaN. That is not below zero, so the descent leaves the edge alone.
fn beautify_quad_cost_angle(v0: Vec3, v1: Vec3, v2: Vec3, v3: Vec3) -> f32 {
    let normal_and_length =
        |corners| LoopMesh::normalize_or_zero_with_length(LoopMesh::calc_tri_cross(corners));
    let (candidate_normal_a, length_a) = normal_and_length([v1, v2, v3]);
    let (candidate_normal_b, length_b) = normal_and_length([v1, v3, v0]);
    if length_a == 0.0 || length_b == 0.0 {
        return NEVER_ROTATE;
    }
    let angle_after = dihedral_between(candidate_normal_a, candidate_normal_b);

    let current_normal_a = LoopMesh::calc_tri_normal([v2, v3, v0]);
    let current_normal_b = LoopMesh::calc_tri_normal([v2, v0, v1]);
    let angle_before = dihedral_between(current_normal_a, current_normal_b);

    angle_after - angle_before
}

/// The dihedral angle (radians, in `[0, π]`) between two triangle normals, each
/// of unit length or zero (§4.1), or NaN if either normal is.
///
/// Measured from the chord between them rather than the arccosine of their dot
/// product, which cannot resolve a shallow fold and reads one where two equal
/// normals are slightly off unit length. A zero normal against a unit one reads
/// `π/3`, and two zero normals read 0.
fn dihedral_between(unit_a: Vec3, unit_b: Vec3) -> f32 {
    let half_chord_angle = |chord: Vec3| (chord.length() / 2.0).clamp(-1.0, 1.0).asin();
    if unit_a.dot(unit_b) >= 0.0 {
        2.0 * half_chord_angle(unit_a - unit_b)
    } else {
        std::f32::consts::PI - 2.0 * half_chord_angle(unit_a + unit_b)
    }
}

/// Which beauty metric decides a rotation (BEAUTIFY_FILL.md §4). `Area` is the
/// zero-init default (an unset `method` runs the area-over-perimeter test);
/// `Angle` is the explicit opt-in dihedral-angle metric.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub enum BeautifyMethod {
    #[default]
    Area,
    Angle,
}

/// The two knobs of the beautify-fill BMOP (BEAUTIFY_FILL.md §1). The element
/// buffers (`faces`, `edges`) are passed as separate arguments to
/// [`LoopMesh::beautify_fill`].
#[derive(Clone, Copy, Debug, Default)]
pub struct BeautifyFillOptions {
    /// Confine rotation to tag-seam edges: an otherwise-eligible edge rotates
    /// only when its two opposite-corner (apex) vertices differ in their
    /// persistent element tag — exactly one tagged (BEAUTIFY_FILL.md §6.2, §3
    /// gate 6). The tag is read from each apex's [`LoopMesh::vert_tag`] bit.
    pub use_restrict_tag: bool,
    /// The beauty metric. Defaults to [`BeautifyMethod::Area`].
    pub method: BeautifyMethod,
}

/// The `geom.out` slot (BEAUTIFY_FILL.md §1 / §7): every edge that was actually
/// rotated, plus the two faces flanking each such edge, as they stand at the end.
/// Each appears once, and each list is in storage order.
#[derive(Clone, Debug, Default)]
pub struct BeautifyFillResult {
    edges: Vec<EdgeKey>,
    faces: Vec<FaceKey>,
}

impl BeautifyFillResult {
    /// True when nothing rotated (an already-optimal patch).
    pub fn is_empty(&self) -> bool {
        self.edges.is_empty()
    }
    /// The number of edges that rotated.
    pub fn len(&self) -> usize {
        self.edges.len()
    }
    /// The rotated edges (the new diagonal of each rotation).
    pub fn edges(&self) -> std::slice::Iter<'_, EdgeKey> {
        self.edges.iter()
    }
    /// The faces flanking the rotated edges.
    pub fn faces(&self) -> std::slice::Iter<'_, FaceKey> {
        self.faces.iter()
    }
}

/// The §5.2 combinatorial signature of a diagonal: the unordered endpoint pair
/// together with the unordered opposite-corner (apex) pair. Rotating an edge
/// swaps the two roles, so the post-rotation signature is [`Self::swapped`].
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
struct EdgeState {
    endpoints: (u32, u32),
    apexes: (u32, u32),
}

impl EdgeState {
    /// The signature of the diagonal `end_a`–`end_b` of a quad.
    fn of_quad([end_a, apex_a, end_b, apex_b]: [VertexKey; 4]) -> Self {
        EdgeState {
            endpoints: sorted_pair(end_a, end_b),
            apexes: sorted_pair(apex_a, apex_b),
        }
    }

    /// The signature this diagonal would land in if rotated — endpoints and
    /// apexes trade roles (§5.2 `rotated_state`).
    fn swapped(self) -> Self {
        EdgeState {
            endpoints: self.apexes,
            apexes: self.endpoints,
        }
    }
}

/// The §5.2 cycle guard of one diagonal: the states it has rotated into. The state
/// it started in is not one of them until a rotation leads back there.
#[derive(Default)]
struct VisitedStates {
    entered: HashSet<EdgeState>,
}

impl VisitedStates {
    /// Whether the diagonal, now in state `current`, may rotate.
    fn may_rotate(&self, current: EdgeState) -> bool {
        !self.entered.contains(&current.swapped())
    }

    /// Record a rotation out of state `left`.
    fn record_rotation(&mut self, left: EdgeState) {
        self.entered.insert(left.swapped());
    }

    fn has_rotated(&self) -> bool {
        !self.entered.is_empty()
    }
}

fn sorted_pair(a: VertexKey, b: VertexKey) -> (u32, u32) {
    let (x, y) = (a.0, b.0);
    if x <= y {
        (x, y)
    } else {
        (y, x)
    }
}

/// One place in the §3 candidate list. The edge holding it changes at every
/// rotation; the visited states stay with the place.
struct Candidate {
    edge: EdgeKey,
    visited: VisitedStates,
}

impl LoopMesh {
    /// Rotate the interior diagonals of a triangle patch toward a better-shaped
    /// triangulation (BEAUTIFY_FILL.md). `faces` is the patch (non-triangles
    /// ignored, §3 gate 3); `edges` is the set of edges *allowed* to rotate
    /// (any edge omitted is a constraint edge and is never touched, §6.1).
    /// Returns the `geom.out` set: every rotated edge plus its two flanking
    /// faces (§7). A key in `faces` may be dead on return, or name another
    /// triangle. An already-optimal patch rotates nothing and returns an empty
    /// result (§8).
    pub fn beautify_fill(
        &mut self,
        faces: &[FaceKey],
        edges: &[EdgeKey],
        options: BeautifyFillOptions,
    ) -> BeautifyFillResult {
        self.run_operator_refreshing_normals(|mesh| mesh.beautify_fill_body(faces, edges, options))
    }

    fn beautify_fill_body(
        &mut self,
        faces: &[FaceKey],
        edges: &[EdgeKey],
        options: BeautifyFillOptions,
    ) -> BeautifyFillResult {
        // §3 — the candidate list. A rotation puts two patch triangles in place of
        // two others, so a candidate's faces stay in the patch and need no
        // tracking.
        let patch: HashSet<FaceKey> = faces
            .iter()
            .copied()
            .filter(|&face| self.face_len(face) == 3)
            .collect();
        let mut candidates: Vec<Candidate> = Vec::new();
        let mut position_of: HashMap<EdgeKey, usize> = HashMap::new();
        for &edge in edges {
            let in_patch = self
                .beautify_flanking_faces(edge)
                .is_some_and(|flanking| flanking.iter().all(|face| patch.contains(face)));
            if !in_patch
                || self.beautify_edge_quad(edge).is_none()
                || position_of.contains_key(&edge)
            {
                continue;
            }
            position_of.insert(edge, candidates.len());
            candidates.push(Candidate {
                edge,
                visited: VisitedStates::default(),
            });
        }

        // §5.1 seed.
        let mut worklist = PriorityHeap::with_capacity(candidates.len());
        for (position, candidate) in candidates.iter().enumerate() {
            if let Some(quad) = self.beautify_edge_quad(candidate.edge) {
                let cost = self.beautify_quad_cost(quad, options);
                if cost < 0.0 {
                    worklist.insert(position, cost);
                }
            }
        }

        // §5.1 descend.
        while let Some(position) = worklist.pop_min() {
            let edge = candidates[position].edge;
            let Some(quad) = self.beautify_edge_quad(edge) else {
                continue;
            };
            // §2 — always the backward step, so the entry face is the join's
            // first face and donates the new triangles' per-face data.
            let Some(new_edge) = self.edge_rotate(edge, false) else {
                // §3 gate 4 — out of the worklist until a neighbour's rotation
                // re-scores it.
                continue;
            };

            candidates[position].edge = new_edge;
            candidates[position]
                .visited
                .record_rotation(EdgeState::of_quad(quad));
            position_of.remove(&edge);
            position_of.insert(new_edge, position);

            // §5.3 — only the four boundary edges of the flanking quad can have
            // changed cost. Each goes back in as a new node even at an unchanged
            // cost, which decides its turn among equal costs.
            for neighbour in self.beautify_quad_boundary_edges(new_edge) {
                let Some(&neighbour_position) = position_of.get(&neighbour) else {
                    continue;
                };
                worklist.remove(neighbour_position);
                // A candidate always has a quad: its two apexes could only meet
                // through a rotation onto an existing edge, which is refused.
                let Some(quad) = self.beautify_edge_quad(neighbour) else {
                    continue;
                };
                let visited = &candidates[neighbour_position].visited;
                if !visited.may_rotate(EdgeState::of_quad(quad)) {
                    continue;
                }
                let cost = self.beautify_quad_cost(quad, options);
                if cost < 0.0 {
                    worklist.insert(neighbour_position, cost);
                }
            }
        }

        // §7 geom.out — read once, at the end: a later rotation may have replaced
        // the faces beside an edge, or the edge itself.
        let mut result = BeautifyFillResult::default();
        for candidate in candidates.iter().filter(|c| c.visited.has_rotated()) {
            result.edges.push(candidate.edge);
            let flanking = self
                .beautify_flanking_faces(candidate.edge)
                .expect("rotated edge is 2-manifold");
            result.faces.extend(flanking);
        }
        result.edges.sort_unstable_by_key(|edge| edge.as_usize());
        result.faces.sort_unstable_by_key(|face| face.as_usize());
        result.faces.dedup();
        result
    }

    /// The flanking quad of `edge` as the cycle `[end, apex, end, apex]`, or
    /// `None` if the edge does not have two faces with a corner each to offer
    /// (§3 gate 2 and the shape test).
    fn beautify_edge_quad(&self, edge: EdgeKey) -> Option<[VertexKey; 4]> {
        let (apex_a, apex_b) = self.edge_rotate_diagonal(edge, false)?;
        let [end_a, end_b] = self.edges.get(edge).vertices;
        Some([end_a, apex_a, end_b, apex_b])
    }

    /// The §4 cost of rotating the quad's diagonal `quad[0]`–`quad[2]` to
    /// `quad[1]`–`quad[3]`, negative when that improves the patch. It is
    /// [`NEVER_ROTATE`] for a degenerate candidate (§3 gate 5) and, under
    /// `use_restrict_tag`, for two apexes that share a tag state (§6.2).
    ///
    /// Whether the candidate diagonal already exists has no part in the cost: a
    /// rotation elsewhere may remove it before this edge is popped (§3 gate 4).
    fn beautify_quad_cost(&self, quad: [VertexKey; 4], options: BeautifyFillOptions) -> f32 {
        if options.use_restrict_tag && self.vert_tag(quad[1]) == self.vert_tag(quad[3]) {
            return NEVER_ROTATE;
        }
        let [end_a, apex_a, end_b, apex_b] = quad.map(|vertex| self.vertex_position(vertex));
        match options.method {
            BeautifyMethod::Area => beautify_quad_cost(end_a, apex_a, end_b, apex_b, true),
            BeautifyMethod::Angle => beautify_quad_cost_angle(end_a, apex_a, end_b, apex_b),
        }
    }

    /// The two faces on `edge`'s radial cycle, or `None` if it is not
    /// 2-manifold.
    fn beautify_flanking_faces(&self, edge: EdgeKey) -> Option<[FaceKey; 2]> {
        let mut radial = self.edge_radial_iter(edge);
        let loop_a = radial.next()?;
        let loop_b = radial.next()?;
        if radial.next().is_some() {
            return None;
        }
        let face_a = self.loops.get(loop_a).face;
        let face_b = self.loops.get(loop_b).face;
        (face_a != face_b).then_some([face_a, face_b])
    }

    /// The four boundary edges of the quad around `diagonal`, which a rotation
    /// has just made, in the order §5.3 re-scores them: from the diagonal's radial
    /// entry loop, the next edge of its triangle and then the previous one, and the
    /// same from its other loop.
    fn beautify_quad_boundary_edges(&self, diagonal: EdgeKey) -> [EdgeKey; 4] {
        let entry_loop = self
            .edge_radial_entry(diagonal)
            .expect("a rotated edge has two faces");
        let other_loop = self.loop_radial_next(entry_loop);
        [
            self.loop_next(entry_loop),
            self.loop_prev(entry_loop),
            self.loop_next(other_loop),
            self.loop_prev(other_loop),
        ]
        .map(|boundary_loop| self.loops.get(boundary_loop).edge)
    }
}

#[cfg(test)]
mod tests {
    use std::collections::HashSet;

    use glam::Vec3;

    use super::{
        beautify_quad_cost_angle, dihedral_between, sorted_pair, EdgeState, VisitedStates,
        NEVER_ROTATE,
    };
    use crate::loopmesh::*;

    fn edge_between(mesh: &LoopMesh, a: VertexKey, b: VertexKey) -> EdgeKey {
        mesh.query_edge_exists(a, b).expect("edge must exist")
    }

    fn tri(mesh: &mut LoopMesh, vs: [VertexKey; 3]) -> FaceKey {
        let es: Vec<EdgeKey> = (0..3)
            .map(|i| mesh.create_edge([vs[i], vs[(i + 1) % 3]], EdgeCreateFlags::NO_DUPLICATE))
            .collect();
        mesh.face_create(&vs, &es, FaceCreateFlags::NONE)
    }

    /// An elongated rhombus split into two triangles along its **long**
    /// diagonal — the unambiguously *wrong* diagonal. `v0/v2` are the far
    /// (long-axis) corners; `v1/v3` are the near (short-axis) corners. Returns
    /// `[v0, v1, v2, v3]` and the two faces. Rotating the shared `{v0,v2}`
    /// diagonal to `{v1,v3}` (the short diagonal) is the unique improvement.
    fn long_diagonal_strip(mesh: &mut LoopMesh) -> ([VertexKey; 4], [FaceKey; 2]) {
        let v0 = mesh.create_vertex(Vec3::new(-3.0, 0.0, 0.0));
        let v1 = mesh.create_vertex(Vec3::new(0.0, -0.6, 0.0));
        let v2 = mesh.create_vertex(Vec3::new(3.0, 0.0, 0.0));
        let v3 = mesh.create_vertex(Vec3::new(0.0, 0.6, 0.0));
        // Both triangles share the long diagonal {v0, v2}.
        let f0 = tri(mesh, [v0, v1, v2]);
        let f1 = tri(mesh, [v0, v2, v3]);
        ([v0, v1, v2, v3], [f0, f1])
    }

    /// The same rhombus split along its **short** diagonal {v1,v3} — already
    /// the optimal (Delaunay-like) triangulation. Returns the verts and faces.
    fn short_diagonal_strip(mesh: &mut LoopMesh) -> ([VertexKey; 4], [FaceKey; 2]) {
        let v0 = mesh.create_vertex(Vec3::new(-3.0, 0.0, 0.0));
        let v1 = mesh.create_vertex(Vec3::new(0.0, -0.6, 0.0));
        let v2 = mesh.create_vertex(Vec3::new(3.0, 0.0, 0.0));
        let v3 = mesh.create_vertex(Vec3::new(0.0, 0.6, 0.0));
        let f0 = tri(mesh, [v1, v2, v3]);
        let f1 = tri(mesh, [v1, v3, v0]);
        ([v0, v1, v2, v3], [f0, f1])
    }

    /// §5 / §8 + §9 strategy 2 — a sub-optimal strip rotates once to the short
    /// diagonal; `geom.out` carries exactly one edge and its two faces.
    #[test]
    fn irregular_strip_rotates_to_better_diagonal() {
        let mut mesh = LoopMesh::new();
        let ([v0, v1, v2, v3], [f0, f1]) = long_diagonal_strip(&mut mesh);
        let diag = edge_between(&mesh, v0, v2);

        let out = mesh.beautify_fill(
            &[f0, f1],
            &[diag],
            BeautifyFillOptions {
                use_restrict_tag: false,
                method: BeautifyMethod::Area,
            },
        );

        assert_eq!(out.edges().count(), 1, "one edge rotated");
        assert_eq!(out.faces().count(), 2, "two flanking faces reported");
        assert!(
            mesh.query_edge_exists(v1, v3).is_some(),
            "the short diagonal {{1,3}} now exists"
        );
        assert!(
            mesh.query_edge_exists(v0, v2).is_none(),
            "the long diagonal {{0,2}} is gone"
        );
        // The reported edge is the new short diagonal.
        let reported = *out.edges().next().unwrap();
        let [a, b] = mesh.edges.get(reported).vertices;
        assert!(
            (a == v1 && b == v3) || (a == v3 && b == v1),
            "geom.out reports the new diagonal"
        );
    }

    /// §8 + §9 strategy 1 — an already-optimal (short-diagonal) strip rotates
    /// nothing; `geom.out` is empty and the mesh is untouched.
    #[test]
    fn already_optimal_strip_is_noop() {
        let mut mesh = LoopMesh::new();
        let ([v0, v1, v2, v3], [f0, f1]) = short_diagonal_strip(&mut mesh);
        let diag = edge_between(&mesh, v1, v3);
        let counts = (mesh.vertex_count(), mesh.edge_count(), mesh.face_count());

        let out = mesh.beautify_fill(
            &[f0, f1],
            &[diag],
            BeautifyFillOptions {
                use_restrict_tag: false,
                method: BeautifyMethod::Area,
            },
        );

        assert!(out.is_empty(), "already-optimal patch: empty geom.out");
        assert_eq!(out.edges().count(), 0);
        assert_eq!(
            (mesh.vertex_count(), mesh.edge_count(), mesh.face_count()),
            counts,
            "mesh untouched"
        );
        assert!(
            mesh.query_edge_exists(v1, v3).is_some(),
            "the short diagonal survives"
        );
        let _ = (v0, v2);
    }

    /// §7 — beautify-fill is a pure re-triangulation: 4 V / 5 E / 2 F before and
    /// after the rotation. Only *which* interior diagonal exists changes.
    #[test]
    fn rotation_preserves_element_counts() {
        let mut mesh = LoopMesh::new();
        let (_v, [f0, f1]) = long_diagonal_strip(&mut mesh);
        let v = _v;
        let diag = edge_between(&mesh, v[0], v[2]);
        let before = (mesh.vertex_count(), mesh.edge_count(), mesh.face_count());
        assert_eq!(before, (4, 5, 2), "strip starts at 4 V / 5 E / 2 F");

        let out = mesh.beautify_fill(
            &[f0, f1],
            &[diag],
            BeautifyFillOptions {
                use_restrict_tag: false,
                method: BeautifyMethod::Area,
            },
        );

        assert!(!out.is_empty());
        assert_eq!(
            (mesh.vertex_count(), mesh.edge_count(), mesh.face_count()),
            before,
            "rotation is 0 V / 0 E / 0 F"
        );
    }

    /// An irregular convex hexagon `[v0..v5]` (boundary order, CCW) with a
    /// deliberately *bad* non-fan starting triangulation `{v0-v3, v0-v4, v1-v3}`
    /// (faces `(0,1,3),(0,3,4),(0,4,5),(1,2,3)`). Its unique area-optimal
    /// triangulation is `{v1-v5, v2-v4, v2-v5}` — flip-distance **four** away,
    /// while there are only three interior diagonals, so *every* descent path
    /// must rotate a diagonal that an earlier rotation *created* (the §5.3
    /// re-admission path). The starting and optimal diagonal sets are disjoint.
    fn irregular_hexagon_patch(mesh: &mut LoopMesh) -> ([VertexKey; 6], [FaceKey; 4]) {
        let coords = [
            (-8.0, 6.0),
            (-7.0, 4.0),
            (-3.0, 0.0),
            (5.0, -5.0),
            (5.0, 2.0),
            (0.0, 5.0),
        ];
        let v: Vec<VertexKey> = coords
            .iter()
            .map(|&(x, y)| mesh.create_vertex(Vec3::new(x, y, 0.0)))
            .collect();
        // CCW boundary order ⇒ increasing-index triangles wind consistently.
        let faces = [
            tri(mesh, [v[0], v[1], v[3]]),
            tri(mesh, [v[0], v[3], v[4]]),
            tri(mesh, [v[0], v[4], v[5]]),
            tri(mesh, [v[1], v[2], v[3]]),
        ];
        (v.try_into().unwrap(), faces)
    }

    /// §5.3 / §9 strategy 3 — a multi-rotation cascade in which a diagonal
    /// *created* by an earlier rotation must itself rotate again to reach the
    /// optimum. The patch's optimum is flip-distance four from the start but has
    /// only three interior diagonals, so a correct descent must re-admit a
    /// created diagonal: `v3-v5` (minted by rotating `v0-v4`) is re-scored by a
    /// later neighbour rotation and rotated again to `v2-v4`. This exercises the
    /// §5.3 re-admission path (a rotated diagonal keeps its place in the
    /// candidate list across its identity change) and pins convergence to the
    /// unique optimum. It also pins the `geom.out` set semantics (§7): the
    /// superseded `v3-v5` must be reported once and replaced by `v2-v4`, never
    /// left lingering as a duplicate.
    #[test]
    fn multi_rotation_cascade_readmits_created_diagonal() {
        let mut mesh = LoopMesh::new();
        let (v, faces) = irregular_hexagon_patch(&mut mesh);
        let diagonals = [
            edge_between(&mesh, v[0], v[3]),
            edge_between(&mesh, v[0], v[4]),
            edge_between(&mesh, v[1], v[3]),
        ];
        let before = (mesh.vertex_count(), mesh.edge_count(), mesh.face_count());

        let out = mesh.beautify_fill(
            &faces,
            &diagonals,
            BeautifyFillOptions {
                use_restrict_tag: false,
                method: BeautifyMethod::Area,
            },
        );

        // Converged to the unique optimum: every original diagonal is gone and
        // all three optimal diagonals are present.
        for (a, b) in [(0, 3), (0, 4), (1, 3)] {
            assert!(
                mesh.query_edge_exists(v[a], v[b]).is_none(),
                "original diagonal {{{a},{b}}} was replaced"
            );
        }
        for (a, b) in [(1, 5), (2, 4), (2, 5)] {
            assert!(
                mesh.query_edge_exists(v[a], v[b]).is_some(),
                "optimal diagonal {{{a},{b}}} is present"
            );
        }
        // `v2-v4` is reachable only by re-rotating the created diagonal `v3-v5`
        // (the §5.3 re-admission path). The superseded `v3-v5` must be gone.
        assert!(
            mesh.query_edge_exists(v[3], v[5]).is_none(),
            "the superseded created diagonal {{3,5}} is gone"
        );

        // `geom.out` set semantics (§7): each currently-present rotated diagonal
        // once (three of them), each flanking face once (all four). A regression
        // that appended the stale `v3-v5` instead of replacing it would report
        // four edges.
        assert_eq!(out.edges().count(), 3, "three rotated diagonals, deduped");
        assert_eq!(out.faces().count(), 4, "four flanking faces, deduped");

        // Every reported edge is a live current diagonal (no stale keys): the
        // reported set is exactly {v1-v5, v2-v4, v2-v5}.
        let expected: HashSet<(u32, u32)> = [(v[1], v[5]), (v[2], v[4]), (v[2], v[5])]
            .iter()
            .map(|&(a, b)| sorted_pair(a, b))
            .collect();
        let reported: HashSet<(u32, u32)> = out
            .edges()
            .map(|&e| {
                let [a, b] = mesh.edges.get(e).vertices;
                sorted_pair(a, b)
            })
            .collect();
        assert_eq!(reported, expected, "geom.out reports the live diagonals");

        // Pure re-triangulation: counts invariant (§7).
        assert_eq!(
            (mesh.vertex_count(), mesh.edge_count(), mesh.face_count()),
            before,
            "rotation is 0 V / 0 E / 0 F"
        );
    }

    /// §6.1 — constraint protection by omission: the beneficial diagonal is
    /// *not* in `edges`, so it must not rotate even though doing so would
    /// improve the patch. `geom.out` is empty and the long diagonal survives.
    #[test]
    fn omitted_edge_is_constraint_and_does_not_rotate() {
        let mut mesh = LoopMesh::new();
        let ([v0, v1, v2, v3], [f0, f1]) = long_diagonal_strip(&mut mesh);
        let diag = edge_between(&mesh, v0, v2);
        let counts = (mesh.vertex_count(), mesh.edge_count(), mesh.face_count());

        // Pass the patch faces but an empty rotatable-edge set — the diagonal is
        // a constraint edge.
        let out = mesh.beautify_fill(
            &[f0, f1],
            &[],
            BeautifyFillOptions {
                use_restrict_tag: false,
                method: BeautifyMethod::Area,
            },
        );

        assert!(out.is_empty(), "no rotatable edge ⇒ empty geom.out");
        assert!(
            mesh.query_edge_exists(v0, v2).is_some(),
            "the constraint diagonal survives"
        );
        assert!(
            mesh.query_edge_exists(v1, v3).is_none(),
            "no rotation occurred"
        );
        assert_eq!(
            (mesh.vertex_count(), mesh.edge_count(), mesh.face_count()),
            counts
        );
        let _ = diag;
    }

    /// A **folded** two-triangle tent: both near corners `v1/v3` lifted out of
    /// the `v0..v2` line so the current `{v0,v2}` diagonal is a sharp ridge,
    /// while the candidate `{v1,v3}` diagonal lies flat. The §4.1 ANGLE metric
    /// prefers the flatter candidate, so it rotates. Returns `[v0,v1,v2,v3]`
    /// (the strip shares the `{v0,v2}` diagonal).
    fn folded_tent_strip(mesh: &mut LoopMesh) -> ([VertexKey; 4], [FaceKey; 2]) {
        let v0 = mesh.create_vertex(Vec3::new(-3.0, 0.0, 0.0));
        let v1 = mesh.create_vertex(Vec3::new(0.0, -0.6, 1.5));
        let v2 = mesh.create_vertex(Vec3::new(3.0, 0.0, 0.0));
        let v3 = mesh.create_vertex(Vec3::new(0.0, 0.6, 1.5));
        let f0 = tri(mesh, [v0, v1, v2]);
        let f1 = tri(mesh, [v0, v2, v3]);
        ([v0, v1, v2, v3], [f0, f1])
    }

    /// A **non-planar saddle** two-triangle strip split on `{v0,v2}`, engineered
    /// so the two §4 metrics *disagree*: the AREA metric rotates `{v0,v2}` →
    /// `{v1,v3}` (the projected quad's `{v0,v2}` split gives the worse
    /// area-over-perimeter ratio, cost ≈ −0.05) while the ANGLE metric **keeps**
    /// `{v0,v2}` (its flanking-triangle dihedral fold is flatter than
    /// `{v1,v3}`'s, cost ≈ +4.4°). This is the discriminating case: a
    /// metric-blind ANGLE path that fell through to AREA would rotate.
    fn saddle_discriminating_strip(mesh: &mut LoopMesh) -> ([VertexKey; 4], [FaceKey; 2]) {
        let v0 = mesh.create_vertex(Vec3::new(-2.5, -0.5, 1.5));
        let v1 = mesh.create_vertex(Vec3::new(-1.5, -2.5, 1.5));
        let v2 = mesh.create_vertex(Vec3::new(2.5, -0.5, 0.0));
        let v3 = mesh.create_vertex(Vec3::new(-1.5, 1.0, 2.0));
        let f0 = tri(mesh, [v0, v1, v2]);
        let f1 = tri(mesh, [v0, v2, v3]);
        ([v0, v1, v2, v3], [f0, f1])
    }

    /// A strip split on `{v0,v2}` whose **candidate** diagonal `{v1,v3}` would
    /// produce a degenerate (zero-area) triangle: the diagonal endpoint `v0` is
    /// collinear with both apexes `v1`/`v3`, so the candidate triangle
    /// `(v1,v0,v3)` has a zero-length normal. The §4.1 ANGLE metric must score
    /// the never-rotate sentinel and keep the edge out of the worklist.
    fn degenerate_candidate_strip(mesh: &mut LoopMesh) -> ([VertexKey; 4], [FaceKey; 2]) {
        let v0 = mesh.create_vertex(Vec3::new(0.0, -3.0, 0.0));
        let v1 = mesh.create_vertex(Vec3::new(0.0, -1.0, 0.0));
        let v2 = mesh.create_vertex(Vec3::new(3.0, 0.0, 0.0));
        let v3 = mesh.create_vertex(Vec3::new(0.0, 1.0, 0.0));
        let f0 = tri(mesh, [v0, v1, v2]);
        let f1 = tri(mesh, [v0, v2, v3]);
        ([v0, v1, v2, v3], [f0, f1])
    }

    /// §4.1 — the ANGLE metric rotates a folded patch toward the flatter
    /// (smaller-dihedral) diagonal. The ridge `{v0,v2}` is replaced by the flat
    /// `{v1,v3}`; `geom.out` carries the one rotated edge and its two faces.
    #[test]
    fn angle_metric_rotates_folded_tent() {
        let mut mesh = LoopMesh::new();
        let ([v0, v1, v2, v3], [f0, f1]) = folded_tent_strip(&mut mesh);
        let diag = edge_between(&mesh, v0, v2);

        let out = mesh.beautify_fill(
            &[f0, f1],
            &[diag],
            BeautifyFillOptions {
                use_restrict_tag: false,
                method: BeautifyMethod::Angle,
            },
        );

        assert_eq!(out.edges().count(), 1, "one edge rotated under ANGLE");
        assert_eq!(out.faces().count(), 2, "two flanking faces reported");
        assert!(
            mesh.query_edge_exists(v1, v3).is_some(),
            "the flatter diagonal {{1,3}} now exists"
        );
        assert!(
            mesh.query_edge_exists(v0, v2).is_none(),
            "the folded ridge diagonal {{0,2}} is gone"
        );
    }

    /// §4.1 / §8 (`method` disagreement) — on the saddle the ANGLE metric is a
    /// **no-op** (the current `{0,2}` fold is already the flatter one) even
    /// though the AREA metric would rotate the same patch. The two runs of the
    /// same fixture must diverge; this pins that the operator honours the metric
    /// selector rather than always falling through to AREA.
    #[test]
    fn angle_metric_keeps_saddle_where_area_rotates() {
        // ANGLE arm: keep {0,2}.
        let mut mesh = LoopMesh::new();
        let ([v0, v1, v2, v3], [f0, f1]) = saddle_discriminating_strip(&mut mesh);
        let diag = edge_between(&mesh, v0, v2);
        let counts = (mesh.vertex_count(), mesh.edge_count(), mesh.face_count());

        let out = mesh.beautify_fill(
            &[f0, f1],
            &[diag],
            BeautifyFillOptions {
                use_restrict_tag: false,
                method: BeautifyMethod::Angle,
            },
        );

        assert!(out.is_empty(), "ANGLE: saddle is already the flatter split");
        assert!(
            mesh.query_edge_exists(v0, v2).is_some(),
            "ANGLE keeps the {{0,2}} diagonal"
        );
        assert!(
            mesh.query_edge_exists(v1, v3).is_none(),
            "ANGLE never creates the {{1,3}} diagonal"
        );
        assert_eq!(
            (mesh.vertex_count(), mesh.edge_count(), mesh.face_count()),
            counts,
            "ANGLE arm: mesh untouched"
        );

        // AREA arm: same fixture rotates — proving the metrics genuinely diverge.
        let mut mesh_area = LoopMesh::new();
        let ([a0, a1, a2, a3], [g0, g1]) = saddle_discriminating_strip(&mut mesh_area);
        let area_diag = edge_between(&mesh_area, a0, a2);
        let area_out = mesh_area.beautify_fill(
            &[g0, g1],
            &[area_diag],
            BeautifyFillOptions {
                use_restrict_tag: false,
                method: BeautifyMethod::Area,
            },
        );
        assert!(!area_out.is_empty(), "AREA rotates the same saddle");
        assert!(
            mesh_area.query_edge_exists(a1, a3).is_some(),
            "AREA rotates to {{1,3}}"
        );
        assert!(
            mesh_area.query_edge_exists(a0, a2).is_none(),
            "AREA drops {{0,2}}"
        );
    }

    /// §4.1 (candidate zero-normal sentinel) / §3 gate 5 — a candidate diagonal
    /// whose flanking triangle is degenerate (collinear) scores the never-rotate
    /// sentinel under ANGLE, so the edge never enters the worklist: the patch is
    /// returned unchanged and `geom.out` is empty.
    #[test]
    fn angle_metric_degenerate_candidate_stays_out_of_worklist() {
        let mut mesh = LoopMesh::new();
        let ([v0, v1, v2, v3], [f0, f1]) = degenerate_candidate_strip(&mut mesh);
        let diag = edge_between(&mesh, v0, v2);
        let counts = (mesh.vertex_count(), mesh.edge_count(), mesh.face_count());

        let out = mesh.beautify_fill(
            &[f0, f1],
            &[diag],
            BeautifyFillOptions {
                use_restrict_tag: false,
                method: BeautifyMethod::Angle,
            },
        );

        assert!(
            out.is_empty(),
            "degenerate candidate ⇒ never-rotate sentinel"
        );
        assert!(
            mesh.query_edge_exists(v0, v2).is_some(),
            "the current diagonal {{0,2}} survives"
        );
        assert!(
            mesh.query_edge_exists(v1, v3).is_none(),
            "the degenerate candidate {{1,3}} is never created"
        );
        assert_eq!(
            (mesh.vertex_count(), mesh.edge_count(), mesh.face_count()),
            counts,
            "mesh untouched"
        );
    }

    /// §6.2 / §3 gate 6 — under `use_restrict_tag`, an edge whose two apexes
    /// share a tag state (here *both* tagged) is front-gated out of the
    /// worklist: the otherwise-beneficial `{0,2} → {1,3}` rotation never fires,
    /// `geom.out` is empty, and the patch is returned unchanged.
    #[test]
    fn restrict_tag_same_apex_tags_blocks_rotation() {
        let mut mesh = LoopMesh::new();
        let ([v0, v1, v2, v3], [f0, f1]) = long_diagonal_strip(&mut mesh);
        let diag = edge_between(&mesh, v0, v2);
        // Apexes are v1 / v3 (the two opposite corners of the shared {0,2}
        // diagonal); give them the SAME tag state.
        mesh.set_vert_tag(v1, true);
        mesh.set_vert_tag(v3, true);
        let counts = (mesh.vertex_count(), mesh.edge_count(), mesh.face_count());

        let out = mesh.beautify_fill(
            &[f0, f1],
            &[diag],
            BeautifyFillOptions {
                use_restrict_tag: true,
                method: BeautifyMethod::Area,
            },
        );

        assert!(out.is_empty(), "same-tag apexes ⇒ empty geom.out");
        assert!(
            mesh.query_edge_exists(v0, v2).is_some(),
            "the long diagonal survives (no rotation)"
        );
        assert!(
            mesh.query_edge_exists(v1, v3).is_none(),
            "the short diagonal was never created"
        );
        assert_eq!(
            (mesh.vertex_count(), mesh.edge_count(), mesh.face_count()),
            counts,
            "mesh untouched"
        );
    }

    /// §6.2 / §3 gate 6 — under `use_restrict_tag`, an edge whose two apexes
    /// *differ* in tag (exactly one tagged) straddles the seam and so passes the
    /// gate: the beneficial `{0,2} → {1,3}` rotation fires, matching the
    /// un-restricted AREA result. Pins that the gate is a tag-*difference* test
    /// (contrast the both-tagged blocks arm above).
    #[test]
    fn restrict_tag_mixed_apex_tags_rotates() {
        let mut mesh = LoopMesh::new();
        let ([v0, v1, v2, v3], [f0, f1]) = long_diagonal_strip(&mut mesh);
        let diag = edge_between(&mesh, v0, v2);
        // Only one apex tagged ⇒ the two apexes differ ⇒ the seam test admits.
        mesh.set_vert_tag(v1, true);

        let out = mesh.beautify_fill(
            &[f0, f1],
            &[diag],
            BeautifyFillOptions {
                use_restrict_tag: true,
                method: BeautifyMethod::Area,
            },
        );

        assert_eq!(out.edges().count(), 1, "one edge rotated");
        assert_eq!(out.faces().count(), 2, "two flanking faces reported");
        assert!(
            mesh.query_edge_exists(v1, v3).is_some(),
            "the short diagonal {{1,3}} now exists"
        );
        assert!(
            mesh.query_edge_exists(v0, v2).is_none(),
            "the long diagonal {{0,2}} is gone"
        );
    }

    /// Regression guard — `use_restrict_tag = false` ignores apex tags entirely.
    /// Both apexes carry the tag (which *would* block under restriction), yet
    /// the unrestricted run still rotates the beneficial diagonal.
    #[test]
    fn restrict_tag_disabled_ignores_apex_tags() {
        let mut mesh = LoopMesh::new();
        let ([v0, v1, v2, v3], [f0, f1]) = long_diagonal_strip(&mut mesh);
        let diag = edge_between(&mesh, v0, v2);
        mesh.set_vert_tag(v1, true);
        mesh.set_vert_tag(v3, true);

        let out = mesh.beautify_fill(
            &[f0, f1],
            &[diag],
            BeautifyFillOptions {
                use_restrict_tag: false,
                method: BeautifyMethod::Area,
            },
        );

        assert_eq!(
            out.edges().count(),
            1,
            "tags ignored ⇒ rotation still fires"
        );
        assert!(
            mesh.query_edge_exists(v1, v3).is_some(),
            "the short diagonal {{1,3}} now exists"
        );
        assert!(
            mesh.query_edge_exists(v0, v2).is_none(),
            "the long diagonal {{0,2}} is gone"
        );
    }

    /// §4.1 — a flat pair costs exactly zero. The kite lies in the plane
    /// `y = z`, whose unit normal is not exactly representable, and its two
    /// diagonals cut it into areas 1:2 and 1:1, so the normals round
    /// differently: an arccosine of their dot product scores it `-3.5e-4`.
    #[test]
    fn angle_cost_of_a_flat_pair_is_exactly_zero() {
        let corners = [
            Vec3::new(-1.0, 0.0, 0.0),
            Vec3::new(0.0, 1.0, 1.0),
            Vec3::new(1.0, 0.0, 0.0),
            Vec3::new(0.0, -2.0, -2.0),
        ];
        let [p0, p1, p2, p3] = corners;
        assert_eq!(beautify_quad_cost_angle(p0, p1, p2, p3), 0.0);

        let mut mesh = LoopMesh::new();
        let verts = corners.map(|position| mesh.create_vertex(position));
        let faces = [
            tri(&mut mesh, [verts[0], verts[1], verts[2]]),
            tri(&mut mesh, [verts[0], verts[2], verts[3]]),
        ];
        let diagonal = edge_between(&mesh, verts[0], verts[2]);
        let options = BeautifyFillOptions {
            use_restrict_tag: false,
            method: BeautifyMethod::Angle,
        };
        assert!(mesh.beautify_fill(&faces, &[diagonal], options).is_empty());
    }

    /// §4.1 — a zero normal against a unit normal reads 60°, and two zero
    /// normals read 0. An edge beside a zero-area triangle whose candidate pair
    /// is flat therefore costs `-π/3`.
    #[test]
    fn angle_cost_reads_a_zero_area_triangle_as_sixty_degrees() {
        const SIXTY_DEGREES: f32 = std::f32::consts::FRAC_PI_3;
        assert!((dihedral_between(Vec3::ZERO, Vec3::Z) - SIXTY_DEGREES).abs() < 1.0e-6);
        assert!((dihedral_between(Vec3::Y, Vec3::ZERO) - SIXTY_DEGREES).abs() < 1.0e-6);
        assert_eq!(dihedral_between(Vec3::ZERO, Vec3::ZERO), 0.0);

        // The second corner lies on the current diagonal, between its ends.
        let cost = beautify_quad_cost_angle(
            Vec3::new(0.0, 0.0, 0.0),
            Vec3::new(1.0, 0.0, 0.0),
            Vec3::new(2.0, 0.0, 0.0),
            Vec3::new(1.0, 1.0, 0.0),
        );
        assert!((cost + SIXTY_DEGREES).abs() < 1.0e-6, "cost {cost}");
    }

    /// §4.1 — the chord tells two shallow folds apart where the dot product of
    /// the unit normals rounds to 1 for both, so the edge rotates to the flatter
    /// diagonal.
    #[test]
    fn angle_metric_resolves_a_shallow_fold() {
        let mut mesh = LoopMesh::new();
        let near_left = mesh.create_vertex(Vec3::new(1.0, 0.0, 0.0));
        let near_right = mesh.create_vertex(Vec3::new(3.0, 0.0, 1.0 / 4096.0));
        let far_left = mesh.create_vertex(Vec3::new(2.0, 1.0, 0.0));
        let far_right = mesh.create_vertex(Vec3::new(4.0, 1.0, 0.0));
        let faces = [
            tri(&mut mesh, [far_right, near_left, near_right]),
            tri(&mut mesh, [far_right, far_left, near_left]),
        ];
        let diagonal = edge_between(&mesh, near_left, far_right);

        let out = mesh.beautify_fill(
            &faces,
            &[diagonal],
            BeautifyFillOptions {
                use_restrict_tag: false,
                method: BeautifyMethod::Angle,
            },
        );

        assert_eq!(out.len(), 1);
        assert!(mesh.query_edge_exists(near_right, far_left).is_some());
        assert!(mesh.query_edge_exists(near_left, far_right).is_none());
    }

    /// §4.1 — a candidate normal too short to normalise counts as zero-area, even
    /// though its raw vector is not zero.
    #[test]
    fn angle_cost_rejects_a_candidate_below_the_normalise_threshold() {
        let corners = [(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)]
            .map(|(x, y)| Vec3::new(x, y, 0.0) * 1.0e-9);
        let [p0, p1, p2, p3] = corners;
        assert_ne!(LoopMesh::calc_tri_cross([p1, p2, p3]), Vec3::ZERO);
        assert_eq!(beautify_quad_cost_angle(p0, p1, p2, p3), NEVER_ROTATE);
    }

    const ANGLE: BeautifyFillOptions = BeautifyFillOptions {
        use_restrict_tag: false,
        method: BeautifyMethod::Angle,
    };

    /// Build the quad `corners` as two triangles split on `{0,2}`.
    fn split_quad(mesh: &mut LoopMesh, corners: [Vec3; 4]) -> ([FaceKey; 2], EdgeKey) {
        let [v0, v1, v2, v3] = corners.map(|position| mesh.create_vertex(position));
        let faces = [tri(mesh, [v0, v1, v2]), tri(mesh, [v0, v2, v3])];
        (faces, edge_between(mesh, v0, v2))
    }

    /// Two triangles folded by about 58°, 30° across the other diagonal. The raw
    /// normals of the current pair are `√14` and `2` long, those of the candidate
    /// pair `√6` and `√8`.
    const FOLDED_PAIR: [Vec3; 4] = [
        Vec3::new(1.0, 0.0, 0.0),
        Vec3::new(3.0, 0.0, 1.0),
        Vec3::new(4.0, 1.0, 0.0),
        Vec3::new(2.0, 1.0, 0.0),
    ];

    /// §4.1 — a candidate whose normal overflows is scored with a zero normal, not
    /// rejected. At 2.8e9 only the triangle of length `2` still normalises, so the
    /// current fold reads 60° and the candidate fold 0. At 4e9 none does, and
    /// both folds read 0.
    #[test]
    fn angle_metric_rotates_into_an_overflowed_triangle() {
        let outcomes = [1.0, 2.8e9, 4.0e9].map(|scale| {
            let corners = FOLDED_PAIR.map(|corner| corner * scale);
            let [p0, p1, p2, p3] = corners;
            let cost = beautify_quad_cost_angle(p0, p1, p2, p3);

            let mut mesh = LoopMesh::new();
            let (faces, diagonal) = split_quad(&mut mesh, corners);
            let rotations = mesh.beautify_fill(&faces, &[diagonal], ANGLE).len();
            (scale, cost.to_degrees().round(), rotations)
        });
        assert_eq!(
            outcomes,
            [(1.0, -28.0, 1), (2.8e9, -60.0, 1), (4.0e9, 0.0, 0)]
        );
    }

    /// §4.1 — a NaN normal normalises to length 0, so its candidate is rejected.
    /// Only the first of the two candidates is NaN here.
    #[test]
    fn angle_cost_rejects_a_nan_candidate() {
        let [p0, p1, p2, p3] = [(1.0, 3.0), (0.0, 0.0), (1.0, 1.0), (2.0, 3.0)]
            .map(|(y, z)| Vec3::new(0.0, y, z) * 1.0e20);
        assert!(LoopMesh::calc_tri_cross([p1, p2, p3]).is_nan());
        assert!(!LoopMesh::calc_tri_cross([p1, p3, p0]).is_nan());
        assert_eq!(beautify_quad_cost_angle(p0, p1, p2, p3), NEVER_ROTATE);
    }

    /// §5.1 — a normal with an infinite component normalises to NaN, and so does
    /// the cost. Such an edge never enters the worklist, and the edges scored after
    /// it still rotate.
    #[test]
    fn nan_cost_stays_out_of_the_worklist() {
        let square = [(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)]
            .map(|(x, y)| Vec3::new(x, y, 0.0) * 1.0e20);
        let [p0, p1, p2, p3] = square;
        assert!(beautify_quad_cost_angle(p0, p1, p2, p3).is_nan());

        let mut mesh = LoopMesh::new();
        let (square_faces, square_diagonal) = split_quad(&mut mesh, square);
        let (pair_faces, pair_diagonal) = split_quad(&mut mesh, FOLDED_PAIR);
        let faces = [square_faces, pair_faces].concat();
        let out = mesh.beautify_fill(&faces, &[square_diagonal, pair_diagonal], ANGLE);

        assert_eq!(out.len(), 1);
        let rotated = *out.edges().next().unwrap();
        let ends = mesh.edge_vertices(rotated).map(|v| mesh.vertex_position(v));
        assert!(ends.contains(&FOLDED_PAIR[1]) && ends.contains(&FOLDED_PAIR[3]));
    }

    /// §5.2 — a diagonal may return once to the state it started in, because no
    /// rotation led there. Each state it has rotated into is closed to it.
    #[test]
    fn visited_states_close_each_state_a_rotation_entered() {
        let start = EdgeState {
            endpoints: (0, 1),
            apexes: (2, 3),
        };
        let other = start.swapped();
        let mut visited = VisitedStates::default();

        assert!(visited.may_rotate(start));
        visited.record_rotation(start);
        assert!(visited.may_rotate(other), "back to the start, once");
        visited.record_rotation(other);
        assert!(!visited.may_rotate(start), "the other state was entered");
        assert!(!visited.may_rotate(other), "the start has been entered too");
    }

    /// §7 — `geom.out` lists the edges and then the faces, each in storage order.
    /// Three disjoint strips are passed in the order they were built and rotate in
    /// the order 1, 2, 0, the largest first. The first new diagonal and the first
    /// kept half go to the end. Each later diagonal takes the slot of the one
    /// killed before it, and each later kept half the slot the strip before left
    /// free, that of its face on the radial entry (`RADIAL_EDGE_STRUCTURE.md` §9,
    /// "Edge rotate").
    #[test]
    fn geom_out_is_in_storage_order() {
        let mut mesh = LoopMesh::new();
        let strips = [1.0, 3.0, 2.0].map(|scale| {
            [(-3.0, 0.0), (0.0, -0.6), (3.0, 0.0), (0.0, 0.6)]
                .map(|(x, y)| mesh.create_vertex(Vec3::new(x, y, 0.0) * scale))
        });
        let mut faces = Vec::new();
        for [v0, v1, v2, v3] in strips {
            faces.push(tri(&mut mesh, [v0, v1, v2]));
            faces.push(tri(&mut mesh, [v0, v2, v3]));
        }
        let diagonals = strips.map(|[v0, _, v2, _]| edge_between(&mesh, v0, v2));

        let out = mesh.beautify_fill(&faces, &diagonals, BeautifyFillOptions::default());

        // Vertex `4 * strip + corner`, as the strips were created.
        let edges: Vec<(u32, u32)> = out
            .edges()
            .map(|&edge| {
                let [from, to] = mesh.edge_vertices(edge);
                sorted_pair(from, to)
            })
            .collect();
        let corners: Vec<Vec<u32>> = out
            .faces()
            .map(|&face| mesh.face_vert_keys(face).iter().map(|key| key.0).collect())
            .collect();
        assert_eq!(
            (edges, corners),
            (
                vec![(9, 11), (1, 3), (5, 7)],
                // Slots 0, 2, 3, 4, 5 and 6.
                [
                    [2, 3, 1],
                    [6, 7, 5],
                    [11, 8, 9],
                    [10, 11, 9],
                    [3, 0, 1],
                    [7, 4, 5],
                ]
                .map(|corners| corners.to_vec())
                .to_vec()
            )
        );
    }

    /// §3 gate 4 — the diagonal `0-5` wants already exists as `1-6` when the
    /// worklist is seeded, and has rotated away to `2-4` by the time `0-5` is
    /// popped, so `0-5` rotates.
    #[test]
    fn edge_rotates_once_its_existing_diagonal_has_gone() {
        let mut mesh = LoopMesh::new();
        let verts = [
            (3.0, 1.0, 2.0),
            (1.0, 2.0, 0.0),
            (0.0, 3.0, 1.0),
            (4.0, 0.0, 2.0),
            (0.0, 2.0, 0.0),
            (2.0, 4.0, 4.0),
            (1.0, 2.0, 4.0),
        ]
        .map(|(x, y, z)| mesh.create_vertex(Vec3::new(x, y, z)));
        let faces = [
            [6, 3, 0],
            [6, 0, 5],
            [6, 2, 3],
            [6, 4, 1],
            [6, 1, 2],
            [5, 0, 1],
            [5, 1, 4],
        ]
        .map(|corners| tri(&mut mesh, corners.map(|index| verts[index])));
        for &vertex in &verts[4..] {
            mesh.set_vert_tag(vertex, true);
        }
        let edges = mesh.edge_keys();

        let out = mesh.beautify_fill(
            &faces,
            &edges,
            BeautifyFillOptions {
                use_restrict_tag: true,
                method: BeautifyMethod::Angle,
            },
        );

        // Lists, not sets, so that an element reported twice shows.
        let triangles = |faces: &[FaceKey]| {
            let mut triangles: Vec<Vec<u32>> = faces
                .iter()
                .map(|&face| {
                    let mut corners: Vec<u32> =
                        mesh.face_vert_keys(face).iter().map(|key| key.0).collect();
                    corners.sort_unstable();
                    corners
                })
                .collect();
            triangles.sort_unstable();
            triangles
        };
        assert_eq!(
            triangles(&mesh.face_keys()),
            [
                [0, 1, 6],
                [0, 3, 6],
                [1, 2, 5],
                [1, 5, 6],
                [2, 3, 6],
                [2, 4, 5],
                [2, 4, 6]
            ]
        );
        let reported_faces: Vec<FaceKey> = out.faces().copied().collect();
        assert_eq!(
            triangles(&reported_faces),
            [[0, 1, 6], [1, 2, 5], [1, 5, 6], [2, 4, 5], [2, 4, 6]]
        );
        // `1-6` rotates first, so `2-4` is stored last. `0-5` follows and its
        // new `1-6` takes the freed slot, and `2-5` then takes that of `0-5`.
        let reported_edges: Vec<(u32, u32)> = out
            .edges()
            .map(|&edge| {
                let [from, to] = mesh.edge_vertices(edge);
                sorted_pair(from, to)
            })
            .collect();
        assert_eq!(reported_edges, [(2, 5), (1, 6), (2, 4)]);
    }

    /// §5.3 — the boundary of the quad `s, b, t, a` after its diagonal `s-t`
    /// rotates to `a-b`, where `[s, t, a]` holds the radial entry. The new
    /// diagonal's entry loop is `a -> b` of the triangle `[a, b, t]`, so `b-t`
    /// comes next and `t-a` is before it. Its other loop is `b -> a` of
    /// `[b, a, s]`, or `a -> b` of `[a, b, s]` if the second face was wound
    /// against the first.
    #[test]
    fn boundary_edges_follow_the_new_diagonals_radial_loops() {
        let [s, t, a, b] = [0, 1, 2, 3];
        for (second_face, expected) in [
            ([t, s, b], [[b, t], [t, a], [a, s], [s, b]]),
            ([s, t, b], [[b, t], [t, a], [s, b], [a, s]]),
        ] {
            let mut mesh = LoopMesh::new();
            let verts = [(0.0, -1.0), (0.0, 1.0), (-1.0, 0.0), (1.0, 0.0)]
                .map(|(x, y)| mesh.create_vertex(Vec3::new(x, y, 0.0)));
            tri(&mut mesh, second_face.map(|index| verts[index]));
            tri(&mut mesh, [verts[s], verts[t], verts[a]]);
            let diagonal = edge_between(&mesh, verts[s], verts[t]);

            let rotated = mesh.edge_rotate(diagonal, false).expect("two triangles");

            let entry = mesh.edge_radial_entry(rotated).expect("two faces");
            assert_eq!(mesh.loop_vertex(entry), verts[a]);
            assert_eq!(mesh.loop_vertex(mesh.loop_next(entry)), verts[b]);
            assert_eq!(
                mesh.beautify_quad_boundary_edges(rotated)[..],
                expected.map(|[from, to]| edge_between(&mesh, verts[from], verts[to])),
                "second face {second_face:?}"
            );
        }
    }

    /// §5.1, §5.3 — equal costs after a re-score. `x` and `y` are the midpoints of
    /// `b-t` and `t-a`, so each of those edges is the long side of a zero-area
    /// triangle and has the AREA metric's "always rotate" cost once the triangle
    /// on its other side has an area. So does `s-t`, as `s` lies on the line of one
    /// of the two:
    ///
    /// ```text
    ///          t
    ///         / \
    ///        y   x
    ///       /     \
    ///      a       b
    ///               \
    ///                s
    /// ```
    ///
    /// `s-t` is passed last, so it is at the root and rotates to `a-b`. Then `b-t`
    /// is inserted, and `t-a` after it, which climbs past the equal `b-t` and
    /// rotates to `b-y`. Last, `b-t` rotates to `x-y`. The mirror image, with
    /// `t-a` behind `b-t`, would have `a-x` for `b-y`. Neither changes after that:
    /// the two diagonals of `a, b, x, y` cost the same.
    ///
    /// With `s` below `b`, `t-a` has that cost before `s-t` rotates as well, and
    /// `b-t` does not. With `s` below `a` it is the other way round.
    #[test]
    fn equal_costs_rotate_in_the_order_of_their_re_score() {
        let [s, t, a, b, x, y] = [0, 1, 2, 3, 4, 5];
        for s_position in [(3.0, -2.0), (-3.0, -2.0)] {
            let mut mesh = LoopMesh::new();
            let verts = [
                s_position,
                (0.0, 4.0),
                (-2.0, 0.0),
                (2.0, 0.0),
                (1.0, 2.0),
                (-1.0, 2.0),
            ]
            .map(|(x, y)| mesh.create_vertex(Vec3::new(x, y, 0.0)));
            let faces = [[s, b, t], [s, t, a], [b, x, t], [t, y, a]]
                .map(|corners| tri(&mut mesh, corners.map(|index| verts[index])));
            let edges = [[t, a], [b, t], [s, t]]
                .map(|[from, to]| edge_between(&mesh, verts[from], verts[to]));

            let out = mesh.beautify_fill(&faces, &edges, BeautifyFillOptions::default());

            // `a-b` is stored last, `b-y` in the slot of `s-t` and `x-y` in that
            // of `t-a`.
            let rotated: Vec<(u32, u32)> = out
                .edges()
                .map(|&edge| {
                    let [from, to] = mesh.edge_vertices(edge);
                    sorted_pair(from, to)
                })
                .collect();
            let expected =
                [[b, y], [x, y], [a, b]].map(|[from, to]| sorted_pair(verts[from], verts[to]));
            assert_eq!(rotated, expected, "s at {s_position:?}");
        }
    }
}
