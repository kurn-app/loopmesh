use std::collections::{HashMap, HashSet};

use crate::loopmesh::*;

/// Parameters for [`LoopMesh::holes_fill`], mirroring the operator's BMOP slot
/// knobs.
///
/// Algorithm in
/// [`HOLES_FILL.md`](../../../../bmesh-guides/operators/HOLES_FILL.md) §1.
#[derive(Copy, Clone, Debug, Default)]
pub struct HolesFillParams {
    /// The **maximum** perimeter vertex count a cap may have to be kept (§5).
    /// After every hole is filled, any cap with **more than** `sides` corners is
    /// deleted. `0` is the sentinel for *no limit* — every cap survives
    /// regardless of size.
    pub sides: usize,
}

/// The `faces.out` of [`LoopMesh::holes_fill`]: every **new** cap the operator
/// created and kept — one n-gon per filled hole that survived the `sides` filter
/// (§1/§5). A hole left unfilled (too many sides, or no closable cycle)
/// contributes nothing.
#[derive(Clone, Debug, Default)]
pub struct HolesFillResult {
    faces: Vec<FaceKey>,
}

impl HolesFillResult {
    pub fn faces(&self) -> &[FaceKey] {
        &self.faces
    }
    pub fn is_empty(&self) -> bool {
        self.faces.is_empty()
    }
}

/// Which of the two opposing fronts has claimed a vertex during one §4.2 search.
#[derive(Copy, Clone, PartialEq, Eq)]
enum Front {
    Near,
    Far,
}

/// What one search attempt records on a vertex it claims (§4.2).
#[derive(Copy, Clone)]
struct Claim {
    front: Front,
    /// The vertex this one was reached from; for a root, the other root.
    predecessor: VertexKey,
    is_root: bool,
    /// The face bordered by the edge this vertex was reached through (for a
    /// root, the seed's face). A fillable edge borders at most one face.
    face: Option<FaceKey>,
    /// The §4.3 spans-distinct-faces flag of this vertex's half-path.
    spans_distinct: bool,
}

/// An accepted cycle: its corners in §4.6 order, the rings it cost, and the
/// seed of the search that found it.
struct FoundCycle {
    corners: Vec<VertexKey>,
    cost: usize,
    seed: EdgeKey,
}

enum SearchOutcome {
    Found(FoundCycle),
    /// The fronts ran out of net: the seed is removed from the net (§4.1).
    Exhausted,
    /// A refinement search reached its budget: the seed keeps its tag (§4.5).
    OverBudget,
}

/// The result of processing one vertex of a ring.
enum VertexStep {
    Accepted {
        connecting: EdgeKey,
    },
    /// `Some` when the vertex had one candidate edge and it claimed a new
    /// vertex, which is then processed at once as part of the same ring.
    Continue(Option<VertexKey>),
}

impl LoopMesh {
    /// Discover the minimal closed cycles bounded by an undirected set of boundary
    /// `edges` and cap each with a **single n-gon** (§1). The operator creates no
    /// vertex and (for a simple hole) no edge — every cap side is an existing
    /// edge of the tagged net — and performs no triangulation (§1.1).
    ///
    /// Algorithm in
    /// [`HOLES_FILL.md`](../../../../bmesh-guides/operators/HOLES_FILL.md):
    /// the §3 boundary-net tagging, the §4 two-front minimal-cycle fill (§4.1
    /// fillable edges / failed-seed net removal, §4.2 two-front breadth-first
    /// walk, §4.3 per-front spans-distinct-faces gate, §4.4 overlap test,
    /// §4.5 refinement and seed order, §4.6 cap build), the §5 `sides` post-fill
    /// deletion of oversized caps, and the §6 attribute / winding flood with the
    /// §6.3 normal recalculation of caps the flood never reaches.
    ///
    /// `sides` is **not** a search constraint: the fill runs unconstrained, then
    /// any cap with more than `sides` corners is deleted (`sides == 0` keeps all,
    /// §5). The surviving caps are returned in `faces.out`.
    pub fn holes_fill(&mut self, edges: &[EdgeKey], params: &HolesFillParams) -> HolesFillResult {
        self.run_operator_refreshing_normals(|mesh| mesh.holes_fill_body(edges, params))
    }

    fn holes_fill_body(&mut self, edges: &[EdgeKey], params: &HolesFillParams) -> HolesFillResult {
        let mut result = HolesFillResult::default();

        // §3 + §4 — the shared minimal-cycle core: tag the net, cap every enclosed
        // cell with one n-gon, and refresh each cap's normal (NORMALS_CALC).
        let mut new_caps = self.edgenet_minimal_cycle_fill(edges);

        // §5 — the `sides` perimeter cap is a post-fill deletion, not a search
        // constraint: every hole was filled above, and only now is each oversized
        // cap killed. `sides == 0` skips the deletion entirely.
        if params.sides != 0 {
            new_caps.retain(|&cap| {
                if self.face_len(cap) > params.sides {
                    self.face_kill(cap);
                    false
                } else {
                    true
                }
            });
        }

        // §6 — inherit the surrounding surface's attributes and winding; caps
        // the flood never reaches keep default attributes and are oriented by a
        // normal recalculation over that set (§6.3).
        self.holes_fill_settle_caps(&new_caps);

        result.faces = new_caps;
        result
    }

    /// §3 + §4 — the shared **edgenet minimal-cycle fill** core, reused verbatim
    /// by [`LoopMesh::holes_fill`] and [`LoopMesh::edgenet_fill`]. Tags the
    /// working net (§3), then repeatedly draws a seed, finds the cheapest cycle
    /// through it and caps that cycle with a single n-gon (§4.1–§4.6) until no
    /// fillable tagged edge remains. Every cap is returned in creation order with
    /// its normal refreshed from its §4.6 corner order.
    ///
    /// Neither the `sides` post-fill deletion (holes-fill §5) nor the §6
    /// attribute / winding settlement is part of the core — those are the
    /// per-operator wrappers applied around this identical engine.
    pub(crate) fn edgenet_minimal_cycle_fill(&mut self, edges: &[EdgeKey]) -> Vec<FaceKey> {
        // §3 — tag the working net. A degenerate self-edge can bound no cell.
        let mut tagged: HashSet<EdgeKey> = HashSet::with_capacity(edges.len());
        for &edge in edges {
            let [a, b] = self.edge_vert_keys(edge);
            if a != b {
                tagged.insert(edge);
            }
        }
        // §7 — fewer than three fillable edges can close no cycle.
        if tagged.len() < 3 {
            return Vec::new();
        }

        // §4.5 — with the seed stack empty, the next seed is the first fillable
        // edge in mesh edge order. Fillability only ever drops within this loop
        // (faces are added, tags removed), so a cursor over the tagged edges in
        // that order never needs to rescan an edge it has passed.
        let mut mesh_order: Vec<EdgeKey> = tagged.iter().copied().collect();
        mesh_order.sort_by_key(|edge| edge.as_usize());
        let mut cursor = 0;

        let mut seed_stack: Vec<EdgeKey> = Vec::new();
        let mut new_caps: Vec<FaceKey> = Vec::new();
        loop {
            let seed = if let Some(edge) = seed_stack.pop() {
                if !self.holes_fill_fillable(edge, &tagged) {
                    continue;
                }
                edge
            } else {
                while cursor < mesh_order.len()
                    && !self.holes_fill_fillable(mesh_order[cursor], &tagged)
                {
                    cursor += 1;
                }
                match mesh_order.get(cursor) {
                    Some(&edge) => edge,
                    None => break,
                }
            };

            let Some(cycle) = self.holes_fill_cheapest_cycle(seed, &mut tagged) else {
                continue;
            };

            // §4.6 — the cap's corner order is the cycle's; no winding vote.
            let cap = self.face_create_verts(&cycle.corners, FaceCreateFlags::NO_DUPLICATE);
            new_caps.push(cap);

            // §4.5 — queue the cap's still-fillable sides in corner order, so the
            // closing side (the producing search's seed) is drawn first.
            let corner_count = cycle.corners.len();
            for index in 0..corner_count {
                let from = cycle.corners[index];
                let to = cycle.corners[(index + 1) % corner_count];
                if let Some(side) = self.query_edge_exists(from, to) {
                    if self.holes_fill_fillable(side, &tagged) {
                        seed_stack.push(side);
                    }
                }
            }
        }

        for &cap in &new_caps {
            self.face_normal_update(cap);
        }
        new_caps
    }

    /// §4.1 — an edge is fillable (step-ok / seed-ok) when it carries the working
    /// tag *and* borders zero or one face (wire or boundary). An edge already
    /// bordering two faces is full; capping it again would make it non-manifold.
    fn holes_fill_fillable(&self, edge: EdgeKey, tagged: &HashSet<EdgeKey>) -> bool {
        if !tagged.contains(&edge) {
            return false;
        }
        let mut radial = self.edge_radial_iter(edge);
        radial.next().is_none() || radial.next().is_none()
    }

    /// The face a fillable edge borders, if any (it borders at most one).
    fn holes_fill_edge_face(&self, edge: EdgeKey) -> Option<FaceKey> {
        self.edge_radial_iter(edge)
            .next()
            .map(|radial| self.loop_face(radial))
    }

    /// §4.2 + §4.5 — run the main search from `seed` and, when its cycle cost a
    /// ring or more, try to replace it with a cheaper cycle through each of its
    /// sides. Every search that runs out of net removes its seed from `tagged`.
    fn holes_fill_cheapest_cycle(
        &self,
        seed: EdgeKey,
        tagged: &mut HashSet<EdgeKey>,
    ) -> Option<FoundCycle> {
        let mut best = match self.holes_fill_search(seed, tagged, None) {
            SearchOutcome::Found(cycle) => cycle,
            SearchOutcome::Exhausted | SearchOutcome::OverBudget => {
                tagged.remove(&seed);
                return None;
            }
        };
        if best.cost == 0 {
            return Some(best);
        }

        // The sides tried are always the original candidate's, each paired with
        // the corner before it, starting from corner 0 and the last corner.
        let original_corners = best.corners.clone();
        let original_seed = best.seed;
        let corner_count = original_corners.len();
        for index in 0..corner_count {
            let corner = original_corners[index];
            let previous = original_corners[(index + corner_count - 1) % corner_count];
            let Some(side) = self.query_edge_exists(corner, previous) else {
                continue;
            };
            if side == original_seed {
                continue;
            }
            match self.holes_fill_search(side, tagged, Some(best.cost)) {
                SearchOutcome::Found(cycle) => best = cycle,
                SearchOutcome::Exhausted => {
                    tagged.remove(&side);
                }
                SearchOutcome::OverBudget => {}
            }
        }
        Some(best)
    }

    /// §4.2 — the two-front ring search from `seed`. The seed's first endpoint
    /// roots the near front and its second the far front. With a `budget`, the
    /// search gives up before starting a ring once that many rings have passed.
    fn holes_fill_search(
        &self,
        seed: EdgeKey,
        tagged: &HashSet<EdgeKey>,
        budget: Option<usize>,
    ) -> SearchOutcome {
        let [near_root, far_root] = self.edge_vert_keys(seed);
        let seed_face = self.holes_fill_edge_face(seed);
        let root_spans = seed_face.is_none();

        let mut claims: HashMap<VertexKey, Claim> = HashMap::new();
        claims.insert(
            near_root,
            Claim {
                front: Front::Near,
                predecessor: far_root,
                is_root: true,
                face: seed_face,
                spans_distinct: root_spans,
            },
        );
        claims.insert(
            far_root,
            Claim {
                front: Front::Far,
                predecessor: near_root,
                is_root: true,
                face: seed_face,
                spans_distinct: root_spans,
            },
        );

        // Ring lists are stacks: ring 0 pops the far root first.
        let mut current_ring: Vec<VertexKey> = vec![near_root, far_root];
        let mut next_ring: Vec<VertexKey> = Vec::new();
        let mut cost = 0usize;
        loop {
            if budget.is_some_and(|limit| cost >= limit) {
                return SearchOutcome::OverBudget;
            }
            while let Some(popped) = current_ring.pop() {
                let mut vertex = popped;
                loop {
                    match self.holes_fill_process_vertex(
                        vertex,
                        tagged,
                        &mut claims,
                        &mut next_ring,
                    ) {
                        VertexStep::Accepted { connecting } => {
                            return SearchOutcome::Found(FoundCycle {
                                corners: Self::holes_fill_cap_corners(connecting, self, &claims),
                                cost,
                                seed,
                            });
                        }
                        VertexStep::Continue(Some(chained)) => {
                            let top = next_ring.pop();
                            debug_assert_eq!(top, Some(chained));
                            vertex = chained;
                        }
                        VertexStep::Continue(None) => break,
                    }
                }
            }
            if next_ring.is_empty() {
                return SearchOutcome::Exhausted;
            }
            std::mem::swap(&mut current_ring, &mut next_ring);
            cost += 1;
        }
    }

    /// §4.2 steps 1–3 for one vertex: walk its disk from the anchor, claiming
    /// unclaimed far ends for its front and testing opposite-front ends as
    /// connecting edges.
    fn holes_fill_process_vertex(
        &self,
        vertex: VertexKey,
        tagged: &HashSet<EdgeKey>,
        claims: &mut HashMap<VertexKey, Claim>,
        next_ring: &mut Vec<VertexKey>,
    ) -> VertexStep {
        let claim = claims[&vertex];
        let mut candidate_count = 0usize;
        let mut last_claimed: Option<VertexKey> = None;
        for edge in self.vertex_disk_iter(vertex) {
            let [first, second] = self.edge_vert_keys(edge);
            let other = if first == vertex { second } else { first };
            if other == claim.predecessor {
                continue;
            }
            // Every remaining edge counts toward the chain test, usable or not.
            candidate_count += 1;
            if !self.holes_fill_fillable(edge, tagged) {
                continue;
            }
            match claims.get(&other) {
                Some(other_claim) if other_claim.front == claim.front => {}
                Some(other_claim) => {
                    // §4.3 — only the flags at the two ends decide; the
                    // connecting edge's own face is never consulted.
                    if (claim.spans_distinct || other_claim.spans_distinct)
                        && !self.holes_fill_overlaps_face(vertex, other, claims)
                    {
                        return VertexStep::Accepted { connecting: edge };
                    }
                }
                None => {
                    let edge_face = self.holes_fill_edge_face(edge);
                    let spans_distinct =
                        claim.spans_distinct || edge_face.is_none() || edge_face != claim.face;
                    claims.insert(
                        other,
                        Claim {
                            front: claim.front,
                            predecessor: vertex,
                            is_root: false,
                            face: edge_face,
                            spans_distinct,
                        },
                    );
                    next_ring.push(other);
                    last_claimed = Some(other);
                }
            }
        }
        if candidate_count == 1 {
            VertexStep::Continue(last_claimed)
        } else {
            VertexStep::Continue(None)
        }
    }

    /// The claimed vertices from `vertex` back to its root.
    fn holes_fill_path_to_root(
        vertex: VertexKey,
        claims: &HashMap<VertexKey, Claim>,
    ) -> impl Iterator<Item = VertexKey> + '_ {
        std::iter::successors(Some(vertex), move |current| {
            let claim = &claims[current];
            (!claim.is_root).then_some(claim.predecessor)
        })
    }

    /// The claimed vertices from `vertex`'s root out to `vertex`.
    fn holes_fill_half_path(
        vertex: VertexKey,
        claims: &HashMap<VertexKey, Claim>,
    ) -> Vec<VertexKey> {
        let mut path: Vec<VertexKey> = Self::holes_fill_path_to_root(vertex, claims).collect();
        path.reverse();
        path
    }

    /// §4.6 — the cap's corners: the root of the connecting edge's second
    /// endpoint out along its half-path to that endpoint, then the first endpoint
    /// back along its half-path to its root. The connecting edge's stored
    /// endpoint order therefore fixes the winding.
    fn holes_fill_cap_corners(
        connecting: EdgeKey,
        mesh: &LoopMesh,
        claims: &HashMap<VertexKey, Claim>,
    ) -> Vec<VertexKey> {
        let [first, second] = mesh.edge_vert_keys(connecting);
        let mut corners = Self::holes_fill_half_path(second, claims);
        corners.extend(Self::holes_fill_path_to_root(first, claims));
        corners
    }

    /// §4.4 — is the loop closed by the edge from `processed` to `other` refused
    /// for containing an existing face? The last face examined decides, so the
    /// visit order matters: `other`'s half-path, then `processed`'s, each from
    /// its root.
    fn holes_fill_overlaps_face(
        &self,
        processed: VertexKey,
        other: VertexKey,
        claims: &HashMap<VertexKey, Claim>,
    ) -> bool {
        let mut visit: Vec<VertexKey> = Self::holes_fill_path_to_root(processed, claims)
            .chain(Self::holes_fill_path_to_root(other, claims))
            .collect();
        visit.reverse();
        let on_loop: HashSet<VertexKey> = visit.iter().copied().collect();

        let mut found_outside: HashSet<FaceKey> = HashSet::new();
        let mut refused = false;
        for &corner in &visit {
            let mut fan = self.vert_fan_loops(corner);
            while let Some(fan_loop) = fan.next(self) {
                let face = self.loop_face(fan_loop);
                if self.face_len(face) > visit.len() || found_outside.contains(&face) {
                    continue;
                }
                refused = self
                    .face_loop_iter(fan_loop)
                    .all(|face_loop| on_loop.contains(&self.loop_vertex(face_loop)));
                if refused {
                    break;
                }
                found_outside.insert(face);
            }
        }
        refused
    }

    /// §6 — settle the caps that survived: flood the surrounding surface's
    /// attributes and winding into them, then orient the caps the flood never
    /// reached (§6.3) by recalculating their normals as a set.
    pub(crate) fn holes_fill_settle_caps(&mut self, caps: &[FaceKey]) {
        if caps.is_empty() {
            return;
        }
        let flood = self.face_attribute_fill_body(caps, true, true);
        let unreached = flood.faces_fail();
        if unreached.is_empty() {
            return;
        }
        for &cap in unreached {
            self.face_normal_update(cap);
        }
        self.recalc_face_normals_body(unreached, false);
    }

    /// Copy `donor`'s face-domain attributes into `cap`: the material index and
    /// any face-domain custom-data (both live in the face attribute table, so a
    /// single copy carries them together) plus the persistent smooth header bit.
    ///
    /// Shared with [`LoopMesh::face_attribute_fill`], which is the same bare
    /// face-domain inheritance pass exposed on its own.
    pub(crate) fn holes_fill_copy_face_attribs(&mut self, donor: FaceKey, cap: FaceKey) {
        self.face_attribs
            .copy_into(cap.as_usize(), donor.as_usize());
        let smooth = self.is_face_smooth(donor);
        self.set_face_smooth(cap, smooth);
    }

    /// Fill `cap`'s corners with loop data side by side, from its first loop
    /// ([`FACE_ATTRIBUTE_FILL.md`](../../../../bmesh-guides/operators/FACE_ATTRIBUTE_FILL.md)
    /// §4.5). A side's donor is the face of the next loop on its radial cycle, or
    /// none when that face is in `unresolved`; it supplies the side's two corners,
    /// matched by vertex, unless an earlier side filled them. The incoming side
    /// therefore wins every corner but the first, where the outgoing side does. A
    /// corner with no donor on either side keeps the data it had.
    ///
    /// Shared with [`LoopMesh::face_attribute_fill`], which passes the live set of
    /// still-unresolved destinations: one resolved earlier is a donor like any
    /// other face, so a value can pass from cap to cap around its vertex.
    pub(crate) fn holes_fill_copy_loop_data(
        &mut self,
        cap: FaceKey,
        unresolved: &HashSet<FaceKey>,
    ) {
        let first_side = self.face_first_loop(cap);
        let mut first_side_donated = false;
        let mut previous_side_donated = false;
        let mut side = first_side;
        loop {
            let next_side = self.loop_next(side);
            let across = self.loop_radial_next(side);
            let donates = across != side && !unresolved.contains(&self.loop_face(across));
            if donates {
                if !previous_side_donated {
                    self.holes_fill_copy_corner_from_side(side, across);
                }
                if next_side != first_side || !first_side_donated {
                    self.holes_fill_copy_corner_from_side(next_side, across);
                }
            }
            if side == first_side {
                first_side_donated = donates;
            }
            previous_side_donated = donates;
            side = next_side;
            if side == first_side {
                break;
            }
        }
    }

    /// Copy to `corner` the loop data the donor holds at the same vertex, at
    /// whichever end of the shared edge that is. `across` is the donor's loop on
    /// that edge; a donor may visit the vertex elsewhere too, with other data.
    fn holes_fill_copy_corner_from_side(&mut self, corner: LoopKey, across: LoopKey) {
        let donor_corner = if self.loop_vertex(across) == self.loop_vertex(corner) {
            across
        } else {
            self.loop_next(across)
        };
        self.loop_attribs
            .copy_into(corner.as_usize(), donor_corner.as_usize());
    }
}

#[cfg(test)]
mod tests {
    use std::collections::HashSet;
    use std::f32::consts::TAU;

    use glam::Vec3;

    use super::HolesFillParams;
    use crate::loopmesh::test_support::{corner_id, distinct_corner_mesh, source_material};
    use crate::loopmesh::*;

    /// Build an `n`×`n` grid of unit quad cells in the z=0 plane with the centre
    /// cell omitted, leaving an open hole bordered by four ring faces. Returns the
    /// mesh and the four hole-rim edges. `n` must be odd so a single centre cell
    /// exists; this helper uses a 3×3 grid (16 verts, 8 faces).
    fn grid_3x3_center_hole() -> (LoopMesh, [EdgeKey; 4]) {
        let mut mesh = LoopMesh::new();
        // 4×4 vertex lattice in row-major order (index = row*4 + col).
        let verts: Vec<VertexKey> = (0..4)
            .flat_map(|row| (0..4).map(move |col| (row, col)))
            .map(|(row, col)| mesh.create_vertex(Vec3::new(col as f32, row as f32, 0.0)))
            .collect();
        let at = |row: usize, col: usize| verts[row * 4 + col];
        // Build all nine cells except the centre one (row 1, col 1).
        for row in 0..3 {
            for col in 0..3 {
                if row == 1 && col == 1 {
                    continue;
                }
                let ring = [
                    at(row, col),
                    at(row, col + 1),
                    at(row + 1, col + 1),
                    at(row + 1, col),
                ];
                mesh.face_create_verts(&ring, FaceCreateFlags::NO_DUPLICATE);
            }
        }
        // The centre cell's four corner vertices and rim edges.
        let c = [at(1, 1), at(1, 2), at(2, 2), at(2, 1)];
        let rim = [
            mesh.query_edge_exists(c[0], c[1]).expect("top rim"),
            mesh.query_edge_exists(c[1], c[2]).expect("right rim"),
            mesh.query_edge_exists(c[2], c[3]).expect("bottom rim"),
            mesh.query_edge_exists(c[3], c[0]).expect("left rim"),
        ];
        (mesh, rim)
    }

    /// Build a free wire ring of `n` verts on a unit circle in the z=0 plane,
    /// returning the ring edges in arbitrary (set) order.
    fn convex_wire_ring(mesh: &mut LoopMesh, n: usize, radius: f32) -> Vec<EdgeKey> {
        let verts: Vec<VertexKey> = (0..n)
            .map(|i| {
                let theta = (i as f32) * TAU / (n as f32);
                mesh.create_vertex(Vec3::new(radius * theta.cos(), radius * theta.sin(), 0.0))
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
    fn surface_hole_caps_with_one_coherent_quad() {
        let (mut mesh, rim) = grid_3x3_center_hole();
        assert_eq!(mesh.face_count(), 8, "centre cell omitted");

        let result = mesh.holes_fill(&rim, &HolesFillParams { sides: 1000 });

        assert_eq!(result.faces().len(), 1, "one cap per hole");
        assert_eq!(mesh.vertex_count(), 16, "no vertex created");
        assert_eq!(mesh.edge_count(), 24, "no edge created (rim reused)");
        assert_eq!(mesh.face_count(), 9, "hole capped by exactly one quad");

        let cap = result.faces()[0];
        assert_eq!(
            mesh.face_len(cap),
            4,
            "the cap is a quad over the four rim verts"
        );

        // §6.2 — the cap must be wound coherently with the surrounding ring: it
        // traverses each shared rim edge opposite to the neighbour ring face.
        for shared in mesh.face_edge_keys(cap) {
            let radial = mesh.edge_loop_keys(shared);
            assert_eq!(radial.len(), 2, "each rim edge now borders cap + ring face");
            let loop_a = radial[0];
            let loop_b = radial[1];
            assert_ne!(
                mesh.loop_vertex(loop_a),
                mesh.loop_vertex(loop_b),
                "coherent neighbours traverse the shared edge in opposite senses"
            );
        }
        mesh.validate_topology();
    }

    #[test]
    fn sides_unbounded_keeps_oversized_quad_cap() {
        let (mut mesh, rim) = grid_3x3_center_hole();
        // sides large enough to keep a 4-perimeter cap (and the formal no-limit
        // sentinel 0 behaves the same for this fixture).
        let result = mesh.holes_fill(&rim, &HolesFillParams { sides: 1000 });
        assert_eq!(
            result.faces().len(),
            1,
            "the quad cap survives the sides filter"
        );
        assert_eq!(mesh.face_count(), 9, "hole stays capped (8 ring + 1 cap)");

        let (mut mesh0, rim0) = grid_3x3_center_hole();
        let result0 = mesh0.holes_fill(&rim0, &HolesFillParams { sides: 0 });
        assert_eq!(result0.faces().len(), 1, "sides==0 is no-limit: cap kept");
        assert_eq!(mesh0.face_count(), 9);
        mesh.validate_topology();
        mesh0.validate_topology();
    }

    #[test]
    fn sides_below_perimeter_deletes_cap_and_reopens_hole() {
        let (mut mesh, rim) = grid_3x3_center_hole();
        // The hole is still filled by the unconstrained search, then its quad cap
        // (perimeter 4 > 3) is deleted by the post-fill pass (§5).
        let result = mesh.holes_fill(&rim, &HolesFillParams { sides: 3 });
        assert!(
            result.is_empty(),
            "the oversized cap is deleted → empty faces.out"
        );
        assert_eq!(
            mesh.face_count(),
            8,
            "hole reopened: only the 8 ring faces remain"
        );
        assert_eq!(mesh.vertex_count(), 16, "no vertex left behind");
        assert_eq!(
            mesh.edge_count(),
            24,
            "rim edges remain (cap kill leaves them)"
        );
        mesh.validate_topology();
    }

    #[test]
    fn free_wire_loop_caps_to_one_ngon() {
        // A free convex hexagon ring with no surrounding surface: capped by one
        // 6-gon, oriented by the §6.3 normal recalculation; only topology is
        // asserted here.
        let mut mesh = LoopMesh::new();
        let ring = convex_wire_ring(&mut mesh, 6, 1.0);

        let result = mesh.holes_fill(&ring, &HolesFillParams { sides: 1000 });

        assert_eq!(result.faces().len(), 1, "free wire loop caps to one face");
        assert_eq!(mesh.vertex_count(), 6, "no vertex created");
        assert_eq!(mesh.edge_count(), 6, "no edge created (loop reused)");
        assert_eq!(mesh.face_count(), 1, "exactly one cap");
        let cap = result.faces()[0];
        assert_eq!(mesh.face_len(cap), 6, "the cap spans all six corners");
        assert!(
            mesh.face_normal(cap).length_squared() > 1e-6,
            "§6.3 fallback gives the isolated cap a well-defined normal"
        );
        mesh.validate_topology();
    }

    #[test]
    fn surface_hole_cap_inherits_material_smooth_and_corner_uv() {
        // §6.1 — every ring face uniformly carries material 3, the smooth flag,
        // and a constant corner UV; the cap inherits all three across its rim.
        let (mut mesh, rim) = grid_3x3_center_hole();
        let uv = mesh
            .register_loop_attribute(ElementAttributeDesc::numeric(
                AttributeKey::custom("uv"),
                AttrType::Vec2,
            ))
            .expect("uv layer registers");

        for face in mesh.face_keys() {
            mesh.set_face_material_index(face, 3);
            mesh.set_face_smooth(face, true);
        }
        for l in mesh.loop_keys() {
            mesh.loop_attribs_mut()
                .set_vec2(uv, l.as_usize(), [0.25, 0.75]);
        }

        let result = mesh.holes_fill(&rim, &HolesFillParams { sides: 0 });
        assert_eq!(result.faces().len(), 1, "one cap per hole");
        let cap = result.faces()[0];

        assert_eq!(
            mesh.face_material_index(cap),
            3,
            "cap inherits the surrounding material index"
        );
        assert!(mesh.is_face_smooth(cap), "cap inherits the smooth flag");
        for cap_loop in mesh.face_loop_keys(cap) {
            let got = mesh
                .loop_attribs()
                .get_vec2(uv, cap_loop.as_usize())
                .unwrap();
            assert_eq!(
                got,
                [0.25, 0.75],
                "every cap corner inherits the surrounding corner UV"
            );
        }
        mesh.validate_topology();
    }

    #[test]
    fn pentagon_caps_inherit_in_reverse_build_order_corner_by_corner() {
        // §6.1's worked example: a pentagonal hole split by wires 0-2 and 0-3 into
        // caps A, B and C, which resolve C, B, A. The values are its table's.
        let mut fixture = distinct_corner_mesh(
            &[
                [0.0, -2.0, 0.0],
                [2.0, -1.0, 0.0],
                [1.5, 1.0, 0.0],
                [-1.5, 1.0, 0.0],
                [-2.0, -1.0, 0.0],
                [2.0, -3.0, 0.0],
                [3.5, 0.5, 0.0],
                [0.0, 3.0, 0.0],
                [-3.5, 0.5, 0.0],
                [-2.0, -3.0, 0.0],
            ],
            &[&[1, 0, 5], &[2, 1, 6], &[3, 2, 7], &[4, 3, 8], &[0, 4, 9]],
            &[],
        );
        for wire in [[0, 2], [0, 3]] {
            let ends = wire.map(|vertex| fixture.verts[vertex]);
            fixture
                .mesh
                .create_edge(ends, EdgeCreateFlags::NO_DUPLICATE);
        }
        let net: Vec<EdgeKey> = [(0, 1), (1, 2), (2, 3), (3, 4), (4, 0), (0, 2), (0, 3)]
            .into_iter()
            .map(|(from, to)| {
                fixture
                    .mesh
                    .query_edge_exists(fixture.verts[from], fixture.verts[to])
                    .expect("rim or wire edge")
            })
            .collect();

        let result = fixture.mesh.holes_fill(&net, &HolesFillParams { sides: 0 });

        let expected: [(&str, [usize; 3], i32, [i32; 3]); 3] = [
            (
                "A",
                [1, 2, 0],
                source_material(0),
                [corner_id(1, 1), corner_id(1, 2), corner_id(4, 0)],
            ),
            (
                "B",
                [2, 3, 0],
                source_material(2),
                [corner_id(2, 2), corner_id(2, 3), corner_id(4, 0)],
            ),
            (
                "C",
                [3, 4, 0],
                source_material(4),
                [corner_id(3, 3), corner_id(3, 4), corner_id(4, 0)],
            ),
        ];
        assert_eq!(result.faces().len(), expected.len());
        for (&cap, (name, ring, material, corners)) in result.faces().iter().zip(expected) {
            assert_eq!(
                fixture.face_data(cap, &ring),
                (material, corners.to_vec()),
                "cap {name}"
            );
        }
        fixture.mesh.validate_topology();
    }

    #[test]
    fn free_wire_cap_keeps_default_attributes() {
        // §6.3 — a cap the flood never reaches has no surface to inherit from, so
        // its material / smooth / loop data stay at their defaults.
        let mut mesh = LoopMesh::new();
        let uv = mesh
            .register_loop_attribute(ElementAttributeDesc::numeric(
                AttributeKey::custom("uv"),
                AttrType::Vec2,
            ))
            .expect("uv layer registers");
        let ring = convex_wire_ring(&mut mesh, 6, 1.0);

        let result = mesh.holes_fill(&ring, &HolesFillParams { sides: 0 });
        assert_eq!(result.faces().len(), 1, "free wire loop caps to one face");
        let cap = result.faces()[0];

        assert_eq!(mesh.face_material_index(cap), 0, "default material slot 0");
        assert!(!mesh.is_face_smooth(cap), "default cap is flat");
        for cap_loop in mesh.face_loop_keys(cap) {
            let got = mesh
                .loop_attribs()
                .get_vec2(uv, cap_loop.as_usize())
                .unwrap();
            assert_eq!(got, [0.0, 0.0], "isolated cap keeps default corner UV");
        }
        mesh.validate_topology();
    }

    #[test]
    fn interior_wire_net_in_face_creates_nothing() {
        // §4.3 / §4.5 — an isolated quad 0-1-2-3 (the lone face) plus a wire
        // diagonal (0,2), selecting two perimeter edges and the diagonal. The
        // minimal cycle 0-1-2 is two quad-perimeter edges plus the wire diagonal.
        // The per-front gate, seeding a perimeter edge first (mesh order), leaves
        // the wire as the bare connecting edge → both fronts' flags stay low → the
        // triangle is refused, and the failed seeds are pruned so no later seeding
        // can reconstruct it. Nothing is created.
        let mut mesh = LoopMesh::new();
        let v0 = mesh.create_vertex(Vec3::new(0.0, 0.0, 0.0));
        let v1 = mesh.create_vertex(Vec3::new(1.0, 0.0, 0.0));
        let v2 = mesh.create_vertex(Vec3::new(1.0, 1.0, 0.0));
        let v3 = mesh.create_vertex(Vec3::new(0.0, 1.0, 0.0));
        // Quad first → its perimeter edges precede the diagonal in insertion order.
        mesh.face_create_verts(&[v0, v1, v2, v3], FaceCreateFlags::NO_DUPLICATE);
        let diagonal = mesh.create_edge([v0, v2], EdgeCreateFlags::NO_DUPLICATE);

        let perim_01 = mesh.query_edge_exists(v0, v1).expect("perimeter 0-1");
        let perim_12 = mesh.query_edge_exists(v1, v2).expect("perimeter 1-2");

        let result = mesh.holes_fill(
            &[perim_01, perim_12, diagonal],
            &HolesFillParams { sides: 0 },
        );

        assert!(result.is_empty(), "interior-edge-net triangle is refused");
        assert_eq!(mesh.face_count(), 1, "only the original quad remains");
        assert_eq!(mesh.vertex_count(), 4, "no vertex created");
        assert_eq!(
            mesh.edge_count(),
            5,
            "the four quad edges plus the diagonal"
        );
        mesh.validate_topology();
    }

    #[test]
    fn face_boundary_only_creates_nothing() {
        // §4.3 / §7 — selecting exactly a face's own boundary is refused: both
        // fronts stay confined to that single face (neither flag rises). The §4.4
        // overlap test would refuse it too: a loop with exactly the vertices of an
        // existing face always is.
        let mut mesh = LoopMesh::new();
        let v0 = mesh.create_vertex(Vec3::new(0.0, 0.0, 0.0));
        let v1 = mesh.create_vertex(Vec3::new(1.0, 0.0, 0.0));
        let v2 = mesh.create_vertex(Vec3::new(1.0, 1.0, 0.0));
        let v3 = mesh.create_vertex(Vec3::new(0.0, 1.0, 0.0));
        mesh.face_create_verts(&[v0, v1, v2, v3], FaceCreateFlags::NO_DUPLICATE);
        let boundary = [
            mesh.query_edge_exists(v0, v1).unwrap(),
            mesh.query_edge_exists(v1, v2).unwrap(),
            mesh.query_edge_exists(v2, v3).unwrap(),
            mesh.query_edge_exists(v3, v0).unwrap(),
        ];

        let result = mesh.holes_fill(&boundary, &HolesFillParams { sides: 0 });

        assert!(result.is_empty(), "a face's own boundary is not re-capped");
        assert_eq!(mesh.face_count(), 1, "only the original quad remains");
        mesh.validate_topology();
    }

    #[test]
    fn two_free_rings_cap_in_ascending_seed_edge_order() {
        // Draw-order pin: two vertex-disjoint wire rings are seeded from the
        // tagged net in ascending edge-index order, so the ring whose edges were
        // created first is capped first. `faces.out` records caps in creation
        // (drain) order, so faces()[0] must span the first ring's verts.
        let mut mesh = LoopMesh::new();
        let first_ring = convex_wire_ring(&mut mesh, 5, 1.0);
        let first_verts: HashSet<VertexKey> = first_ring
            .iter()
            .flat_map(|&e| mesh.edge_vert_keys(e))
            .collect();
        let second_ring = convex_wire_ring(&mut mesh, 4, 1.0);
        let mut all: Vec<EdgeKey> = first_ring;
        all.extend(second_ring);

        let result = mesh.holes_fill(&all, &HolesFillParams { sides: 0 });

        assert_eq!(result.faces().len(), 2, "each ring caps independently");
        let cap0 = result.faces()[0];
        assert_eq!(mesh.face_len(cap0), 5, "first cap spans the first ring");
        for corner in mesh.face_vert_keys(cap0) {
            assert!(
                first_verts.contains(&corner),
                "the first-drained cap covers exactly the first ring's verts"
            );
        }
        mesh.validate_topology();
    }

    #[test]
    fn under_edged_input_creates_nothing() {
        // Two wire edges cannot close a cycle (§7).
        let mut mesh = LoopMesh::new();
        let a = mesh.create_vertex(Vec3::new(0.0, 0.0, 0.0));
        let b = mesh.create_vertex(Vec3::new(1.0, 0.0, 0.0));
        let c = mesh.create_vertex(Vec3::new(0.5, 1.0, 0.0));
        let e0 = mesh.create_edge([a, b], EdgeCreateFlags::NO_DUPLICATE);
        let e1 = mesh.create_edge([b, c], EdgeCreateFlags::NO_DUPLICATE);

        let result = mesh.holes_fill(&[e0, e1], &HolesFillParams { sides: 0 });

        assert!(result.is_empty(), "sub-three-edge input fills nothing");
        assert_eq!(mesh.face_count(), 0);
        mesh.validate_topology();
    }

    /// Build `faces` over a wire hexagon (vertices 0-5) plus `outer` vertices
    /// numbered from 6, fill the hexagon and return the mesh, its vertices and
    /// the caps. The faces are built before the wires.
    fn fill_hexagon_over(
        outer: &[[f32; 2]],
        faces: &[&[usize]],
    ) -> (LoopMesh, Vec<VertexKey>, Vec<FaceKey>) {
        const HEXAGON: [[f32; 2]; 6] = [
            [2.0, 0.0],
            [1.0, 2.0],
            [-1.0, 2.0],
            [-2.0, 0.0],
            [-1.0, -2.0],
            [1.0, -2.0],
        ];
        let mut mesh = LoopMesh::new();
        let verts: Vec<VertexKey> = HEXAGON
            .iter()
            .chain(outer)
            .map(|&[x, y]| mesh.create_vertex(Vec3::new(x, y, 0.0)))
            .collect();
        for face in faces {
            let corners: Vec<VertexKey> = face.iter().map(|&index| verts[index]).collect();
            mesh.face_create_verts(&corners, FaceCreateFlags::NO_DUPLICATE);
        }
        let net: Vec<EdgeKey> = (0..6)
            .map(|index| {
                mesh.create_edge(
                    [verts[index], verts[(index + 1) % 6]],
                    EdgeCreateFlags::NO_DUPLICATE,
                )
            })
            .collect();
        let edge_count = mesh.edge_count();

        let caps = mesh
            .holes_fill(&net, &HolesFillParams { sides: 0 })
            .faces()
            .to_vec();

        assert_eq!(mesh.edge_count(), edge_count, "no edge created");
        assert_eq!(mesh.face_count(), faces.len() + caps.len());
        mesh.validate_topology();
        (mesh, verts, caps)
    }

    fn assert_hexagon_capped(outer: &[[f32; 2]], faces: &[&[usize]]) {
        let (mesh, verts, caps) = fill_hexagon_over(outer, faces);
        assert_eq!(caps.len(), 1, "the hexagon is capped once");
        assert_eq!(mesh.face_len(caps[0]), 6);
        let corners: HashSet<VertexKey> = mesh.face_vert_keys(caps[0]).into_iter().collect();
        assert_eq!(corners, verts[..6].iter().copied().collect());
    }

    fn assert_hexagon_refused(outer: &[[f32; 2]], faces: &[&[usize]]) {
        let (_, _, caps) = fill_hexagon_over(outer, faces);
        assert!(caps.is_empty(), "the hexagon is refused");
    }

    #[test]
    fn overlap_cancelled_by_a_later_face() {
        // §4.4 — the connecting edge is tested from both ends; the spur at vertex 3
        // cancels the triangle's refusal in at least one of the two tests.
        assert_hexagon_capped(&[[-4.0, 1.0], [-4.0, -1.0]], &[&[0, 2, 4], &[3, 6, 7]]);
    }

    #[test]
    fn overlap_examines_a_contained_face_again() {
        assert_hexagon_refused(&[[2.0, -4.0], [3.0, -3.0]], &[&[0, 2, 4], &[5, 6, 7]]);
    }

    #[test]
    fn overlap_skips_a_face_larger_than_the_loop() {
        let outer = [
            [-4.0, 1.0],
            [-5.0, 1.0],
            [-6.0, 0.0],
            [-5.0, -1.0],
            [-4.0, -1.0],
            [-3.0, -0.5],
        ];
        assert_hexagon_refused(&outer, &[&[0, 2, 4], &[3, 6, 7, 8, 9, 10, 11]]);
    }

    #[test]
    fn overlap_cancelled_by_a_face_behind_the_contained_one() {
        // §4.4 — at vertex 2 the scan stops before the quad, so the quad is
        // still unexamined at vertex 3.
        assert_hexagon_capped(&[[-3.0, 2.0], [-2.0, 1.5]], &[&[0, 2, 4], &[2, 6, 3, 7]]);
    }

    #[test]
    fn overlap_skips_a_face_already_found_outside() {
        assert_hexagon_refused(&[[-3.0, 2.0], [-2.0, 1.5]], &[&[2, 6, 3, 7], &[0, 2, 4]]);
    }

    #[test]
    fn overlap_scan_leaves_a_corner_at_a_contained_face() {
        assert_hexagon_refused(&[[-2.0, 4.0], [-1.0, 4.0]], &[&[0, 2, 4], &[2, 6, 7]]);
    }

    #[test]
    fn overlap_walks_a_corner_in_fan_order() {
        // §4.4 — the fan at vertex 3 reaches the contained face before the last
        // triangle, which is then first examined at vertex 4.
        assert_hexagon_capped(&[[-3.0, -3.0]], &[&[3, 6, 5], &[3, 2, 0], &[3, 4, 6]]);
    }

    #[test]
    fn overlap_visits_the_processed_half_path_last() {
        // §4.4 — with the two half-paths visited the other way round, the cap is
        // the whole ring 0-1-2-3 instead.
        let mut mesh = LoopMesh::new();
        let verts = [[0.0, 0.0], [2.0, 0.0], [2.0, 2.0], [0.0, 2.0], [4.0, 1.0]]
            .map(|[x, y]| mesh.create_vertex(Vec3::new(x, y, 0.0)));
        for face in [[0, 1, 3], [1, 2, 4]] {
            mesh.face_create_verts(
                &face.map(|index| verts[index]),
                FaceCreateFlags::NO_DUPLICATE,
            );
        }
        let net = [[0, 1], [1, 2], [2, 3], [3, 0], [1, 3]].map(|ends| {
            mesh.create_edge(
                ends.map(|index| verts[index]),
                EdgeCreateFlags::NO_DUPLICATE,
            )
        });

        let result = mesh.holes_fill(&net, &HolesFillParams { sides: 0 });

        let caps: Vec<HashSet<VertexKey>> = result
            .faces()
            .iter()
            .map(|&cap| mesh.face_vert_keys(cap).into_iter().collect())
            .collect();
        assert_eq!(caps, [HashSet::from([verts[1], verts[2], verts[3]])]);
        mesh.validate_topology();
    }
}
