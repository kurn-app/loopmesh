use std::collections::HashSet;

use glam::Vec3;
use smallvec::SmallVec;

use crate::loopmesh::math::lerp_one_term;
use crate::loopmesh::*;

/// Parameters for [`LoopMesh::bridge_loops`], mirroring the slot inputs of
/// `bmesh-guides/operators/BRIDGE_LOOPS.md` §1.
#[derive(Clone, Copy, Debug)]
pub struct BridgeLoopsParams {
    /// Grouping mode (§1 / §4.1). When set the discovered loops are bridged
    /// two at a time as disjoint pairs and the loop count must be even.
    pub use_pairs: bool,
    /// Chain closure (§1 / §4.2). When set (and `use_pairs` clear, > 2 loops)
    /// the chain's last loop is also bridged back to the first. Forced off
    /// whenever `use_merge` is set.
    pub use_cyclic: bool,
    /// Weld mode (§1 / §8). When set the operator welds each loop pair
    /// vertex-for-vertex instead of building a band; requires equal lengths.
    pub use_merge: bool,
    /// Position / customdata interpolation fraction for the weld path (§8).
    /// Only consulted when `use_merge` is set.
    pub merge_factor: f32,
    /// Deliberate twist of the rung correspondence for closed pairs (§5.6),
    /// applied after the lowest-distance rotation. For a non-zero `t` the
    /// pairing becomes `A_i -> B_{(i - t - 1) mod n}` (floored modulo); `t == 0`
    /// leaves §5.4's `A_i -> B_i` untouched. Only consulted for closed pairs.
    pub twist_offset: i32,
}

impl Default for BridgeLoopsParams {
    fn default() -> Self {
        Self {
            use_pairs: false,
            use_cyclic: false,
            use_merge: false,
            merge_factor: 0.5,
            twist_offset: 0,
        }
    }
}

/// Output of [`LoopMesh::bridge_loops`] (§1 output slots).
#[derive(Clone, Debug, Default)]
pub struct BridgeLoopsResult {
    /// `false` when a validation gate cancelled the operator (§3.1), or when
    /// loops that share a vertex would make a later pair of a merge use a vertex
    /// an earlier pair removed (§8.2). The mesh is then left unchanged and both
    /// output sets are empty.
    pub ok: bool,
    /// Every face of every band, reused faces and the triangles the §7
    /// refinement leaves included, in storage order (§7.4). Empty for the merge
    /// path (§8).
    pub faces_out: Vec<FaceKey>,
    /// Every edge of a band face that lies along neither loop: the rungs, and
    /// an unequal pair's diagonals (§6.3), in storage order. Empty for the
    /// merge path.
    pub edges_out: Vec<EdgeKey>,
}

/// A discovered edge loop: its ordered vertex sequence, whether it is a closed
/// ring, and its length-weighted centre (§3.3). The centre is computed once, at
/// discovery; the alignment flips and rotates `verts` in place (§4.3).
struct EdgeLoop {
    verts: Vec<VertexKey>,
    closed: bool,
    centre: Vec3,
}

/// How a discovery walk ended (§3.2).
#[derive(Clone, Copy, PartialEq, Eq)]
enum WalkEnd {
    /// No way on.
    Open,
    /// Back at the vertex it started from.
    Closed,
    /// More than one way on, which discards the loop.
    Branch,
}

impl EdgeLoop {
    fn len(&self) -> usize {
        self.verts.len()
    }
}

impl LoopMesh {
    /// Bridge a set of selected edge loops with bands of faces (build mode) or
    /// weld them together (merge mode).
    ///
    /// Implements `bmesh-guides/operators/BRIDGE_LOOPS.md`:
    ///
    /// - **§3 loop discovery** — the input edges are walked into open chains and
    ///   closed rings. A walk that finds more than one way on at a vertex
    ///   discards its loop. A later walk can still use the edges it did not
    ///   cross, so the edges' storage order decides which loops survive (§3.4).
    /// - **§3.1 validation** — fewer than two loops, an odd loop count under
    ///   `use_pairs`, or unequal loop lengths under `use_merge` each cancel the
    ///   operator (no-op, `ok = false`), as does a merge that would use a vertex
    ///   it has already removed (§8.2).
    /// - **§4 grouping** — with more than two loops the list is reordered from
    ///   the loop farthest from the mean centre, appending the nearest loop each
    ///   time; `use_pairs` also weighs how the loops face each other (§4.3). The
    ///   loops are then paired either as a chain (`(0,1),(1,2),…`, plus the
    ///   closing `(n−1,0)` band under `use_cyclic`) or as disjoint pairs
    ///   (`(0,1),(2,3),…`) under `use_pairs`.
    /// - **§5 alignment** — for each pair B is matched to A (the longer loop):
    ///   open loops have their direction reconciled (§5.1) and their winding
    ///   reconciled against the between-loops axis (§5.2); the build path also
    ///   votes the band's facing against bordering faces (§5.3); the shorter
    ///   loop is padded to the longer's length with repeated verts (§5.5);
    ///   closed loops are then rotated to the lowest-distance offset (§5.4)
    ///   plus `twist_offset` (§5.6). A loop keeps its flips and rotations for its
    ///   next pair, except the rotations of a padded copy (§4.3).
    /// - **§6 band build** — the aligned sequences are walked in lockstep,
    ///   emitting a quad per step (a triangle where a padded vert repeats),
    ///   reusing an already-existing face and skipping degenerate steps. A band
    ///   face, reused or not, takes the customdata, stored normal and every flag
    ///   but selection of a bordering face, or of a face at the vertex where a
    ///   loop edge has none (§6.2). A created face's corners copy their
    ///   customdata the same way; a reused face keeps its own. The rung edges are
    ///   reported in `edges.out` (§6.3).
    /// - **§7 refinement** — an unequal-length band is triangulated, then its
    ///   rungs and diagonals are rotated to flatten it, never joining two verts
    ///   of one loop. This uses the persistent vertex tag: such a pair returns
    ///   with loop A's verts untagged and loop B's tagged.
    /// - **§8 merge** — under `use_merge` each A vertex is mapped onto its B
    ///   partner (after moving B by `merge_factor` toward A and blending its
    ///   customdata), and the map is handed to [`Self::weld_verts`]; no band is
    ///   built and the element counts drop. A vertex both loops have on one rung
    ///   is deleted with every edge and face on it, including faces that touch
    ///   the loops nowhere else (§8.2).
    pub fn bridge_loops(
        &mut self,
        edges: &[EdgeKey],
        params: BridgeLoopsParams,
    ) -> BridgeLoopsResult {
        self.run_operator_refreshing_normals(|mesh| mesh.bridge_loops_body(edges, params))
    }

    fn bridge_loops_body(
        &mut self,
        edges: &[EdgeKey],
        params: BridgeLoopsParams,
    ) -> BridgeLoopsResult {
        let mut loops = self.bridge_discover_loops(edges);

        // §3.1 — fewer than two loops cancels.
        if loops.len() < 2 {
            return BridgeLoopsResult::default();
        }

        // §1 — use_cyclic is forced off in merge mode.
        let use_cyclic = params.use_cyclic && !params.use_merge;

        // §3.1 — pair mode needs an even count.
        if params.use_pairs && loops.len() % 2 != 0 {
            return BridgeLoopsResult::default();
        }

        // §3.1 — merge requires every loop to have the same length.
        if params.use_merge {
            let first_len = loops[0].len();
            if loops.iter().any(|l| l.len() != first_len) {
                return BridgeLoopsResult::default();
            }
        }

        // §4.3 — two loops stay in discovery order.
        if loops.len() > 2 {
            self.bridge_order_loops(&mut loops, params.use_pairs);
        }
        let pair_indices = bridge_pairings(loops.len(), params.use_pairs, use_cyclic);

        // §8.2 — such a merge has no defined result. Cancelling here, before the
        // first pair moves a vertex, leaves the caller an unchanged mesh.
        if params.use_merge && merge_reuses_removed_vertex(&loops, &pair_indices) {
            return BridgeLoopsResult::default();
        }

        let mut faces_out: Vec<FaceKey> = Vec::new();
        let mut marked_edges: HashSet<EdgeKey> = HashSet::new();

        for (first, second) in pair_indices {
            // §5 — A is the longer loop. Only the roles swap: the list order
            // holds for the pairs to come.
            let (index_a, index_b) = if loops[first].len() < loops[second].len() {
                (second, first)
            } else {
                (first, second)
            };
            let [loop_a, loop_b] = loops
                .get_disjoint_mut([index_a, index_b])
                .expect("a pair names two different loops");

            // §4.3 — the alignment works on the listed loops, so its flips and
            // rotations carry over to their next pair. A padded B is a copy.
            let padded_b = self.bridge_align_pair(loop_a, loop_b, params, !params.use_merge);
            let padded = padded_b.is_some();
            let (loop_a, loop_b) = (&*loop_a, padded_b.as_ref().unwrap_or(loop_b));

            if params.use_merge {
                self.bridge_merge_pair(loop_a, loop_b, params.merge_factor);
            } else {
                let mut band_faces = self.bridge_build_band(loop_a, loop_b);
                if padded {
                    self.bridge_refine_band(loop_a, loop_b, &mut band_faces);
                }
                self.bridge_mark_band_edges(loop_a, loop_b, &band_faces, &mut marked_edges);
                faces_out.extend(band_faces);
            }
        }

        // §7.4 — the slots are read off the finished mesh. A later pair can
        // rework a face it shares with an earlier one, so a key collected on
        // the way may be dead. It may also have been reissued, but every face
        // and edge created here belongs to a band, so a live key is a member.
        faces_out.retain(|&face| self.faces.try_get(face).is_some());
        faces_out.sort_unstable_by_key(|face| face.as_usize());
        faces_out.dedup();
        let mut edges_out: Vec<EdgeKey> = marked_edges
            .into_iter()
            .filter(|&edge| self.edges.try_get(edge).is_some())
            .collect();
        edges_out.sort_unstable_by_key(|edge| edge.as_usize());

        BridgeLoopsResult {
            ok: true,
            faces_out,
            edges_out,
        }
    }

    /// §3.2 — build the edge loops with two walks from each seed edge, and discard
    /// every loop whose walk finds more than one way on.
    ///
    /// Seeds are taken in edge storage order, so the input order of `edges`
    /// only selects. When no vertex has more than two selected edges, each list
    /// crosses its seed edge from its second stored endpoint to its first, and an
    /// open loop is headed on the second endpoint's side. With a branch vertex a
    /// kept open loop may do neither (§3.4). A ring always starts at the first
    /// endpoint and runs away from the second. On a free band of open or no-depth
    /// pairs that order alone decides the winding; two closed rings in the general
    /// case wind the same whatever their discovery direction (§5.7).
    fn bridge_discover_loops(&self, edges: &[EdgeKey]) -> Vec<EdgeLoop> {
        let mut tagged: HashSet<EdgeKey> = edges.iter().copied().collect();
        let mut seeds: Vec<EdgeKey> = tagged.iter().copied().collect();
        seeds.sort_unstable_by_key(|edge| edge.as_usize());

        let mut listed: HashSet<VertexKey> = HashSet::with_capacity(seeds.len());
        let mut verts: Vec<VertexKey> = Vec::new();
        let mut loops = Vec::new();

        for seed in seeds {
            // The seed keeps its tag unless a walk crosses it, so a later loop can
            // still count it or run through it.
            if !tagged.contains(&seed) {
                continue;
            }
            let [seed_first, seed_second] = self.edge_vertices(seed);

            verts.clear();
            let mut end = self.bridge_walk(
                seed_second,
                seed_first,
                &mut tagged,
                &mut listed,
                &mut verts,
            );
            verts.reverse();
            if end == WalkEnd::Open {
                end = self.bridge_walk(
                    seed_first,
                    seed_second,
                    &mut tagged,
                    &mut listed,
                    &mut verts,
                );
            }
            if end == WalkEnd::Branch || verts.len() < 2 {
                continue;
            }

            loops.push(EdgeLoop {
                centre: self.bridge_centre(&verts),
                verts: std::mem::take(&mut verts),
                closed: end == WalkEnd::Closed,
            });
        }

        loops
    }

    /// §3.2 — one walk along tagged edges from `start`, away from `came_from`. It
    /// appends each vertex it reaches to `verts` and untags each edge it crosses.
    /// A `start` that is already listed adds nothing.
    fn bridge_walk(
        &self,
        start: VertexKey,
        came_from: VertexKey,
        tagged: &mut HashSet<EdgeKey>,
        listed: &mut HashSet<VertexKey>,
        verts: &mut Vec<VertexKey>,
    ) -> WalkEnd {
        if listed.contains(&start) {
            return WalkEnd::Open;
        }
        let (mut vert, mut previous) = (start, came_from);
        loop {
            verts.push(vert);
            listed.insert(vert);

            let mut way_on = None;
            for edge in self.iter_disk_edges(vert) {
                let far = self.edges.get(edge).other_vertex(vert).unwrap();
                // By vertex, not by edge: a parallel edge leads back as well.
                if far == previous || !tagged.contains(&edge) {
                    continue;
                }
                if way_on.replace((edge, far)).is_some() {
                    return WalkEnd::Branch;
                }
            }
            let Some((edge, far)) = way_on else {
                return WalkEnd::Open;
            };

            tagged.remove(&edge);
            if far == start {
                return WalkEnd::Closed;
            }
            (previous, vert) = (vert, far);
        }
    }

    /// §3.3 — the mean of the verts, each weighted by the lengths of its two
    /// segments on the cyclic list (an open loop's closing segment included), or
    /// the origin when no segment has a length.
    fn bridge_centre(&self, verts: &[VertexKey]) -> Vec3 {
        let (Some(&head), Some(&tail)) = (verts.first(), verts.last()) else {
            return Vec3::ZERO;
        };
        let mut position = self.vertex_position(head);
        let mut length_before = position.distance(self.vertex_position(tail));
        let mut weighted_sum = Vec3::ZERO;
        let mut total_weight = 0.0_f32;
        for index in 0..verts.len() {
            let next_position = self.vertex_position(verts[(index + 1) % verts.len()]);
            let length_after = position.distance(next_position);
            let weight = length_before + length_after;
            weighted_sum += position * weight;
            total_weight += weight;
            position = next_position;
            length_before = length_after;
        }
        if total_weight == 0.0 {
            Vec3::ZERO
        } else {
            weighted_sum / total_weight
        }
    }

    /// §4.3 — rebuild the list greedily: first the loop whose centre is farthest
    /// from the mean of the centres, then each time the remaining loop that
    /// scores lowest against the one appended last. Ties go to the loop
    /// discovered earlier.
    fn bridge_order_loops(&self, loops: &mut Vec<EdgeLoop>, use_pairs: bool) {
        let centre_sum: Vec3 = loops.iter().map(|edge_loop| edge_loop.centre).sum();
        let mean_centre = centre_sum / loops.len() as f32;
        let first = earliest_lowest(
            loops
                .iter()
                .map(|edge_loop| -edge_loop.centre.distance_squared(mean_centre)),
        );

        // Only the pair score reads the normals. They follow the closed-path rule
        // whatever the loop, over the discovery order: no pair has flipped one yet.
        let mut remaining: Vec<(EdgeLoop, Vec3)> = loops
            .drain(..)
            .map(|edge_loop| {
                let normal = if use_pairs {
                    self.bridge_loop_normal(&edge_loop, false, Vec3::ZERO)
                } else {
                    Vec3::ZERO
                };
                (edge_loop, normal)
            })
            .collect();

        // `remove` keeps the rest in discovery order, which the tie rule needs.
        let (mut last, mut last_normal) = remaining.remove(first);
        while !remaining.is_empty() {
            let next = earliest_lowest(remaining.iter().map(|(candidate, normal)| {
                let between = candidate.centre - last.centre;
                if use_pairs {
                    bridge_pair_score(between, last_normal, *normal)
                } else {
                    between.length_squared()
                }
            }));
            let (next_loop, next_normal) = remaining.remove(next);
            loops.push(std::mem::replace(&mut last, next_loop));
            last_normal = next_normal;
        }
        loops.push(last);
    }

    /// §5 — match loop B to loop A so step `i` of A corresponds to step `i` of
    /// B. The caller passes the longer loop as A. `build_mode` enables the
    /// build-only facing steps (§5.3).
    ///
    /// Flips act on both loops in place. The rotation and the twist act on
    /// `loop_b` in place when the lengths agree. Otherwise B is padded (§5.5):
    /// they act on the padded copy, which is returned and takes B's part in the
    /// band.
    fn bridge_align_pair(
        &self,
        loop_a: &mut EdgeLoop,
        loop_b: &mut EdgeLoop,
        params: BridgeLoopsParams,
        build_mode: bool,
    ) -> Option<EdgeLoop> {
        debug_assert!(loop_a.len() >= loop_b.len(), "A is the longer loop");

        let between = loop_a.centre - loop_b.centre;

        let closed = loop_a.closed && loop_b.closed;

        if !closed {
            self.bridge_reconcile_open_direction(loop_a, loop_b, between);
        }

        self.bridge_reconcile_winding(loop_a, loop_b, between, !closed, build_mode);

        // §5.5 — pad B up to A's length with repeated verts.
        let mut padded_b =
            (loop_a.len() > loop_b.len()).then(|| bridge_pad_loop(loop_b, loop_a.len()));

        if closed {
            let walked_b = padded_b.as_mut().unwrap_or(loop_b);
            // §5.4 — rotate B to the lowest-distance offset against A.
            self.bridge_rotate_lowest_distance(loop_a, walked_b);
            // §5.6 — apply the deliberate twist after the lowest-distance pick.
            bridge_apply_twist(walked_b, params.twist_offset);
        }

        padded_b
    }

    /// §5.1 — for open loops, flip B if the two chains were discovered running
    /// opposite ways (their end-to-end directions, projected off the
    /// between-loops axis, point against each other).
    fn bridge_reconcile_open_direction(
        &self,
        loop_a: &EdgeLoop,
        loop_b: &mut EdgeLoop,
        between: Vec3,
    ) {
        let dir_a = self.bridge_end_to_end(loop_a);
        let dir_b = self.bridge_end_to_end(loop_b);

        // The part of each direction across the axis, negated and scaled alike. In
        // this form a loop exactly along a slanted axis gives an exact zero.
        let across_a = dir_a.cross(between).cross(between);
        let across_b = dir_b.cross(between).cross(between);

        // A direction with nothing across the axis leaves only the unprojected
        // ones to compare. The test has no tolerance.
        let (cmp_a, cmp_b) = if across_a == Vec3::ZERO || across_b == Vec3::ZERO {
            (dir_a, dir_b)
        } else {
            (across_a, across_b)
        };

        if cmp_a.dot(cmp_b) < 0.0 {
            loop_b.verts.reverse();
        }
    }

    fn bridge_end_to_end(&self, edge_loop: &EdgeLoop) -> Vec3 {
        let head = self.vertex_position(*edge_loop.verts.first().unwrap());
        let tail = self.vertex_position(*edge_loop.verts.last().unwrap());
        head - tail
    }

    /// §5.2 / §5.3 — reconcile the two loops' facing against the between-loops
    /// axis, then (build mode only) run the outward test and, on a mesh with
    /// faces, the boundary-edge vote.
    fn bridge_reconcile_winding(
        &self,
        loop_a: &mut EdgeLoop,
        loop_b: &mut EdgeLoop,
        between: Vec3,
        open_path: bool,
        build_mode: bool,
    ) {
        const FACING_EPS: f32 = 1.0e-5;

        let axis = Self::normalize_or_zero(between);
        let mut normal_a = self.bridge_loop_normal(loop_a, open_path, axis);
        let mut normal_b = self.bridge_loop_normal(loop_b, open_path, axis);

        // A flip negates the stored normal rather than recomputing it: the
        // open-path normal does not follow the walk direction.
        let flip = |edge_loop: &mut EdgeLoop, normal: &mut Vec3| {
            edge_loop.verts.reverse();
            *normal = -*normal;
        };

        let dot_a = normal_a.dot(between);
        let dot_b = normal_b.dot(between);

        let no_depth = between.length_squared() < FACING_EPS
            || (dot_a.abs() < FACING_EPS && dot_b.abs() < FACING_EPS);
        if no_depth {
            if normal_a.dot(normal_b) < 0.0 {
                flip(loop_b, &mut normal_b);
            }
        } else if (dot_a < 0.0) != (dot_b < 0.0) {
            flip(loop_b, &mut normal_b);
        }

        if !build_mode {
            return;
        }

        if (normal_a + normal_b).dot(between) < 0.0 {
            flip(loop_a, &mut normal_a);
            flip(loop_b, &mut normal_b);
        }

        if self.face_count() == 0 {
            return;
        }

        // A band face crosses A's edge against A's direction and B's edge
        // along B's, so the two tallies count with opposite signs.
        let mut tally_a = self.bridge_boundary_vote(loop_a);
        let mut tally_b = -self.bridge_boundary_vote(loop_b);
        if tally_a == 0 && tally_b == 0 {
            return;
        }

        let mut flip_a = false;
        let mut flip_b = false;
        if dot_a.abs() < FACING_EPS && tally_a < 0 {
            flip_a = true;
            tally_a = -tally_a;
        }
        if dot_b.abs() < FACING_EPS && tally_b < 0 {
            flip_b = true;
            tally_b = -tally_b;
        }
        if tally_a + tally_b < 0 {
            flip_a = !flip_a;
            flip_b = !flip_b;
        }
        if flip_a {
            flip(loop_a, &mut normal_a);
        }
        if flip_b {
            flip(loop_b, &mut normal_b);
        }
    }

    /// §5.2 — the loop's normal. On the closed path it is the Newell normal of
    /// the ring in its current order; on the open path it is built from the
    /// between-loops axis, summing the axis with each segment's component
    /// removed (tail-to-head segment included), so it is independent of the walk
    /// direction.
    ///
    /// It is a unit vector for any ordinary sum. If the sum has a NaN component or
    /// is shorter than `1e-10`, `z` is set to 1 after normalising, and `x` and `y`
    /// stay as they are. If its squared length overflows, each finite component
    /// becomes zero and an infinite one NaN.
    fn bridge_loop_normal(&self, edge_loop: &EdgeLoop, open_path: bool, axis: Vec3) -> Vec3 {
        let positions: SmallVec<[Vec3; 16]> = edge_loop
            .verts
            .iter()
            .map(|&v| self.vertex_position(v))
            .collect();
        let sum = if open_path {
            bridge_axis_built_normal(&positions, axis)
        } else {
            bridge_newell_normal(&positions)
        };
        let mut normal = Self::normalize_or_zero(sum);
        // Tests the length and not `normal`: a sum too long to square also
        // normalises to zero, and that zero must stand.
        let length = sum.length();
        if length < 1.0e-10 || length.is_nan() {
            normal.z = 1.0;
        }
        normal
    }

    /// §5.3 — signed tally of how the existing boundary faces on a loop's edges
    /// traverse those edges: `+1` where the face runs along the loop's list
    /// direction, `-1` where it runs against it.
    fn bridge_boundary_vote(&self, edge_loop: &EdgeLoop) -> i32 {
        let mut tally = 0_i32;
        let span = if edge_loop.closed {
            edge_loop.len()
        } else {
            edge_loop.len().saturating_sub(1)
        };
        for i in 0..span {
            let v0 = edge_loop.verts[i];
            let v1 = edge_loop.verts[(i + 1) % edge_loop.len()];
            let Some(edge) = self.query_edge_exists(v0, v1) else {
                continue;
            };
            let radial: SmallVec<[LoopKey; 4]> = self.iter_radial_loops(edge).collect();
            if radial.len() != 1 {
                continue;
            }
            // A boundary face traverses the edge v0->v1 in the loop's direction
            // when the bordering loop's own vertex is v0.
            if self.loop_vertex(radial[0]) == v0 {
                tally += 1;
            } else {
                tally -= 1;
            }
        }
        tally
    }

    /// §5.4 — rotate B (a closed loop, already padded to A's length) to the
    /// starting offset that minimises the total rung length against A's fixed
    /// start. An early cutoff skips candidates that already exceed the running
    /// best.
    fn bridge_rotate_lowest_distance(&self, loop_a: &EdgeLoop, loop_b: &mut EdgeLoop) {
        let count = loop_b.len();
        if count == 0 {
            return;
        }
        let pos_a: SmallVec<[Vec3; 16]> = loop_a
            .verts
            .iter()
            .map(|&v| self.vertex_position(v))
            .collect();
        let pos_b: SmallVec<[Vec3; 16]> = loop_b
            .verts
            .iter()
            .map(|&v| self.vertex_position(v))
            .collect();
        debug_assert_eq!(pos_a.len(), count, "B is padded before it is rotated");

        let mut best_offset = 0;
        let mut best_total = f32::INFINITY;
        for offset in 0..count {
            let mut total = 0.0_f32;
            for i in 0..count {
                let delta = pos_a[i] - pos_b[(i + offset) % count];
                total += delta.length();
                if total >= best_total {
                    break;
                }
            }
            if total < best_total {
                best_total = total;
                best_offset = offset;
            }
        }

        if best_offset != 0 {
            loop_b.verts.rotate_left(best_offset);
        }
    }

    /// §6 — walk the two aligned sequences in lockstep, emitting a band face
    /// per step: a quad, or a triangle where a padded B vert repeats. Returns the
    /// band's faces, reused ones included.
    fn bridge_build_band(
        &mut self,
        loop_a: &EdgeLoop,
        loop_b: &EdgeLoop,
    ) -> SmallVec<[FaceKey; 16]> {
        let mut band_faces: SmallVec<[FaceKey; 16]> = SmallVec::new();
        let closed = loop_a.closed && loop_b.closed;
        let count = loop_a.len().min(loop_b.len());
        if count < 2 {
            return band_faces;
        }
        let steps = if closed { count } else { count - 1 };

        for step in 0..steps {
            let next = (step + 1) % count;
            let v_a = loop_a.verts[step];
            let v_a_next = loop_a.verts[next];
            let v_b = loop_b.verts[step];
            let v_b_next = loop_b.verts[next];

            if let Some(face) = self.bridge_emit_face(v_a, v_a_next, v_b, v_b_next) {
                band_faces.push(face);
            }
        }

        band_faces
    }

    /// §7 — refine an unequal pair's band: split its quads, then let one
    /// restricted beautify pass over the whole band rotate rungs and diagonals.
    /// `band_faces` ends up holding the band's triangles as the pass left them.
    fn bridge_refine_band(
        &mut self,
        loop_a: &EdgeLoop,
        loop_b: &EdgeLoop,
        band_faces: &mut SmallVec<[FaceKey; 16]>,
    ) {
        // §7 step 1 — in storage order, which differs from step order when a
        // step reused an older quad or a new one filled a freed slot. The quad
        // split last holds the radial entry of the rung it shares, and that
        // face's data goes to both triangles when the rung rotates.
        band_faces.sort_unstable_by_key(|face| face.as_usize());
        for index in 0..band_faces.len() {
            let face = band_faces[index];
            if self.face_len(face) > 3 {
                let triangles =
                    self.face_triangulate_collect(face, QuadMethod::Beauty, NgonMethod::Beauty);
                band_faces.extend(triangles.split_off);
            }
        }

        // §7 step 2 — in this order, so a vert on both loops ends up tagged.
        for &vert in &loop_a.verts {
            self.set_vert_tag(vert, false);
        }
        for &vert in &loop_b.verts {
            self.set_vert_tag(vert, true);
        }

        // The guide passes every mesh edge in storage order. An edge can only
        // rotate when both its faces are band triangles, so the band's own edges
        // in the same order give the same candidates without a mesh-wide walk.
        let mut band_edges: Vec<EdgeKey> = Vec::with_capacity(3 * band_faces.len());
        for &face in band_faces.iter() {
            band_edges.extend(
                self.iter_face_loops(face)
                    .map(|corner| self.loop_edge(corner)),
            );
        }
        band_edges.sort_unstable_by_key(|edge| edge.as_usize());
        band_edges.dedup();

        let rotated = self.beautify_fill(
            band_faces,
            &band_edges,
            BeautifyFillOptions {
                use_restrict_tag: true,
                method: BeautifyMethod::Angle,
            },
        );
        // A rotation replaces two of the band's faces. It may reissue their keys.
        band_faces.extend(rotated.faces().copied());
        band_faces.retain(|face| self.faces.try_get(*face).is_some());
    }

    /// §6 — create (or reuse) one band face spanning the four (or three) corner
    /// verts. Either kind takes the example face's data; only a created one takes
    /// corner customdata (§6.2). Returns `None` for the duplicate-vertex guard
    /// (§6).
    fn bridge_emit_face(
        &mut self,
        v_a: VertexKey,
        v_a_next: VertexKey,
        v_b: VertexKey,
        v_b_next: VertexKey,
    ) -> Option<FaceKey> {
        // §6 duplicate-vertex guard — a face with a repeated corner is
        // degenerate, so the step is skipped.
        let corners: SmallVec<[VertexKey; 4]> = if v_b != v_b_next {
            SmallVec::from_slice(&[v_b, v_b_next, v_a_next, v_a])
        } else {
            SmallVec::from_slice(&[v_b, v_a_next, v_a])
        };
        if has_duplicate_vert(&corners) {
            return None;
        }

        // §6.2 — find the source corners before a new face is created: once it is
        // attached it would answer the lookups itself. A reused face, and a mesh
        // without layers, still need the example face's flags and normal.
        let [source_loop_a, source_loop_a_next] = self.bridge_source_corners(v_a, v_a_next);
        let [source_loop_b, source_loop_b_next] = if v_b != v_b_next {
            self.bridge_source_corners(v_b, v_b_next)
        } else {
            [self.bridge_first_corner_at(v_b); 2]
        };
        let example_face = source_loop_a.or(source_loop_b).map(|l| self.loop_face(l));

        // §6 already-existing face guard.
        let face = match self.face_exists(&corners) {
            Some(existing) => existing,
            None => {
                // In the order of `corners`.
                let source_loops: SmallVec<[Option<LoopKey>; 4]> = if v_b != v_b_next {
                    SmallVec::from_slice(&[
                        source_loop_b,
                        source_loop_b_next,
                        source_loop_a_next,
                        source_loop_a,
                    ])
                } else {
                    SmallVec::from_slice(&[source_loop_b, source_loop_a_next, source_loop_a])
                };
                self.bridge_create_face(&corners, &source_loops)
            }
        };
        if let Some(example_face) = example_face {
            self.bridge_copy_face_data(example_face, face);
        }

        Some(face)
    }

    /// §6.2 — create a band face over `corners`, each corner copying the
    /// customdata of the source at the same position.
    fn bridge_create_face(
        &mut self,
        corners: &[VertexKey],
        source_loops: &[Option<LoopKey>],
    ) -> FaceKey {
        let face = self.face_create_verts(corners, FaceCreateFlags::NONE);

        if !self.loop_attribs.is_empty() {
            let band_loops: SmallVec<[LoopKey; 4]> = self.iter_face_loops(face).collect();
            for (band_loop, source) in band_loops.iter().zip(source_loops) {
                if let Some(source) = source {
                    self.loop_attribs
                        .copy_into(band_loop.as_usize(), source.as_usize());
                }
            }
        }
        face
    }

    /// §6.2 — copy `example`'s face layers, stored normal and flags onto
    /// `band_face`, which keeps its own selection bit (clear on a created face).
    /// Changes nothing when the two are the same face.
    fn bridge_copy_face_data(&mut self, example: FaceKey, band_face: FaceKey) {
        self.face_attribs
            .copy_into(band_face.as_usize(), example.as_usize());
        let source = self.faces.get(example);
        let (source_flags, source_normal) = (source.eflags, source.normal);
        let target = self.faces.get_mut(band_face);
        target.eflags =
            (source_flags & !ElementFlags::SELECTED) | (target.eflags & ElementFlags::SELECTED);
        target.normal = source_normal;
    }

    /// §6.2 — the source corners for the two ends of the loop edge `{v0, v1}`,
    /// in that order. An edge with a face gives both corners of the face on its
    /// radial entry. Otherwise each end is looked up alone, and an end with no
    /// face borrows the other's corner.
    fn bridge_source_corners(&self, v0: VertexKey, v1: VertexKey) -> [Option<LoopKey>; 2] {
        let entry = self
            .query_edge_exists(v0, v1)
            .and_then(|edge| self.edge_radial_entry(edge));
        if let Some(entry) = entry {
            let next = self.loop_next(entry);
            return if self.loop_vertex(entry) == v0 {
                [Some(entry), Some(next)]
            } else {
                [Some(next), Some(entry)]
            };
        }
        let corner_0 = self.bridge_first_corner_at(v0);
        let corner_1 = self.bridge_first_corner_at(v1);
        [corner_0.or(corner_1), corner_1.or(corner_0)]
    }

    /// §6.2 — the corner at `vert` of the face on the radial entry of the first
    /// edge in `vert`'s disk cycle that has a face.
    fn bridge_first_corner_at(&self, vert: VertexKey) -> Option<LoopKey> {
        self.vert_fan_loops(vert).next(self)
    }

    /// §6.3 — mark every edge of the pair's band faces, then unmark the edges
    /// lying along either loop.
    fn bridge_mark_band_edges(
        &self,
        loop_a: &EdgeLoop,
        loop_b: &EdgeLoop,
        band_faces: &[FaceKey],
        marked_edges: &mut HashSet<EdgeKey>,
    ) {
        for &face in band_faces {
            marked_edges.extend(
                self.iter_face_loops(face)
                    .map(|corner| self.loop_edge(corner)),
            );
        }
        for edge_loop in [loop_a, loop_b] {
            let span = if edge_loop.closed {
                edge_loop.len()
            } else {
                edge_loop.len().saturating_sub(1)
            };
            for i in 0..span {
                let v0 = edge_loop.verts[i];
                let v1 = edge_loop.verts[(i + 1) % edge_loop.len()];
                if let Some(edge) = self.query_edge_exists(v0, v1) {
                    marked_edges.remove(&edge);
                }
            }
        }
    }

    /// §8 — weld each A vertex onto its B partner. Each B vertex is first moved
    /// to `interp(A, B, merge_factor)` and its vertex data set by the
    /// vertex-pair blend at the same fraction (a copy of A at 0, B's own at 1),
    /// then the accumulated `(A → B)` map is welded. A vertex both loops have on one
    /// rung is mapped to itself, which deletes it (§8.2).
    fn bridge_merge_pair(&mut self, loop_a: &EdgeLoop, loop_b: &EdgeLoop, merge_factor: f32) {
        let count = loop_a.len().min(loop_b.len());
        let mut pairs: Vec<(VertexKey, VertexKey)> = Vec::with_capacity(count);
        for i in 0..count {
            let v_a = loop_a.verts[i];
            let v_b = loop_b.verts[i];
            // §8 — survivor B sits at interp(A, B, merge_factor): factor 0 lands
            // on A, factor 1 keeps B.
            let pos_a = self.vertex_position(v_a);
            let pos_b = self.vertex_position(v_b);
            self.set_vertex_position(v_b, lerp_one_term(pos_a, pos_b, merge_factor));

            if !self.vertex_attribs.is_empty() {
                self.interpolate_vertex_pair(v_b, v_a, v_b, merge_factor);
            }

            pairs.push((v_a, v_b));
        }
        self.weld_verts(&pairs, false);
    }
}

/// §4 — the ordered list of loop index pairs to bridge for the given grouping.
fn bridge_pairings(count: usize, use_pairs: bool, use_cyclic: bool) -> Vec<(usize, usize)> {
    if use_pairs {
        (0..count).step_by(2).map(|i| (i, i + 1)).collect()
    } else {
        let mut pairs: Vec<(usize, usize)> = (0..count - 1).map(|i| (i, i + 1)).collect();
        if use_cyclic && count > 2 {
            pairs.push((count - 1, 0));
        }
        pairs
    }
}

/// §8.2 — whether a pair of the merge would use a vertex that an earlier pair
/// removed. The loops are equally long, so each pair removes its first loop.
fn merge_reuses_removed_vertex(loops: &[EdgeLoop], pairs: &[(usize, usize)]) -> bool {
    if pairs.len() < 2 {
        return false;
    }
    let mut removed: HashSet<VertexKey> = HashSet::new();
    for &(first, second) in pairs {
        let mut used = loops[first].verts.iter().chain(&loops[second].verts);
        if used.any(|vert| removed.contains(vert)) {
            return true;
        }
        removed.extend(&loops[first].verts);
    }
    false
}

/// The index of the lowest score, the earliest on a tie.
fn earliest_lowest(scores: impl Iterator<Item = f32>) -> usize {
    let mut lowest = (0, f32::INFINITY);
    for (index, score) in scores.enumerate() {
        if score < lowest.1 {
            lowest = (index, score);
        }
    }
    lowest.0
}

/// §4.3 — the pair-mode score of two loops whose centres lie `between` apart: the
/// distance, scaled down the closer both normals lie to the line between the
/// centres. Not clamped: §5.2's fallback normal can be longer than a unit
/// vector, and the score then goes negative.
fn bridge_pair_score(between: Vec3, normal_last: Vec3, normal_candidate: Vec3) -> f32 {
    let line = LoopMesh::normalize_or_zero(between);
    let off_line = |normal: Vec3| 1.0 - line.dot(normal).abs();
    between.length() * (off_line(normal_last) + off_line(normal_candidate))
}

/// §5.6 — re-shift the rung correspondence of the (closed) loop B after the
/// §5.4 lowest-distance rotation. For a non-zero `twist = t` the pairing
/// becomes `A_i -> B_{(i - t - 1) mod n}` (floored modulo); `t == 0` skips the
/// step entirely and leaves §5.4's `A_i -> B_i` untouched. The one-time `-1`
/// reference correction fires only when the twist is non-zero, so the mapping
/// is discontinuous across zero (`t == -1` also reproduces the identity).
///
/// The band walk reads `loop_b.verts[i]` as the partner of `loop_a.verts[i]`,
/// so we need `verts_new[i] == verts_old[(i - t - 1) mod n]`. A left rotation
/// by `s` gives `verts_new[i] == verts_old[(i + s) mod n]`, hence
/// `s = (-t - 1) mod n`, taken with floored modulo for negative `t`.
fn bridge_apply_twist(loop_b: &mut EdgeLoop, twist: i32) {
    let count = loop_b.len();
    if count == 0 || twist == 0 {
        return;
    }
    let shift = (-twist - 1).rem_euclid(count as i32) as usize;
    if shift != 0 {
        loop_b.verts.rotate_left(shift);
    }
}

/// §5.5 — a copy of B expanded to `target` verts by repeating verts, so the
/// extra steps of the band collapse into triangles. Each repeat sits next to its
/// original. `target` is longer than B.
///
/// Stage 1 repeats every entry while twice the length still falls short of
/// `target`. With `s` entries then and `d` missing, stage 2 repeats the entries
/// at `ceil((2k + 1) · s / 2d) - 1` for `k` in `0..d`; `d <= s`, so these are
/// distinct and ascending.
fn bridge_pad_loop(loop_b: &EdgeLoop, target: usize) -> EdgeLoop {
    let count = loop_b.len();
    debug_assert!(0 < count && count < target);
    let mut copies = 1;
    while 2 * count * copies < target {
        copies *= 2;
    }
    let doubled = count * copies;
    let missing = target - doubled;
    let repeat_position = |k: usize| ((2 * k + 1) * doubled).div_ceil(2 * missing) - 1;

    let mut padded: Vec<VertexKey> = Vec::with_capacity(target);
    let mut repeated = 0;
    for position in 0..doubled {
        let vert = loop_b.verts[position / copies];
        padded.push(vert);
        if repeated < missing && repeat_position(repeated) == position {
            padded.push(vert);
            repeated += 1;
        }
    }
    debug_assert_eq!(padded.len(), target);
    EdgeLoop {
        verts: padded,
        closed: loop_b.closed,
        centre: loop_b.centre,
    }
}

fn has_duplicate_vert(verts: &[VertexKey]) -> bool {
    for i in 0..verts.len() {
        for j in (i + 1)..verts.len() {
            if verts[i] == verts[j] {
                return true;
            }
        }
    }
    false
}

/// Newell's method polygon normal (un-normalised) of a closed ring.
fn bridge_newell_normal(positions: &[Vec3]) -> Vec3 {
    let count = positions.len();
    let mut normal = Vec3::ZERO;
    for i in 0..count {
        let cur = positions[i];
        let next = positions[(i + 1) % count];
        normal.x += (cur.y - next.y) * (cur.z + next.z);
        normal.y += (cur.z - next.z) * (cur.x + next.x);
        normal.z += (cur.x - next.x) * (cur.y + next.y);
    }
    normal
}

/// §5.2 open path — un-normalised sum, over every segment of the list taken
/// cyclically, of `d × (axis × d)`: the axis with the segment's component
/// removed, scaled by `|d|²`.
fn bridge_axis_built_normal(positions: &[Vec3], axis: Vec3) -> Vec3 {
    let count = positions.len();
    let mut normal = Vec3::ZERO;
    for i in 0..count {
        let prev = positions[(i + count - 1) % count];
        let segment = positions[i] - prev;
        normal += segment.cross(axis.cross(segment));
    }
    normal
}

#[cfg(test)]
mod tests {
    use glam::Vec3;

    use crate::loopmesh::test_support::{
        corner_id, distinct_corner_mesh, source_material, DistinctCornerMesh,
    };
    use crate::loopmesh::*;

    /// Build an open chain of `verts.len()` verts at the given positions and
    /// return its verts and the chain edges (selected for bridging).
    fn open_chain(mesh: &mut LoopMesh, positions: &[Vec3]) -> (Vec<VertexKey>, Vec<EdgeKey>) {
        let verts: Vec<VertexKey> = positions.iter().map(|&p| mesh.create_vertex(p)).collect();
        let edges: Vec<EdgeKey> = (0..verts.len() - 1)
            .map(|i| mesh.create_edge([verts[i], verts[i + 1]], EdgeCreateFlags::NONE))
            .collect();
        (verts, edges)
    }

    /// Build a closed ring and return its verts and ring edges.
    fn closed_ring(mesh: &mut LoopMesh, positions: &[Vec3]) -> (Vec<VertexKey>, Vec<EdgeKey>) {
        let verts: Vec<VertexKey> = positions.iter().map(|&p| mesh.create_vertex(p)).collect();
        let n = verts.len();
        let edges: Vec<EdgeKey> = (0..n)
            .map(|i| mesh.create_edge([verts[i], verts[(i + 1) % n]], EdgeCreateFlags::NONE))
            .collect();
        (verts, edges)
    }

    /// §2 / §6 / §9 — two open equal-length loops (k = 3 edges) bridge to a
    /// clean quad strip: `+0 V, +4 E, +3 F`.
    #[test]
    fn open_equal_loops_quad_strip() {
        let mut mesh = LoopMesh::new();
        let (_a, ea) = open_chain(
            &mut mesh,
            &[
                Vec3::new(0.0, 1.0, 0.0),
                Vec3::new(1.0, 1.0, 0.0),
                Vec3::new(2.0, 1.0, 0.0),
                Vec3::new(3.0, 1.0, 0.0),
            ],
        );
        let (_b, eb) = open_chain(
            &mut mesh,
            &[
                Vec3::new(0.0, 0.0, 0.0),
                Vec3::new(1.0, 0.0, 0.0),
                Vec3::new(2.0, 0.0, 0.0),
                Vec3::new(3.0, 0.0, 0.0),
            ],
        );
        let (v0, e0, f0) = (mesh.vertex_count(), mesh.edge_count(), mesh.face_count());

        let mut selected = ea.clone();
        selected.extend(eb.iter().copied());
        let result = mesh.bridge_loops(&selected, BridgeLoopsParams::default());

        assert!(result.ok);
        assert_eq!(mesh.vertex_count() - v0, 0);
        assert_eq!(mesh.edge_count() - e0, 4);
        assert_eq!(mesh.face_count() - f0, 3);
        assert_eq!(result.faces_out.len(), 3);
        // §6.3 — only the four rung edges, not the loop edges.
        assert_eq!(result.edges_out.len(), 4);
    }

    /// The face's corner verts in face order, rotated to start at `first` so
    /// two windings compare directly.
    fn face_cycle_from(mesh: &LoopMesh, face: FaceKey, first: VertexKey) -> Vec<VertexKey> {
        let mut cycle: Vec<VertexKey> = mesh
            .iter_face_loops(face)
            .map(|corner| mesh.loop_vertex(corner))
            .collect();
        if let Some(start) = cycle.iter().position(|&v| v == first) {
            cycle.rotate_left(start);
        }
        cycle
    }

    /// Two open four-vertex chains, `y = 0` and `y = 1`, with each chain's edges
    /// created in the given direction. Returns the verts (`y = 0` chain first)
    /// and every chain edge, `y = 1` chain's edges listed first.
    fn free_open_pair(
        mesh: &mut LoopMesh,
        edges_ascending: bool,
    ) -> (Vec<VertexKey>, Vec<EdgeKey>) {
        let verts: Vec<VertexKey> = (0..8)
            .map(|i| mesh.create_vertex(Vec3::new((i % 4) as f32, (i / 4) as f32, 0.0)))
            .collect();
        let mut edges = Vec::new();
        for chain in [0, 4] {
            for step in 0..3 {
                let (from, to) = (verts[chain + step], verts[chain + step + 1]);
                let pair = if edges_ascending {
                    [from, to]
                } else {
                    [to, from]
                };
                edges.push(mesh.create_edge(pair, EdgeCreateFlags::NONE));
            }
        }
        edges.rotate_left(3);
        (verts, edges)
    }

    /// §3.2 / §5.7 — on a mesh with no faces the band takes loop A's discovery
    /// direction. Edges created `(0,1), (1,2), (2,3)` discover the list
    /// `[3, 2, 1, 0]`, so the band faces `+z` with first quad `(7, 6, 2, 3)`.
    /// The selection lists the `y = 1` chain first: the slot order plays no part.
    #[test]
    fn free_open_band_winds_from_seed_order() {
        let mut mesh = LoopMesh::new();
        let (verts, edges) = free_open_pair(&mut mesh, true);

        let result = mesh.bridge_loops(&edges, BridgeLoopsParams::default());

        assert_eq!(result.faces_out.len(), 3);
        for &face in &result.faces_out {
            assert!(mesh.face_normal(face).dot(Vec3::Z) > 0.99);
        }
        let first_quad = mesh
            .face_exists(&[verts[7], verts[6], verts[2], verts[3]])
            .expect("first band quad");
        assert_eq!(
            face_cycle_from(&mesh, first_quad, verts[7]),
            vec![verts[7], verts[6], verts[2], verts[3]]
        );
    }

    /// §3.2 / §5.7 contrast — the same chains with every edge created the other
    /// way round discover `[0, 1, 2, 3]` and `[4, 5, 6, 7]`, and the band flips
    /// to face `-z`, first quad `(4, 5, 1, 0)`.
    #[test]
    fn free_open_band_reverses_with_seed_direction() {
        let mut mesh = LoopMesh::new();
        let (verts, edges) = free_open_pair(&mut mesh, false);

        let result = mesh.bridge_loops(&edges, BridgeLoopsParams::default());

        assert_eq!(result.faces_out.len(), 3);
        for &face in &result.faces_out {
            assert!(mesh.face_normal(face).dot(Vec3::Z) < -0.99);
        }
        let first_quad = mesh
            .face_exists(&[verts[4], verts[5], verts[1], verts[0]])
            .expect("first band quad");
        assert_eq!(
            face_cycle_from(&mesh, first_quad, verts[4]),
            vec![verts[4], verts[5], verts[1], verts[0]]
        );
    }

    /// §5.2 no-depth / §5.7 — concentric coplanar squares with exactly equal
    /// centres: B flips to agree with A's clockwise discovery order, the outward
    /// test sees a zero axis, and every band face faces `+z`, first quad
    /// `(4, 5, 3, 0)`.
    #[test]
    fn free_concentric_rings_wind_from_seed_order() {
        let mut mesh = LoopMesh::new();
        let (outer, outer_edges) = closed_ring(
            &mut mesh,
            &[
                Vec3::new(-2.0, -2.0, 0.0),
                Vec3::new(2.0, -2.0, 0.0),
                Vec3::new(2.0, 2.0, 0.0),
                Vec3::new(-2.0, 2.0, 0.0),
            ],
        );
        let (inner, inner_edges) = closed_ring(
            &mut mesh,
            &[
                Vec3::new(-1.0, -1.0, 0.0),
                Vec3::new(-1.0, 1.0, 0.0),
                Vec3::new(1.0, 1.0, 0.0),
                Vec3::new(1.0, -1.0, 0.0),
            ],
        );
        let mut selected = outer_edges;
        selected.extend(inner_edges);

        let result = mesh.bridge_loops(&selected, BridgeLoopsParams::default());

        assert_eq!(result.faces_out.len(), 4);
        for &face in &result.faces_out {
            assert!(mesh.face_normal(face).dot(Vec3::Z) > 0.99);
        }
        let first_quad = mesh
            .face_exists(&[inner[0], inner[1], outer[3], outer[0]])
            .expect("first band quad");
        assert_eq!(
            face_cycle_from(&mesh, first_quad, inner[0]),
            vec![inner[0], inner[1], outer[3], outer[0]]
        );
    }

    /// §5.4 + §6 wrap — two closed equal-length rings (k = 4) bridge to a tube:
    /// `+0 V, +4 E, +4 F`. The rings are z-offset so the between-loops axis is
    /// well-defined and the lowest-distance rotation lines the rungs straight.
    #[test]
    fn closed_equal_loops_tube() {
        let mut mesh = LoopMesh::new();
        let (_a, ea) = closed_ring(
            &mut mesh,
            &[
                Vec3::new(0.0, 0.0, 1.0),
                Vec3::new(1.0, 0.0, 1.0),
                Vec3::new(1.0, 1.0, 1.0),
                Vec3::new(0.0, 1.0, 1.0),
            ],
        );
        let (_b, eb) = closed_ring(
            &mut mesh,
            &[
                Vec3::new(0.0, 0.0, 0.0),
                Vec3::new(1.0, 0.0, 0.0),
                Vec3::new(1.0, 1.0, 0.0),
                Vec3::new(0.0, 1.0, 0.0),
            ],
        );
        let (v0, e0, f0) = (mesh.vertex_count(), mesh.edge_count(), mesh.face_count());

        let mut selected = ea.clone();
        selected.extend(eb.iter().copied());
        let result = mesh.bridge_loops(&selected, BridgeLoopsParams::default());

        assert!(result.ok);
        assert_eq!(mesh.vertex_count() - v0, 0);
        assert_eq!(mesh.edge_count() - e0, 4);
        assert_eq!(mesh.face_count() - f0, 4);
        assert_eq!(result.faces_out.len(), 4);
        assert_eq!(result.edges_out.len(), 4);
    }

    /// Build `n` stacked open chains (each 3 verts / 2 edges) at ascending z,
    /// so each band is 2 quads + 3 rungs.
    fn stacked_open(mesh: &mut LoopMesh, n: usize) -> Vec<EdgeKey> {
        let mut selected = Vec::new();
        for layer in 0..n {
            let z = layer as f32;
            let (_v, e) = open_chain(
                mesh,
                &[
                    Vec3::new(0.0, 0.0, z),
                    Vec3::new(1.0, 0.0, z),
                    Vec3::new(2.0, 0.0, z),
                ],
            );
            selected.extend(e);
        }
        selected
    }

    /// §4.2 — `use_cyclic` on a 3-loop stack adds the closing band: 3 bands
    /// (`+9 E, +6 F`) vs 2 bands when off (`+6 E, +4 F`).
    #[test]
    fn use_cyclic_closes_chain() {
        // Cyclic off — open chain of two bands.
        let mut mesh = LoopMesh::new();
        let selected = stacked_open(&mut mesh, 3);
        let (e0, f0) = (mesh.edge_count(), mesh.face_count());
        let result = mesh.bridge_loops(&selected, BridgeLoopsParams::default());
        assert!(result.ok);
        assert_eq!(mesh.edge_count() - e0, 6);
        assert_eq!(mesh.face_count() - f0, 4);

        // Cyclic on — three bands.
        let mut mesh = LoopMesh::new();
        let selected = stacked_open(&mut mesh, 3);
        let (e0, f0) = (mesh.edge_count(), mesh.face_count());
        let params = BridgeLoopsParams {
            use_cyclic: true,
            ..Default::default()
        };
        let result = mesh.bridge_loops(&selected, params);
        assert!(result.ok);
        assert_eq!(mesh.edge_count() - e0, 9);
        assert_eq!(mesh.face_count() - f0, 6);
    }

    /// §4.1 — `use_pairs` on a 4-loop stack bridges 2 disjoint pairs
    /// (`+6 E, +4 F`) vs chain mode's 3 bands (`+9 E, +6 F`).
    #[test]
    fn use_pairs_bridges_disjoint_pairs() {
        let mut mesh = LoopMesh::new();
        let selected = stacked_open(&mut mesh, 4);
        let (e0, f0) = (mesh.edge_count(), mesh.face_count());
        let params = BridgeLoopsParams {
            use_pairs: true,
            ..Default::default()
        };
        let result = mesh.bridge_loops(&selected, params);
        assert!(result.ok);
        assert_eq!(mesh.edge_count() - e0, 6);
        assert_eq!(mesh.face_count() - f0, 4);

        // Chain mode on the same stack — three bands.
        let mut mesh = LoopMesh::new();
        let selected = stacked_open(&mut mesh, 4);
        let (e0, f0) = (mesh.edge_count(), mesh.face_count());
        let result = mesh.bridge_loops(&selected, BridgeLoopsParams::default());
        assert!(result.ok);
        assert_eq!(mesh.edge_count() - e0, 9);
        assert_eq!(mesh.face_count() - f0, 6);
    }

    /// §8 — `use_merge` welds two equal-length open loops into one; element
    /// counts drop (8 V → 4 V, 6 E → 3 E) and no band faces are created.
    #[test]
    fn use_merge_welds_loops() {
        let mut mesh = LoopMesh::new();
        let (_a, ea) = open_chain(
            &mut mesh,
            &[
                Vec3::new(0.0, 1.0, 0.0),
                Vec3::new(1.0, 1.0, 0.0),
                Vec3::new(2.0, 1.0, 0.0),
                Vec3::new(3.0, 1.0, 0.0),
            ],
        );
        let (_b, eb) = open_chain(
            &mut mesh,
            &[
                Vec3::new(0.0, 0.0, 0.0),
                Vec3::new(1.0, 0.0, 0.0),
                Vec3::new(2.0, 0.0, 0.0),
                Vec3::new(3.0, 0.0, 0.0),
            ],
        );
        assert_eq!(mesh.vertex_count(), 8);
        assert_eq!(mesh.edge_count(), 6);

        let mut selected = ea.clone();
        selected.extend(eb.iter().copied());
        let params = BridgeLoopsParams {
            use_merge: true,
            merge_factor: 0.5,
            ..Default::default()
        };
        let result = mesh.bridge_loops(&selected, params);

        assert!(result.ok);
        assert_eq!(mesh.vertex_count(), 4);
        assert_eq!(mesh.edge_count(), 3);
        assert_eq!(mesh.face_count(), 0);
        assert!(result.faces_out.is_empty());
        assert!(result.edges_out.is_empty());
    }

    /// §8 — `merge_factor` is load-bearing: factor 0 lands survivors on loop A,
    /// factor 1 keeps loop B; the surviving positions differ.
    #[test]
    fn merge_factor_changes_survivor_positions() {
        let survivor_y = |factor: f32| -> f32 {
            let mut mesh = LoopMesh::new();
            let (_a, ea) = open_chain(
                &mut mesh,
                &[
                    Vec3::new(0.0, 4.0, 0.0),
                    Vec3::new(1.0, 4.0, 0.0),
                    Vec3::new(2.0, 4.0, 0.0),
                ],
            );
            let (_b, eb) = open_chain(
                &mut mesh,
                &[
                    Vec3::new(0.0, 0.0, 0.0),
                    Vec3::new(1.0, 0.0, 0.0),
                    Vec3::new(2.0, 0.0, 0.0),
                ],
            );
            let mut selected = ea.clone();
            selected.extend(eb.iter().copied());
            let params = BridgeLoopsParams {
                use_merge: true,
                merge_factor: factor,
                ..Default::default()
            };
            mesh.bridge_loops(&selected, params);
            // The survivors are the welded loop; average their y so the pin is
            // independent of which survivor the iterator yields first.
            let mut iter = mesh.mesh_verts();
            let mut sum = 0.0_f32;
            let mut n = 0.0_f32;
            while let Some(v) = iter.next(&mesh) {
                sum += mesh.vertex_position(v).y;
                n += 1.0;
            }
            sum / n
        };

        // The load-bearing pin: the survivor positions differ between the two
        // factors (§8 — merge_factor blends A↔B). factor 0 lands on one loop's
        // plane, factor 1 on the other.
        let at_zero = survivor_y(0.0);
        let at_one = survivor_y(1.0);
        assert!((at_zero - at_one).abs() > 1.0);
    }

    /// §5.5 / §6.1 / §7 — a 4-vert loop bridged to a 3-vert loop pads with a
    /// triangle step, then triangulates the band: `+0 V, +6 E, +5 F`.
    #[test]
    fn mismatched_loops_refined() {
        let mut mesh = LoopMesh::new();
        let (_a, ea) = open_chain(
            &mut mesh,
            &[
                Vec3::new(0.0, 1.0, 0.0),
                Vec3::new(1.0, 1.0, 0.0),
                Vec3::new(2.0, 1.0, 0.0),
                Vec3::new(3.0, 1.0, 0.0),
            ],
        );
        let (_b, eb) = open_chain(
            &mut mesh,
            &[
                Vec3::new(0.5, 0.0, 0.0),
                Vec3::new(1.5, 0.0, 0.0),
                Vec3::new(2.5, 0.0, 0.0),
            ],
        );
        let (v0, e0, f0) = (mesh.vertex_count(), mesh.edge_count(), mesh.face_count());

        let mut selected = ea.clone();
        selected.extend(eb.iter().copied());
        let result = mesh.bridge_loops(&selected, BridgeLoopsParams::default());

        assert!(result.ok);
        assert_eq!(mesh.vertex_count() - v0, 0);
        assert_eq!(mesh.edge_count() - e0, 6);
        assert_eq!(mesh.face_count() - f0, 5);
        // Every refined band face is a triangle.
        for &f in &result.faces_out {
            assert_eq!(mesh.face_len(f), 3);
        }
    }

    /// §3.1 — a single loop cancels: `ok = false`, mesh unchanged.
    #[test]
    fn single_loop_cancels() {
        let mut mesh = LoopMesh::new();
        let (_a, ea) = open_chain(
            &mut mesh,
            &[
                Vec3::new(0.0, 0.0, 0.0),
                Vec3::new(1.0, 0.0, 0.0),
                Vec3::new(2.0, 0.0, 0.0),
            ],
        );
        let (v0, e0, f0) = (mesh.vertex_count(), mesh.edge_count(), mesh.face_count());
        let result = mesh.bridge_loops(&ea, BridgeLoopsParams::default());
        assert!(!result.ok);
        assert_eq!(
            (mesh.vertex_count(), mesh.edge_count(), mesh.face_count()),
            (v0, e0, f0)
        );
    }

    /// §3.1 — an odd loop count under `use_pairs` cancels, mesh unchanged.
    #[test]
    fn pairs_odd_count_cancels() {
        let mut mesh = LoopMesh::new();
        let selected = stacked_open(&mut mesh, 3);
        let (v0, e0, f0) = (mesh.vertex_count(), mesh.edge_count(), mesh.face_count());
        let params = BridgeLoopsParams {
            use_pairs: true,
            ..Default::default()
        };
        let result = mesh.bridge_loops(&selected, params);
        assert!(!result.ok);
        assert_eq!(
            (mesh.vertex_count(), mesh.edge_count(), mesh.face_count()),
            (v0, e0, f0)
        );
    }

    /// §8 — the weld's customdata step is the vertex-pair blend: factor 0
    /// gives each survivor B its partner A's vertex data verbatim, factor 1
    /// leaves B's own, and anything strictly between blends.
    #[test]
    fn merge_copies_vertex_data_at_the_ends_of_the_factor_range() {
        const A_ROW: [(u32, f32); 2] = [(0, 0.0), (1, 0.5)];
        const B_ROW: [(u32, f32); 2] = [(2, 0.0), (3, 0.75)];
        let survivor_row = |factor: f32| -> Vec<(u32, f32)> {
            let mut mesh = LoopMesh::new();
            let (a, _) = open_chain(
                &mut mesh,
                &[Vec3::new(0.0, 1.0, 0.0), Vec3::new(1.0, 1.0, 0.0)],
            );
            let (b, _) = open_chain(
                &mut mesh,
                &[Vec3::new(0.0, 0.0, 0.0), Vec3::new(1.0, 0.0, 0.0)],
            );
            let deform = mesh
                .register_vertex_sparse_family(SparseFamilyDesc::deform())
                .unwrap();
            for (vertex, row) in [(a[0], A_ROW), (b[0], B_ROW)] {
                for (index, value) in row {
                    assert!(mesh.vertex_attribs_mut().set_sparse(
                        SparseMember::new(deform, index),
                        vertex.as_usize(),
                        value
                    ));
                }
            }
            let as_loop = |verts: &[VertexKey]| super::EdgeLoop {
                verts: verts.to_vec(),
                closed: false,
                centre: Vec3::ZERO,
            };
            mesh.bridge_merge_pair(&as_loop(&a), &as_loop(&b), factor);
            assert!(mesh.vertices.try_get(b[0]).is_some(), "B survives the weld");
            mesh.vertex_attribs()
                .sparse_row(deform, b[0].as_usize())
                .to_vec()
        };

        assert_eq!(survivor_row(0.0), A_ROW);
        assert_eq!(survivor_row(1.0), B_ROW);
        assert_eq!(survivor_row(0.5), [(1, 0.25), (3, 0.375)]);
    }

    /// §3.1 — unequal loop lengths under `use_merge` cancel, mesh unchanged.
    #[test]
    fn merge_unequal_lengths_cancels() {
        let mut mesh = LoopMesh::new();
        let (_a, ea) = open_chain(
            &mut mesh,
            &[
                Vec3::new(0.0, 1.0, 0.0),
                Vec3::new(1.0, 1.0, 0.0),
                Vec3::new(2.0, 1.0, 0.0),
                Vec3::new(3.0, 1.0, 0.0),
            ],
        );
        let (_b, eb) = open_chain(
            &mut mesh,
            &[
                Vec3::new(0.0, 0.0, 0.0),
                Vec3::new(1.0, 0.0, 0.0),
                Vec3::new(2.0, 0.0, 0.0),
            ],
        );
        let (v0, e0, f0) = (mesh.vertex_count(), mesh.edge_count(), mesh.face_count());
        let mut selected = ea.clone();
        selected.extend(eb.iter().copied());
        let params = BridgeLoopsParams {
            use_merge: true,
            ..Default::default()
        };
        let result = mesh.bridge_loops(&selected, params);
        assert!(!result.ok);
        assert_eq!(
            (mesh.vertex_count(), mesh.edge_count(), mesh.face_count()),
            (v0, e0, f0)
        );
    }

    /// §5.6 — `twist_offset` on a closed pair re-shifts the rung connectivity
    /// without changing element counts (the tube's face/edge totals are the
    /// same; only the rung incidence rotates).
    #[test]
    fn twist_offset_preserves_counts() {
        let build = |twist: i32| -> (usize, usize, usize) {
            let mut mesh = LoopMesh::new();
            let (a_verts, _b_verts, ea, eb) = twist_rings(&mut mesh);
            let mut selected = ea;
            selected.extend(eb);
            let _ = a_verts;
            let params = BridgeLoopsParams {
                twist_offset: twist,
                ..Default::default()
            };
            let result = mesh.bridge_loops(&selected, params);
            assert!(result.ok);
            (mesh.vertex_count(), mesh.edge_count(), mesh.face_count())
        };
        assert_eq!(build(0), build(1));
    }

    /// §5.6 — the specific rung incidence at `n = 4`. For the z-stacked, index-
    /// aligned rings the §5.4 baseline pairs `A_i -> B_i`, so the worked table
    /// applies directly: `t = 0` and `t = -1` reproduce that identity, `t = 1`
    /// maps `A_i -> B_{(i+2)%4}`, and `t = 2` maps `A_i -> B_{(i+1)%4}`. We
    /// assert the cross-rung connectivity, not just the element counts.
    #[test]
    fn twist_offset_pins_rung_incidence() {
        // For each `A_i`, which `B_j` shares a rung edge with it.
        let partner_map = |twist: i32| -> [usize; 4] {
            let mut mesh = LoopMesh::new();
            let (a_verts, b_verts, ea, eb) = twist_rings(&mut mesh);
            let mut selected = ea;
            selected.extend(eb);
            let params = BridgeLoopsParams {
                twist_offset: twist,
                ..Default::default()
            };
            assert!(mesh.bridge_loops(&selected, params).ok);

            let mut map = [usize::MAX; 4];
            for (i, &av) in a_verts.iter().enumerate() {
                for (j, &bv) in b_verts.iter().enumerate() {
                    if mesh.query_edge_exists(av, bv).is_some() {
                        assert_eq!(map[i], usize::MAX, "A_{i} has more than one rung");
                        map[i] = j;
                    }
                }
            }
            assert!(map.iter().all(|&j| j != usize::MAX), "every A vert is rung");
            map
        };

        // Baseline §5.4 is the identity for this fixture.
        assert_eq!(partner_map(0), [0, 1, 2, 3]);
        // `t = -1` reproduces the identity (the `-1` reference correction).
        assert_eq!(partner_map(-1), [0, 1, 2, 3]);
        // `t = 1` shifts the rung index by +2: A_i -> B_{(i+2)%4}.
        assert_eq!(partner_map(1), [2, 3, 0, 1]);
        // `t = 2` shifts by +1: A_i -> B_{(i+1)%4}.
        assert_eq!(partner_map(2), [1, 2, 3, 0]);
    }

    /// §6.2 — every band-face corner copies its per-loop customdata verbatim
    /// from the bordering existing face's corner at the *same* vertex. The
    /// regression this pins: a rim edge `{from, to}` borders one face whose two
    /// corner loops sit at `from` and `to`; both band corners on that edge must
    /// source from that face — not just the one whose loop vertex matches the
    /// radial loop's own vertex.
    #[test]
    fn band_corners_source_per_corner_customdata() {
        let mut mesh = LoopMesh::new();

        // Loop A (the bridged top chain) and a wider chain above it that we
        // close into bordering quads on each A edge.
        let (a, ea) = open_chain(
            &mut mesh,
            &[
                Vec3::new(0.0, 1.0, 0.0),
                Vec3::new(1.0, 1.0, 0.0),
                Vec3::new(2.0, 1.0, 0.0),
                Vec3::new(3.0, 1.0, 0.0),
            ],
        );
        let above: Vec<VertexKey> = (0..a.len())
            .map(|i| mesh.create_vertex(Vec3::new(i as f32, 2.0, 0.0)))
            .collect();

        let uv = mesh
            .register_loop_attribute(ElementAttributeDesc::numeric(
                AttributeKey::custom("uv"),
                AttrType::Vec2,
            ))
            .unwrap();

        // One bordering quad per A edge: `[a_i, a_{i+1}, above_{i+1}, above_i]`.
        // Each corner gets a UV unique to its vertex so the source is provable.
        let vert_uv = |mesh: &LoopMesh, v: VertexKey| -> [f32; 2] {
            let p = mesh.vertex_position(v);
            [p.x, p.y]
        };
        for i in 0..a.len() - 1 {
            let corners = [a[i], a[i + 1], above[i + 1], above[i]];
            let edges: Vec<EdgeKey> = (0..4)
                .map(|k| {
                    mesh.create_edge(
                        [corners[k], corners[(k + 1) % 4]],
                        EdgeCreateFlags::NO_DUPLICATE,
                    )
                })
                .collect();
            let face = mesh.face_create(&corners, &edges, FaceCreateFlags::NONE);
            for l in mesh.iter_face_loops(face).collect::<Vec<_>>() {
                let v = mesh.loop_vertex(l);
                let value = vert_uv(&mesh, v);
                mesh.loop_attribs_mut().set_vec2(uv, l.as_usize(), value);
            }
        }

        let (_b, eb) = open_chain(
            &mut mesh,
            &[
                Vec3::new(0.0, 0.0, 0.0),
                Vec3::new(1.0, 0.0, 0.0),
                Vec3::new(2.0, 0.0, 0.0),
                Vec3::new(3.0, 0.0, 0.0),
            ],
        );

        let mut selected = ea.clone();
        selected.extend(eb.iter().copied());
        let result = mesh.bridge_loops(&selected, BridgeLoopsParams::default());
        assert!(result.ok);

        // Each band face borders one A edge; its two corners at the A vertices
        // must carry that A vertex's UV, sourced from the bordering quad.
        let a_set: std::collections::HashSet<VertexKey> = a.iter().copied().collect();
        let mut a_corners_checked = 0;
        for &face in &result.faces_out {
            for l in mesh.iter_face_loops(face).collect::<Vec<_>>() {
                let v = mesh.loop_vertex(l);
                if !a_set.contains(&v) {
                    continue;
                }
                let got = mesh.loop_attribs().get_vec2(uv, l.as_usize()).unwrap();
                assert_eq!(
                    got,
                    vert_uv(&mesh, v),
                    "band corner at A vertex must source the bordering face's UV"
                );
                // The default layer value is [0,0]; every A corner here has a
                // non-zero y, so a defaulted corner would fail the equality
                // above. This guard makes the "not left at default" intent
                // explicit for the y=1 corners.
                assert_ne!(got, [0.0, 0.0]);
                a_corners_checked += 1;
            }
        }
        // Three band quads, two A corners each.
        assert_eq!(a_corners_checked, 6);
    }

    /// §3.3 — the segments 3 and 4 and the closing 5 of a right angle weight its
    /// corners 8, 7 and 9, and a loop without length is centred on the origin.
    #[test]
    fn centre_weights_verts_by_neighbouring_segments() {
        let mut mesh = LoopMesh::new();
        let mut centre_of = |positions: &[Vec3]| {
            let verts: Vec<VertexKey> = positions.iter().map(|&p| mesh.create_vertex(p)).collect();
            mesh.bridge_centre(&verts)
        };
        let right_angle = centre_of(&[
            Vec3::new(0.0, 0.0, 0.0),
            Vec3::new(3.0, 0.0, 0.0),
            Vec3::new(3.0, 4.0, 0.0),
        ]);
        let point = centre_of(&[Vec3::ONE, Vec3::ONE]);
        assert_eq!((right_angle, point), (Vec3::new(2.0, 1.5, 0.0), Vec3::ZERO));
    }

    /// The §5.2 normal of a loop through `positions`: built from `axis` on the open
    /// path, or the Newell normal when there is none.
    fn loop_normal(positions: &[Vec3], axis: Option<Vec3>) -> Vec3 {
        let mut mesh = LoopMesh::new();
        let edge_loop = super::EdgeLoop {
            verts: positions.iter().map(|&p| mesh.create_vertex(p)).collect(),
            closed: axis.is_none(),
            centre: Vec3::ZERO,
        };
        mesh.bridge_loop_normal(&edge_loop, axis.is_some(), axis.unwrap_or(Vec3::ZERO))
    }

    /// §5.2 — a size, and the normal of a loop whose sum is `(2 * size², 0, 0)`.
    /// Only a sum too short to normalise, or nearly so, gets `z = 1`: one whose
    /// squared length overflows also normalises to zero, and stays zero.
    const NORMAL_BY_SIZE: [(f32, Vec3); 6] = [
        (0.0, Vec3::Z),
        (1.0e-9, Vec3::Z),
        (1.0e-6, Vec3::new(1.0, 0.0, 1.0)),
        (1.0, Vec3::X),
        (1.0e9, Vec3::X),
        (4.0e9, Vec3::ZERO),
    ];

    #[test]
    fn closed_loop_normal_by_length_of_its_sum() {
        let square = |size: f32, height: f32| {
            [
                Vec3::new(0.0, 0.0, height),
                Vec3::new(0.0, size, height),
                Vec3::new(0.0, size, height + size),
                Vec3::new(0.0, 0.0, height + size),
            ]
        };
        let normals = NORMAL_BY_SIZE.map(|(size, _)| (size, loop_normal(&square(size, 0.0), None)));
        assert_eq!(normals, NORMAL_BY_SIZE);

        // Its terms overflow with both signs, so the sum is NaN.
        assert_eq!(loop_normal(&square(1.0e20, 1.0e20), None), Vec3::Z);
    }

    #[test]
    fn open_loop_normal_by_length_of_its_sum() {
        let chain = |size: f32| [Vec3::ZERO, Vec3::new(0.0, size, 0.0)];
        let normals =
            NORMAL_BY_SIZE.map(|(size, _)| (size, loop_normal(&chain(size), Some(Vec3::X))));
        assert_eq!(normals, NORMAL_BY_SIZE);

        // Its two slopes overflow with opposite signs, so the sum is NaN.
        let peak = [
            Vec3::ZERO,
            Vec3::new(1.0e20, 1.0e20, 0.0),
            Vec3::new(2.0e20, 0.0, 0.0),
        ];
        assert_eq!(loop_normal(&peak, Some(Vec3::X)), Vec3::Z);

        // Centres too far apart, or coincident, leave no axis to build from.
        assert_eq!(loop_normal(&chain(4.0e9), Some(Vec3::ZERO)), Vec3::Z);
    }

    /// Order one loop per `(positions, centre)` and return the discovery indices
    /// in list order. Only the normals read the positions.
    fn loop_order(loops: &[(&[Vec3], Vec3)], use_pairs: bool) -> Vec<usize> {
        let mut mesh = LoopMesh::new();
        let mut listed: Vec<super::EdgeLoop> = loops
            .iter()
            .map(|&(positions, centre)| super::EdgeLoop {
                verts: positions.iter().map(|&p| mesh.create_vertex(p)).collect(),
                closed: true,
                centre,
            })
            .collect();
        let heads: Vec<VertexKey> = listed.iter().map(|edge_loop| edge_loop.verts[0]).collect();
        mesh.bridge_order_loops(&mut listed, use_pairs);
        listed
            .iter()
            .map(|edge_loop| vertex_index(&heads, edge_loop.verts[0]))
            .collect()
    }

    /// §4.3 — the pair score is not clamped. The sliver takes §5.2's fallback
    /// normal `(1, 0, 1)`, so seen from the first loop it scores below zero and
    /// beats the triangles listed before and after it, which score exactly zero.
    #[test]
    fn negative_pair_score_beats_zero() {
        let triangle = [Vec3::ZERO, Vec3::X, Vec3::Y];
        let sliver = [Vec3::new(0.0, 2.0_f32.powi(-35), 2.0), Vec3::Z, Vec3::ZERO];
        let above = Vec3::new(0.0, 0.0, 4.0);
        let aside = Vec3::new(3.0, 0.0, 4.0);

        let score = super::bridge_pair_score(aside, Vec3::Z, Vec3::new(1.0, 0.0, 1.0));
        let order = loop_order(
            &[
                (&triangle, Vec3::ZERO),
                (&triangle, above),
                (&sliver, aside),
                (&triangle, above),
            ],
            true,
        );
        assert_eq!((score < 0.0, order[..2].to_vec()), (true, vec![0, 2]));
    }

    /// §4.3 — two loops equally far from the one appended last keep their
    /// discovery order.
    #[test]
    fn append_tie_goes_to_the_earlier_loop() {
        let centres = [Vec3::new(0.0, 0.0, 3.0), Vec3::X, Vec3::NEG_X];
        let loops = centres.map(|centre| (&[Vec3::ZERO][..], centre));
        assert_eq!(loop_order(&loops, false), [0, 1, 2]);
    }

    /// §4.3 — an alignment that pads B leaves the flip on B's own list and keeps
    /// the rotation on the padded copy. A runs counter-clockwise from 0° above a
    /// clockwise B, whose flipped list starts at 180°.
    #[test]
    fn padded_loop_keeps_its_flip_but_not_its_rotation() {
        let mut mesh = LoopMesh::new();
        let mut ring_at = |height: f32, degrees: &[f32]| {
            let positions: Vec<Vec3> = degrees
                .iter()
                .map(|angle| {
                    let (sin, cos) = angle.to_radians().sin_cos();
                    Vec3::new(cos, sin, height)
                })
                .collect();
            super::EdgeLoop {
                verts: closed_ring(&mut mesh, &positions).0,
                closed: true,
                centre: Vec3::new(0.0, 0.0, height),
            }
        };
        let mut loop_a = ring_at(1.0, &[0.0, 60.0, 120.0, 180.0, 240.0, 300.0]);
        let mut loop_b = ring_at(0.0, &[90.0, 0.0, 270.0, 180.0]);
        let a_list = loop_a.verts.clone();
        let mut b_flipped = loop_b.verts.clone();
        b_flipped.reverse();

        let padded = mesh
            .bridge_align_pair(&mut loop_a, &mut loop_b, BridgeLoopsParams::default(), true)
            .expect("B is shorter");

        assert_ne!(padded.verts[0], b_flipped[0], "the copy is rotated");
        assert_eq!((loop_a.verts, loop_b.verts), (a_list, b_flipped));
    }

    /// The z-stacked, index-aligned ring pair used by the twist tests. The two
    /// rings share x,y so §5.4 lines them up index-to-index (offset 0) and the
    /// direction/winding passes do not reverse B — giving the identity baseline.
    /// Returns A verts, B verts, A ring edges, B ring edges.
    #[allow(clippy::type_complexity)]
    fn twist_rings(
        mesh: &mut LoopMesh,
    ) -> (Vec<VertexKey>, Vec<VertexKey>, Vec<EdgeKey>, Vec<EdgeKey>) {
        let (a, ea) = closed_ring(
            mesh,
            &[
                Vec3::new(0.0, 0.0, 1.0),
                Vec3::new(1.0, 0.0, 1.0),
                Vec3::new(1.0, 1.0, 1.0),
                Vec3::new(0.0, 1.0, 1.0),
            ],
        );
        let (b, eb) = closed_ring(
            mesh,
            &[
                Vec3::new(0.0, 0.0, 0.0),
                Vec3::new(1.0, 0.0, 0.0),
                Vec3::new(1.0, 1.0, 0.0),
                Vec3::new(0.0, 1.0, 0.0),
            ],
        );
        (a, b, ea, eb)
    }

    /// A mesh of loose edges, created in the order given. Returns the verts and
    /// the edges.
    fn loose_edges(
        positions: &[[f32; 3]],
        pairs: &[(usize, usize)],
    ) -> (LoopMesh, Vec<VertexKey>, Vec<EdgeKey>) {
        let mut mesh = LoopMesh::new();
        let verts: Vec<VertexKey> = positions
            .iter()
            .map(|&position| mesh.create_vertex(Vec3::from(position)))
            .collect();
        let edges = pairs
            .iter()
            .map(|&(from, to)| mesh.create_edge([verts[from], verts[to]], EdgeCreateFlags::NONE))
            .collect();
        (mesh, verts, edges)
    }

    fn vertex_index(verts: &[VertexKey], vertex: VertexKey) -> usize {
        verts
            .iter()
            .position(|&candidate| candidate == vertex)
            .expect("the bridge adds no vertex")
    }

    /// Each face as its sorted fixture vertex indices, the list sorted too.
    fn face_index_sets(mesh: &LoopMesh, verts: &[VertexKey], faces: &[FaceKey]) -> Vec<Vec<usize>> {
        let mut sets: Vec<Vec<usize>> = faces
            .iter()
            .map(|&face| {
                let mut set: Vec<usize> = mesh
                    .face_vert_keys(face)
                    .into_iter()
                    .map(|vertex| vertex_index(verts, vertex))
                    .collect();
                set.sort_unstable();
                set
            })
            .collect();
        sets.sort_unstable();
        sets
    }

    /// Each edge as its sorted fixture vertex indices, the list sorted too.
    fn edge_index_pairs(
        mesh: &LoopMesh,
        verts: &[VertexKey],
        edges: &[EdgeKey],
    ) -> Vec<(usize, usize)> {
        let mut pairs: Vec<(usize, usize)> = edges
            .iter()
            .map(|&edge| {
                let [from, to] = mesh
                    .edge_vertices(edge)
                    .map(|vertex| vertex_index(verts, vertex));
                (from.min(to), from.max(to))
            })
            .collect();
        pairs.sort_unstable();
        pairs
    }

    fn assert_slots_in_storage_order(result: &BridgeLoopsResult) {
        let faces: Vec<usize> = result.faces_out.iter().map(|key| key.as_usize()).collect();
        let edges: Vec<usize> = result.edges_out.iter().map(|key| key.as_usize()).collect();
        assert!(faces.windows(2).all(|pair| pair[0] < pair[1]), "{faces:?}");
        assert!(edges.windows(2).all(|pair| pair[0] < pair[1]), "{edges:?}");
    }

    /// The loop edges of the 3-against-2 bands of §7.2.
    const THREE_TWO_LOOPS: [(usize, usize); 3] = [(0, 1), (1, 2), (3, 4)];

    /// §7.2's first worked example.
    const BENT_BAND: [[f32; 3]; 5] = [
        [0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [3.0, 0.0, 1.0],
        [2.0, 1.0, 0.0],
        [4.0, 1.0, 0.0],
    ];

    /// [`BENT_BAND`] with room for a face on every loop edge.
    const BENT_BAND_ATTACHED: [[f32; 3]; 10] = [
        BENT_BAND[0],
        BENT_BAND[1],
        BENT_BAND[2],
        BENT_BAND[3],
        BENT_BAND[4],
        [0.0, -1.0, 0.0],
        [1.0, -1.0, 0.0],
        [3.0, -1.0, 1.0],
        [2.0, 2.0, 0.0],
        [4.0, 2.0, 0.0],
    ];

    /// The three loop edges of a 3-against-2 band whose faces created them.
    fn three_two_edges(source: &DistinctCornerMesh) -> Vec<EdgeKey> {
        THREE_TWO_LOOPS
            .iter()
            .map(|&(from, to)| {
                source
                    .mesh
                    .query_edge_exists(source.verts[from], source.verts[to])
                    .expect("a face carries the loop edge")
            })
            .collect()
    }

    /// The live face on exactly these fixture vertices.
    fn face_on(source: &DistinctCornerMesh, ring: &[usize]) -> FaceKey {
        let keys: Vec<VertexKey> = ring.iter().map(|&vertex| source.verts[vertex]).collect();
        source
            .mesh
            .face_exists(&keys)
            .expect("the band has a face on these vertices")
    }

    /// §5.5 — the guide's placement table, plus a length the doubling stage
    /// stops just short of doubling again.
    #[test]
    fn padding_places_repeats_as_tabulated() {
        let padded = |count: usize, target: usize| -> Vec<u32> {
            let edge_loop = super::EdgeLoop {
                verts: (0..count as u32).map(VertexKey).collect(),
                closed: false,
                centre: Vec3::ZERO,
            };
            let padded = super::bridge_pad_loop(&edge_loop, target);
            padded.verts.iter().map(|vertex| vertex.0).collect()
        };
        assert_eq!(padded(2, 3), [0, 0, 1]);
        assert_eq!(padded(3, 4), [0, 1, 1, 2]);
        assert_eq!(padded(3, 5), [0, 0, 1, 2, 2]);
        assert_eq!(padded(3, 10), [0, 0, 0, 1, 1, 1, 1, 2, 2, 2]);
        assert_eq!(padded(3, 6), [0, 0, 1, 1, 2, 2]);
    }

    /// §5.5 / §7.2 — nothing rotates on a flat band, so the padding decides
    /// which A edges each B vertex takes. 3 against 17 pads to 6, 5 and 6
    /// copies, and the two quads both give their A edge to the middle vertex.
    #[test]
    fn flat_band_follows_the_padding() {
        const A_COUNT: usize = 17;
        let mut positions: Vec<[f32; 3]> = (0..A_COUNT).map(|i| [i as f32, 0.0, 0.0]).collect();
        positions.extend([[0.0, 1.0, 0.0], [8.0, 1.0, 0.0], [16.0, 1.0, 0.0]]);
        let mut pairs: Vec<(usize, usize)> = (0..A_COUNT - 1).map(|i| (i, i + 1)).collect();
        pairs.extend([(17, 18), (18, 19)]);
        let (mut mesh, verts, edges) = loose_edges(&positions, &pairs);

        let result = mesh.bridge_loops(&edges, BridgeLoopsParams::default());

        let mut expected = vec![vec![5, 17, 18], vec![11, 18, 19]];
        expected.extend((0..5).map(|a| vec![a, a + 1, 17]));
        expected.extend((5..11).map(|a| vec![a, a + 1, 18]));
        expected.extend((11..16).map(|a| vec![a, a + 1, 19]));
        expected.sort_unstable();
        assert_eq!(face_index_sets(&mesh, &verts, &mesh.face_keys()), expected);
        assert_eq!(
            face_index_sets(&mesh, &verts, &result.faces_out),
            expected,
            "faces.out holds the whole band"
        );
        // §7.4 — an open pair of `k` and `m` verts reports `k + m - 1` edges.
        assert_eq!(result.edges_out.len(), A_COUNT + 3 - 1);
    }

    /// §7.2, first example — rung `1–4` rotates to `2–3`, and both slots hold
    /// the band as the rotation left it. The second call starts with all of A
    /// tagged, which step 2 of §7 clears.
    #[test]
    fn bent_band_rotates_a_rung() {
        for tag_a_first in [false, true] {
            let (mut mesh, verts, edges) = loose_edges(&BENT_BAND, &THREE_TWO_LOOPS);
            for &vertex in &verts[..3] {
                mesh.set_vert_tag(vertex, tag_a_first);
            }

            let result = mesh.bridge_loops(&edges, BridgeLoopsParams::default());

            let expected = [[0, 1, 3], [1, 2, 3], [2, 3, 4]];
            assert_eq!(face_index_sets(&mesh, &verts, &mesh.face_keys()), expected);
            assert_eq!(face_index_sets(&mesh, &verts, &result.faces_out), expected);
            assert_eq!(
                edge_index_pairs(&mesh, &verts, &result.edges_out),
                [(0, 3), (1, 3), (2, 3), (2, 4)]
            );
            assert_slots_in_storage_order(&result);
        }
    }

    /// §7.2, second example, with a face on every loop edge and one more at
    /// vertex 4 that borders neither loop and comes first in its disk cycle.
    fn restricted_band() -> DistinctCornerMesh {
        distinct_corner_mesh(
            &[
                [-1.0, 0.0, 0.0],
                [0.0, -2.0, 0.0],
                [1.0, 0.0, 1.0],
                [-1.0, 2.0, 0.0],
                [0.0, 2.0, 0.0],
                [-1.0, -3.0, 0.0],
                [1.0, -3.0, 1.0],
                [-1.0, 3.0, 0.0],
                [0.0, 3.0, 0.0],
                [1.0, 2.5, 0.0],
                [0.5, 3.0, 0.0],
            ],
            &[&[4, 9, 10], &[5, 1, 0], &[6, 2, 1], &[3, 4, 8, 7]],
            &[],
        )
    }

    /// §7.1 / §7.2 — chord `0–2` would flatten rung `1–4`, but both its ends are
    /// on A. Beautify-fill without the restriction takes it, so the band's shape
    /// does depend on the tags.
    #[test]
    fn restriction_blocks_a_same_loop_chord() {
        let mut source = restricted_band();
        let edges = three_two_edges(&source);

        let result = source
            .mesh
            .bridge_loops(&edges, BridgeLoopsParams::default());

        assert_eq!(
            face_index_sets(&source.mesh, &source.verts, &result.faces_out),
            [[0, 1, 4], [0, 3, 4], [1, 2, 4]]
        );
        assert_eq!(
            edge_index_pairs(&source.mesh, &source.verts, &result.edges_out),
            [(0, 3), (0, 4), (1, 4), (2, 4)]
        );

        let all_edges = source.mesh.edge_keys();
        let unrestricted = BeautifyFillOptions {
            use_restrict_tag: false,
            method: BeautifyMethod::Angle,
        };
        source
            .mesh
            .beautify_fill(&result.faces_out, &all_edges, unrestricted);
        assert!(source
            .mesh
            .query_edge_exists(source.verts[0], source.verts[2])
            .is_some());
    }

    /// §6.2 — a padding step looks its repeated vertex up in the disk cycle even
    /// though B's edge there has a face, while the quad beside it takes the
    /// corner from that edge's face.
    #[test]
    fn padding_step_looks_up_its_repeated_vertex() {
        let mut source = restricted_band();
        let edges = three_two_edges(&source);

        source
            .mesh
            .bridge_loops(&edges, BridgeLoopsParams::default());

        assert_eq!(
            source.face_data(face_on(&source, &[4, 1, 2]), &[1, 2, 4]),
            (
                source_material(2),
                vec![corner_id(2, 1), corner_id(2, 2), corner_id(0, 4)]
            )
        );
        for (ring, corners) in [
            (
                [0, 1, 4],
                [corner_id(1, 0), corner_id(1, 1), corner_id(3, 4)],
            ),
            (
                [0, 3, 4],
                [corner_id(1, 0), corner_id(3, 3), corner_id(3, 4)],
            ),
        ] {
            assert_eq!(
                source.face_data(face_on(&source, &ring), &ring),
                (source_material(1), corners.to_vec())
            );
        }
    }

    /// §7.4 — steps 0 and 1 copy different faces, and the rung between them
    /// rotates. Both of its triangles take the face data of the one on the
    /// rung's radial entry, the quad's half, and every corner stays with its
    /// vertex: vertex 1 keeps step 0's in `{1, 2, 3}`.
    #[test]
    fn rotated_rung_carries_face_and_corner_data() {
        let mut source = distinct_corner_mesh(
            &BENT_BAND_ATTACHED,
            &[&[5, 6, 1, 0], &[6, 7, 2, 1], &[3, 4, 9, 8]],
            &[],
        );
        let edges = three_two_edges(&source);

        source
            .mesh
            .bridge_loops(&edges, BridgeLoopsParams::default());

        for (ring, corners) in [
            (
                [0, 1, 3],
                [corner_id(0, 0), corner_id(0, 1), corner_id(2, 3)],
            ),
            (
                [1, 2, 3],
                [corner_id(1, 1), corner_id(1, 2), corner_id(2, 3)],
            ),
            (
                [2, 3, 4],
                [corner_id(1, 2), corner_id(2, 3), corner_id(2, 4)],
            ),
        ] {
            assert_eq!(
                source.face_data(face_on(&source, &ring), &ring),
                (source_material(0), corners.to_vec()),
                "{ring:?}"
            );
        }
    }

    /// §6 / §7 — a step that finds its face already there reuses it, and the
    /// refinement and both slots treat it as a band face: its rung `1–4`
    /// rotates, and rung `2–4`, which predates the call, is reported.
    #[test]
    fn reused_face_is_refined_and_reported() {
        let mut source = distinct_corner_mesh(
            &BENT_BAND_ATTACHED,
            &[&[5, 6, 1, 0], &[6, 7, 2, 1], &[3, 4, 9, 8], &[4, 1, 2]],
            &[],
        );
        let edges = three_two_edges(&source);

        let result = source
            .mesh
            .bridge_loops(&edges, BridgeLoopsParams::default());

        assert_eq!(source.mesh.face_count(), 6);
        assert_eq!(
            face_index_sets(&source.mesh, &source.verts, &result.faces_out),
            [[0, 1, 3], [1, 2, 3], [2, 3, 4]]
        );
        assert_eq!(
            edge_index_pairs(&source.mesh, &source.verts, &result.edges_out),
            [(0, 3), (1, 3), (2, 3), (2, 4)]
        );
    }

    const ALL_FLAGS_BUT_SELECTION: ElementFlags = ElementFlags::HIDDEN
        .union(ElementFlags::SMOOTH)
        .union(ElementFlags::TAG0)
        .union(ElementFlags::TAG1)
        .union(ElementFlags::TAG2);

    /// The example's stored normal in the three tests below, no face's own.
    const EXAMPLE_NORMAL: Vec3 = Vec3::new(0.0, 0.6, 0.8);

    /// Bridge edges `0–1` and `2–3` on a mesh without layers and return the band
    /// face's flags and stored normal, read before the refresh on return replaces
    /// the normal. The step finds its face already there when `quad_flags` is
    /// given and creates it otherwise. Face `[4, 5, 1, 0]` is attached to `0–1`
    /// last, so it is the example (§6.2).
    fn band_face_data_beside_example(
        quad_flags: Option<ElementFlags>,
        example_flags: ElementFlags,
    ) -> (ElementFlags, Vec3) {
        let (mut mesh, verts, edges) = loose_edges(
            &[
                [0.0, 0.0, 0.0],
                [1.0, 0.0, 0.0],
                [0.0, 1.0, 0.0],
                [1.0, 1.0, 0.0],
                [0.0, -1.0, 0.0],
                [1.0, -1.0, 0.0],
            ],
            &[(0, 1), (2, 3)],
        );
        let reused = quad_flags.map(|flags| {
            let quad = mesh.face_create_verts(
                &[0, 1, 3, 2].map(|corner| verts[corner]),
                FaceCreateFlags::NONE,
            );
            mesh.faces.get_mut(quad).eflags = flags;
            quad
        });
        let example = mesh.face_create_verts(
            &[4, 5, 1, 0].map(|corner| verts[corner]),
            FaceCreateFlags::NONE,
        );
        let example_data = mesh.faces.get_mut(example);
        example_data.eflags = example_flags;
        example_data.normal = EXAMPLE_NORMAL;

        let (band_face, band_data) = mesh.run_operator_refreshing_normals(|mesh| {
            let result = mesh.bridge_loops(&edges, BridgeLoopsParams::default());
            let [band_face] = result.faces_out[..] else {
                panic!("one step gives one band face");
            };
            let band_data = (mesh.face_flags(band_face), mesh.face_normal(band_face));
            (band_face, band_data)
        });

        assert_eq!(mesh.face_count(), 2);
        assert!(reused.is_none() || reused == Some(band_face));
        assert_eq!(mesh.face_flags(example), example_flags);
        band_data
    }

    /// §6.2 — a created face takes the example's flags, tags included, and starts
    /// unselected.
    #[test]
    fn created_face_takes_every_example_flag_but_selection() {
        assert_eq!(
            band_face_data_beside_example(None, ALL_FLAGS_BUT_SELECTION | ElementFlags::SELECTED),
            (ALL_FLAGS_BUT_SELECTION, EXAMPLE_NORMAL)
        );
    }

    /// §6.2 — a reused face's own flags give way to the example's, but not its
    /// selection.
    #[test]
    fn selected_reused_face_stays_selected() {
        let example_flags = ElementFlags::HIDDEN | ElementFlags::TAG1;
        let quad_flags = ElementFlags::SELECTED | ElementFlags::SMOOTH | ElementFlags::TAG0;
        assert_eq!(
            band_face_data_beside_example(Some(quad_flags), example_flags),
            (example_flags | ElementFlags::SELECTED, EXAMPLE_NORMAL)
        );
    }

    /// §6.2 — a selected example does not select a reused face.
    #[test]
    fn unselected_reused_face_stays_unselected() {
        assert_eq!(
            band_face_data_beside_example(
                Some(ElementFlags::NONE),
                ALL_FLAGS_BUT_SELECTION | ElementFlags::SELECTED
            ),
            (ALL_FLAGS_BUT_SELECTION, EXAMPLE_NORMAL)
        );
    }

    /// §5.4 / §5.6 — the rotation and the twist act on the padded ring. Rings of
    /// 7 and 4 verts; a closed pair reports `k + m` faces and edges (§7.4).
    #[test]
    fn closed_unequal_rings_rotate_and_twist_after_padding() {
        let positions = [
            [2.75, -2.0, 0.5],
            [2.25, 1.0, 0.75],
            [1.5, 2.75, 0.25],
            [-1.75, 1.5, 1.0],
            [-3.0, 1.0, 0.0],
            [-3.5, -1.0, 0.75],
            [1.0, -2.0, 0.25],
            [-1.75, 0.0, 3.0],
            [0.25, -2.25, 2.25],
            [1.75, -0.5, 2.5],
            [0.75, 2.0, 2.75],
        ];
        let pairs: Vec<(usize, usize)> = (0..7)
            .map(|i| (i, (i + 1) % 7))
            .chain((0..4).map(|i| (7 + i, 7 + (i + 1) % 4)))
            .collect();
        let shared = [
            [0, 1, 9],
            [0, 6, 9],
            [1, 2, 10],
            [1, 9, 10],
            [2, 3, 10],
            [3, 7, 10],
            [5, 6, 8],
            [6, 8, 9],
        ];
        for (twist_offset, others) in [
            (0, [[3, 4, 7], [4, 5, 7], [5, 7, 8]]),
            (1, [[3, 4, 8], [3, 7, 8], [4, 5, 8]]),
        ] {
            let (mut mesh, verts, edges) = loose_edges(&positions, &pairs);
            let params = BridgeLoopsParams {
                twist_offset,
                ..Default::default()
            };

            let result = mesh.bridge_loops(&edges, params);

            let mut expected = [shared.as_slice(), others.as_slice()].concat();
            expected.sort_unstable();
            assert_eq!(
                face_index_sets(&mesh, &verts, &result.faces_out),
                expected,
                "twist {twist_offset}"
            );
            assert_eq!(mesh.face_count(), 11);
            assert_eq!(result.edges_out.len(), 11);
        }
    }

    /// §6.2 — neither loop edge has a face, so each end is looked up in its own
    /// disk cycle. Verts 1 and 2 have none and borrow from the edge's other end.
    /// Vertex 0's first edge with a face carries faces 0 and 1; its radial entry
    /// is the one attached last.
    #[test]
    fn bare_loop_edges_borrow_corners_at_their_verts() {
        let mut source = distinct_corner_mesh(
            &[
                [0.0, 0.0, 0.0],
                [2.0, 0.0, 0.0],
                [0.0, 2.0, 0.0],
                [2.0, 2.0, 0.0],
                [-1.0, -1.0, 0.0],
                [0.0, -1.0, 0.0],
                [-1.0, -2.0, 0.0],
                [-1.0, 1.0, 0.0],
                [-2.0, 0.0, 0.0],
                [3.0, 3.0, 0.0],
                [2.0, 3.0, 0.0],
            ],
            &[&[0, 4, 5], &[0, 4, 6, 5], &[0, 7, 8], &[3, 9, 10]],
            &[],
        );
        let edges = [(0, 1), (2, 3)].map(|(from, to)| {
            source.mesh.create_edge(
                [source.verts[from], source.verts[to]],
                EdgeCreateFlags::NONE,
            )
        });

        let result = source
            .mesh
            .bridge_loops(&edges, BridgeLoopsParams::default());

        assert_eq!(result.faces_out.len(), 1);
        assert_eq!(
            source.face_data(result.faces_out[0], &[0, 1, 2, 3]),
            (
                source_material(1),
                vec![
                    corner_id(1, 0),
                    corner_id(1, 0),
                    corner_id(3, 3),
                    corner_id(3, 3)
                ]
            )
        );
    }

    /// §7.3 / §7.4 — a chain refines each unequal pair on its own and fills the
    /// slots once: together the bands are every face of the mesh and every edge
    /// that is not a loop edge, each joining two different loops.
    #[test]
    fn chain_of_unequal_loops_reports_every_band() {
        let mut positions = BENT_BAND.to_vec();
        positions.extend([[0.0, 2.0, 0.0], [1.0, 2.0, 0.0], [3.0, 2.0, 1.0]]);
        let loop_of = [0, 0, 0, 1, 1, 2, 2, 2];
        let pairs = [(0, 1), (1, 2), (3, 4), (5, 6), (6, 7)];
        let (mut mesh, verts, edges) = loose_edges(&positions, &pairs);

        let result = mesh.bridge_loops(&edges, BridgeLoopsParams::default());

        assert_eq!(mesh.face_count(), 6);
        assert_eq!(result.faces_out, mesh.face_keys());
        assert!(result
            .faces_out
            .iter()
            .all(|&face| mesh.face_len(face) == 3));
        let mut band_edges = mesh.edge_keys();
        band_edges.retain(|edge| !edges.contains(edge));
        assert_eq!(result.edges_out, band_edges);
        assert_eq!(result.edges_out.len(), 8);
        for (from, to) in edge_index_pairs(&mesh, &verts, &result.edges_out) {
            assert_ne!(loop_of[from], loop_of[to], "edge {from}-{to}");
        }
    }

    /// §7.4 — the slots are in storage order on an equal pair too. The freed
    /// slots are reused newest first, so the band is not built in that order.
    #[test]
    fn equal_band_slots_are_in_storage_order() {
        let mut mesh = LoopMesh::new();
        let edges = stacked_open(&mut mesh, 2);
        let scratch: Vec<VertexKey> = (0..4)
            .map(|i| mesh.create_vertex(Vec3::new(i as f32, 9.0, 0.0)))
            .collect();
        let scratch_faces = [[0, 1, 2], [0, 2, 3]]
            .map(|ring| mesh.face_create_verts(&ring.map(|i| scratch[i]), FaceCreateFlags::NONE));
        let mut scratch_edges = mesh.edge_keys();
        scratch_edges.retain(|edge| !edges.contains(edge));
        for face in scratch_faces {
            mesh.face_kill(face);
        }
        for edge in scratch_edges {
            mesh.edge_kill(edge);
        }

        let result = mesh.bridge_loops(&edges, BridgeLoopsParams::default());

        assert_eq!((result.faces_out.len(), result.edges_out.len()), (2, 3));
        assert_slots_in_storage_order(&result);
    }

    /// §7 step 1 — the quads are split in storage order, whichever step met them
    /// first. Rung `3–7` lies between steps 2 and 3 and rotates to `4–6`, and
    /// both results take the material of the quad split last. The quad that is in
    /// the mesh before the call is stored first, so the other one decides.
    #[test]
    fn band_quads_split_in_storage_order() {
        let positions = [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [2.0, 0.0, 0.0],
            [3.0, 0.0, 1.0],
            [4.0, 0.0, 0.0],
            [0.0, 2.0, 1.0],
            [2.0, 2.0, 0.0],
            [5.0, 2.0, 0.0],
            [6.0, 2.0, 0.0],
            [0.0, -2.0, 0.0],
            [1.0, -2.0, 0.0],
            [2.0, -2.0, 0.0],
        ];
        let step_3_stored: [&[usize]; 4] = [&[0, 1, 9], &[1, 2, 10], &[2, 3, 11], &[7, 8, 4, 3]];
        let step_2_stored: [&[usize]; 4] = [&[0, 1, 9], &[1, 2, 10], &[6, 7, 3, 2], &[3, 4, 11]];
        let rotated_materials = [step_3_stored, step_2_stored].map(|faces| {
            let mut source = distinct_corner_mesh(&positions, &faces, &[]);
            let edges = [(0, 1), (1, 2), (2, 3), (3, 4), (5, 6), (6, 7), (7, 8)].map(
                |(from, to): (usize, usize)| {
                    source.mesh.create_edge(
                        [source.verts[from], source.verts[to]],
                        EdgeCreateFlags::NO_DUPLICATE,
                    )
                },
            );

            source
                .mesh
                .bridge_loops(&edges, BridgeLoopsParams::default());

            [[3, 4, 6], [4, 6, 7]]
                .map(|ring| source.mesh.face_material_index(face_on(&source, &ring)))
        });
        assert_eq!(rotated_materials, [[3, 3], [4, 4]]);
    }

    /// The loops discovery keeps on loose edges listed in storage order: the
    /// vertex list of each, and whether it is a ring.
    fn kept_loops(pairs: &[(usize, usize)]) -> Vec<(Vec<usize>, bool)> {
        let vertex_count = pairs.iter().map(|&(v0, v1)| v0.max(v1) + 1).max().unwrap();
        let positions: Vec<[f32; 3]> = (0..vertex_count).map(|x| [x as f32, 0.0, 0.0]).collect();
        let (mesh, verts, edges) = loose_edges(&positions, pairs);
        mesh.bridge_discover_loops(&edges)
            .iter()
            .map(|edge_loop| {
                let list = edge_loop.verts.iter();
                let indices = list.map(|&vertex| vertex_index(&verts, vertex)).collect();
                (indices, edge_loop.closed)
            })
            .collect()
    }

    /// §3.2 / §3.4 — a walk that meets two ways on discards its loop. The first
    /// three selections are the ring `0–3` with a tail at 0, then come the figure
    /// 8 through 0 and the star of §9, which keeps only its separate edge.
    #[test]
    fn branch_vertex_discards_the_loop() {
        let nothing: Vec<(Vec<usize>, bool)> = Vec::new();
        assert_eq!(
            kept_loops(&[(0, 1), (1, 2), (2, 3), (3, 0), (0, 4)]),
            nothing
        );
        assert_eq!(
            kept_loops(&[(0, 4), (0, 1), (1, 2), (2, 3), (3, 0)]),
            nothing
        );
        assert_eq!(
            kept_loops(&[(0, 4), (4, 5), (0, 1), (1, 2), (2, 3), (3, 0)]),
            nothing
        );
        assert_eq!(
            kept_loops(&[(0, 1), (1, 2), (2, 0), (0, 3), (3, 4), (4, 0)]),
            nothing
        );
        assert_eq!(
            kept_loops(&[(0, 1), (2, 3), (0, 4), (0, 5)]),
            [(vec![3, 2], false)]
        );
    }

    /// §3.4 — later seeds build loops from the edges a discarded loop left, an
    /// earlier seed's edge included.
    #[test]
    fn later_seeds_use_the_edges_a_discarded_loop_left() {
        let open = |list: &[usize]| (list.to_vec(), false);
        assert_eq!(
            kept_loops(&[(1, 2), (2, 3), (3, 0), (0, 1), (0, 4)]),
            [open(&[2, 1])]
        );
        assert_eq!(
            kept_loops(&[(2, 1), (2, 3), (3, 0), (0, 1), (0, 4)]),
            [open(&[4, 0, 3, 2, 1])]
        );
        assert_eq!(
            kept_loops(&[(0, 1), (1, 2), (2, 3), (3, 0), (0, 4), (4, 5)]),
            [open(&[5, 4])]
        );
        assert_eq!(
            kept_loops(&[(4, 5), (0, 4), (0, 1), (1, 2), (2, 3), (3, 0)]),
            [(vec![0, 3, 2, 1], true)]
        );
        assert_eq!(
            kept_loops(&[(1, 2), (3, 4), (0, 1), (2, 0), (0, 3), (4, 0)]),
            [open(&[2, 1]), open(&[4, 3])]
        );
        assert_eq!(
            kept_loops(&[(0, 1), (1, 2), (2, 3), (3, 4), (5, 6), (2, 5)]),
            [open(&[4, 3]), open(&[6, 5, 2, 3])]
        );
    }

    /// §3.2 — a list of fewer than two vertices is discarded. The seed `(3, 1)`
    /// lists only vertex 3, and the seed `(0, 1)`, with both ends listed, nothing.
    #[test]
    fn seed_with_both_ends_listed_keeps_nothing() {
        let kept = kept_loops(&[(0, 4), (2, 0), (3, 1), (0, 1), (1, 4)]);
        assert_eq!(kept, []);
    }

    /// §3.2 — an edge parallel to the seed leads back to the seed's other end, so
    /// it is not a way on. Further along the chain a parallel edge is one.
    #[test]
    fn edge_parallel_to_the_seed_is_no_way_on() {
        assert_eq!(
            kept_loops(&[(0, 1), (0, 1), (1, 2), (2, 3)]),
            [(vec![3, 2, 1, 0], false)]
        );
        assert_eq!(kept_loops(&[(0, 1), (1, 2), (1, 2)]), []);
    }

    /// The edges of §8.2's examples. Discovery keeps `[8, 7, 4, 3]` and
    /// `[6, 5, 2, 3]`.
    const SHARED_END_EDGES: [(usize, usize); 8] = [
        (0, 1),
        (1, 2),
        (2, 3),
        (3, 4),
        (4, 7),
        (7, 8),
        (5, 6),
        (2, 5),
    ];

    /// §8.2's first example: the shared vertex 3 is on the same rung of both lists.
    const SAME_RUNG_POSITIONS: [[f32; 3]; 9] = [
        [-2.0, 0.0, 0.0],
        [-1.0, 0.0, 0.0],
        [0.0, 0.0, 0.0],
        [1.0, 1.0, 0.0],
        [2.0, 1.0, 0.0],
        [1.0, -1.0, 0.0],
        [2.0, -1.0, 0.0],
        [3.0, 1.0, 0.0],
        [4.0, 1.0, 0.0],
    ];

    fn live_positions(mesh: &LoopMesh) -> Vec<(VertexKey, Vec3)> {
        let mut iter = mesh.mesh_verts();
        std::iter::from_fn(|| iter.next(mesh))
            .map(|vertex| (vertex, mesh.vertex_position(vertex)))
            .collect()
    }

    fn live_edge_ends(mesh: &LoopMesh) -> Vec<(EdgeKey, [VertexKey; 2])> {
        let mut iter = mesh.mesh_edges();
        std::iter::from_fn(|| iter.next(mesh))
            .map(|edge| (edge, mesh.edge_vertices(edge)))
            .collect()
    }

    fn live_edge_pairs(mesh: &LoopMesh, verts: &[VertexKey]) -> Vec<(usize, usize)> {
        let edges: Vec<EdgeKey> = live_edge_ends(mesh).iter().map(|&(edge, _)| edge).collect();
        edge_index_pairs(mesh, verts, &edges)
    }

    /// §8.2 — a rung whose two sides are one vertex maps it to itself, and the weld
    /// deletes it with a face that touches the loops nowhere else.
    #[test]
    fn merge_deletes_a_vertex_shared_on_one_rung() {
        for with_face in [false, true] {
            let (mut mesh, mut verts, edges) = loose_edges(&SAME_RUNG_POSITIONS, &SHARED_END_EDGES);
            if with_face {
                verts.push(mesh.create_vertex(Vec3::new(0.5, 3.0, 0.0)));
                verts.push(mesh.create_vertex(Vec3::new(1.5, 3.0, 0.0)));
                let triangle = [verts[3], verts[10], verts[9]];
                mesh.face_create_verts(&triangle, FaceCreateFlags::NONE);
            }

            let result = mesh.bridge_loops(&edges, MERGE);

            let mut expected_edges = vec![(0, 1), (1, 2), (2, 5), (5, 6)];
            if with_face {
                expected_edges.push((9, 10));
            }
            assert!(result.ok);
            assert!(mesh.vertices.try_get(verts[3]).is_none());
            assert_eq!(live_edge_pairs(&mesh, &verts), expected_edges);
            assert_eq!(
                (mesh.vertex_count(), mesh.face_count()),
                (if with_face { 7 } else { 5 }, 0)
            );
        }
    }

    /// §8.2's second example — the shared vertex is a target on the first rung and
    /// a source on the last, which reads it where the first moved it.
    #[test]
    fn merge_chains_through_a_vertex_shared_on_two_rungs() {
        let (mut mesh, verts, edges) = loose_edges(
            &[
                [4.0, -8.0, 0.0],
                [2.0, -6.0, 0.0],
                [0.0, -4.0, 0.0],
                [0.0, 0.0, 0.0],
                [2.0, 0.0, 0.0],
                [-4.0, -4.0, 0.0],
                [-4.0, 0.0, 0.0],
                [4.0, 0.0, 0.0],
                [6.0, 0.0, 0.0],
            ],
            &SHARED_END_EDGES,
        );

        assert!(mesh.bridge_loops(&edges, MERGE).ok);

        assert_eq!(mesh.vertex_count(), 5);
        assert_eq!(
            live_edge_pairs(&mesh, &verts),
            [(0, 1), (1, 2), (2, 5), (2, 6), (5, 6)]
        );
        assert_eq!(mesh.vertex_position(verts[6]), Vec3::new(-0.5, 0.0, 0.0));
    }

    const MERGE: BridgeLoopsParams = BridgeLoopsParams {
        use_pairs: false,
        use_cyclic: false,
        use_merge: true,
        merge_factor: 0.5,
        twist_offset: 0,
    };

    /// `P = [8, 7, 4, 3]` around `x = 1.6` and `Q = [6, 5, 2, 3]` around `x = 6.4`,
    /// sharing vertex 3, and one separate loop of four vertices per column. All of
    /// them lie in one plane, so the list order follows the distances along `x`.
    fn sharing_loops_and_columns(columns: &[f32]) -> (LoopMesh, Vec<EdgeKey>) {
        let (mut mesh, _, mut edges) = loose_edges(
            &[
                [10.0, 1.0, 0.0],
                [9.0, 1.0, 0.0],
                [8.0, 1.0, 0.0],
                [4.0, 0.0, 0.0],
                [0.0, 1.0, 0.0],
                [8.0, 2.0, 0.0],
                [8.0, 3.0, 0.0],
                [0.0, 2.0, 0.0],
                [0.0, 3.0, 0.0],
            ],
            &SHARED_END_EDGES,
        );
        for &x in columns {
            let column = [3.5, 2.5, 1.5, 0.5].map(|y| Vec3::new(x, y, 0.0));
            edges.extend(open_chain(&mut mesh, &column).1);
        }
        (mesh, edges)
    }

    /// §8.2 — a merge whose later pair uses a vertex an earlier pair removed
    /// cancels before anything moves. The lists are `P, Q, R` and `P, R, Q` (or
    /// its mirror) in chain mode, and `(P, R), (Q, S)` in pair mode.
    #[test]
    fn merge_that_reuses_a_removed_vertex_cancels() {
        let cases: [(&[f32], bool); 3] = [(&[8.0], false), (&[4.0], false), (&[4.0, 7.5], true)];
        for (columns, use_pairs) in cases {
            let (mut mesh, edges) = sharing_loops_and_columns(columns);
            let before = (live_positions(&mesh), live_edge_ends(&mesh));

            let result = mesh.bridge_loops(&edges, BridgeLoopsParams { use_pairs, ..MERGE });

            assert!(!result.ok, "{columns:?}");
            assert!(result.faces_out.is_empty() && result.edges_out.is_empty());
            assert_eq!(
                (live_positions(&mesh), live_edge_ends(&mesh)),
                before,
                "{columns:?}"
            );
        }
    }

    /// §8.2 — the shared vertex may come back while it is still there: in the last
    /// pair of the chain `R, P, Q`, and in the second loop of the first of the
    /// pairs `(R, P), (Q, S)`.
    #[test]
    fn merge_reuses_a_shared_vertex_that_is_still_there() {
        let cases: [(&[f32], bool, (usize, usize)); 2] =
            [(&[-10.0], false, (5, 4)), (&[-4.0, 9.0], true, (9, 8))];
        for (columns, use_pairs, counts) in cases {
            let (mut mesh, edges) = sharing_loops_and_columns(columns);
            let result = mesh.bridge_loops(&edges, BridgeLoopsParams { use_pairs, ..MERGE });
            assert!(result.ok, "{columns:?}");
            assert_eq!(
                (mesh.vertex_count(), mesh.edge_count()),
                counts,
                "{columns:?}"
            );
        }
    }

    /// §7 — only a length difference triggers the refinement. This pair shares an
    /// end vertex, so the step there is skipped (§6), and the other two steps stay
    /// quads.
    #[test]
    fn equal_pair_sharing_a_vertex_keeps_its_quads() {
        let (mut mesh, verts, edges) = loose_edges(&SAME_RUNG_POSITIONS, &SHARED_END_EDGES);

        let result = mesh.bridge_loops(&edges, BridgeLoopsParams::default());

        assert_eq!(
            face_index_sets(&mesh, &verts, &result.faces_out),
            [[2, 4, 5, 7], [5, 6, 7, 8]]
        );
        assert_eq!(
            edge_index_pairs(&mesh, &verts, &result.edges_out),
            [(2, 4), (5, 7), (6, 8)]
        );
    }
}
