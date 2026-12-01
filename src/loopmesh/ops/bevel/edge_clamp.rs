//! The edge-mode overlap clamp (BEVEL.md §7.10): one global limit on `offset`, read off the
//! pristine mesh before any boundvert is placed.

use std::f32::consts::PI;

use super::*;

/// Below this a visit's corner reach, or the collapse offset it gives, is no limit at all
/// (BEVEL.md §7.10.1).
const CORNER_REACH_FLOOR: f32 = 1.0e-6;

/// The accumulated turn at which the straight-run walk stops (BEVEL.md §7.10.1).
const STRAIGHT_RUN_TURN: f32 = 1.0e-4;

/// The `PERCENT` limit where both of a spoke's face neighbours are beveled (BEVEL.md §7.10.3).
const PERCENT_LIMIT: f32 = 50.0;

/// Which neighbour of the visited spoke a slide runs along (BEVEL.md §7.10.1).
#[derive(Clone, Copy)]
enum SlideSide {
    /// The neighbour at the visited vertex.
    Near,
    /// The neighbour at the spoke's far end.
    Far,
}

/// What every visit of one call reads (BEVEL.md §7.10.1): the beveled edges and their
/// offsets, the bevel set, and each bevel-set vertex's face-bearing disk walk.
struct OverlapVisits {
    offset_type: BevelOffsetType,
    offset: f32,
    beveled: HashSet<EdgeKey>,
    edge_offsets: HashMap<EdgeKey, f32>,
    edge_weights: Option<HashMap<EdgeKey, f32>>,
    disk_walks: HashMap<VertexKey, Vec<EdgeKey>>,
}

impl OverlapVisits {
    fn in_bevel_set(&self, vertex: VertexKey) -> bool {
        self.disk_walks.contains_key(&vertex)
    }

    /// The offset a visit reads for `edge` (BEVEL.md §7.10.1): its §7.9.1 offset times its
    /// gated bevel weight (§8.7.2), `0` when it is not beveled. Only read under the modes that
    /// give an edge one offset on both sides and at both ends.
    fn edge_offset(&self, edge: EdgeKey) -> f32 {
        if !self.beveled.contains(&edge) {
            return 0.0;
        }
        let unweighted = self.edge_offsets.get(&edge).copied().unwrap_or(self.offset);
        let weight = match &self.edge_weights {
            None => 1.0,
            Some(weights) => weights.get(&edge).copied().unwrap_or(0.0),
        };
        unweighted * weight
    }

    /// The spoke just after (`after`) or just before `edge` in `vertex`'s disk walk, wrapping
    /// across an open fan's gap. `None` when `edge` is not on the walk.
    fn walk_neighbour(&self, vertex: VertexKey, edge: EdgeKey, after: bool) -> Option<EdgeKey> {
        let walk = self.disk_walks.get(&vertex)?;
        let count = walk.len();
        let index = walk.iter().position(|&spoke| spoke == edge)?;
        let neighbour = if after {
            (index + 1) % count
        } else {
            (index + count - 1) % count
        };
        Some(walk[neighbour])
    }
}

/// The unsigned angles a visit's spoke makes with its near neighbour at the visited vertex and
/// with its far neighbour at its far end (BEVEL.md §7.10.1).
#[derive(Clone, Copy)]
struct NeighbourAngles {
    near: f32,
    far: f32,
}

impl NeighbourAngles {
    fn on(self, side: SlideSide) -> f32 {
        match side {
            SlideSide::Near => self.near,
            SlideSide::Far => self.far,
        }
    }
}

/// One visit's neighbourhood (BEVEL.md §7.10.1): the spoke leaving `vertex` for
/// `far_vertex`, the loop of the face whose corner at `vertex` leaves along it (none across an
/// open fan's gap), and the spoke's neighbour at each end — after it in `vertex`'s disk walk,
/// and before it in `far_vertex`'s (or the face's other edge there, outside the bevel set).
struct SpokeVisit {
    vertex: VertexKey,
    spoke: EdgeKey,
    far_vertex: VertexKey,
    face_loop: Option<LoopKey>,
    near_neighbour: EdgeKey,
    far_neighbour: EdgeKey,
    far_in_bevel_set: bool,
}

impl SpokeVisit {
    /// A far neighbour outside the bevel set carries no offset, beveled or not.
    fn far_neighbour_offset(&self, visits: &OverlapVisits) -> f32 {
        if self.far_in_bevel_set {
            visits.edge_offset(self.far_neighbour)
        } else {
            0.0
        }
    }
}

impl LoopMesh {
    /// The offset an edge bevel of `geom` with `clamp_overlap` set builds at (BEVEL.md
    /// §7.10): `options.offset`, or the smaller limit the visits of §7.10.1 find. Every
    /// per-edge offset is linear in `offset`, so building at the limit is §7.10.2's uniform
    /// `limit / offset` scale of every edge-end offset.
    ///
    /// The beveled edges are `geom`'s manifold edges (§2.1); the bevel set is their
    /// endpoints. A slide off a fold whose two edges run back onto each other can measure a
    /// height a rounding error below zero; the limit is floored at `0`, which builds nothing.
    pub(super) fn edge_overlap_limit(&self, geom: &[GeomKey], options: &BevelOptions) -> f32 {
        let offset = options.offset;
        let mut beveled: HashSet<EdgeKey> = HashSet::new();
        let mut beveled_edges: Vec<EdgeKey> = Vec::new();
        for entry in geom {
            if let GeomKey::Edge(edge) = *entry {
                if self.edge_radial_iter(edge).count() == 2 && beveled.insert(edge) {
                    beveled_edges.push(edge);
                }
            }
        }
        if beveled_edges.is_empty() || offset <= 0.0 {
            return offset;
        }

        let mut disk_walks: HashMap<VertexKey, Vec<EdgeKey>> = HashMap::new();
        let mut bevel_set: Vec<VertexKey> = Vec::new();
        for &edge in &beveled_edges {
            for endpoint in self.edge_vert_keys(edge) {
                if let std::collections::hash_map::Entry::Vacant(entry) = disk_walks.entry(endpoint)
                {
                    entry.insert(self.face_bearing_disk_walk(endpoint));
                    bevel_set.push(endpoint);
                }
            }
        }

        let visits = OverlapVisits {
            offset_type: options.offset_type,
            offset,
            edge_offsets: self.dihedral_edge_offsets(&beveled_edges, options.offset_type, offset),
            beveled,
            edge_weights: edge_weight_index(options),
            disk_walks,
        };

        let mut limit = offset;
        for &vertex in &bevel_set {
            for &spoke in &visits.disk_walks[&vertex] {
                limit = limit.min(self.overlap_visit_limit(&visits, vertex, spoke));
            }
        }
        limit.max(0.0)
    }

    /// `vertex`'s face-bearing spokes (BEVEL.md §7.2.1) in its disk walk's order (§7.6.2). An
    /// open fan's trailing spoke, which no face leaves along, closes the list, so the walk
    /// wraps from it across the gap to the leading spoke.
    fn face_bearing_disk_walk(&self, vertex: VertexKey) -> Vec<EdgeKey> {
        let ring = self.vertex_corner_ring(vertex);
        let mut spokes: Vec<EdgeKey> = ring.iter().map(|corner| corner.incoming_edge).collect();
        if let (Some(first), Some(last)) = (ring.first(), ring.last()) {
            if last.outgoing_edge != first.incoming_edge {
                spokes.push(last.outgoing_edge);
            }
        }
        spokes
    }

    /// The largest offset one visit of `spoke` at `vertex` tolerates (BEVEL.md §7.10.1 /
    /// §7.10.3); `f32::INFINITY` when it sets no limit.
    fn overlap_visit_limit(
        &self,
        visits: &OverlapVisits,
        vertex: VertexKey,
        spoke: EdgeKey,
    ) -> f32 {
        let Some(visit) = self.spoke_visit(visits, vertex, spoke) else {
            return f32::INFINITY;
        };
        match visits.offset_type {
            BevelOffsetType::Percent | BevelOffsetType::Absolute => {
                self.fixed_length_limit(visits, &visit)
            }
            _ => {
                let angles = NeighbourAngles {
                    near: self.neighbour_angle(&visit, SlideSide::Near),
                    far: self.neighbour_angle(&visit, SlideSide::Far),
                };
                self.strip_collapse_limit(visits, &visit, angles)
                    .min(self.unbeveled_slide_limit(visits, &visit, angles))
            }
        }
    }

    /// The neighbourhood one visit reads (BEVEL.md §7.10.1), or `None` when the visit sets no
    /// limit for want of a neighbour on either side.
    fn spoke_visit(
        &self,
        visits: &OverlapVisits,
        vertex: VertexKey,
        spoke: EdgeKey,
    ) -> Option<SpokeVisit> {
        let far_vertex = self.spoke_far_vertex(spoke, vertex);
        let face_loop = self
            .edge_radial_iter(spoke)
            .find(|&loop_key| self.loop_vertex(loop_key) == vertex);
        let near_neighbour = match face_loop {
            Some(loop_key) => self.loop_edge(self.loop_prev(loop_key)),
            None => visits.walk_neighbour(vertex, spoke, true)?,
        };
        let far_in_bevel_set = visits.in_bevel_set(far_vertex);
        let far_neighbour = if far_in_bevel_set {
            visits.walk_neighbour(far_vertex, spoke, false)?
        } else {
            self.loop_edge(self.loop_next(face_loop?))
        };
        if near_neighbour == spoke || far_neighbour == spoke {
            return None;
        }
        Some(SpokeVisit {
            vertex,
            spoke,
            far_vertex,
            face_loop,
            near_neighbour,
            far_neighbour,
            far_in_bevel_set,
        })
    }

    /// §7.10.3: under `PERCENT` and `ABSOLUTE` a spoke limits only between two beveled face
    /// neighbours, at a fixed value that reads neither offsets nor weights.
    fn fixed_length_limit(&self, visits: &OverlapVisits, visit: &SpokeVisit) -> f32 {
        let between_beveled = visits.beveled.contains(&visit.near_neighbour)
            && visit.far_in_bevel_set
            && visits.beveled.contains(&visit.far_neighbour);
        if !between_beveled {
            return f32::INFINITY;
        }
        match visits.offset_type {
            BevelOffsetType::Percent => PERCENT_LIMIT,
            _ => self.edge_length(visit.spoke) / 2.0,
        }
    }

    /// The offset at which the meets of the spoke's offset line with its two neighbours'
    /// coincide inside the visited face (BEVEL.md §7.10.1's corner reach): each meet's
    /// distance along the spoke is linear in `offset`, so the two close the spoke's length
    /// at `offset · length / reach`.
    fn strip_collapse_limit(
        &self,
        visits: &OverlapVisits,
        visit: &SpokeVisit,
        angles: NeighbourAngles,
    ) -> f32 {
        let spoke_offset = visits.edge_offset(visit.spoke);
        let distance_along_spoke = |neighbour_offset: f32, angle: f32| {
            let sine = angle.sin();
            if sine == 0.0 {
                0.0
            } else {
                (neighbour_offset + angle.cos() * spoke_offset) / sine
            }
        };
        let reach = distance_along_spoke(visits.edge_offset(visit.near_neighbour), angles.near)
            + distance_along_spoke(visit.far_neighbour_offset(visits), angles.far);
        if reach <= CORNER_REACH_FLOOR {
            return f32::INFINITY;
        }
        let collapse = visits.offset * self.edge_length(visit.spoke) / reach;
        if collapse > CORNER_REACH_FLOOR {
            collapse
        } else {
            f32::INFINITY
        }
    }

    /// The offset at which a beveled spoke's boundvert, sliding along an unbeveled neighbour
    /// in the visited face, reaches the end of that neighbour's straight run (BEVEL.md
    /// §7.10.1). A neighbour counts as unbeveled when it carries no offset at all, weight `0`
    /// included.
    fn unbeveled_slide_limit(
        &self,
        visits: &OverlapVisits,
        visit: &SpokeVisit,
        angles: NeighbourAngles,
    ) -> f32 {
        let spoke_offset = visits.edge_offset(visit.spoke);
        let Some(face_loop) = visit.face_loop else {
            return f32::INFINITY;
        };
        if spoke_offset <= f32::EPSILON {
            return f32::INFINITY;
        }
        let mut limit = f32::INFINITY;
        for (neighbour_offset, side) in [
            (visits.edge_offset(visit.near_neighbour), SlideSide::Near),
            (visit.far_neighbour_offset(visits), SlideSide::Far),
        ] {
            if neighbour_offset == 0.0 {
                let height = self.straight_run_height(face_loop, side, angles.on(side));
                limit = limit.min(height * visits.offset / spoke_offset);
            }
        }
        limit
    }

    /// The unsigned angle at the spoke's end on `side` between the spoke and that side's
    /// neighbour (BEVEL.md §7.10.1).
    fn neighbour_angle(&self, visit: &SpokeVisit, side: SlideSide) -> f32 {
        let (corner, other_end, neighbour) = match side {
            SlideSide::Near => (visit.vertex, visit.far_vertex, visit.near_neighbour),
            SlideSide::Far => (visit.far_vertex, visit.vertex, visit.far_neighbour),
        };
        let corner_position = self.vertex_position(corner);
        unit_chord_angle_between(
            self.edge_far_position(neighbour, corner) - corner_position,
            self.vertex_position(other_end) - corner_position,
        )
    }

    /// How far from the visited spoke's line the visited face's boundary reaches once it turns
    /// (BEVEL.md §7.10.1's straight-run walk): starting on the neighbour at `side`, each edge
    /// adds its length times the sine of the turn accumulated so far, and the walk stops after
    /// the first edge at which that turn reaches [`STRAIGHT_RUN_TURN`]. `spoke_loop` is the
    /// visited face's loop along the spoke and `angle` the spoke's angle with the starting
    /// neighbour.
    fn straight_run_height(&self, spoke_loop: LoopKey, side: SlideSide, angle: f32) -> f32 {
        let step = |loop_key: LoopKey| match side {
            SlideSide::Near => self.loop_prev(loop_key),
            SlideSide::Far => self.loop_next(loop_key),
        };
        let mut current = step(spoke_loop);
        let mut turn = PI - angle;
        let mut height = self.edge_length(self.loop_edge(current)) * turn.sin();
        // A face's turns cannot all stay under the threshold, but a degenerate one could
        // keep the walk going round it; one lap is as far as a boundary can be walked.
        let mut remaining = self.face_len(self.loop_face(spoke_loop));
        while turn < STRAIGHT_RUN_TURN && remaining > 0 {
            remaining -= 1;
            let next = step(current);
            let (joint, current_end, next_end) = match side {
                SlideSide::Near => (
                    self.loop_vertex(current),
                    self.loop_vertex(self.loop_next(current)),
                    self.loop_vertex(next),
                ),
                SlideSide::Far => (
                    self.loop_vertex(next),
                    self.loop_vertex(current),
                    self.loop_vertex(self.loop_next(next)),
                ),
            };
            let joint_position = self.vertex_position(joint);
            let interior = unit_chord_angle_between(
                self.vertex_position(current_end) - joint_position,
                self.vertex_position(next_end) - joint_position,
            );
            turn += PI - interior;
            height += self.edge_length(self.loop_edge(next)) * turn.sin();
            current = next;
        }
        height
    }

    fn edge_length(&self, edge: EdgeKey) -> f32 {
        let [first, second] = self.edge_vert_keys(edge);
        (self.vertex_position(second) - self.vertex_position(first)).length()
    }

    fn spoke_far_vertex(&self, edge: EdgeKey, vertex: VertexKey) -> VertexKey {
        let [first, second] = self.edge_vert_keys(edge);
        if first == vertex {
            second
        } else {
            first
        }
    }
}
