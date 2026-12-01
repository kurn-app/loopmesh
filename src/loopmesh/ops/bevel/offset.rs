//! Offset modes and the overlap clamp (BEVEL.md §4.3 / §4.4 / §8.7.2).

use super::*;

/// The corner axis `Σ_i normalize(v − A_i)` (BEVEL.md §4.3): the un-normalised
/// sum of the inward edge directions. Only its direction matters — it is the
/// reference each edge's angle `φ_i` is measured against.
pub(super) fn corner_axis(vertex: Vec3, far_positions: &[Vec3]) -> Vec3 {
    far_positions.iter().fold(Vec3::ZERO, |axis, &far| {
        let inward = vertex - far;
        let length = inward.length();
        if length <= f32::EPSILON {
            axis
        } else {
            axis + inward / length
        }
    })
}

/// The largest offset a single beveled edge can tolerate before its two ring
/// verts collide (BEVEL.md §4.4.2): `L / (k_a + k_b)`, where `k_a`, `k_b` are the
/// per-offset slide rates at the two ends (`k_b = 0` when the far end is not
/// beveled). When neither end slides, the edge never limits.
pub(super) fn edge_collision_offset(length: f32, rate_near: f32, rate_far: f32) -> f32 {
    let rate_sum = rate_near + rate_far;
    if rate_sum <= 0.0 {
        f32::INFINITY
    } else {
        length / rate_sum
    }
}

/// The gated per-corner bevel weight for `affect = Vertices` (BEVEL.md §8.7.2).
/// The three-way rule: gate off ⇒ `1.0` (full offset, weights ignored); gate on
/// and the vertex present in the slice ⇒ its stored float; gate on and absent ⇒
/// `0.0` (no slide — the asymmetric "weighting on but nothing to read" default).
pub(super) fn corner_weight(
    use_weights: bool,
    vert_weights: &[(VertexKey, f32)],
    vertex: VertexKey,
) -> f32 {
    if !use_weights {
        return 1.0;
    }
    vert_weights
        .iter()
        .find_map(|&(key, weight)| (key == vertex).then_some(weight))
        .unwrap_or(0.0)
}

/// The §4.4 global clamp factor: gather every beveled edge's collision offset,
/// take the smallest, and shrink everything by `min_collision / requested` if
/// that minimum falls below the requested offset (BEVEL.md §4.4.2). A shared
/// edge contributes both endpoints' slide rates; an edge beveled at one end only
/// contributes its near rate (far rate 0). Returns a factor in `(0, 1]`: every
/// beveled vertex's resolved slide is multiplied by it uniformly (§4.4.3).
pub(super) fn clamp_factor(
    requested_offset: f32,
    beveled: &[VertexKey],
    frames: &[BevelFrame],
) -> f32 {
    let mut min_collision = f32::INFINITY;
    for frame in frames {
        for placement in &frame.placements {
            let length = (placement.far_position - frame.vertex_position).length();
            let rate_near = placement.rate;
            // §4.4.2: a two-ended collision. If the far endpoint is also beveled,
            // look up *its* slide rate on this same edge so both ends' slides are
            // summed; otherwise the far rate is 0 and the edge collides only at
            // its own far endpoint.
            let rate_far = if beveled.contains(&placement.far_vertex) {
                far_end_rate(frames, placement.edge, frame.vertex)
            } else {
                0.0
            };
            let collision = edge_collision_offset(length, rate_near, rate_far);
            if collision < min_collision {
                min_collision = collision;
            }
        }
    }

    if min_collision < requested_offset && requested_offset > 0.0 {
        min_collision / requested_offset
    } else {
        1.0
    }
}

/// The slide rate at the far end of `edge`: the rate the beveled frame whose
/// vertex is *not* `near_vertex` assigns to `edge`. Returns 0 if no other frame
/// bevels `edge` (BEVEL.md §4.4.2).
pub(super) fn far_end_rate(frames: &[BevelFrame], edge: EdgeKey, near_vertex: VertexKey) -> f32 {
    for frame in frames {
        if frame.vertex == near_vertex {
            continue;
        }
        for placement in &frame.placements {
            if placement.edge == edge {
                return placement.rate;
            }
        }
    }
    0.0
}

/// The smallest slide a near-degenerate angle mode is allowed to produce
/// (BEVEL.md §4.3): a hundredth of `offset`, the established fallback when the
/// `WIDTH` / `DEPTH` denominator underflows rather than dividing by ~0.
pub(super) const DEGENERATE_SLIDE_FRACTION: f32 = 0.01;

/// Per-edge slide distance `d_i` for a single-segment vertex bevel (BEVEL.md
/// §4 / §4.3). Each `offset_type` interprets `offset` as a different physical
/// quantity and solves for the slide that realises it; the surgery downstream
/// is mode-agnostic.
pub(super) fn slide_distance(
    offset: f32,
    offset_type: BevelOffsetType,
    vertex: Vec3,
    far: Vec3,
    corner_axis: Vec3,
) -> f32 {
    match offset_type {
        // §4 / §4.3: plain and fixed slide — `d_i = offset`. The two coincide at
        // the foundational no-weights level (§4.3).
        BevelOffsetType::Offset | BevelOffsetType::Absolute => offset,

        // §4.3: a per-edge fraction of that edge's own length, no angle term.
        BevelOffsetType::Percent => (far - vertex).length() * offset / 100.0,

        // §4.3 angle modes: re-measure against `φ_i`, the angle between the
        // edge's inward direction and the corner axis.
        BevelOffsetType::Width => {
            let phi = inward_axis_angle(vertex, far, corner_axis);
            let denominator = (2.0 * phi.sin()).abs();
            if denominator <= f32::EPSILON {
                offset * DEGENERATE_SLIDE_FRACTION
            } else {
                offset / denominator
            }
        }
        BevelOffsetType::Depth => {
            let phi = inward_axis_angle(vertex, far, corner_axis);
            let denominator = phi.cos().abs();
            if denominator <= f32::EPSILON {
                offset * DEGENERATE_SLIDE_FRACTION
            } else {
                offset / denominator
            }
        }
    }
}

/// `φ_i` — the angle in `0..π` between edge `e_i`'s inward direction
/// `normalize(v − A_i)` and the corner axis (BEVEL.md §4.3).
pub(super) fn inward_axis_angle(vertex: Vec3, far: Vec3, corner_axis: Vec3) -> f32 {
    let inward = vertex - far;
    let inward_length = inward.length();
    let axis_length = corner_axis.length();
    if inward_length <= f32::EPSILON || axis_length <= f32::EPSILON {
        return 0.0;
    }
    let cosine = (inward / inward_length).dot(corner_axis / axis_length);
    cosine.clamp(-1.0, 1.0).acos()
}

/// The user's `offset` together with the mode it is measured in (BEVEL.md §7.9): what every
/// edge-bevel placement reads instead of the raw offset. Each beveled edge turns it into a pair
/// of per-side offsets at each of its endpoints ([`LoopMesh::edge_end_offsets`]), and the two
/// length modes also change *how* the flanking boundverts are placed
/// ([`slides_along_edges`](Self::slides_along_edges)).
///
/// `edge_offsets` is the per-call table of each beveled edge's one `WIDTH` / `DEPTH` offset
/// ([`LoopMesh::dihedral_edge_offsets`]), so a dihedral is measured once per edge rather than at
/// every placement that reads it. Empty under the other modes, which never measure one.
///
/// `edge_weights` is the per-call index of the caller's per-edge bevel weights
/// ([`edge_weight_index`]), present only while the weight gate is on (BEVEL.md §8.7.2).
#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) struct EdgeMeasure<'t> {
    pub(super) offset_type: BevelOffsetType,
    pub(super) offset: f32,
    pub(super) edge_offsets: Option<&'t HashMap<EdgeKey, f32>>,
    pub(super) edge_weights: Option<&'t HashMap<EdgeKey, f32>>,
}

impl<'t> EdgeMeasure<'t> {
    /// A measure with no per-edge table: a `WIDTH` / `DEPTH` placement then measures the
    /// dihedral where it reads it.
    pub(super) fn new(offset_type: BevelOffsetType, offset: f32) -> Self {
        EdgeMeasure {
            offset_type,
            offset,
            edge_offsets: None,
            edge_weights: None,
        }
    }

    /// A measure reading each beveled edge's `WIDTH` / `DEPTH` offset off `edge_offsets`.
    pub(super) fn with_edge_offsets(
        offset_type: BevelOffsetType,
        offset: f32,
        edge_offsets: &'t HashMap<EdgeKey, f32>,
    ) -> Self {
        EdgeMeasure {
            offset_type,
            offset,
            edge_offsets: Some(edge_offsets),
            edge_weights: None,
        }
    }

    /// This measure with the weight gate set by `edge_weights` (BEVEL.md §8.7.2): `None` is
    /// the gate off, `Some` the gate on with that index.
    pub(super) fn with_edge_weights(self, edge_weights: Option<&'t HashMap<EdgeKey, f32>>) -> Self {
        EdgeMeasure {
            edge_weights,
            ..self
        }
    }

    /// `edge`'s gated bevel weight (BEVEL.md §8.7.2): `1.0` with the gate off; with it on, the
    /// stored weight, or `0.0` for an edge the caller gave none.
    pub(super) fn weight(self, edge: EdgeKey) -> f32 {
        match self.edge_weights {
            None => 1.0,
            Some(weights) => weights.get(&edge).copied().unwrap_or(0.0),
        }
    }

    /// The fraction of its leg a firing `loop_slide` sector's boundvert slides under
    /// `PERCENT` (BEVEL.md §8.8.3 / §8.7.7.4): `w̄ · offset / 100`, where `w̄` is the mean of
    /// the sector's two flanking weights.
    pub(super) fn percent_slide_fraction(self, sector: &Sector) -> f32 {
        let mean_weight =
            (self.weight(sector.bounding_edges[0]) + self.weight(sector.bounding_edges[1])) / 2.0;
        mean_weight * self.offset / 100.0
    }

    /// Whether the weight gate is on (BEVEL.md §8.7.2).
    pub(super) fn reads_weights(self) -> bool {
        self.edge_weights.is_some()
    }

    /// `offset` measured as [`BevelOffsetType::Offset`].
    pub(super) fn plain(offset: f32) -> Self {
        EdgeMeasure::new(BevelOffsetType::Offset, offset)
    }

    /// Whether the mode defines the offset as a distance *along* an edge (BEVEL.md §7.9.3):
    /// terminal strip verts slide along their legs, junction boundverts meet on chords slid
    /// along the sector's face edges, and the width reconciliation does not run.
    pub(super) fn slides_along_edges(self) -> bool {
        matches!(
            self.offset_type,
            BevelOffsetType::Percent | BevelOffsetType::Absolute
        )
    }

    /// How far a junction chord slides along `edge_length` (BEVEL.md §7.9.3's `reach`), for a
    /// chord belonging to a beveled edge of weight `weight` (§8.7.7.3): `w · len · offset / 100`
    /// under `PERCENT`, `offset · w` otherwise.
    pub(super) fn reach(self, edge_length: f32, weight: f32) -> f32 {
        match self.offset_type {
            BevelOffsetType::Percent => weight * edge_length * self.offset / 100.0,
            _ => self.offset * weight,
        }
    }
}

/// The per-call index of `options.edge_weights` (BEVEL.md §8.7.2), built once so no placement
/// scans the caller's slice. `None` while the gate is off, so an unweighted bevel builds
/// nothing. An edge listed twice keeps its first weight.
pub(super) fn edge_weight_index(options: &BevelOptions) -> Option<HashMap<EdgeKey, f32>> {
    if !options.use_weights {
        return None;
    }
    let mut index = HashMap::with_capacity(options.edge_weights.len());
    for &(edge, weight) in options.edge_weights {
        index.entry(edge).or_insert(weight);
    }
    Some(index)
}

/// One beveled edge's two offsets at one endpoint (BEVEL.md §7.9.1): `left` on the side of the
/// spoke before the edge in the disk walk, `right` on the side of the spoke after it.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) struct SideOffsets {
    pub(super) left: f32,
    pub(super) right: f32,
}

impl SideOffsets {
    pub(super) fn both(offset: f32) -> Self {
        SideOffsets {
            left: offset,
            right: offset,
        }
    }

    /// Both sides scaled by an edge's bevel weight (BEVEL.md §8.7.3).
    pub(super) fn scaled(self, weight: f32) -> Self {
        SideOffsets {
            left: self.left * weight,
            right: self.right * weight,
        }
    }

    /// The offset on the side of a flanking spoke: `left` for the spoke before the edge,
    /// `right` for the one after it.
    pub(super) fn beside(self, spoke_precedes_edge: bool) -> f32 {
        if spoke_precedes_edge {
            self.left
        } else {
            self.right
        }
    }
}

/// Below this the `WIDTH` / `DEPTH` divisor of an edge's dihedral is treated as zero and the
/// edge takes [`DEGENERATE_SLIDE_FRACTION`] of the offset (BEVEL.md §7.9.1). A strict `<` on
/// the divisor's magnitude.
pub(super) const EDGE_DIHEDRAL_DIVISOR_FLOOR: f32 = 1.0e-6;

/// `length · offset / 100`, in that order (BEVEL.md §7.9.1).
pub(super) fn percent_of_length(length: f32, offset: f32) -> f32 {
    length * offset / 100.0
}

/// The one per-edge offset `WIDTH` and `DEPTH` give an edge whose dihedral is `dihedral`
/// radians (BEVEL.md §7.9.1); any other mode hands `offset` back unchanged.
pub(super) fn dihedral_edge_offset(
    offset_type: BevelOffsetType,
    offset: f32,
    dihedral: f32,
) -> f32 {
    let divisor = match offset_type {
        BevelOffsetType::Width => 2.0 * (dihedral / 2.0).sin(),
        BevelOffsetType::Depth => (dihedral / 2.0).cos(),
        _ => return offset,
    };
    let divisor = divisor.abs();
    if divisor < EDGE_DIHEDRAL_DIVISOR_FLOOR {
        DEGENERATE_SLIDE_FRACTION * offset
    } else {
        offset / divisor
    }
}

/// The per-side offsets one beveled edge carries at one endpoint (BEVEL.md §7.9.1), from the
/// quantities each mode reads: the edge's dihedral for `WIDTH` / `DEPTH`, and the lengths of
/// the spokes just before and after it for `PERCENT`. Each is asked for only by the mode that
/// reads it.
pub(super) fn edge_end_side_offsets(
    measure: EdgeMeasure,
    dihedral: impl FnOnce() -> f32,
    before_length: impl FnOnce() -> f32,
    after_length: impl FnOnce() -> f32,
) -> SideOffsets {
    let offset = measure.offset;
    match measure.offset_type {
        BevelOffsetType::Offset | BevelOffsetType::Absolute => SideOffsets::both(offset),
        BevelOffsetType::Width | BevelOffsetType::Depth => SideOffsets::both(dihedral_edge_offset(
            measure.offset_type,
            offset,
            dihedral(),
        )),
        BevelOffsetType::Percent => SideOffsets {
            left: percent_of_length(before_length(), offset),
            right: percent_of_length(after_length(), offset),
        },
    }
}

impl LoopMesh {
    /// The interior angle between a manifold edge's two faces (BEVEL.md §7.9.1): `π` for a
    /// flat edge, `π/2` for a cube edge, `0` when the two normals are antiparallel. Unsigned,
    /// so a convex and a concave fold at the same angle read the same. Measured with the
    /// operator's one `angle_between`; an edge without exactly two faces reads as flat.
    pub(super) fn edge_dihedral(&self, edge: EdgeKey) -> f32 {
        let mut radial = self.edge_radial_iter(edge);
        let (Some(first), Some(second), None) = (radial.next(), radial.next(), radial.next())
        else {
            return std::f32::consts::PI;
        };
        let normal = |loop_key: LoopKey| {
            self.face_newell_normal(self.loop_face(loop_key))
                .unwrap_or(Vec3::ZERO)
        };
        std::f32::consts::PI - unit_chord_angle_between(normal(first), normal(second))
    }

    /// Each of `edges`' one `WIDTH` / `DEPTH` offset (BEVEL.md §7.9.1), measured once for the
    /// whole call. Empty, and measuring nothing, under every other mode.
    pub(super) fn dihedral_edge_offsets(
        &self,
        edges: &[EdgeKey],
        offset_type: BevelOffsetType,
        offset: f32,
    ) -> HashMap<EdgeKey, f32> {
        if !matches!(offset_type, BevelOffsetType::Width | BevelOffsetType::Depth) {
            return HashMap::new();
        }
        edges
            .iter()
            .map(|&edge| {
                let dihedral = self.edge_dihedral(edge);
                (edge, dihedral_edge_offset(offset_type, offset, dihedral))
            })
            .collect()
    }

    /// `edge`'s per-side offsets at `vertex` (BEVEL.md §7.9.1), where `before` and `after` are
    /// the face-bearing spokes just before and just after `edge` in `vertex`'s disk walk, each
    /// scaled by `edge`'s bevel weight (§8.7.3).
    pub(super) fn edge_end_offsets(
        &self,
        edge: EdgeKey,
        vertex: VertexKey,
        before: EdgeKey,
        after: EdgeKey,
        measure: EdgeMeasure,
    ) -> SideOffsets {
        let weight = measure.weight(edge);
        if let Some(&edge_offset) = measure.edge_offsets.and_then(|table| table.get(&edge)) {
            return SideOffsets::both(edge_offset).scaled(weight);
        }
        let spoke_length = |spoke: EdgeKey| {
            (self.edge_far_position(spoke, vertex) - self.vertex_position(vertex)).length()
        };
        edge_end_side_offsets(
            measure,
            || self.edge_dihedral(edge),
            || spoke_length(before),
            || spoke_length(after),
        )
        .scaled(weight)
    }

    /// `face`'s other edge at `vertex`, besides `edge` — the spoke a face corner pairs with
    /// `edge` there. `None` when `face` has no corner at `vertex` through `edge`.
    pub(super) fn face_other_edge_at(
        &self,
        face: FaceKey,
        vertex: VertexKey,
        edge: EdgeKey,
    ) -> Option<EdgeKey> {
        let (incoming, outgoing) = self.face_corner_edges(face, vertex)?;
        if incoming == edge {
            Some(outgoing)
        } else if outgoing == edge {
            Some(incoming)
        } else {
            None
        }
    }
}

/// §8.5.1's equal-offset tolerance: a beveled spoke's left offset passes when it sits within
/// this of the reference, absolute and inclusive, in single precision.
pub(super) const TRI_CORNER_OFFSET_TOLERANCE: f32 = 1.0e-6;

impl LoopMesh {
    /// §8.5.1's equal-offset clause (BEVEL.md §8.5.1, §7.9.4): every beveled spoke's left
    /// offset at `vertex` is within [`TRI_CORNER_OFFSET_TOLERANCE`] of the left offset of the
    /// spoke in slot 0 of `corners`, the §7.6.1.2 array. Right offsets are never compared. Each
    /// beveled spoke closes exactly one sector, which is where its left offset is read. The
    /// offsets compared are the weighted ones (§8.7.7.6), so distinct edge weights fail the
    /// clause even under `OFFSET` / `ABSOLUTE`.
    ///
    /// When slot 0 holds an unbeveled spoke §8.5.1 takes `0` as the reference and refuses the
    /// corner; that refusal is not implemented in any mode, so the beveled spokes are then
    /// compared against the first of their own number instead.
    pub(super) fn junction_left_offsets_agree(
        &self,
        vertex: VertexKey,
        corners: &[VertexCorner],
        sectors: &[Sector],
        measure: EdgeMeasure,
    ) -> bool {
        if !measure.reads_weights()
            && matches!(
                measure.offset_type,
                BevelOffsetType::Offset | BevelOffsetType::Absolute
            )
        {
            return true;
        }
        let left_offsets: Vec<(EdgeKey, f32)> = sectors
            .iter()
            .filter_map(|sector| {
                let closing = *sector.bounding_edges.last()?;
                Some((
                    closing,
                    self.sector_flank_offsets(vertex, sector, measure).1,
                ))
            })
            .collect();
        let slot_zero = corners.first().map(|corner| corner.incoming_edge);
        let reference = left_offsets
            .iter()
            .find(|&&(spoke, _)| Some(spoke) == slot_zero)
            .or(left_offsets.first())
            .map(|&(_, left)| left);
        let Some(reference) = reference else {
            return true;
        };
        left_offsets
            .iter()
            .all(|&(_, left)| (left - reference).abs() <= TRI_CORNER_OFFSET_TOLERANCE)
    }
}
