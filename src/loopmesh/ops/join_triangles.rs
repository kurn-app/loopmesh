use std::collections::BinaryHeap;
use std::f32::consts::PI;

use crate::loopmesh::*;

/// Float-noise slack: two face normals whose squared difference is within this
/// bound contribute exactly zero to the planarity term, matching the
/// "near-flat quad adds nothing" rule in
/// `bmesh-guides/operators/JOIN_TRIANGLES.md` §5.1 term 1.
const NORMAL_EPS: f32 = 0.0001;

/// §6.3 — ceiling on the influence multiplier `topology_influence × alignment`
/// (the product is capped, not the influence alone). Staying below 1 leaves at
/// least 1% of a candidate's gap to its influencer, so a re-scored key never
/// reaches the influencer's error and a zero-error rival can never be
/// out-pulled (§6.4 mechanism 1). §6.1's seed factor reuses the same value.
const INFLUENCE_CAP: f32 = 0.99;

/// Parameters controlling [`LoopMesh::join_triangles`].
///
/// Mirrors the operator's BMOP slot set described in
/// `bmesh-guides/operators/JOIN_TRIANGLES.md` §1. Both angle thresholds
/// default to `π` (gate disabled); the bool gates default to `false`;
/// `topology_influence` defaults to `0` (pure quad-quality order).
#[derive(Clone, Copy)]
pub struct JoinTrianglesParams {
    /// §4.1 — reject an edge carrying the seam flag.
    pub cmp_seam: bool,
    /// §4.1 — reject an edge that is not smooth (the sharp / hard edge).
    pub cmp_sharp: bool,
    /// §4.1 — reject an edge whose two triangles carry different materials.
    pub cmp_materials: bool,
    /// §4.2 — reject an edge that is a UV-island boundary.
    pub cmp_uvs: bool,
    /// §4.2 — reject an edge that is a vertex-colour-island boundary.
    pub cmp_vcols: bool,
    /// §4.3 — fold gate. When below `π`, reject an edge whose two triangles'
    /// face normals diverge by more than this angle (radians). At `π` disabled.
    pub angle_face_threshold: f32,
    /// §4.4 — shape gate. When below `π`, reject an edge whose resulting quad
    /// would deviate from a rectangle at any corner by more than this angle, or
    /// whose quad would be flipped (self-overlapping). At `π` disabled.
    pub angle_shape_threshold: f32,
    /// §6 — grid-flow re-prioritisation strength (0–2). At `0` (default) the
    /// merge order is pure quad-quality (§5.1). When non-zero, pre-existing and
    /// freshly-merged good quads discount their grid-continuing neighbour
    /// candidate edges so the merge front flows into existing grid topology; a
    /// purely *ordering* heuristic that can flip which contested candidate wins.
    pub topology_influence: f32,
    /// §7 — output-selection control. When `false` (default) the result's
    /// `joined` carries the merged quads; when `true` it instead reports the
    /// input triangles that were *not* merged in `unmerged`.
    pub deselect_joined: bool,
}

impl Default for JoinTrianglesParams {
    fn default() -> Self {
        Self {
            cmp_seam: false,
            cmp_sharp: false,
            cmp_materials: false,
            cmp_uvs: false,
            cmp_vcols: false,
            angle_face_threshold: PI,
            angle_shape_threshold: PI,
            topology_influence: 0.0,
            deselect_joined: false,
        }
    }
}

/// Outcome of [`LoopMesh::join_triangles`] (`JOIN_TRIANGLES.md` §7).
///
/// `joined` lists the merged quads produced by the sweep (the default
/// `faces.out` content). `unmerged` lists the input triangles that survived
/// un-merged (the `deselect_joined` content). Both are always populated so a
/// caller can read either regardless of the `deselect_joined` flag; the flag
/// only changes which set BMesh's `faces.out` slot would report.
#[derive(Clone, PartialEq, Eq, Debug, Default)]
pub struct JoinTrianglesResult {
    pub joined: Vec<FaceKey>,
    pub unmerged: Vec<FaceKey>,
}

/// One queued candidate edge in the merge heap, ordered ascending by `error`
/// (best-quad-first, §5.1). `insertion_order` breaks error ties by the edge's
/// mesh-iteration order (§8), the deterministic tiebreak BMesh's queue uses.
#[derive(Copy, Clone)]
struct Candidate {
    error: f32,
    insertion_order: u32,
    edge: EdgeKey,
}

impl PartialEq for Candidate {
    fn eq(&self, other: &Self) -> bool {
        self.cmp(other) == std::cmp::Ordering::Equal
    }
}
impl Eq for Candidate {}
impl PartialOrd for Candidate {
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(other))
    }
}
impl Ord for Candidate {
    fn cmp(&self, other: &Self) -> std::cmp::Ordering {
        // `BinaryHeap` is a max-heap; invert so the lowest error pops first,
        // and the earlier insertion order wins an error tie.
        other
            .error
            .total_cmp(&self.error)
            .then(other.insertion_order.cmp(&self.insertion_order))
    }
}

/// One loop's stored value on a §4.2 island-gate layer, compared per component.
#[derive(Clone, Copy, PartialEq)]
enum LoopCdValue {
    Float([f32; 4]),
    Byte([u8; 4]),
}

/// The precomputed delimit-gate configuration for one operator run (§4).
struct DelimitConfig {
    cmp_seam: bool,
    cmp_sharp: bool,
    cmp_materials: bool,
    cmp_uvs: bool,
    cmp_vcols: bool,
    /// `Some(cos θ)` when the §4.3 fold gate is active (`angle_face_threshold <
    /// π`); `None` when disabled.
    angle_face_cos: Option<f32>,
    /// `Some(θ)` when the §4.4 shape gate is active; `None` when disabled.
    angle_shape_threshold: Option<f32>,
    /// The UV (Vec2) loop layers consulted by the §4.2 `cmp_uvs` gate.
    uv_layers: Vec<crate::loopmesh::ElementAttributeKey>,
    /// The colour loop layers consulted by the §4.2 `cmp_vcols` gate: every
    /// float-colour (Vec4) and byte-colour (Vec4U8) layer, keyed on storage
    /// alone so a byte layer without the colour role is still consulted.
    vcol_layers: Vec<crate::loopmesh::ElementAttributeKey>,
    /// The resolved per-face `material_index` layer key consulted by the §4.1
    /// `cmp_materials` gate, resolved once per run (mirroring `uv_layers` /
    /// `vcol_layers`) so the per-edge check needs no descriptor scan. `None`
    /// when `cmp_materials` is off or no material layer exists — in the latter
    /// case every face reads as the default `0`.
    material_layer: Option<crate::loopmesh::ElementAttributeKey>,
    /// The resolved per-edge `seam` layer key consulted by the §4.1 `cmp_seam`
    /// gate, resolved once per run (mirroring `material_layer`) so the per-edge
    /// check needs no descriptor scan. `None` when `cmp_seam` is off or no seam
    /// layer exists — in the latter case every edge reads as "no seam".
    seam_layer: Option<crate::loopmesh::ElementAttributeKey>,
    /// The resolved per-edge `sharp` layer key consulted by the §4.1 `cmp_sharp`
    /// gate, resolved once per run (mirroring `seam_layer`) so the per-edge check
    /// needs no descriptor scan. `None` when `cmp_sharp` is off or no sharp layer
    /// exists — in the latter case every edge reads as **smooth** (not sharp), so
    /// the gate does not fire by default.
    sharp_layer: Option<crate::loopmesh::ElementAttributeKey>,
}

/// The per-face attribute layer name carrying each face's material index, the
/// convention the §4.1 `cmp_materials` gate reads. Stored as a single-component
/// `I32` numeric layer; a face with no stored value (or no layer at all) is
/// material `0`, the default. See `bmesh-guides/operators/DISSOLVE_LIMIT.md`
/// §3 (the `MATERIAL` delimiter) and `JOIN_TRIANGLES.md` §4.1.
pub const MATERIAL_INDEX_ATTRIBUTE: &str = "material_index";

/// The per-edge attribute layer name carrying each edge's seam flag, the
/// convention the §4.1 `cmp_seam` gate reads. Stored as a single-component
/// `I32` numeric layer (mirroring the per-face material-index choice): a
/// non-zero value means "this edge is a seam", and an edge with no stored value
/// (or no layer at all) is not a seam. The per-domain boolean-attribute model
/// for persistent edge state such as seams is the one endorsed in
/// `bmesh-guides/BMESH.md` §6; see `JOIN_TRIANGLES.md` §4.1.
pub const SEAM_ATTRIBUTE: &str = "seam";

/// The per-edge attribute layer name carrying each edge's sharp (non-smooth)
/// flag, the convention the §4.1 `cmp_sharp` gate reads. Stored as a
/// single-component `I32` numeric layer (mirroring [`SEAM_ATTRIBUTE`]): a
/// non-zero value means "this edge is sharp" (the smooth shading hint is
/// cleared), and an edge with no stored value (or no layer at all) is **smooth**
/// — i.e. not sharp.
///
/// Note the polarity, pinned by `bmesh-guides/operators/JOIN_TRIANGLES.md`
/// §4.1 and `bmesh-guides/BMESH.md` §6: an edge is "sharp" precisely when
/// it is *not smooth*, and the default state of an edge is **smooth**. The
/// per-domain boolean-attribute model that endorses representing shading
/// sharpness as a `sharp_edge` attribute (rather than a smooth header bit) is the
/// one described in `BMESH.md` §6. Because the default reads as not-sharp, an
/// unset/default edge never blocks the merge under `cmp_sharp` — the same net
/// "default does not block" effect [`SEAM_ATTRIBUTE`] has, despite the inverted
/// meaning of the stored bit.
pub const SHARP_ATTRIBUTE: &str = "sharp";

impl LoopMesh {
    /// Whether `edge` carries the seam flag, or the default `false` when no
    /// per-edge seam layer exists or the edge has no stored value.
    ///
    /// The seam flag is a per-edge attribute under the [`SEAM_ATTRIBUTE`]
    /// convention; the §4.1 `cmp_seam` gate of [`LoopMesh::join_triangles`]
    /// rejects an edge that carries it.
    pub fn edge_seam(&self, edge: EdgeKey) -> bool {
        let attribs = self.edge_attribs();
        match attribs.find(&AttributeKey::custom(SEAM_ATTRIBUTE)) {
            Some(layer) => attribs.get_i32(layer, edge.as_usize()).unwrap_or(0) != 0,
            None => false,
        }
    }

    /// Set `edge`'s seam flag under the [`SEAM_ATTRIBUTE`] convention,
    /// registering the per-edge `I32` layer on first use.
    ///
    /// Idempotent in the layer: repeated calls reuse the single registered
    /// layer. Edges never assigned a value keep the default `false`.
    pub fn set_edge_seam(&mut self, edge: EdgeKey, seam: bool) {
        let key = AttributeKey::custom(SEAM_ATTRIBUTE);
        let layer = match self.edge_attribs().find(&key) {
            Some(layer) => layer,
            None => self
                .register_edge_attribute(ElementAttributeDesc::numeric(key, AttrType::I32))
                .expect("I32x1 is a supported edge attribute format"),
        };
        self.edge_attribs_mut()
            .set_i32(layer, edge.as_usize(), seam as i32);
    }

    /// Whether `edge` is **sharp** (the smooth shading hint is cleared), or the
    /// default `false` (smooth) when no per-edge sharp layer exists or the edge
    /// has no stored value.
    ///
    /// The sharp flag is a per-edge attribute under the [`SHARP_ATTRIBUTE`]
    /// convention; the §4.1 `cmp_sharp` gate of [`LoopMesh::join_triangles`]
    /// rejects an edge that is sharp (not smooth). The default state of an edge
    /// is smooth, so an unset edge reads as not-sharp and never blocks the merge.
    pub fn edge_sharp(&self, edge: EdgeKey) -> bool {
        let attribs = self.edge_attribs();
        match attribs.find(&AttributeKey::custom(SHARP_ATTRIBUTE)) {
            Some(layer) => attribs.get_i32(layer, edge.as_usize()).unwrap_or(0) != 0,
            None => false,
        }
    }

    /// Set `edge`'s sharp flag under the [`SHARP_ATTRIBUTE`] convention,
    /// registering the per-edge `I32` layer on first use. Setting `true` marks
    /// the edge sharp (not smooth); setting `false` marks it smooth.
    ///
    /// Idempotent in the layer: repeated calls reuse the single registered
    /// layer. Edges never assigned a value keep the default `false` (smooth).
    pub fn set_edge_sharp(&mut self, edge: EdgeKey, sharp: bool) {
        let key = AttributeKey::custom(SHARP_ATTRIBUTE);
        let layer = match self.edge_attribs().find(&key) {
            Some(layer) => layer,
            None => self
                .register_edge_attribute(ElementAttributeDesc::numeric(key, AttrType::I32))
                .expect("I32x1 is a supported edge attribute format"),
        };
        self.edge_attribs_mut()
            .set_i32(layer, edge.as_usize(), sharp as i32);
    }

    /// The material index assigned to `face`, or the default `0` when no
    /// per-face material layer exists or the face has no stored value.
    ///
    /// The material index is a per-face integer attribute under the
    /// [`MATERIAL_INDEX_ATTRIBUTE`] convention; the §4.1 `cmp_materials` gate of
    /// [`LoopMesh::join_triangles`] rejects an edge whose two faces disagree on
    /// this value.
    pub fn face_material_index(&self, face: FaceKey) -> i32 {
        let attribs = self.face_attribs();
        match attribs.find(&AttributeKey::custom(MATERIAL_INDEX_ATTRIBUTE)) {
            Some(layer) => attribs.get_i32(layer, face.as_usize()).unwrap_or(0),
            None => 0,
        }
    }

    /// Assign `face`'s material index under the [`MATERIAL_INDEX_ATTRIBUTE`]
    /// convention, registering the per-face `I32` layer on first use.
    ///
    /// Idempotent in the layer: repeated calls reuse the single registered
    /// layer. Faces never assigned a value keep the default `0`.
    pub fn set_face_material_index(&mut self, face: FaceKey, index: i32) {
        let key = AttributeKey::custom(MATERIAL_INDEX_ATTRIBUTE);
        let layer = match self.face_attribs().find(&key) {
            Some(layer) => layer,
            None => self
                .register_face_attribute(ElementAttributeDesc::numeric(key, AttrType::I32))
                .expect("I32x1 is a supported face attribute format"),
        };
        self.face_attribs_mut()
            .set_i32(layer, face.as_usize(), index);
    }

    /// Merge adjacent input triangles back into quads.
    ///
    /// Implements `bmesh-guides/operators/JOIN_TRIANGLES.md`:
    ///
    /// - **§3.1** — tag every input face that is a triangle; non-triangles are
    ///   ignored.
    /// - **§3.2 / §3.3** — gather every manifold edge whose two faces are both
    ///   input triangles and which passes every enabled delimit gate (§4),
    ///   scoring each by the §5.1 quad-error of the quad it would produce.
    /// - **§5.2 / §5.3** — pop the best-quad-first candidate and merge its two
    ///   triangles via the JFKE primitive ([`LoopMesh::faces_join`],
    ///   `RADIAL_EDGE_STRUCTURE.md` §8.4); a candidate whose triangle was
    ///   already consumed by an earlier merge is declined (stale-skip).
    /// - **§4** — the delimit gates: flag/material (§4.1), customdata-island
    ///   (§4.2), fold-angle (§4.3), quad-shape/sliver (§4.4).
    /// - **§7** — the output: by default the merged quads; with
    ///   `deselect_joined`, the un-merged input triangles.
    ///
    /// The §4.2 UV / vertex-colour island gates read loop customdata, which
    /// loopmesh stores directly. The §4.1 material gate reads the per-face
    /// material attribute layer ([`LoopMesh::face_material_index`] /
    /// [`LoopMesh::set_face_material_index`]). The §4.1 seam gate reads the
    /// per-edge seam attribute layer ([`LoopMesh::edge_seam`] /
    /// [`LoopMesh::set_edge_seam`]). The §4.1 sharp gate reads the per-edge sharp
    /// attribute layer ([`LoopMesh::edge_sharp`] / [`LoopMesh::set_edge_sharp`]);
    /// an edge is sharp when it is *not smooth*, and the default state is smooth,
    /// so an unset edge never blocks the merge.
    ///
    /// - **§6** — when `topology_influence` is non-zero, pre-existing input
    ///   quads (§6.1) and each freshly-merged quad (§6.2) discount their
    ///   grid-continuing neighbour candidate edges (§6.3), reordering the heap
    ///   so the merge front flows into existing grid topology. At `0` (default)
    ///   none of §6 runs and the order is pure §5.1 quality.
    ///
    /// Reads the stored face normals as they are, so the caller must have
    /// refreshed them (e.g. `mesh_normals_update`): a freshly built mesh stores
    /// zero normals.
    pub fn join_triangles(
        &mut self,
        faces: &[FaceKey],
        params: JoinTrianglesParams,
    ) -> JoinTrianglesResult {
        self.run_operator_refreshing_normals(|mesh| mesh.join_triangles_body(faces, params))
    }

    fn join_triangles_body(
        &mut self,
        faces: &[FaceKey],
        params: JoinTrianglesParams,
    ) -> JoinTrianglesResult {
        let delimit = self.join_triangles_build_delimit(&params);

        // §3.1 — tag the input triangles. A pushed op-flag layer that vanishes
        // when the operator returns.
        let input_tag = self.push_face_op_flag_layer();
        const INPUT_BIT: u8 = 0;
        const SEEDED_BIT: u8 = 1;
        for &face in faces {
            if self.faces.try_get(face).is_some() && self.face_len(face) == 3 {
                self.face_op_flag_set(input_tag, face, INPUT_BIT);
            }
        }

        let influence_active = params.topology_influence != 0.0;

        // §3.2 — gather candidate edges into the merge heap. When §6 is active
        // we also keep an edge→error map of the *authoritative* score for each
        // queued candidate; a re-score (§6.3) lowers that score and pushes a
        // fresh heap entry, and a stale (superseded) entry is dropped on pop.
        let mut heap: BinaryHeap<Candidate> = BinaryHeap::new();
        let mut current_error: std::collections::HashMap<EdgeKey, (f32, u32)> =
            std::collections::HashMap::new();
        let mut insertion_order: u32 = 0;
        {
            let mut edge_iter = self.mesh_edges();
            while let Some(edge) = edge_iter.next(self) {
                if let Some((face_a, face_b)) =
                    self.join_triangles_edge_tri_pair(edge, input_tag, INPUT_BIT)
                {
                    if self.join_triangles_is_delimit(edge, face_a, face_b, &delimit) {
                        continue;
                    }
                    let corners = self.join_triangles_quad_corners(edge);
                    let error = join_triangles_quad_error(&corners);
                    heap.push(Candidate {
                        error,
                        insertion_order,
                        edge,
                    });
                    if influence_active {
                        current_error.insert(edge, (error, insertion_order));
                    }
                    insertion_order += 1;
                }
            }
        }

        // §6.1 — seed the influence from the pre-existing quads in `faces`,
        // before any merge. The slot is a set (§8), so a quad listed twice
        // seeds once.
        if influence_active && !heap.is_empty() {
            let seed_factor = join_triangles_seed_error_factor(params.topology_influence);
            for &face in faces {
                if self.faces.try_get(face).is_some()
                    && self.face_len(face) == 4
                    && !self.face_op_flag_test(input_tag, face, SEEDED_BIT)
                {
                    self.face_op_flag_set(input_tag, face, SEEDED_BIT);
                    let seed_error =
                        join_triangles_quad_error(&self.join_triangles_quad_corners_of_face(face))
                            * seed_factor;
                    self.join_triangles_reprioritise_quad(
                        face,
                        self.face_normal(face),
                        seed_error,
                        params.topology_influence,
                        &mut heap,
                        &mut current_error,
                    );
                }
            }
        }

        // §5.2 — greedy pop-and-merge.
        let mut joined: Vec<FaceKey> = Vec::new();
        while let Some(candidate) = heap.pop() {
            // §6 lazy-deletion: skip an entry whose score has since been
            // superseded by a lower re-scored entry for the same edge.
            if influence_active {
                match current_error.get(&candidate.edge) {
                    Some(&(error, order))
                        if error == candidate.error && order == candidate.insertion_order => {}
                    _ => continue,
                }
            }
            if let Some(quad) = self.join_triangles_try_merge(candidate.edge) {
                joined.push(quad);
                if influence_active {
                    current_error.remove(&candidate.edge);
                    // §6.2 — the quad passes on the key it was popped with, so a
                    // discount carries forward along the grid front.
                    self.join_triangles_reprioritise_quad(
                        quad,
                        self.face_normal(quad),
                        candidate.error,
                        params.topology_influence,
                        &mut heap,
                        &mut current_error,
                    );
                }
            } else if influence_active {
                current_error.remove(&candidate.edge);
            }
        }

        // §7 — the un-merged input triangles are the input faces that are still
        // live triangles after the sweep. The slot is a set (§8), so a face
        // that appears more than once in `faces` is reported once: the still-set
        // INPUT tag doubles as the "not yet recorded" marker, cleared on record.
        let mut unmerged: Vec<FaceKey> = Vec::new();
        for &face in faces {
            if self.faces.try_get(face).is_some()
                && self.face_len(face) == 3
                && self.face_op_flag_test(input_tag, face, INPUT_BIT)
            {
                unmerged.push(face);
                self.face_op_flag_clear(input_tag, face, INPUT_BIT);
            }
        }

        self.pop_face_op_flag_layer(input_tag);
        JoinTrianglesResult { joined, unmerged }
    }

    /// §4 — assemble the gate configuration once per run, resolving the angle
    /// thresholds to their active forms and collecting the loop layers the
    /// customdata-island gates consult.
    fn join_triangles_build_delimit(&self, params: &JoinTrianglesParams) -> DelimitConfig {
        let angle_face_cos = if params.angle_face_threshold < PI {
            Some(params.angle_face_threshold.cos())
        } else {
            None
        };
        let angle_shape_threshold = if params.angle_shape_threshold < PI {
            Some(params.angle_shape_threshold)
        } else {
            None
        };

        let attribs = self.loop_attribs();
        let uv_layers: Vec<crate::loopmesh::ElementAttributeKey> = if params.cmp_uvs {
            attribs
                .iter_descriptors()
                .filter(|(key, _)| {
                    matches!(
                        attribs.storage_of(*key),
                        Some(crate::loopmesh::AttributeStorage::Vec2(_))
                    )
                })
                .map(|(key, _)| key)
                .collect()
        } else {
            Vec::new()
        };
        let vcol_layers: Vec<crate::loopmesh::ElementAttributeKey> = if params.cmp_vcols {
            attribs
                .iter_descriptors()
                .filter(|(key, _)| {
                    matches!(
                        attribs.storage_of(*key),
                        Some(
                            crate::loopmesh::AttributeStorage::Vec4(_)
                                | crate::loopmesh::AttributeStorage::Vec4U8(_)
                        )
                    )
                })
                .map(|(key, _)| key)
                .collect()
        } else {
            Vec::new()
        };

        let material_layer = if params.cmp_materials {
            self.face_attribs()
                .find(&AttributeKey::custom(MATERIAL_INDEX_ATTRIBUTE))
        } else {
            None
        };

        let seam_layer = if params.cmp_seam {
            self.edge_attribs()
                .find(&AttributeKey::custom(SEAM_ATTRIBUTE))
        } else {
            None
        };

        let sharp_layer = if params.cmp_sharp {
            self.edge_attribs()
                .find(&AttributeKey::custom(SHARP_ATTRIBUTE))
        } else {
            None
        };

        DelimitConfig {
            cmp_seam: params.cmp_seam,
            cmp_sharp: params.cmp_sharp,
            cmp_materials: params.cmp_materials,
            cmp_uvs: params.cmp_uvs,
            cmp_vcols: params.cmp_vcols,
            angle_face_cos,
            angle_shape_threshold,
            uv_layers,
            vcol_layers,
            material_layer,
            seam_layer,
            sharp_layer,
        }
    }

    /// §3.2 — the two distinct faces flanking a manifold `edge`, returned only
    /// when both are INPUT-tagged triangles. `None` for boundary / non-manifold
    /// edges or when either face is not a tagged triangle.
    fn join_triangles_edge_tri_pair(
        &self,
        edge: EdgeKey,
        input_tag: crate::op_flags::FaceOpFlagLayer,
        input_bit: u8,
    ) -> Option<(FaceKey, FaceKey)> {
        let mut radial = self.radial_loops(edge);
        let head = radial.next(self)?;
        let second = radial.next(self)?;
        if radial.next(self).is_some() {
            return None;
        }
        let head_face = self.loops.get(head).face;
        let second_face = self.loops.get(second).face;
        if head_face == second_face {
            return None;
        }
        if !self.face_op_flag_test(input_tag, head_face, input_bit)
            || !self.face_op_flag_test(input_tag, second_face, input_bit)
        {
            return None;
        }
        Some((head_face, second_face))
    }

    /// §3.3 — the four corners of the quad a merge across `edge` would produce,
    /// read off the radial-edge structure without performing the merge. The
    /// quad winds: `edge.start → opposite-tri apex → edge.end → own-tri apex`.
    fn join_triangles_quad_corners(&self, edge: EdgeKey) -> [Vec3; 4] {
        let loop_a = self
            .edge_radial_entry(edge)
            .expect("manifold edge has a loop");
        let loop_op = self.loop_radial_next(loop_a);

        let start = self.loops.get(loop_a).vertex;
        let opposite_apex = self.loops.get(self.loop_prev(loop_op)).vertex;
        let end = self.loops.get(self.loop_next(loop_a)).vertex;
        let own_apex = self.loops.get(self.loop_prev(loop_a)).vertex;

        [
            self.vertices.get(start).position,
            self.vertices.get(opposite_apex).position,
            self.vertices.get(end).position,
            self.vertices.get(own_apex).position,
        ]
    }

    /// §4 — true when `edge` fails any enabled delimit gate; checked in §4.1 →
    /// §4.4 order, short-circuiting on the first failure.
    fn join_triangles_is_delimit(
        &self,
        edge: EdgeKey,
        face_a: FaceKey,
        face_b: FaceKey,
        delimit: &DelimitConfig,
    ) -> bool {
        // §4.1 — flag and material gates.
        if delimit.cmp_seam && self.join_triangles_edge_is_seam_cached(delimit.seam_layer, edge) {
            return true;
        }
        if delimit.cmp_sharp && self.join_triangles_edge_is_sharp_cached(delimit.sharp_layer, edge)
        {
            return true;
        }
        if delimit.cmp_materials
            && self.join_triangles_face_material_cached(delimit.material_layer, face_a)
                != self.join_triangles_face_material_cached(delimit.material_layer, face_b)
        {
            return true;
        }

        // §4.2 — customdata-island gates.
        if delimit.cmp_uvs && !self.join_triangles_edge_loop_cd_contiguous(edge, &delimit.uv_layers)
        {
            return true;
        }
        if delimit.cmp_vcols
            && !self.join_triangles_edge_loop_cd_contiguous(edge, &delimit.vcol_layers)
        {
            return true;
        }

        // §4.3 — fold gate.
        if let Some(angle_face_cos) = delimit.angle_face_cos {
            let normal_a = self.faces.get(face_a).normal;
            let normal_b = self.faces.get(face_b).normal;
            if normal_a.dot(normal_b) < angle_face_cos {
                return true;
            }
        }

        // §4.4 — shape gate (flipped quad or corner deviation).
        if let Some(threshold) = delimit.angle_shape_threshold {
            let corners = self.join_triangles_quad_corners(edge);
            if join_triangles_quad_is_flipped(&corners)
                || join_triangles_quad_corner_deviation_exceeds(&corners, threshold)
            {
                return true;
            }
        }

        false
    }

    /// §4.2 — true when `edge` is loop-CD contiguous across *every* given loop
    /// layer: each layer's per-loop value agrees at both shared endpoints
    /// across the edge's two flanking faces. A mismatch on any layer at either
    /// endpoint is an island boundary (returns `false`). With no layers the
    /// edge is trivially contiguous.
    ///
    /// The two flanking loops `la`, `lb` each run from their `.vertex` to
    /// `loop_next(.).vertex`; the loop↔edge invariant
    /// (`RADIAL_EDGE_STRUCTURE.md` §5.1) makes those the edge's two endpoints.
    /// Corners pair by shared endpoint vertex.
    fn join_triangles_edge_loop_cd_contiguous(
        &self,
        edge: EdgeKey,
        layers: &[crate::loopmesh::ElementAttributeKey],
    ) -> bool {
        if layers.is_empty() {
            return true;
        }
        let mut radial = self.radial_loops(edge);
        let Some(loop_a) = radial.next(self) else {
            return true;
        };
        let Some(loop_b) = radial.next(self) else {
            return true;
        };

        let a_start = loop_a;
        let a_end = self.loop_next(loop_a);
        let b_start = loop_b;
        let b_end = self.loop_next(loop_b);

        let vertex_a = self.loops.get(a_start).vertex;
        let (b_at_a_start, b_at_a_end) = if self.loops.get(b_start).vertex == vertex_a {
            (b_start, b_end)
        } else {
            (b_end, b_start)
        };

        for &layer in layers {
            if self.join_triangles_loop_cd(layer, a_start)
                != self.join_triangles_loop_cd(layer, b_at_a_start)
                || self.join_triangles_loop_cd(layer, a_end)
                    != self.join_triangles_loop_cd(layer, b_at_a_end)
            {
                return false;
            }
        }
        true
    }

    /// Read a loop's value from a Vec2, Vec4 or Vec4U8 loop layer for the §4.2
    /// contiguity comparison. Exact per-component equality of the stored
    /// values, matching the dissolve-family island predicate; bytes are kept
    /// as bytes so the comparison never goes through a lossy conversion.
    fn join_triangles_loop_cd(
        &self,
        layer: crate::loopmesh::ElementAttributeKey,
        loop_key: LoopKey,
    ) -> LoopCdValue {
        let attribs = self.loop_attribs();
        let slot = loop_key.as_usize();
        if let Some(uv) = attribs.get_vec2(layer, slot) {
            return LoopCdValue::Float([uv[0], uv[1], 0.0, 0.0]);
        }
        if let Some(col) = attribs.get_vec4(layer, slot) {
            return LoopCdValue::Float(col);
        }
        if let Some(bytes) = attribs.get_vec4u8(layer, slot) {
            return LoopCdValue::Byte(bytes);
        }
        LoopCdValue::Float([0.0; 4])
    }

    /// §5.4 — merge the two triangles flanking `edge` into one quad through the
    /// pairwise composed join, or `None` when either side is no longer a
    /// triangle (a stale candidate whose triangle was already consumed, §5.3).
    /// The entry triangle goes first, so the quad copies its per-face data and
    /// its stored normal, which §6.3 then reads unrecomputed.
    fn join_triangles_try_merge(&mut self, edge: EdgeKey) -> Option<FaceKey> {
        if self.edges.try_get(edge).is_none() {
            return None;
        }
        // The walk is entry-seeded (§6.2), so `entry` is the edge's radial entry
        // and `other` its successor.
        let mut radial = self.radial_loops(edge);
        let entry = radial.next(self)?;
        let other = radial.next(self)?;
        if radial.next(self).is_some() {
            return None;
        }
        let face_a = self.loops.get(entry).face;
        let face_b = self.loops.get(other).face;
        if face_a == face_b {
            return None;
        }
        if self.face_len(face_a) != 3 || self.face_len(face_b) != 3 {
            return None;
        }
        self.faces_join(&[face_a, face_b])
    }

    /// §4.1 — whether `edge` carries the seam flag, read through the layer key
    /// resolved once per run in [`Self::join_triangles_build_delimit`]. A `None`
    /// key (no seam layer registered) or an edge with no stored value reports
    /// the default `false`, so the `cmp_seam` gate only fires on a genuinely
    /// seam-flagged edge. This is the hot-path equivalent of the public
    /// [`LoopMesh::edge_seam`], avoiding the per-call descriptor scan and
    /// `AttributeKey` allocation that accessor performs.
    fn join_triangles_edge_is_seam_cached(
        &self,
        seam_layer: Option<crate::loopmesh::ElementAttributeKey>,
        edge: EdgeKey,
    ) -> bool {
        match seam_layer {
            Some(layer) => {
                self.edge_attribs()
                    .get_i32(layer, edge.as_usize())
                    .unwrap_or(0)
                    != 0
            }
            None => false,
        }
    }

    /// §4.1 — whether `edge` is sharp (the smooth bit cleared), read through the
    /// layer key resolved once per run in [`Self::join_triangles_build_delimit`].
    /// A `None` key (no sharp layer registered) or an edge with no stored value
    /// reports the default `false` (smooth), so the `cmp_sharp` gate only fires
    /// on a genuinely sharp edge and never blocks the merge by default. This is
    /// the hot-path equivalent of the public [`LoopMesh::edge_sharp`], avoiding
    /// the per-call descriptor scan and `AttributeKey` allocation that accessor
    /// performs.
    fn join_triangles_edge_is_sharp_cached(
        &self,
        sharp_layer: Option<crate::loopmesh::ElementAttributeKey>,
        edge: EdgeKey,
    ) -> bool {
        match sharp_layer {
            Some(layer) => {
                self.edge_attribs()
                    .get_i32(layer, edge.as_usize())
                    .unwrap_or(0)
                    != 0
            }
            None => false,
        }
    }

    /// §4.1 — the face's material index, read through the layer key resolved
    /// once per run in [`Self::join_triangles_build_delimit`]. A `None` key (no
    /// material layer registered) or a face with no stored value reports the
    /// default `0`, so the `cmp_materials` gate only fires when two adjacent
    /// faces carry *different* indices. This is the hot-path equivalent of the
    /// public [`LoopMesh::face_material_index`], avoiding the per-call
    /// descriptor scan and `AttributeKey` allocation that accessor performs.
    fn join_triangles_face_material_cached(
        &self,
        material_layer: Option<crate::loopmesh::ElementAttributeKey>,
        face: FaceKey,
    ) -> i32 {
        match material_layer {
            Some(layer) => self
                .face_attribs()
                .get_i32(layer, face.as_usize())
                .unwrap_or(0),
            None => 0,
        }
    }

    /// §6.2 / §6.3 — re-score `quad`'s neighbourhood toward `influencer_error`
    /// (the seed error in §6.1, the popped key in §6.2).
    ///
    /// Each perimeter edge of `quad` with a triangle beyond it is a hinge; that
    /// triangle's other two edges are targets when a triangle lies beyond them
    /// too. Targets are not de-duplicated: an edge reached through two hinges is
    /// re-scored twice, each time from its current key, so discounts compound.
    /// `quad_normal` is the quad's stored normal, which §6.3's unfolding aligns
    /// the candidate against.
    ///
    /// At most eight targets per quad (§10), walked with lending iterators so
    /// the re-score allocates nothing beyond the heap entries it pushes.
    fn join_triangles_reprioritise_quad(
        &self,
        quad: FaceKey,
        quad_normal: Vec3,
        influencer_error: f32,
        topology_influence: f32,
        heap: &mut BinaryHeap<Candidate>,
        current_error: &mut std::collections::HashMap<EdgeKey, (f32, u32)>,
    ) {
        let quad_corners = self.join_triangles_quad_corners_of_face(quad);
        let mut quad_loops = self.face_loops(quad);
        while let Some(quad_loop) = quad_loops.next(self) {
            let hinge = self.loop_edge(quad_loop);
            let Some(triangle_hinge_loop) = self.join_triangles_other_loop(hinge, quad) else {
                continue;
            };
            let triangle = self.loops.get(triangle_hinge_loop).face;
            if self.face_len(triangle) != 3 {
                continue;
            }
            // The edge behind the hinge corner first, then the one ahead (§6.2).
            for target in [
                self.loop_edge(self.loop_prev(triangle_hinge_loop)),
                self.loop_edge(self.loop_next(triangle_hinge_loop)),
            ] {
                let Some(far_face) = self.join_triangles_edge_other_face(target, triangle) else {
                    continue;
                };
                if self.face_len(far_face) != 3 {
                    continue;
                }
                let Some(&(target_error, target_order)) = current_error.get(&target) else {
                    continue; // never queued, gated out, or already popped
                };
                if influencer_error >= target_error {
                    continue; // equal errors would leave the key unchanged anyway
                }
                let alignment =
                    self.join_triangles_hinged_alignment(&quad_corners, quad_normal, hinge, target);
                let rescored = join_triangles_rescored_error(
                    target_error,
                    influencer_error,
                    topology_influence,
                    alignment,
                );
                if rescored != target_error {
                    current_error.insert(target, (rescored, target_order));
                    heap.push(Candidate {
                        error: rescored,
                        insertion_order: target_order,
                        edge: target,
                    });
                }
            }
        }
    }

    /// The face on the radial-opposite side of a manifold `edge` from `face`,
    /// or `None` when the edge is not shared by exactly two distinct faces.
    fn join_triangles_edge_other_face(&self, edge: EdgeKey, face: FaceKey) -> Option<FaceKey> {
        self.join_triangles_other_loop(edge, face)
            .map(|loop_key| self.loops.get(loop_key).face)
    }

    /// The loop on a manifold `edge` belonging to the face other than `face`,
    /// or `None` when the edge is not shared by exactly two distinct faces.
    fn join_triangles_other_loop(&self, edge: EdgeKey, face: FaceKey) -> Option<LoopKey> {
        let mut radial = self.radial_loops(edge);
        let first = radial.next(self)?;
        let second = radial.next(self)?;
        if radial.next(self).is_some() {
            return None;
        }
        let face_a = self.loops.get(first).face;
        let face_b = self.loops.get(second).face;
        if face_a == face_b {
            None
        } else if face_a == face {
            Some(second)
        } else if face_b == face {
            Some(first)
        } else {
            None
        }
    }

    /// §6.3 alignment of the quad a merge across `target` would build with the
    /// influencing quad, measured after unfolding the candidate about `hinge`
    /// into the influencer's plane, so a natural fold across the hinge costs
    /// nothing. `influencer_corners` run from the influencer's first loop and
    /// the candidate's corners follow §3.3.
    ///
    /// Returns `0.0` when `target` has no quad to reconstruct: the edge is dead
    /// or has no radial entry.
    fn join_triangles_hinged_alignment(
        &self,
        influencer_corners: &[Vec3; 4],
        influencer_normal: Vec3,
        hinge: EdgeKey,
        target: EdgeKey,
    ) -> f32 {
        let Some(candidate_verts) = self.join_triangles_quad_corners_verts(target) else {
            return 0.0;
        };
        let mut candidate_corners =
            candidate_verts.map(|vertex| self.vertices.get(vertex).position);
        let [hinge_start, hinge_end] = self.edges.get(hinge).vertices;
        let hinge_point = self.vertices.get(hinge_start).position;
        let hinge_direction =
            (self.vertices.get(hinge_end).position - hinge_point).normalize_or_zero();
        if hinge_direction != Vec3::ZERO {
            let candidate_normal = (candidate_corners[0] - candidate_corners[2])
                .cross(candidate_corners[1] - candidate_corners[3])
                .normalize_or_zero();
            let unfold = glam::Quat::from_axis_angle(
                hinge_direction,
                join_triangles_signed_angle_about(
                    hinge_direction,
                    candidate_normal,
                    influencer_normal,
                ),
            );
            // The hinge's own corners lie on the rotation line and stay put.
            for corner in &mut candidate_corners {
                *corner = hinge_point + unfold * (*corner - hinge_point);
            }
        }
        join_triangles_edge_alignment(influencer_corners, &candidate_corners)
    }

    /// §3.3 corner reconstruction returning the four corner *vertices* (cycle
    /// order) of the quad a merge across `edge` would build, or `None` when the
    /// edge is no longer manifold (a post-merge §6.2 re-score may reach an edge
    /// whose radial cycle has changed). Mirrors the graceful non-manifold path
    /// of [`Self::join_triangles_edge_other_face`].
    fn join_triangles_quad_corners_verts(&self, edge: EdgeKey) -> Option<[VertexKey; 4]> {
        self.edges.try_get(edge)?;
        let loop_a = self.edge_radial_entry(edge)?;
        let loop_op = self.loop_radial_next(loop_a);
        Some([
            self.loops.get(loop_a).vertex,
            self.loops.get(self.loop_prev(loop_op)).vertex,
            self.loops.get(self.loop_next(loop_a)).vertex,
            self.loops.get(self.loop_prev(loop_a)).vertex,
        ])
    }

    /// The four corner positions of an existing quad `face` in cycle order, for
    /// scoring its §5.1 quad-error as an influence seed (§6.1 / §6.2).
    fn join_triangles_quad_corners_of_face(&self, face: FaceKey) -> [Vec3; 4] {
        let mut positions = [Vec3::ZERO; 4];
        let mut loops = self.face_loops(face);
        let mut index = 0;
        while let Some(loop_key) = loops.next(self) {
            if index < 4 {
                positions[index] = self.vertices.get(self.loops.get(loop_key).vertex).position;
            }
            index += 1;
        }
        positions
    }
}

/// §5.1 — the quad-error join-quality measure: the sum of the non-planarity,
/// non-rectangularity, and concavity terms. Lower is a better quad and merges
/// first.
fn join_triangles_quad_error(quad: &[Vec3; 4]) -> f32 {
    join_triangles_planarity_term(quad)
        + join_triangles_rectangularity_term(quad)
        + join_triangles_concavity_term(quad)
}

/// §5.1 term 1 — non-planarity. The quad is split along each diagonal into two
/// triangles; the angle between the two triangle normals is measured per
/// diagonal, the two summed, and normalised by 2π. A flat quad contributes 0;
/// normals that match within `NORMAL_EPS` contribute 0 for that split.
fn join_triangles_planarity_term(quad: &[Vec3; 4]) -> f32 {
    let [v1, v2, v3, v4] = *quad;
    let split_angle = |a: Vec3, b: Vec3, c: Vec3, d: Vec3, e: Vec3, f: Vec3| -> f32 {
        let normal_first = (b - a).cross(c - a);
        let normal_second = (e - d).cross(f - d);
        if (normal_first - normal_second).length_squared() < NORMAL_EPS {
            return 0.0;
        }
        normal_first.angle_between(normal_second)
    };
    // Diagonal v1–v3: triangles (v1,v2,v3) and (v1,v3,v4).
    let diagonal_a = split_angle(v1, v2, v3, v1, v3, v4);
    // Diagonal v2–v4: triangles (v2,v3,v4) and (v2,v4,v1).
    let diagonal_b = split_angle(v2, v3, v4, v2, v4, v1);
    (diagonal_a + diagonal_b) / (2.0 * PI)
}

/// §5.1 term 2 — non-rectangularity. The four perimeter edge directions are
/// taken as unit vectors; at each corner the angle between successive
/// directions is compared to π/2; the four absolute deviations are summed and
/// normalised by 2π. Four right-angle corners contribute 0.
fn join_triangles_rectangularity_term(quad: &[Vec3; 4]) -> f32 {
    let directions = join_triangles_perimeter_directions(quad);
    let mut total = 0.0f32;
    for corner in 0..4 {
        // At each corner the incoming edge reversed meets the outgoing edge.
        let incoming = -directions[(corner + 3) % 4];
        let outgoing = directions[corner];
        let angle = incoming.angle_between(outgoing);
        total += (angle - std::f32::consts::FRAC_PI_2).abs();
    }
    total / (2.0 * PI)
}

/// §5.1 term 3 — concavity (area imbalance). The quad is triangulated both ways;
/// the total area of each pairing is computed; the term is `1 − area_min /
/// area_max` (or `1` when the larger area is zero). A balanced convex quad
/// contributes near 0; a lopsided concave one near 1.
fn join_triangles_concavity_term(quad: &[Vec3; 4]) -> f32 {
    let [v1, v2, v3, v4] = *quad;
    let area = |a: Vec3, b: Vec3, c: Vec3| -> f32 { (b - a).cross(c - a).length() * 0.5 };
    let pairing_a = area(v1, v2, v3) + area(v1, v3, v4);
    let pairing_b = area(v2, v3, v4) + area(v4, v1, v2);
    let (area_min, area_max) = if pairing_a <= pairing_b {
        (pairing_a, pairing_b)
    } else {
        (pairing_b, pairing_a)
    };
    if area_max <= 0.0 {
        1.0
    } else {
        1.0 - area_min / area_max
    }
}

/// The four perimeter edge directions of the quad (`v1→v2`, `v2→v3`, `v3→v4`,
/// `v4→v1`) as unit vectors. A zero-length edge yields a zero vector.
fn join_triangles_perimeter_directions(quad: &[Vec3; 4]) -> [Vec3; 4] {
    [
        (quad[1] - quad[0]).normalize_or_zero(),
        (quad[2] - quad[1]).normalize_or_zero(),
        (quad[3] - quad[2]).normalize_or_zero(),
        (quad[0] - quad[3]).normalize_or_zero(),
    ]
}

/// §4.4 item 2 — true when any of the quad's four corner angles deviates from a
/// right angle (π/2) by more than `threshold`.
fn join_triangles_quad_corner_deviation_exceeds(quad: &[Vec3; 4], threshold: f32) -> bool {
    let directions = join_triangles_perimeter_directions(quad);
    for corner in 0..4 {
        let incoming = -directions[(corner + 3) % 4];
        let outgoing = directions[corner];
        let angle = incoming.angle_between(outgoing);
        if (angle - std::f32::consts::FRAC_PI_2).abs() > threshold {
            return true;
        }
    }
    false
}

/// §4.4 item 1 — true when the quad is flipped (self-overlapping, "bow-tie").
///
/// The four corners arrive in the §3.3 winding `start → opposite-apex → end →
/// own-apex`, so `start`/`end` are the merge edge's endpoints and the other two
/// are the two source triangles' apexes. A simple quad — convex *or* concave —
/// has the two apexes on opposite sides of the shared-edge line; the two source
/// triangles then meet edge-to-edge without overlapping. A bow-tie is exactly
/// the case where both apexes fall on the *same* side: the two triangles
/// overlap and the merged perimeter crosses itself.
///
/// We read the side of each apex from the sign of `edge × (apex − start)` about
/// the same reference vector. Opposite sides give a negative dot product
/// (simple); a non-negative dot means same-side (overlap) or collinear, both of
/// which are rejected as not a valid simple quad.
fn join_triangles_quad_is_flipped(quad: &[Vec3; 4]) -> bool {
    let [start, opposite_apex, end, own_apex] = *quad;
    let edge_direction = end - start;
    let opposite_side = edge_direction.cross(opposite_apex - start);
    let own_side = edge_direction.cross(own_apex - start);
    opposite_side.dot(own_side) >= 0.0
}

/// §6.1 — the factor a pre-existing quad's §5.1 error is scaled by before it
/// seeds its neighbourhood. Above 1 below influence `1 / INFLUENCE_CAP`, so a
/// weak influence makes an existing quad count as worse than its shape; near
/// influence 2 any existing quad counts as almost perfect.
fn join_triangles_seed_error_factor(topology_influence: f32) -> f32 {
    2.0 - topology_influence * INFLUENCE_CAP
}

/// §6.3 — a candidate's key after one re-score: moved from `current_error`
/// toward `influencer_error` by the capped multiplier. The caller skips the
/// re-score when the influencer is no better than the current key.
fn join_triangles_rescored_error(
    current_error: f32,
    influencer_error: f32,
    topology_influence: f32,
    alignment: f32,
) -> f32 {
    let multiplier = (topology_influence * alignment).min(INFLUENCE_CAP);
    current_error + (influencer_error - current_error) * multiplier
}

/// §6.3 alignment of `candidate` (already unfolded into the influencer's
/// plane) with `influencer`, from `1` (matching edge directions) down to `0`.
///
/// `matched` sums the angles between corresponding edges and `shifted` the
/// angles with the candidate's edges taken one step on. Their complements
/// against `4π` count each pairing with every direction reversed. The
/// smallest of the four is the best pairing's total deviation; a total of `π`
/// (45° per edge on average) or more scores `0`.
fn join_triangles_edge_alignment(influencer: &[Vec3; 4], candidate: &[Vec3; 4]) -> f32 {
    // §6.3 orients each edge as a corner minus the next corner, the reverse of
    // the perimeter directions.
    let influencer_directions =
        join_triangles_perimeter_directions(influencer).map(|direction| -direction);
    let candidate_directions =
        join_triangles_perimeter_directions(candidate).map(|direction| -direction);
    // A zero-length edge has no direction to compare; it lends no influence.
    if influencer_directions
        .iter()
        .chain(&candidate_directions)
        .any(|direction| *direction == Vec3::ZERO)
    {
        return 0.0;
    }
    let total_deviation = |offset: usize| -> f32 {
        (0..4)
            .map(|edge| {
                influencer_directions[edge].angle_between(candidate_directions[(edge + offset) % 4])
            })
            .sum()
    };
    let matched = total_deviation(0);
    let shifted = total_deviation(1);
    let four_half_turns = 4.0 * PI;
    let best = matched
        .min(shifted)
        .min(four_half_turns - matched)
        .min(four_half_turns - shifted);
    (1.0 - best / PI).max(0.0)
}

/// The angle about the unit `axis` that rotates `from` onto `to`, both taken
/// in the plane perpendicular to `axis`. Zero when either has no component in
/// that plane.
fn join_triangles_signed_angle_about(axis: Vec3, from: Vec3, to: Vec3) -> f32 {
    let from_in_plane = from - axis * from.dot(axis);
    let to_in_plane = to - axis * to.dot(axis);
    axis.dot(from_in_plane.cross(to_in_plane))
        .atan2(from_in_plane.dot(to_in_plane))
}

#[cfg(test)]
mod tests {
    use glam::Vec3;

    use super::JoinTrianglesParams;
    use crate::loopmesh::*;

    /// Build a single triangle from three fresh verts at the given positions,
    /// returning the face key. Edges are deduplicated so two triangles sharing
    /// an edge share its edge key. Every test builder stores each new face's
    /// normal, as a caller leaves them: the operator reads the stored ones.
    fn build_tri(mesh: &mut LoopMesh, positions: [Vec3; 3]) -> FaceKey {
        let verts: Vec<VertexKey> = positions.iter().map(|&p| mesh.create_vertex(p)).collect();
        build_tri_from_verts(mesh, [verts[0], verts[1], verts[2]])
    }

    fn build_tri_from_verts(mesh: &mut LoopMesh, verts: [VertexKey; 3]) -> FaceKey {
        let e0 = mesh.create_edge([verts[0], verts[1]], EdgeCreateFlags::NO_DUPLICATE);
        let e1 = mesh.create_edge([verts[1], verts[2]], EdgeCreateFlags::NO_DUPLICATE);
        let e2 = mesh.create_edge([verts[2], verts[0]], EdgeCreateFlags::NO_DUPLICATE);
        let face = mesh.face_create(&verts, &[e0, e1, e2], FaceCreateFlags::NONE);
        mesh.face_calc_normal(face);
        face
    }

    /// Two coplanar triangles forming the unit square `{0,1,2,3}` split along
    /// the diagonal `0–2`. Returns `(face_lower, face_upper)`.
    fn two_tris_shared_edge(mesh: &mut LoopMesh) -> (FaceKey, FaceKey, [VertexKey; 4]) {
        let v0 = mesh.create_vertex(Vec3::new(0.0, 0.0, 0.0));
        let v1 = mesh.create_vertex(Vec3::new(1.0, 0.0, 0.0));
        let v2 = mesh.create_vertex(Vec3::new(1.0, 1.0, 0.0));
        let v3 = mesh.create_vertex(Vec3::new(0.0, 1.0, 0.0));
        // Lower triangle 0-1-2, upper triangle 0-2-3, sharing edge 0-2.
        let lower = build_tri_from_verts(mesh, [v0, v1, v2]);
        let upper = build_tri_from_verts(mesh, [v0, v2, v3]);
        (lower, upper, [v0, v1, v2, v3])
    }

    #[test]
    fn single_tri_pair_merges_to_quad() {
        let mut mesh = LoopMesh::new();
        let (lower, upper, _) = two_tris_shared_edge(&mut mesh);
        assert_eq!(
            (mesh.vertex_count(), mesh.edge_count(), mesh.face_count()),
            (4, 5, 2)
        );

        let result = mesh.join_triangles(&[lower, upper], JoinTrianglesParams::default());

        assert_eq!(mesh.vertex_count(), 4, "no vert removed");
        assert_eq!(mesh.edge_count(), 4, "the shared diagonal is gone (−1 E)");
        assert_eq!(mesh.face_count(), 1, "one quad (−1 F)");
        assert_eq!(result.joined.len(), 1);
        assert_eq!(mesh.face_len(result.joined[0]), 4);
        assert!(result.unmerged.is_empty());
        mesh.validate_topology();
    }

    #[test]
    fn material_index_round_trips_with_default_zero() {
        let mut mesh = LoopMesh::new();
        let (lower, upper, _) = two_tris_shared_edge(&mut mesh);

        // Unassigned faces are material 0 (no layer registered yet).
        assert_eq!(mesh.face_material_index(lower), 0);
        assert_eq!(mesh.face_material_index(upper), 0);

        mesh.set_face_material_index(lower, 2);
        // The second assignment reuses the registered layer (idempotent layer).
        mesh.set_face_material_index(upper, 5);

        assert_eq!(mesh.face_material_index(lower), 2);
        assert_eq!(mesh.face_material_index(upper), 5);
    }

    #[test]
    fn cmp_materials_blocks_merge_across_material_boundary() {
        // §4.1 — two adjacent triangles carrying different material indices must
        // not be merged when `cmp_materials` is enabled.
        let mut mesh = LoopMesh::new();
        let (lower, upper, _) = two_tris_shared_edge(&mut mesh);
        mesh.set_face_material_index(lower, 0);
        mesh.set_face_material_index(upper, 1);

        let result = mesh.join_triangles(
            &[lower, upper],
            JoinTrianglesParams {
                cmp_materials: true,
                ..Default::default()
            },
        );

        assert!(
            result.joined.is_empty(),
            "the material boundary blocks the merge"
        );
        assert_eq!(mesh.face_count(), 2, "both triangles survive");
        assert_eq!(mesh.face_len(lower), 3);
        assert_eq!(mesh.face_len(upper), 3);
        mesh.validate_topology();
    }

    #[test]
    fn cmp_materials_blocks_explicit_nonzero_vs_unset_default() {
        // The asymmetry the cached-key path must preserve: one face carries an
        // explicit non-zero index, the other is never assigned (default 0). The
        // material layer exists (registered by the first assignment) but the
        // unset face has no stored value, so the gate must still read it as 0
        // and fire on the mismatch.
        let mut mesh = LoopMesh::new();
        let (lower, upper, _) = two_tris_shared_edge(&mut mesh);
        mesh.set_face_material_index(lower, 5);
        // `upper` deliberately left unset → default 0.

        let result = mesh.join_triangles(
            &[lower, upper],
            JoinTrianglesParams {
                cmp_materials: true,
                ..Default::default()
            },
        );

        assert!(
            result.joined.is_empty(),
            "explicit 5 vs default 0 is a material boundary"
        );
        assert_eq!(mesh.face_count(), 2, "both triangles survive");
        assert_eq!(
            mesh.face_material_index(upper),
            0,
            "unset face reads default 0"
        );
        mesh.validate_topology();
    }

    #[test]
    fn cmp_materials_allows_merge_for_equal_materials() {
        // Equal explicit materials, and the default (unset → 0) case, both let
        // the edge merge with `cmp_materials` enabled.
        for assign_equal in [false, true] {
            let mut mesh = LoopMesh::new();
            let (lower, upper, _) = two_tris_shared_edge(&mut mesh);
            if assign_equal {
                mesh.set_face_material_index(lower, 3);
                mesh.set_face_material_index(upper, 3);
            }

            let result = mesh.join_triangles(
                &[lower, upper],
                JoinTrianglesParams {
                    cmp_materials: true,
                    ..Default::default()
                },
            );

            assert_eq!(
                result.joined.len(),
                1,
                "equal materials merge (assigned={assign_equal})"
            );
            assert_eq!(mesh.face_count(), 1);
            assert_eq!(mesh.face_len(result.joined[0]), 4);
            mesh.validate_topology();
        }
    }

    #[test]
    fn cmp_materials_false_ignores_material_difference() {
        // The default path: with `cmp_materials` off, differing materials are
        // irrelevant and the edge merges exactly as the no-material case does.
        let mut mesh = LoopMesh::new();
        let (lower, upper, _) = two_tris_shared_edge(&mut mesh);
        mesh.set_face_material_index(lower, 0);
        mesh.set_face_material_index(upper, 7);

        let result = mesh.join_triangles(&[lower, upper], JoinTrianglesParams::default());

        assert_eq!(
            result.joined.len(),
            1,
            "material difference ignored when gate is off"
        );
        assert_eq!(mesh.face_count(), 1);
        assert_eq!(mesh.face_len(result.joined[0]), 4);
        mesh.validate_topology();
    }

    /// The shared diagonal edge of the `two_tris_shared_edge` fixture (the
    /// `0-2` edge between the lower and upper triangles).
    fn shared_diagonal(mesh: &LoopMesh, verts: [VertexKey; 4]) -> EdgeKey {
        mesh.query_edge_exists(verts[0], verts[2])
            .expect("the two triangles share the 0-2 diagonal")
    }

    #[test]
    fn edge_seam_round_trips_with_default_false() {
        let mut mesh = LoopMesh::new();
        let (_lower, _upper, verts) = two_tris_shared_edge(&mut mesh);
        let diagonal = shared_diagonal(&mesh, verts);
        let perimeter = mesh
            .query_edge_exists(verts[0], verts[1])
            .expect("perimeter edge 0-1 exists");

        // Unflagged edges are not seams (no layer registered yet).
        assert!(!mesh.edge_seam(diagonal));
        assert!(!mesh.edge_seam(perimeter));

        mesh.set_edge_seam(diagonal, true);
        // The second assignment reuses the registered layer (idempotent layer).
        mesh.set_edge_seam(perimeter, false);

        assert!(mesh.edge_seam(diagonal));
        assert!(
            !mesh.edge_seam(perimeter),
            "explicit false reads as no seam"
        );

        // Clearing a previously-set seam round-trips back to false.
        mesh.set_edge_seam(diagonal, false);
        assert!(!mesh.edge_seam(diagonal));
    }

    #[test]
    fn cmp_seam_blocks_merge_across_seam_edge() {
        // §4.1 — a seam-flagged shared edge must not be merged across when
        // `cmp_seam` is enabled.
        let mut mesh = LoopMesh::new();
        let (lower, upper, verts) = two_tris_shared_edge(&mut mesh);
        let diagonal = shared_diagonal(&mesh, verts);
        mesh.set_edge_seam(diagonal, true);

        let result = mesh.join_triangles(
            &[lower, upper],
            JoinTrianglesParams {
                cmp_seam: true,
                ..Default::default()
            },
        );

        assert!(result.joined.is_empty(), "the seam blocks the merge");
        assert_eq!(mesh.face_count(), 2, "both triangles survive");
        assert_eq!(mesh.face_len(lower), 3);
        assert_eq!(mesh.face_len(upper), 3);
        mesh.validate_topology();
    }

    #[test]
    fn cmp_seam_allows_merge_when_no_seam() {
        // With `cmp_seam` on, an edge with no seam (unset → default false, or
        // explicit false) merges exactly as the no-seam case does.
        for assign_false in [false, true] {
            let mut mesh = LoopMesh::new();
            let (lower, upper, verts) = two_tris_shared_edge(&mut mesh);
            if assign_false {
                let diagonal = shared_diagonal(&mesh, verts);
                mesh.set_edge_seam(diagonal, false);
            }

            let result = mesh.join_triangles(
                &[lower, upper],
                JoinTrianglesParams {
                    cmp_seam: true,
                    ..Default::default()
                },
            );

            assert_eq!(
                result.joined.len(),
                1,
                "no seam merges (assigned={assign_false})"
            );
            assert_eq!(mesh.face_count(), 1);
            assert_eq!(mesh.face_len(result.joined[0]), 4);
            mesh.validate_topology();
        }
    }

    #[test]
    fn cmp_seam_false_ignores_seam_flag() {
        // The default path: with `cmp_seam` off, a seam-flagged edge is
        // irrelevant and the pair merges exactly as the no-seam case does.
        let mut mesh = LoopMesh::new();
        let (lower, upper, verts) = two_tris_shared_edge(&mut mesh);
        let diagonal = shared_diagonal(&mesh, verts);
        mesh.set_edge_seam(diagonal, true);

        let result = mesh.join_triangles(&[lower, upper], JoinTrianglesParams::default());

        assert_eq!(result.joined.len(), 1, "seam ignored when gate is off");
        assert_eq!(mesh.face_count(), 1);
        assert_eq!(mesh.face_len(result.joined[0]), 4);
        mesh.validate_topology();
    }

    #[test]
    fn edge_sharp_round_trips_with_default_false() {
        let mut mesh = LoopMesh::new();
        let (_lower, _upper, verts) = two_tris_shared_edge(&mut mesh);
        let diagonal = shared_diagonal(&mesh, verts);
        let perimeter = mesh
            .query_edge_exists(verts[0], verts[1])
            .expect("perimeter edge 0-1 exists");

        // The default state of an edge is smooth, i.e. not sharp (no layer
        // registered yet). Polarity check: default reads as not-sharp.
        assert!(!mesh.edge_sharp(diagonal));
        assert!(!mesh.edge_sharp(perimeter));

        mesh.set_edge_sharp(diagonal, true);
        // The second assignment reuses the registered layer (idempotent layer).
        mesh.set_edge_sharp(perimeter, false);

        assert!(mesh.edge_sharp(diagonal));
        assert!(
            !mesh.edge_sharp(perimeter),
            "explicit false reads as smooth"
        );

        // Clearing a previously-set sharp edge round-trips back to smooth.
        mesh.set_edge_sharp(diagonal, false);
        assert!(!mesh.edge_sharp(diagonal));
    }

    #[test]
    fn cmp_sharp_blocks_merge_across_sharp_edge() {
        // §4.1 — a sharp (non-smooth) shared edge must not be merged across when
        // `cmp_sharp` is enabled.
        let mut mesh = LoopMesh::new();
        let (lower, upper, verts) = two_tris_shared_edge(&mut mesh);
        let diagonal = shared_diagonal(&mesh, verts);
        mesh.set_edge_sharp(diagonal, true);

        let result = mesh.join_triangles(
            &[lower, upper],
            JoinTrianglesParams {
                cmp_sharp: true,
                ..Default::default()
            },
        );

        assert!(result.joined.is_empty(), "the sharp edge blocks the merge");
        assert_eq!(mesh.face_count(), 2, "both triangles survive");
        assert_eq!(mesh.face_len(lower), 3);
        assert_eq!(mesh.face_len(upper), 3);
        mesh.validate_topology();
    }

    #[test]
    fn cmp_sharp_allows_merge_when_smooth() {
        // With `cmp_sharp` on, a smooth edge (unset → default smooth, or
        // explicit false) merges exactly as the no-sharp case does. The default
        // (unset) path is the parity subtlety: a default edge is smooth, not
        // sharp, so the gate must not block it.
        for assign_smooth in [false, true] {
            let mut mesh = LoopMesh::new();
            let (lower, upper, verts) = two_tris_shared_edge(&mut mesh);
            if assign_smooth {
                let diagonal = shared_diagonal(&mesh, verts);
                mesh.set_edge_sharp(diagonal, false);
            }

            let result = mesh.join_triangles(
                &[lower, upper],
                JoinTrianglesParams {
                    cmp_sharp: true,
                    ..Default::default()
                },
            );

            assert_eq!(
                result.joined.len(),
                1,
                "smooth merges (assigned={assign_smooth})"
            );
            assert_eq!(mesh.face_count(), 1);
            assert_eq!(mesh.face_len(result.joined[0]), 4);
            mesh.validate_topology();
        }
    }

    #[test]
    fn cmp_sharp_false_ignores_sharp_flag() {
        // The default path: with `cmp_sharp` off, a sharp-flagged edge is
        // irrelevant and the pair merges exactly as the smooth case does.
        let mut mesh = LoopMesh::new();
        let (lower, upper, verts) = two_tris_shared_edge(&mut mesh);
        let diagonal = shared_diagonal(&mesh, verts);
        mesh.set_edge_sharp(diagonal, true);

        let result = mesh.join_triangles(&[lower, upper], JoinTrianglesParams::default());

        assert_eq!(result.joined.len(), 1, "sharp ignored when gate is off");
        assert_eq!(mesh.face_count(), 1);
        assert_eq!(mesh.face_len(result.joined[0]), 4);
        mesh.validate_topology();
    }

    #[test]
    fn deselect_joined_reports_unmerged_triangles() {
        let mut mesh = LoopMesh::new();
        let (lower, upper, _) = two_tris_shared_edge(&mut mesh);

        let result = mesh.join_triangles(
            &[lower, upper],
            JoinTrianglesParams {
                deselect_joined: true,
                ..Default::default()
            },
        );

        // Both input triangles were consumed by the single merge, so the
        // un-merged-triangle set is empty; the quad still formed.
        assert_eq!(mesh.face_count(), 1);
        assert!(result.unmerged.is_empty());
        mesh.validate_topology();
    }

    #[test]
    fn deselect_joined_reports_surviving_unmerged_triangle() {
        // A mergeable tri-pair plus a lone triangle that shares no mergeable
        // edge with anything: the pair merges, the lone triangle survives and
        // must appear in `unmerged`.
        let mut mesh = LoopMesh::new();
        let (lower, upper, _) = two_tris_shared_edge(&mut mesh);
        let lone = build_tri(
            &mut mesh,
            [
                Vec3::new(5.0, 0.0, 0.0),
                Vec3::new(6.0, 0.0, 0.0),
                Vec3::new(5.0, 1.0, 0.0),
            ],
        );

        let result = mesh.join_triangles(
            &[lower, upper, lone],
            JoinTrianglesParams {
                deselect_joined: true,
                ..Default::default()
            },
        );

        assert_eq!(result.joined.len(), 1, "the tri-pair merges");
        assert_eq!(
            result.unmerged,
            vec![lone],
            "the lone triangle survives un-merged"
        );
        assert_eq!(mesh.face_count(), 2, "merged quad + surviving triangle");
        assert_eq!(mesh.face_len(lone), 3);
        mesh.validate_topology();
    }

    #[test]
    fn quad_is_flipped_rejects_bowtie_accepts_convex() {
        // Corners arrive in the §3.3 winding `start, opposite-apex, end,
        // own-apex`. A convex quad has the two apexes on opposite sides of the
        // shared-edge line; a bow-tie has them on the same side.
        let convex = [
            Vec3::new(0.0, 0.0, 0.0),
            Vec3::new(1.0, -1.0, 0.0),
            Vec3::new(2.0, 0.0, 0.0),
            Vec3::new(1.0, 1.0, 0.0),
        ];
        assert!(
            !super::join_triangles_quad_is_flipped(&convex),
            "a convex quad is not flipped"
        );

        // Same shared edge, but both apexes above it -> the two source
        // triangles overlap -> bow-tie.
        let bowtie = [
            Vec3::new(0.0, 0.0, 0.0),
            Vec3::new(1.0, 1.0, 0.0),
            Vec3::new(2.0, 0.0, 0.0),
            Vec3::new(1.0, 2.0, 0.0),
        ];
        assert!(
            super::join_triangles_quad_is_flipped(&bowtie),
            "a same-side bow-tie quad is flipped"
        );

        // A concave (arrowhead) but simple quad keeps the apexes on opposite
        // sides, so it must not be rejected as flipped.
        let concave = [
            Vec3::new(0.0, 0.0, 0.0),
            Vec3::new(1.0, -1.0, 0.0),
            Vec3::new(2.0, 0.0, 0.0),
            Vec3::new(1.0, 0.2, 0.0),
        ];
        assert!(
            !super::join_triangles_quad_is_flipped(&concave),
            "a concave simple quad is not flipped"
        );
    }

    #[test]
    fn tri_strip_greedy_merges_squares_first() {
        // A strip of four triangles forming two unit squares:
        //   square A: verts 0,1,4,3   split by diagonal 1-3 → tris (0,1,3),(1,4,3)
        //   square B: verts 1,2,5,4   split by diagonal 2-4 → tris (1,2,4),(2,5,4)
        // The two per-square diagonals are well-shaped (square) merges; the
        // shared vertical 1-4 between the squares is contested. Greedy
        // best-quad-first merges each square's diagonal and leaves the vertical.
        let mut mesh = LoopMesh::new();
        let v: Vec<VertexKey> = [
            (0.0, 0.0),
            (1.0, 0.0),
            (2.0, 0.0),
            (0.0, 1.0),
            (1.0, 1.0),
            (2.0, 1.0),
        ]
        .iter()
        .map(|&(x, y)| mesh.create_vertex(Vec3::new(x, y, 0.0)))
        .collect();

        let t0 = build_tri_from_verts(&mut mesh, [v[0], v[1], v[3]]);
        let t1 = build_tri_from_verts(&mut mesh, [v[1], v[4], v[3]]);
        let t2 = build_tri_from_verts(&mut mesh, [v[1], v[2], v[4]]);
        let t3 = build_tri_from_verts(&mut mesh, [v[2], v[5], v[4]]);

        assert_eq!(
            (mesh.vertex_count(), mesh.edge_count(), mesh.face_count()),
            (6, 9, 4)
        );

        let result = mesh.join_triangles(&[t0, t1, t2, t3], JoinTrianglesParams::default());

        assert_eq!(mesh.face_count(), 2, "two quads form");
        assert_eq!(result.joined.len(), 2);
        for &quad in &result.joined {
            assert_eq!(mesh.face_len(quad), 4);
        }
        // 6 V, 9 E, 4 F → −2 E, −2 F: 6 V, 7 E, 2 F.
        assert_eq!(mesh.vertex_count(), 6);
        assert_eq!(mesh.edge_count(), 7);
        mesh.validate_topology();
    }

    #[test]
    fn non_triangle_input_is_ignored() {
        // A tri-pair plus an already-quad face sharing no mergeable edge with
        // the tris: only the tri-pair merges; the quad is untouched.
        let mut mesh = LoopMesh::new();
        let (lower, upper, _) = two_tris_shared_edge(&mut mesh);

        // A standalone quad off to the side.
        let q0 = mesh.create_vertex(Vec3::new(3.0, 0.0, 0.0));
        let q1 = mesh.create_vertex(Vec3::new(4.0, 0.0, 0.0));
        let q2 = mesh.create_vertex(Vec3::new(4.0, 1.0, 0.0));
        let q3 = mesh.create_vertex(Vec3::new(3.0, 1.0, 0.0));
        let eq0 = mesh.create_edge([q0, q1], EdgeCreateFlags::NO_DUPLICATE);
        let eq1 = mesh.create_edge([q1, q2], EdgeCreateFlags::NO_DUPLICATE);
        let eq2 = mesh.create_edge([q2, q3], EdgeCreateFlags::NO_DUPLICATE);
        let eq3 = mesh.create_edge([q3, q0], EdgeCreateFlags::NO_DUPLICATE);
        let quad = mesh.face_create(
            &[q0, q1, q2, q3],
            &[eq0, eq1, eq2, eq3],
            FaceCreateFlags::NONE,
        );

        let result = mesh.join_triangles(&[lower, upper, quad], JoinTrianglesParams::default());

        assert_eq!(result.joined.len(), 1, "only the tri-pair merges");
        assert_eq!(
            mesh.face_count(),
            2,
            "merged quad + the untouched input quad"
        );
        assert!(
            mesh.faces.try_get(quad).is_some(),
            "the input quad survives"
        );
        assert_eq!(mesh.face_len(quad), 4);
        mesh.validate_topology();
    }

    #[test]
    fn angle_face_threshold_blocks_and_allows_fold() {
        // Two triangles folded 90° across their shared edge 0-2. The shared
        // edge runs along x=... ; fold the upper triangle up out of the plane.
        let build = |mesh: &mut LoopMesh| -> (FaceKey, FaceKey) {
            let v0 = mesh.create_vertex(Vec3::new(0.0, 0.0, 0.0));
            let v1 = mesh.create_vertex(Vec3::new(1.0, 0.0, 0.0));
            let v2 = mesh.create_vertex(Vec3::new(1.0, 1.0, 0.0));
            // Upper apex folded up: same footprint but z != 0 so the dihedral
            // across edge 0-2 is 90°.
            let v3 = mesh.create_vertex(Vec3::new(0.0, 0.0, 1.0));
            let lower = build_tri_from_verts(mesh, [v0, v1, v2]);
            let upper = build_tri_from_verts(mesh, [v0, v2, v3]);
            (lower, upper)
        };

        // Tight threshold blocks the fold.
        let mut blocked = LoopMesh::new();
        let (l, u) = build(&mut blocked);
        let blocked_result = blocked.join_triangles(
            &[l, u],
            JoinTrianglesParams {
                angle_face_threshold: 0.1,
                ..Default::default()
            },
        );
        assert!(
            blocked_result.joined.is_empty(),
            "tight fold gate blocks merge"
        );
        assert_eq!(blocked.face_count(), 2, "both triangles survive");
        blocked.validate_topology();

        // Disabled threshold (π) permits the fold.
        let mut allowed = LoopMesh::new();
        let (l, u) = build(&mut allowed);
        let allowed_result = allowed.join_triangles(&[l, u], JoinTrianglesParams::default());
        assert_eq!(allowed_result.joined.len(), 1, "disabled fold gate merges");
        assert_eq!(allowed.face_count(), 1);
        allowed.validate_topology();
    }

    #[test]
    fn angle_shape_threshold_blocks_and_allows_sliver() {
        // A long thin lozenge: corners deviate far from right angles, so a
        // tight shape gate rejects the merge but the disabled gate allows it.
        let build = |mesh: &mut LoopMesh| -> (FaceKey, FaceKey) {
            let v0 = mesh.create_vertex(Vec3::new(0.0, 0.0, 0.0));
            let v1 = mesh.create_vertex(Vec3::new(4.0, 0.2, 0.0));
            let v2 = mesh.create_vertex(Vec3::new(8.0, 0.0, 0.0));
            let v3 = mesh.create_vertex(Vec3::new(4.0, -0.2, 0.0));
            // Quad 0-1-2-3 split along diagonal 0-2.
            let lower = build_tri_from_verts(mesh, [v0, v1, v2]);
            let upper = build_tri_from_verts(mesh, [v0, v2, v3]);
            (lower, upper)
        };

        let mut blocked = LoopMesh::new();
        let (l, u) = build(&mut blocked);
        let blocked_result = blocked.join_triangles(
            &[l, u],
            JoinTrianglesParams {
                angle_shape_threshold: 0.1,
                ..Default::default()
            },
        );
        assert!(
            blocked_result.joined.is_empty(),
            "tight shape gate rejects sliver"
        );
        assert_eq!(blocked.face_count(), 2);
        blocked.validate_topology();

        let mut allowed = LoopMesh::new();
        let (l, u) = build(&mut allowed);
        let allowed_result = allowed.join_triangles(&[l, u], JoinTrianglesParams::default());
        assert_eq!(
            allowed_result.joined.len(),
            1,
            "disabled shape gate merges sliver"
        );
        allowed.validate_topology();
    }

    #[test]
    fn cmp_uvs_blocks_uv_island_boundary() {
        // A tri-pair whose shared diagonal is a UV-island seam: the per-loop
        // UVs disagree across the edge. cmp_uvs gates it out; off it merges.
        let layer_name = "uv";
        let build = |mesh: &mut LoopMesh| -> (FaceKey, FaceKey) {
            let (lower, upper, _) = two_tris_shared_edge(mesh);
            (lower, upper)
        };

        let mut blocked = LoopMesh::new();
        let uv = register_uv_layer(&mut blocked, layer_name);
        let (l, u) = build(&mut blocked);
        // Give every loop a UV; make the two faces disagree at the shared
        // diagonal endpoints so the edge is an island boundary.
        set_loop_uvs_island_split(&mut blocked, l, u, uv);
        let blocked_result = blocked.join_triangles(
            &[l, u],
            JoinTrianglesParams {
                cmp_uvs: true,
                ..Default::default()
            },
        );
        assert!(
            blocked_result.joined.is_empty(),
            "cmp_uvs gates the UV seam"
        );
        assert_eq!(blocked.face_count(), 2);
        blocked.validate_topology();

        let mut allowed = LoopMesh::new();
        let uv = register_uv_layer(&mut allowed, layer_name);
        let (l, u) = build(&mut allowed);
        set_loop_uvs_island_split(&mut allowed, l, u, uv);
        let allowed_result = allowed.join_triangles(&[l, u], JoinTrianglesParams::default());
        assert_eq!(
            allowed_result.joined.len(),
            1,
            "cmp_uvs off merges across the seam"
        );
        allowed.validate_topology();
    }

    #[test]
    fn cmp_vcols_blocks_colour_island_boundary() {
        let layer_name = "col";
        let build = |mesh: &mut LoopMesh| -> (FaceKey, FaceKey) {
            let (lower, upper, _) = two_tris_shared_edge(mesh);
            (lower, upper)
        };

        let mut blocked = LoopMesh::new();
        let col = register_col_layer(&mut blocked, layer_name);
        let (l, u) = build(&mut blocked);
        set_loop_cols_island_split(&mut blocked, l, u, col);
        let blocked_result = blocked.join_triangles(
            &[l, u],
            JoinTrianglesParams {
                cmp_vcols: true,
                ..Default::default()
            },
        );
        assert!(
            blocked_result.joined.is_empty(),
            "cmp_vcols gates the colour seam"
        );
        assert_eq!(blocked.face_count(), 2);
        blocked.validate_topology();

        let mut allowed = LoopMesh::new();
        let col = register_col_layer(&mut allowed, layer_name);
        let (l, u) = build(&mut allowed);
        set_loop_cols_island_split(&mut allowed, l, u, col);
        let allowed_result = allowed.join_triangles(&[l, u], JoinTrianglesParams::default());
        assert_eq!(
            allowed_result.joined.len(),
            1,
            "cmp_vcols off merges across the seam"
        );
        allowed.validate_topology();
    }

    /// §4.2 consults byte-colour layers too, keyed on storage: a generic
    /// (non-colour-role) Vec4U8 loop layer split across the diagonal blocks
    /// the merge with `cmp_vcols` on.
    #[test]
    fn cmp_vcols_blocks_byte_colour_island_boundary() {
        let layer_name = "byte_col";
        let build = |mesh: &mut LoopMesh| -> (FaceKey, FaceKey) {
            let (lower, upper, _) = two_tris_shared_edge(mesh);
            (lower, upper)
        };

        let mut blocked = LoopMesh::new();
        let col = register_byte_col_layer(&mut blocked, layer_name);
        let (l, u) = build(&mut blocked);
        set_loop_byte_cols_island_split(&mut blocked, l, u, col);
        let blocked_result = blocked.join_triangles(
            &[l, u],
            JoinTrianglesParams {
                cmp_vcols: true,
                ..Default::default()
            },
        );
        assert!(
            blocked_result.joined.is_empty(),
            "cmp_vcols gates the byte-colour seam"
        );
        assert_eq!(blocked.face_count(), 2);
        blocked.validate_topology();

        let mut allowed = LoopMesh::new();
        let col = register_byte_col_layer(&mut allowed, layer_name);
        let (l, u) = build(&mut allowed);
        set_loop_byte_cols_island_split(&mut allowed, l, u, col);
        let allowed_result = allowed.join_triangles(&[l, u], JoinTrianglesParams::default());
        assert_eq!(
            allowed_result.joined.len(),
            1,
            "cmp_vcols off merges across the byte-colour seam"
        );
        assert_eq!(allowed.face_count(), 1);
        allowed.validate_topology();
    }

    /// Build the §6.4 contested-influence fixture: a pre-existing quad `Q`
    /// plus a contested apex triangle `Ta` whose two candidate partners (`Tc`
    /// on the grid-aligned left, `Tb` on the unaligned right) build *congruent*
    /// quads (equal §5.1 error). Returns `(faces, [Q, Tc, Ta, Tb])`.
    ///
    /// Layout (XY plane):
    /// ```text
    ///   3 ------- 4 ------------ 5
    ///   |    Q    |\    Ta      /|
    ///   |         | \    ___---/ |
    ///   0 ------- 1 -- 2 ------- 6
    /// ```
    /// `Q = [0,1,4,3]`, `Tc = [1,2,4]`, `Ta = [2,5,4]`, `Tb = [2,6,5]`.
    /// Candidate edges: `{2,4}` (Tc|Ta) and `{2,5}` (Ta|Tb).
    ///
    /// The shared `{2,5}` edge is created *before* `{2,4}` so that, at
    /// `topology_influence == 0`, the equal-error tie is broken by insertion
    /// order toward the unaligned `{2,5}` merge (consuming Ta+Tb, leaving Tc).
    /// The influence then has to flip the tie the *other* way to be observable.
    fn build_contested_influence(mesh: &mut LoopMesh) -> (Vec<FaceKey>, [FaceKey; 4]) {
        let p = |x: f32, y: f32| Vec3::new(x, y, 0.0);
        let v: Vec<VertexKey> = [
            p(0.0, 0.0), // 0
            p(1.0, 0.0), // 1
            p(2.0, 0.0), // 2
            p(0.0, 1.0), // 3
            p(1.0, 1.0), // 4
            p(3.0, 1.0), // 5
            p(3.0, 0.0), // 6
        ]
        .iter()
        .map(|&pos| mesh.create_vertex(pos))
        .collect();

        // Pre-create the two contested edges in the order that gives the
        // unaligned {2,5} merge the earlier insertion tiebreak at influence 0.
        mesh.create_edge([v[2], v[5]], EdgeCreateFlags::NO_DUPLICATE);
        mesh.create_edge([v[2], v[4]], EdgeCreateFlags::NO_DUPLICATE);

        let make_face = |mesh: &mut LoopMesh, idx: &[usize]| -> FaceKey {
            let verts: Vec<VertexKey> = idx.iter().map(|&i| v[i]).collect();
            let edges: Vec<EdgeKey> = (0..verts.len())
                .map(|i| {
                    mesh.create_edge(
                        [verts[i], verts[(i + 1) % verts.len()]],
                        EdgeCreateFlags::NO_DUPLICATE,
                    )
                })
                .collect();
            let face = mesh.face_create(&verts, &edges, FaceCreateFlags::NONE);
            mesh.face_calc_normal(face);
            face
        };

        let q = make_face(mesh, &[0, 1, 4, 3]);
        let tc = make_face(mesh, &[1, 2, 4]);
        let ta = make_face(mesh, &[2, 5, 4]);
        let tb = make_face(mesh, &[2, 6, 5]);
        (vec![q, tc, ta, tb], [q, tc, ta, tb])
    }

    /// The §6.4 tie-break flip: at `topology_influence == 0` the congruent-quad
    /// tie is decided by insertion order and one triangle survives; at
    /// `topology_influence == 2` the pre-existing quad `Q`'s grid-pull discounts
    /// the aligned candidate below the tie and a *different* triangle survives.
    #[test]
    fn topology_influence_flips_contested_tie_break() {
        // Influence 0 — pure §5.1 order; the insertion-order tiebreak merges the
        // unaligned {2,5} pair (Ta+Tb), leaving Tc = [1,2,4].
        let mut zero = LoopMesh::new();
        let (faces, [_q, tc, _ta, _tb]) = build_contested_influence(&mut zero);
        let zero_result = zero.join_triangles(&faces, JoinTrianglesParams::default());

        assert_eq!(
            (zero.vertex_count(), zero.edge_count(), zero.face_count()),
            (7, 9, 3)
        );
        assert_eq!(
            zero_result.joined.len(),
            1,
            "one tri-pair merges at influence 0"
        );
        assert_eq!(zero_result.unmerged, vec![tc], "Tc survives at influence 0");
        assert!(zero.faces.try_get(tc).is_some());
        assert_eq!(zero.face_len(tc), 3);
        zero.validate_topology();

        // Influence 2 — Q discounts its grid-continuing neighbour candidate
        // {2,4} below the tie; it now pops first, merges Tc+Ta, leaving Tb.
        let mut two = LoopMesh::new();
        let (faces, [_q, tc2, _ta2, tb2]) = build_contested_influence(&mut two);
        let two_result = two.join_triangles(
            &faces,
            JoinTrianglesParams {
                topology_influence: 2.0,
                ..Default::default()
            },
        );

        assert_eq!(
            (two.vertex_count(), two.edge_count(), two.face_count()),
            (7, 9, 3)
        );
        assert_eq!(
            two_result.joined.len(),
            1,
            "one tri-pair merges at influence 2"
        );
        assert_eq!(two_result.unmerged, vec![tb2], "Tb survives at influence 2");
        assert!(two.faces.try_get(tb2).is_some());
        assert_eq!(
            two.face_len(tb2),
            3,
            "Tb is still a triangle at influence 2"
        );
        let _ = tc2;
        two.validate_topology();
    }

    /// Build the contested-influence fixture but with the candidate-side
    /// geometry **folded 90° about the shared `{1,4}` edge** (the line `x = 1`):
    /// the region `x > 1` is rotated into `z`, so verts 2,5,6 leave the `Q`
    /// plane. `Q` stays flat; the fold is exactly the natural fold across the
    /// shared edge that §6.3 says alignment must *not* penalise.
    ///
    /// §6.3 unfolds the candidate quad about the hinge into `Q`'s plane before
    /// comparing edge directions, so the 90° fold must leave the influence
    /// outcome identical to the flat fixture.
    fn build_contested_influence_folded(mesh: &mut LoopMesh) -> (Vec<FaceKey>, [FaceKey; 4]) {
        // Fold the candidate plane up about x = 1: (x, y, 0) with x > 1 maps to
        // (1, y, x - 1). Q's verts (x <= 1) stay in the z = 0 plane.
        let fold = |x: f32, y: f32| {
            if x > 1.0 {
                Vec3::new(1.0, y, x - 1.0)
            } else {
                Vec3::new(x, y, 0.0)
            }
        };
        let v: Vec<VertexKey> = [
            (0.0, 0.0), // 0
            (1.0, 0.0), // 1
            (2.0, 0.0), // 2
            (0.0, 1.0), // 3
            (1.0, 1.0), // 4
            (3.0, 1.0), // 5
            (3.0, 0.0), // 6
        ]
        .iter()
        .map(|&(x, y)| mesh.create_vertex(fold(x, y)))
        .collect();

        mesh.create_edge([v[2], v[5]], EdgeCreateFlags::NO_DUPLICATE);
        mesh.create_edge([v[2], v[4]], EdgeCreateFlags::NO_DUPLICATE);

        let make_face = |mesh: &mut LoopMesh, idx: &[usize]| -> FaceKey {
            let verts: Vec<VertexKey> = idx.iter().map(|&i| v[i]).collect();
            let edges: Vec<EdgeKey> = (0..verts.len())
                .map(|i| {
                    mesh.create_edge(
                        [verts[i], verts[(i + 1) % verts.len()]],
                        EdgeCreateFlags::NO_DUPLICATE,
                    )
                })
                .collect();
            let face = mesh.face_create(&verts, &edges, FaceCreateFlags::NONE);
            mesh.face_calc_normal(face);
            face
        };

        let q = make_face(mesh, &[0, 1, 4, 3]);
        let tc = make_face(mesh, &[1, 2, 4]);
        let ta = make_face(mesh, &[2, 5, 4]);
        let tb = make_face(mesh, &[2, 6, 5]);
        (vec![q, tc, ta, tb], [q, tc, ta, tb])
    }

    /// §6.3 fold-invariance: folding the candidate side 90° about the shared
    /// edge must leave the influence outcome unchanged. At `topology_influence
    /// == 2` the folded fixture must still flip the contested tie toward the
    /// grid-continuing candidate and leave Tb surviving — exactly as the flat
    /// fixture does — proving alignment compares the two quads' flows in a
    /// common plane rather than penalising the natural fold.
    #[test]
    fn topology_influence_alignment_is_fold_invariant() {
        let mut folded = LoopMesh::new();
        let (faces, [_q, _tc, _ta, tb]) = build_contested_influence_folded(&mut folded);
        let result = folded.join_triangles(
            &faces,
            JoinTrianglesParams {
                topology_influence: 2.0,
                ..Default::default()
            },
        );

        assert_eq!(
            (
                folded.vertex_count(),
                folded.edge_count(),
                folded.face_count()
            ),
            (7, 9, 3)
        );
        assert_eq!(
            result.joined.len(),
            1,
            "one tri-pair merges across the fold"
        );
        assert_eq!(
            result.unmerged,
            vec![tb],
            "the fold does not change the flip: Tb still survives at influence 2"
        );
        assert_eq!(folded.face_len(tb), 3);
        folded.validate_topology();
    }

    /// The two settings reach the *same* V/E/F counts but a different survivor,
    /// i.e. a non-isomorphic divergence — the cleanest observable signature of
    /// the parameter (§6.4). This is the in-crate analogue of the A/B
    /// `assert_topology_influence_diverges` backstop.
    #[test]
    fn topology_influence_divergence_is_non_isomorphic() {
        let mut zero = LoopMesh::new();
        let (faces, _) = build_contested_influence(&mut zero);
        let zero_survivor = {
            let r = zero.join_triangles(&faces, JoinTrianglesParams::default());
            assert_eq!(r.unmerged.len(), 1);
            zero.face_vert_keys(r.unmerged[0])
        };

        let mut two = LoopMesh::new();
        let (faces, _) = build_contested_influence(&mut two);
        let two_survivor = {
            let r = two.join_triangles(
                &faces,
                JoinTrianglesParams {
                    topology_influence: 2.0,
                    ..Default::default()
                },
            );
            assert_eq!(r.unmerged.len(), 1);
            two.face_vert_keys(r.unmerged[0])
        };

        // Same counts both ways.
        assert_eq!(zero.vertex_count(), two.vertex_count());
        assert_eq!(zero.edge_count(), two.edge_count());
        assert_eq!(zero.face_count(), two.face_count());
        // Different surviving triangle ⇒ non-isomorphic.
        assert_ne!(
            zero_survivor, two_survivor,
            "the leftover triangle must differ between influence 0 and 2"
        );
    }

    /// `topology_influence` is an *ordering* heuristic: where no triangle is
    /// contested, every candidate merges regardless of order, so a non-zero
    /// influence changes nothing observable. Default (`0`) and `2` agree here.
    #[test]
    fn topology_influence_unobservable_without_contention() {
        let build = |mesh: &mut LoopMesh| {
            let (lower, upper, _) = two_tris_shared_edge(mesh);
            vec![lower, upper]
        };

        let mut zero = LoopMesh::new();
        let faces = build(&mut zero);
        let zero_result = zero.join_triangles(&faces, JoinTrianglesParams::default());

        let mut two = LoopMesh::new();
        let faces = build(&mut two);
        let two_result = two.join_triangles(
            &faces,
            JoinTrianglesParams {
                topology_influence: 2.0,
                ..Default::default()
            },
        );

        assert_eq!(zero_result.joined.len(), two_result.joined.len());
        assert_eq!(zero.face_count(), two.face_count());
        assert_eq!(
            (zero.vertex_count(), zero.edge_count(), zero.face_count()),
            (4, 4, 1)
        );
        two.validate_topology();
    }

    fn face_from_indices(mesh: &mut LoopMesh, verts: &[VertexKey], indices: &[usize]) -> FaceKey {
        let corners: Vec<VertexKey> = indices.iter().map(|&index| verts[index]).collect();
        let edges: Vec<EdgeKey> = (0..corners.len())
            .map(|i| {
                mesh.create_edge(
                    [corners[i], corners[(i + 1) % corners.len()]],
                    EdgeCreateFlags::NO_DUPLICATE,
                )
            })
            .collect();
        let face = mesh.face_create(&corners, &edges, FaceCreateFlags::NONE);
        mesh.face_calc_normal(face);
        face
    }

    fn influence_params(topology_influence: f32) -> JoinTrianglesParams {
        JoinTrianglesParams {
            topology_influence,
            ..Default::default()
        }
    }

    /// §6.2 reads a freshly merged quad's corners from its first loop: the
    /// quad starts at the first loop of the triangle holding the merged edge's
    /// radial entry, or one corner on when that loop lies on the merged edge,
    /// and winds as that triangle does.
    #[test]
    fn merged_quad_starts_at_entry_triangle_first_boundary_loop() {
        let mut saw_first_loop_on_edge = false;
        let mut saw_first_loop_off_edge = false;
        for lower_rotation in 0..3 {
            for upper_rotation in 0..3 {
                let mut mesh = LoopMesh::new();
                let p = |x: f32, y: f32| Vec3::new(x, y, 0.0);
                let verts: Vec<VertexKey> = [p(0.0, 0.0), p(1.0, 0.0), p(1.0, 1.0), p(0.0, 1.0)]
                    .iter()
                    .map(|&position| mesh.create_vertex(position))
                    .collect();
                let rotate = |corners: [usize; 3], by: usize| -> Vec<usize> {
                    (0..3).map(|i| corners[(i + by) % 3]).collect()
                };
                let lower =
                    face_from_indices(&mut mesh, &verts, &rotate([0, 1, 2], lower_rotation));
                let upper =
                    face_from_indices(&mut mesh, &verts, &rotate([0, 2, 3], upper_rotation));
                let diagonal = shared_diagonal(&mesh, [verts[0], verts[1], verts[2], verts[3]]);

                let entry_face = mesh
                    .loops
                    .get(mesh.edge_radial_entry(diagonal).unwrap())
                    .face;
                let first = mesh.face_first_loop(entry_face);
                let start_loop = if mesh.loop_edge(first) == diagonal {
                    saw_first_loop_on_edge = true;
                    mesh.loop_next(first)
                } else {
                    saw_first_loop_off_edge = true;
                    first
                };
                let expected_start = mesh.loop_vertex(start_loop);
                let expected_second = mesh.loop_vertex(mesh.loop_next(start_loop));

                let result = mesh.join_triangles(&[lower, upper], JoinTrianglesParams::default());
                assert_eq!(result.joined.len(), 1);
                let quad = result.joined[0];
                let quad_first = mesh.face_first_loop(quad);
                assert_eq!(mesh.loop_vertex(quad_first), expected_start);
                assert_eq!(
                    mesh.loop_vertex(mesh.loop_next(quad_first)),
                    expected_second
                );
            }
        }
        assert!(saw_first_loop_on_edge && saw_first_loop_off_edge);
    }

    #[test]
    fn seed_error_factor_matches_guide_values() {
        for (influence, expected) in [(1.0, 1.01), (1.5, 0.515), (2.0, 0.02)] {
            let factor = super::join_triangles_seed_error_factor(influence);
            assert!(
                (factor - expected).abs() < 1e-6,
                "influence {influence}: factor {factor}, expected {expected}"
            );
        }
    }

    #[test]
    fn rescored_error_caps_the_product_and_compounds() {
        let aligned = 1.0 / 3.0;
        // Saturated: 2 × 2/3 caps at 0.99, leaving 1% of the gap.
        let saturated = super::join_triangles_rescored_error(aligned, 0.0, 2.0, 2.0 / 3.0);
        assert!((saturated - aligned * 0.01).abs() < 1e-7, "{saturated}");
        // Below the cap the discount is linear in influence × alignment.
        let linear = super::join_triangles_rescored_error(aligned, 0.0, 1.2, 2.0 / 3.0);
        assert!((linear - aligned * 0.2).abs() < 1e-6, "{linear}");
        // Alignment 0 leaves the key alone.
        assert_eq!(
            super::join_triangles_rescored_error(aligned, 0.0, 2.0, 0.0),
            aligned
        );

        // Two re-scores against one influencer compound in either order.
        let influencer = 0.1;
        let (first, second) = ((0.5, 1.0), (0.3, 1.0));
        let forward = super::join_triangles_rescored_error(
            super::join_triangles_rescored_error(aligned, influencer, first.0, first.1),
            influencer,
            second.0,
            second.1,
        );
        let backward = super::join_triangles_rescored_error(
            super::join_triangles_rescored_error(aligned, influencer, second.0, second.1),
            influencer,
            first.0,
            first.1,
        );
        let closed_form = influencer + (aligned - influencer) * (1.0 - 0.5) * (1.0 - 0.3);
        assert!(
            (forward - closed_form).abs() < 1e-6,
            "{forward} vs {closed_form}"
        );
        assert!(
            (backward - closed_form).abs() < 1e-6,
            "{backward} vs {closed_form}"
        );
    }

    /// The flat-mesh values the guide tabulates for the §6.3 alignment.
    #[test]
    fn edge_alignment_matches_guide_table() {
        let p = |x: f32, y: f32| Vec3::new(x, y, 0.0);
        let square = [p(0.0, 0.0), p(1.0, 0.0), p(1.0, 1.0), p(0.0, 1.0)];
        let sqrt3 = 3.0f32.sqrt();

        let next_cell = [p(1.0, 0.0), p(2.0, 0.0), p(2.0, 1.0), p(1.0, 1.0)];
        let continuation = super::join_triangles_edge_alignment(&square, &next_cell);
        assert!((continuation - 1.0).abs() < 1e-6, "{continuation}");

        let sheared = [
            p(1.0, 0.0),
            p(1.0 + sqrt3, 1.0),
            p(1.0 + sqrt3, 2.0),
            p(1.0, 1.0),
        ];
        let partial = super::join_triangles_edge_alignment(&square, &sheared);
        assert!((partial - 2.0 / 3.0).abs() < 1e-5, "{partial}");

        let half = std::f32::consts::FRAC_1_SQRT_2;
        let diamond = [
            p(1.0, 0.5),
            p(1.0 + half, 0.5 - half),
            p(1.0 + 2.0 * half, 0.5),
            p(1.0 + half, 0.5 + half),
        ];
        let turned = super::join_triangles_edge_alignment(&square, &diamond);
        assert!(turned.abs() < 1e-5, "{turned}");
    }

    /// The guide's `contested_tri_beside_split_square` family (§6.4 "General
    /// note"): a unit square split by its diagonal merges first with key 0 and
    /// influences `Tc`, whose quad with the contested `Ta` is a 60°/120°
    /// parallelogram (error 1/3, alignment 2/3). The rival `Tb` makes a right
    /// trapezoid with `Ta` whose slanted corners sit `rival_slant_degrees` off a
    /// right angle (error `slant / 180`). Returns `(faces, tc, tb)`.
    fn build_tri_beside_split_square(
        mesh: &mut LoopMesh,
        rival_slant_degrees: f32,
    ) -> (Vec<FaceKey>, FaceKey, FaceKey) {
        let sqrt3 = 3.0f32.sqrt();
        let p = |x: f32, y: f32| Vec3::new(x, y, 0.0);
        let verts: Vec<VertexKey> = [
            p(0.0, 0.0),
            p(1.0, 0.0),
            p(1.0, 1.0),
            p(0.0, 1.0),
            p(1.0 + sqrt3, 1.0),
            p(1.0 + sqrt3, 2.0),
            p(1.0 - rival_slant_degrees.to_radians().tan(), 2.0),
        ]
        .iter()
        .map(|&position| mesh.create_vertex(position))
        .collect();
        let lower = face_from_indices(mesh, &verts, &[0, 1, 2]);
        let upper = face_from_indices(mesh, &verts, &[0, 2, 3]);
        let tc = face_from_indices(mesh, &verts, &[1, 4, 2]);
        let ta = face_from_indices(mesh, &verts, &[4, 5, 2]);
        let tb = face_from_indices(mesh, &verts, &[2, 5, 6]);
        (vec![lower, upper, tc, ta, tb], tc, tb)
    }

    fn split_square_survivor(
        rival_slant_degrees: f32,
        topology_influence: f32,
    ) -> (FaceKey, FaceKey, Vec<FaceKey>) {
        let mut mesh = LoopMesh::new();
        let (faces, tc, tb) = build_tri_beside_split_square(&mut mesh, rival_slant_degrees);
        let result = mesh.join_triangles(&faces, influence_params(topology_influence));
        mesh.validate_topology();
        (tc, tb, result.unmerged)
    }

    /// §6.3 cap: at influence 2 the multiplier saturates at 0.99, leaving the
    /// aligned key at 1/300. A rival at 1/150 loses; one at 1/600 still wins.
    #[test]
    fn topology_influence_cap_brackets_the_rival() {
        let (_tc, tb, unmerged) = split_square_survivor(1.2, 2.0);
        assert_eq!(unmerged, vec![tb], "aligned key 1/300 beats a 1/150 rival");
        let (tc, _tb, unmerged) = split_square_survivor(0.3, 2.0);
        assert_eq!(unmerged, vec![tc], "a 1/600 rival beats aligned key 1/300");
        let (tc, _tb, unmerged) = split_square_survivor(1.2, 0.0);
        assert_eq!(unmerged, vec![tc], "without influence the rival wins");
    }

    /// §6.3 alignment: at influence 1.2 with alignment 2/3 the multiplier is
    /// 0.8, so the aligned key is 1/15. A rival at 1/12 loses; one at 1/20 wins.
    #[test]
    fn topology_influence_alignment_brackets_the_rival() {
        let (_tc, tb, unmerged) = split_square_survivor(15.0, 1.2);
        assert_eq!(unmerged, vec![tb], "aligned key 1/15 beats a 1/12 rival");
        let (tc, _tb, unmerged) = split_square_survivor(9.0, 1.2);
        assert_eq!(unmerged, vec![tc], "a 1/20 rival beats aligned key 1/15");
    }

    /// The guide's `contested_tri_beside_sheared_quad` family: a pre-existing
    /// 60°/120° parallelogram `P` (sides 1 and 2, error 1/3) seeds `Tc`, whose
    /// quad with the contested `Ta` is `P`'s next grid cell (alignment 1). `Ta`
    /// has a right angle, so the rival `Tb` makes a right trapezoid with it
    /// whose slanted corners sit `rival_slant_degrees` off a right angle.
    ///
    /// With `with_second_row`, a second contested cell continues the grid past
    /// `Ta` (`Tc2` aligned, `Tb2` the rival at `second_slant_degrees`), reached
    /// only by the quad `Tc + Ta` builds. Returns `(faces, [tc, tb, tc2, tb2])`;
    /// the last two are `tc`/`tb` again without the second row.
    fn build_tri_beside_sheared_quad(
        mesh: &mut LoopMesh,
        rival_slant_degrees: f32,
        second_row: Option<f32>,
    ) -> (Vec<FaceKey>, [FaceKey; 4]) {
        let sqrt3 = 3.0f32.sqrt();
        let p = |x: f32, y: f32| Vec3::new(x, y, 0.0);
        let mut positions = vec![
            p(0.0, 0.0),
            p(1.0, 0.0),
            p(2.0, sqrt3),
            p(1.0, sqrt3),
            p(2.0, 0.0),
            p(3.0, sqrt3),
            p(3.0, -rival_slant_degrees.to_radians().tan()),
        ];
        if let Some(second_slant_degrees) = second_row {
            positions.extend([
                p(4.0, 2.0 * sqrt3),
                p(3.0, 2.0 * sqrt3),
                p(4.0, sqrt3 - second_slant_degrees.to_radians().tan()),
            ]);
        }
        let verts: Vec<VertexKey> = positions
            .iter()
            .map(|&position| mesh.create_vertex(position))
            .collect();
        let parallelogram = face_from_indices(mesh, &verts, &[0, 1, 2, 3]);
        let tc = face_from_indices(mesh, &verts, &[1, 4, 2]);
        let ta = face_from_indices(mesh, &verts, &[4, 5, 2]);
        let tb = face_from_indices(mesh, &verts, &[4, 6, 5]);
        let mut faces = vec![parallelogram, tc, ta, tb];
        let [tc2, tb2] = if second_row.is_some() {
            let tc2 = face_from_indices(mesh, &verts, &[2, 5, 8]);
            let ta2 = face_from_indices(mesh, &verts, &[5, 7, 8]);
            let tb2 = face_from_indices(mesh, &verts, &[5, 9, 7]);
            faces.extend([tc2, ta2, tb2]);
            [tc2, tb2]
        } else {
            [tc, tb]
        };
        (faces, [tc, tb, tc2, tb2])
    }

    /// §6.1 seed: at influence 1.5 the parallelogram seeds with
    /// `1/3 × 0.515`, so the aligned key is about 0.1733. A 0.2 rival loses; a
    /// 0.15 rival wins.
    #[test]
    fn topology_influence_seed_brackets_the_rival() {
        let mut flip = LoopMesh::new();
        let (faces, [_tc, tb, _, _]) = build_tri_beside_sheared_quad(&mut flip, 36.0, None);
        let result = flip.join_triangles(&faces, influence_params(1.5));
        assert_eq!(
            result.unmerged,
            vec![tb],
            "aligned key 0.1733 beats a 0.2 rival"
        );
        flip.validate_topology();

        let mut hold = LoopMesh::new();
        let (faces, [tc, _tb, _, _]) = build_tri_beside_sheared_quad(&mut hold, 27.0, None);
        let result = hold.join_triangles(&faces, influence_params(1.5));
        assert_eq!(
            result.unmerged,
            vec![tc],
            "a 0.15 rival beats aligned key 0.1733"
        );
        hold.validate_topology();
    }

    /// §6.2: the quad `Tc + Ta` builds influences with the key it was popped
    /// with (about 0.1733), not its recomputed error (1/3, which equals `Tc2`'s
    /// and so would leave it unchanged). The discount carries forward and
    /// `Tc2` beats a 0.25 rival it would otherwise lose to.
    #[test]
    fn topology_influence_merged_quad_passes_on_popped_key() {
        let mut mesh = LoopMesh::new();
        let (faces, [_tc, tb, _tc2, tb2]) =
            build_tri_beside_sheared_quad(&mut mesh, 36.0, Some(45.0));
        let result = mesh.join_triangles(&faces, influence_params(1.5));
        assert_eq!(result.joined.len(), 2);
        assert_eq!(result.unmerged, vec![tb, tb2]);
        mesh.validate_topology();
    }

    /// A pre-existing right trapezoid `Q = t0 t1 t2 t3` (corners 90°, 45°,
    /// 135°, 90°; §5.1 error 1/4) with its first loop at `t[first_corner]`.
    /// Across its slanted side `t1–t2`, `Tc + Ta` would build `C`, `Q` turned
    /// 180° about that side's midpoint (so `C`'s edges are `Q`'s reversed, and
    /// its error is also 1/4). `Tb` contests `Ta` with a right trapezoid whose
    /// slanted corners sit 7.125° and 18.975° off a right angle, error 0.145.
    ///
    /// Returns `(faces, verts, tc, tb)`: `verts` are `t0..t3`, then `D`, `A`,
    /// `Y`, where the half-turn maps `t0 → A`, `t1 → t2`, `t2 → t1`, `t3 → D`.
    fn build_trapezoid_beside_turned_copy(
        mesh: &mut LoopMesh,
        first_corner: usize,
    ) -> (Vec<FaceKey>, Vec<VertexKey>, FaceKey, FaceKey) {
        let p = |x: f32, y: f32| Vec3::new(x, y, 0.0);
        let rival_offset = 2.0 * 18.975f32.to_radians().tan();
        let verts: Vec<VertexKey> = [
            p(0.0, 0.0),
            p(2.25, 0.0),
            p(0.25, 2.0),
            p(0.0, 2.0),
            p(2.5, 0.0),
            p(2.5, 2.0),
            p(2.5 + rival_offset, 2.0),
        ]
        .iter()
        .map(|&position| mesh.create_vertex(position))
        .collect();
        let quad_corners: Vec<usize> = (0..4).map(|i| (i + first_corner) % 4).collect();
        let quad = face_from_indices(mesh, &verts, &quad_corners);
        let tc = face_from_indices(mesh, &verts, &[2, 1, 5]);
        let ta = face_from_indices(mesh, &verts, &[1, 4, 5]);
        let tb = face_from_indices(mesh, &verts, &[4, 6, 5]);
        (vec![quad, tc, ta, tb], verts, tc, tb)
    }

    /// §6.3 for a non-parallelogram: with `C`'s edges `Q`'s reversed, the
    /// alignment depends on `r`, how many corners `C`'s list (from §3.3)
    /// starts after `Q`'s (from its first loop). By hand from §6.3, with `Q`'s
    /// edge directions at 180°, 315°, 0°, 90°: `r` of 0 or 3 gives a best
    /// total of 0, so `a = 1`; `r` of 1 or 2 gives a best total of 90°, so
    /// `a = 1/2`.
    ///
    /// At influence 1.5 the seed is `1/4 × 0.515`, and the aligned key is
    /// 0.12996 at `a = 1` (multiplier capped at 0.99) or 0.15906 at `a = 1/2`
    /// (multiplier 0.75). The 0.145 rival loses to the first and beats the
    /// second, so the merge outcome reads `Q`'s start loop.
    #[test]
    fn topology_influence_alignment_reads_quad_from_its_first_loop() {
        let mut saw_aligned = false;
        let mut saw_misaligned = false;
        for first_corner in 0..4 {
            let mut mesh = LoopMesh::new();
            let (faces, verts, tc, tb) =
                build_trapezoid_beside_turned_copy(&mut mesh, first_corner);
            let quad = faces[0];
            let quad_list = [verts[0], verts[1], verts[2], verts[3]];
            let candidate_list = [verts[5], verts[2], verts[1], verts[4]];
            mesh.calc_face_normals();

            let quad_start = mesh.loop_vertex(mesh.face_first_loop(quad));
            let quad_offset = quad_list
                .iter()
                .position(|&vertex| vertex == quad_start)
                .unwrap();
            assert_eq!(quad_offset, first_corner);
            let diagonal = mesh.query_edge_exists(verts[1], verts[5]).unwrap();
            let candidate_start = mesh.loop_vertex(mesh.edge_radial_entry(diagonal).unwrap());
            let candidate_offset = candidate_list
                .iter()
                .position(|&vertex| vertex == candidate_start)
                .unwrap();

            let relative = (candidate_offset + 4 - quad_offset) % 4;
            let expected_alignment = if relative == 0 || relative == 3 {
                1.0
            } else {
                0.5
            };
            let hinge = mesh.query_edge_exists(verts[1], verts[2]).unwrap();
            let alignment = mesh.join_triangles_hinged_alignment(
                &mesh.join_triangles_quad_corners_of_face(quad),
                mesh.face_normal(quad),
                hinge,
                diagonal,
            );
            assert!(
                (alignment - expected_alignment).abs() < 1e-3,
                "first corner {first_corner}, r {relative}: a {alignment}, expected {expected_alignment}"
            );

            let result = mesh.join_triangles(&faces, influence_params(1.5));
            if relative == 0 || relative == 3 {
                saw_aligned = true;
                assert_eq!(result.unmerged, vec![tb], "first corner {first_corner}");
            } else {
                saw_misaligned = true;
                assert_eq!(result.unmerged, vec![tc], "first corner {first_corner}");
            }
            mesh.validate_topology();
        }
        assert!(saw_aligned && saw_misaligned);
    }

    /// §6.2 compounding through the real walk: a dart `Q` (reflex at `V`)
    /// with a 20° wedge outside `V` filled by the fan `T1`, `T2`, which share
    /// the edge `V–X`. That edge is reached once through each triangle, each
    /// time across its own hinge. §6.3 gives the (concave) candidate quad an
    /// alignment between 0.66 and 0.81 whatever the start offsets, so at
    /// influence 2 both multipliers saturate at 0.99. From a key of 1 against
    /// an influencer error of 0 the key ends at `(1 − 0.99)² = 1e-4`; a single
    /// re-score would leave `0.01`.
    #[test]
    fn topology_influence_fan_edge_is_rescored_once_per_hinge() {
        let mut mesh = LoopMesh::new();
        let wedge = 20.0f32.to_radians();
        let p = |x: f32, y: f32| Vec3::new(x, y, 0.0);
        let positions = [
            p(0.0, 0.0),                                             // V
            p(1.0, 0.0),                                             // P1
            p(wedge.cos(), wedge.sin()),                             // P2
            p(-3.0, -0.5),                                           // F
            p(0.5 * (wedge / 2.0).cos(), 0.5 * (wedge / 2.0).sin()), // X
        ];
        let verts: Vec<VertexKey> = positions
            .iter()
            .map(|&position| mesh.create_vertex(position))
            .collect();
        let quad = face_from_indices(&mut mesh, &verts, &[0, 2, 3, 1]);
        face_from_indices(&mut mesh, &verts, &[0, 1, 4]);
        face_from_indices(&mut mesh, &verts, &[0, 4, 2]);
        mesh.calc_face_normals();
        let fan_edge = mesh.query_edge_exists(verts[0], verts[4]).unwrap();

        let mut heap = std::collections::BinaryHeap::new();
        let mut current_error = std::collections::HashMap::new();
        current_error.insert(fan_edge, (1.0f32, 0u32));
        mesh.join_triangles_reprioritise_quad(
            quad,
            mesh.face_normal(quad),
            0.0,
            2.0,
            &mut heap,
            &mut current_error,
        );
        assert_eq!(heap.len(), 2, "one re-score per hinge");
        let (rescored, _) = current_error[&fan_edge];
        assert!((rescored - 1e-4).abs() < 1e-7, "{rescored}");
    }

    /// The slot is a set (§8): a seed quad listed twice seeds once. In the
    /// sheared-quad family at influence 1.5, one seed leaves the aligned key at
    /// 0.17328 and a second would compound it to 0.17168, so a rival at 0.1725
    /// wins only if the duplicate is ignored.
    #[test]
    fn topology_influence_duplicate_seed_quad_seeds_once() {
        let mut mesh = LoopMesh::new();
        let rival_slant = 0.1725 * 180.0;
        let (mut faces, [tc, _tb, _, _]) =
            build_tri_beside_sheared_quad(&mut mesh, rival_slant, None);
        faces.push(faces[0]);
        let result = mesh.join_triangles(&faces, influence_params(1.5));
        assert_eq!(result.unmerged, vec![tc]);
        mesh.validate_topology();
    }

    fn register_uv_layer(mesh: &mut LoopMesh, name: &'static str) -> ElementAttributeKey {
        mesh.register_loop_attribute(ElementAttributeDesc::numeric(
            AttributeKey::custom(name),
            AttrType::Vec2,
        ))
        .expect("uv layer registers")
    }

    fn register_col_layer(mesh: &mut LoopMesh, name: &'static str) -> ElementAttributeKey {
        mesh.register_loop_attribute(ElementAttributeDesc::numeric(
            AttributeKey::custom(name),
            AttrType::Vec4,
        ))
        .expect("colour layer registers")
    }

    fn register_byte_col_layer(mesh: &mut LoopMesh, name: &'static str) -> ElementAttributeKey {
        mesh.register_loop_attribute(ElementAttributeDesc::numeric(
            AttributeKey::custom(name),
            AttrType::Vec4U8,
        ))
        .expect("byte colour layer registers")
    }

    /// Set per-loop UVs so the two triangles disagree at the shared-diagonal
    /// endpoints: the lower face's corners get one constant UV, the upper
    /// face's another, so the shared edge is an island boundary.
    fn set_loop_uvs_island_split(
        mesh: &mut LoopMesh,
        lower: FaceKey,
        upper: FaceKey,
        layer: ElementAttributeKey,
    ) {
        for face in [lower, upper] {
            let value = if face == lower { 0.0 } else { 0.5 };
            for loop_key in mesh.face_loop_keys(face) {
                mesh.loop_attribs_mut()
                    .set_vec2(layer, loop_key.as_usize(), [value, value]);
            }
        }
    }

    fn set_loop_cols_island_split(
        mesh: &mut LoopMesh,
        lower: FaceKey,
        upper: FaceKey,
        layer: ElementAttributeKey,
    ) {
        for face in [lower, upper] {
            let value = if face == lower { 0.0 } else { 0.5 };
            for loop_key in mesh.face_loop_keys(face) {
                mesh.loop_attribs_mut().set_vec4(
                    layer,
                    loop_key.as_usize(),
                    [value, value, value, 1.0],
                );
            }
        }
    }

    fn set_loop_byte_cols_island_split(
        mesh: &mut LoopMesh,
        lower: FaceKey,
        upper: FaceKey,
        layer: ElementAttributeKey,
    ) {
        for face in [lower, upper] {
            let value = if face == lower { 0 } else { 128 };
            for loop_key in mesh.face_loop_keys(face) {
                mesh.loop_attribs_mut().set_vec4u8(
                    layer,
                    loop_key.as_usize(),
                    [value, value, value, 255],
                );
            }
        }
    }

    /// A flat triangle and one folded 30° from it about the shared edge
    /// `p0–p1`, built in either order, with normals current. Returns
    /// `(flat, folded, shared)`.
    fn build_folded_tri_pair(
        mesh: &mut LoopMesh,
        folded_first: bool,
    ) -> (FaceKey, FaceKey, EdgeKey) {
        let fold = 30.0f32.to_radians();
        let p0 = mesh.create_vertex(Vec3::new(0.0, 0.0, 0.0));
        let p1 = mesh.create_vertex(Vec3::new(0.0, 1.0, 0.0));
        let flat_apex = mesh.create_vertex(Vec3::new(-1.0, 0.5, 0.0));
        let folded_apex = mesh.create_vertex(Vec3::new(fold.cos(), 0.5, fold.sin()));
        let (flat, folded) = if folded_first {
            let folded = build_tri_from_verts(mesh, [p1, p0, folded_apex]);
            let flat = build_tri_from_verts(mesh, [p0, p1, flat_apex]);
            (flat, folded)
        } else {
            let flat = build_tri_from_verts(mesh, [p0, p1, flat_apex]);
            let folded = build_tri_from_verts(mesh, [p1, p0, folded_apex]);
            (flat, folded)
        };
        mesh.calc_face_normals();
        let shared = mesh.query_edge_exists(p0, p1).unwrap();
        (flat, folded, shared)
    }

    /// §5.4: inside the operator's body the quad carries the stored normal of
    /// the triangle holding the merged edge's radial-entry loop, which on a
    /// freshly built pair is the triangle created second. Run nested inside
    /// another operator, the quad keeps it (15° from its geometric normal on
    /// this 30° fold) until the outer operator returns and refreshes.
    #[test]
    fn nested_merged_quad_keeps_entry_triangle_stored_normal() {
        for folded_first in [false, true] {
            let mut mesh = LoopMesh::new();
            let (flat, folded, shared) = build_folded_tri_pair(&mut mesh, folded_first);
            let entry_triangle = mesh.loop_face(mesh.edge_radial_entry(shared).unwrap());
            let created_second = if folded_first { flat } else { folded };
            assert_eq!(entry_triangle, created_second);
            let entry_normal = mesh.face_normal(entry_triangle);

            let quad = mesh.run_operator_refreshing_normals(|mesh| {
                let result = mesh.join_triangles(&[flat, folded], JoinTrianglesParams::default());
                assert_eq!(result.joined.len(), 1);
                let quad = result.joined[0];
                let stored = mesh.face_normal(quad);
                assert_eq!(stored, entry_normal, "folded_first={folded_first}");
                let computed = mesh.face_compute_normal(quad);
                assert!(
                    (stored.angle_between(computed) - 15f32.to_radians()).abs() < 1e-3,
                    "stored {stored}, computed {computed}"
                );
                quad
            });
            assert_eq!(mesh.face_normal(quad), mesh.face_compute_normal(quad));
            mesh.validate_topology();
        }
    }

    /// `BMESH.md` §11.3: run as the outermost operator, join-triangles returns
    /// with every stored normal refreshed, so the merged quad stores its own
    /// geometric normal, and so does every vertex.
    #[test]
    fn outermost_join_triangles_refreshes_output_normals() {
        let mut mesh = LoopMesh::new();
        let (flat, folded, _) = build_folded_tri_pair(&mut mesh, false);
        let result = mesh.join_triangles(&[flat, folded], JoinTrianglesParams::default());
        assert_eq!(result.joined.len(), 1);
        crate::loopmesh::test_support::assert_face_normals_refreshed(&mesh);
        let quad_normal = mesh.face_compute_normal(result.joined[0]);
        for vertex in mesh.face_vert_keys(result.joined[0]) {
            assert!(
                (mesh.vertex_normal(vertex) - quad_normal).length() < 1e-5,
                "a vertex of the lone quad takes the quad's refreshed normal"
            );
        }
        mesh.validate_topology();
    }

    /// §4.3: the fold gate reads the triangles' stored normals. A flat pair
    /// whose apex is then folded 90° without a refresh still stores coplanar
    /// normals, so the tight gate that blocks a current 90° fold lets it merge.
    #[test]
    fn fold_gate_reads_stale_stored_normals() {
        let mut mesh = LoopMesh::new();
        let (lower, upper, verts) = two_tris_shared_edge(&mut mesh);
        mesh.set_vertex_position(verts[3], Vec3::new(0.0, 0.0, 1.0));
        let result = mesh.join_triangles(
            &[lower, upper],
            JoinTrianglesParams {
                angle_face_threshold: 0.1,
                ..Default::default()
            },
        );
        assert_eq!(
            result.joined.len(),
            1,
            "the stale flat normals pass the gate"
        );
        assert_eq!(mesh.face_count(), 1);
        mesh.validate_topology();
    }
}
