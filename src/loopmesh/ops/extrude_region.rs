use smallvec::SmallVec;

use super::extrude_mixed::DeleteDecisionEdges;
use super::join_triangles::{SEAM_ATTRIBUTE, SHARP_ATTRIBUTE};
use crate::loopmesh::*;

/// The header flags an extrude duplicate takes from its source (EXTRUDE.md
/// §3.4, §11.1). Selection never carries over.
pub(super) const DUPLICATE_COPIED_FLAGS: ElementFlags =
    ElementFlags::SMOOTH.union(ElementFlags::HIDDEN);

/// Whether the vertical edges an edge-only pass creates take region extrude's
/// seam / sharp inference (EXTRUDE.md §4.4) or keep the creation defaults.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum VerticalEdgeMarks {
    /// Standalone edge-only extrude.
    Defaults,
    /// Edges a region extrude routes to the edge-only pass.
    InferFromRegion,
}

/// The seam and sharp edge layers a region extrude's vertical edges read and
/// write (EXTRUDE.md §4.4), looked up once per call. A missing layer means no
/// edge carries that mark, so inference never needs to register one.
#[derive(Clone, Copy, Debug)]
pub(super) struct VerticalEdgeMarkLayers {
    seam: Option<ElementAttributeKey>,
    sharp: Option<ElementAttributeKey>,
}

impl LoopMesh {
    /// Extrude a region of selected faces.
    ///
    /// Every vertex and edge referenced by any face in `faces` is duplicated.
    /// For each *boundary* edge (one with exactly one selected face on its
    /// radial cycle), a "wall" quad is created spanning the original edge to
    /// its duplicate.
    ///
    /// When some selected edge has an unselected face, each selected face's
    /// perimeter is re-anchored to the duplicate vertices/edges, leaving the
    /// original boundary edges attached to the unselected neighbours, and the
    /// interior edges of the selection (every radial face selected) are
    /// deleted along with any interior vertex they leave without edges.
    /// Otherwise (a surround-free selection) the originals are kept and
    /// flipped beside a fresh duplicate cap, as with `use_keep_orig`
    /// (EXTRUDE.md §3.2.1).
    ///
    /// Non-manifold edges are handled by their selected-face count alone
    /// (EXTRUDE.md §3.3): one selected face gives one wall whatever else is
    /// on the radial; two or more give no wall, so with an unselected face
    /// also present the original and duplicate are left as an unwalled seam.
    ///
    /// This is a pure-topology op; the caller is responsible for displacing the
    /// new vertices after it returns.
    ///
    /// Customdata: every new vertex copies its source vertex's attribs;
    /// every duplicated edge copies its source edge's attribs; a kept
    /// original's duplicate cap copies its face attribs and stored normal.
    /// Each wall copies from the loop after the wall's own in the original
    /// edge's radial cycle, read right after the wall is built (EXTRUDE.md
    /// §4.3, §4.7): that loop's face gives the wall's face attribs and stored
    /// normal, and its corners give the wall's four corner loops. The delete pass and the kept-original flip
    /// have run by then, so that loop is the surround's when the originals
    /// were deleted, and the kept input face's on a mesh-boundary edge when
    /// they were kept. Both the original-side and duplicate-side corners take
    /// the source's corner at the matching endpoint, so each wall column reads
    /// identically top and bottom. A wall alone on its original edge (a
    /// mesh-boundary edge whose input face was deleted) keeps default loop
    /// and face customdata and a zero stored normal. The kept-original flip
    /// (§6.1) negates each kept face's stored normal with its winding.
    /// The newly-created side ("vertical") edges between old and new verts
    /// take default attribute values, except that each is marked seam or
    /// sharp when an edge with two or more faces at its duplicate end is
    /// (§4.4).
    ///
    /// Header flags: every duplicate and cap carries its source's smooth and
    /// hidden flags; a wall takes its source face's smooth flag and is
    /// visible (§3.4, §4.3). Nothing new is selected.
    ///
    /// Every edge of a face in `faces` counts as named, so this is the call
    /// that names the faces' edges too, as an editor selection does: those
    /// edges are what the delete decision tests (EXTRUDE.md §3.1). For the
    /// faces-only `geom`, which tests no edge and so keeps and flips every
    /// original, call [`extrude_region_geom`](Self::extrude_region_geom) with
    /// `edges` empty.
    ///
    /// See `bmesh-guides/operators/EXTRUDE.md` for the full algorithm
    /// description and parity contract.
    pub fn extrude_region(&mut self, faces: &[FaceKey]) -> ExtrudeResult {
        self.run_operator_refreshing_normals(|mesh| mesh.extrude_region_body(faces))
    }

    fn extrude_region_body(&mut self, faces: &[FaceKey]) -> ExtrudeResult {
        self.extrude_region_faces_closure(&ExtrudeRegionParams {
            faces,
            ..Default::default()
        })
    }

    /// [`extrude_region`](Self::extrude_region) with the `use_normal_flip`
    /// parameter exposed: when set, each side-wall quad's winding is reversed
    /// (EXTRUDE.md §4.2 / §5). The default (`false`) winds each wall so its
    /// loop on the duplicate edge runs opposite the duplicate face's loop;
    /// flipping reverses that choice, so the wall's outward normal points the
    /// other way. Topology (counts, incidence) is identical either way — only
    /// the per-wall loop direction differs.
    ///
    /// As with [`extrude_region`](Self::extrude_region), each face's edges
    /// count as named in the delete decision (EXTRUDE.md §3.1); for a
    /// faces-only `geom`, use [`extrude_region_geom`](Self::extrude_region_geom).
    pub fn extrude_region_ex(&mut self, faces: &[FaceKey], use_normal_flip: bool) -> ExtrudeResult {
        self.run_operator_refreshing_normals(|mesh| {
            mesh.extrude_region_ex_body(faces, use_normal_flip)
        })
    }

    fn extrude_region_ex_body(
        &mut self,
        faces: &[FaceKey],
        use_normal_flip: bool,
    ) -> ExtrudeResult {
        self.extrude_region_faces_closure(&ExtrudeRegionParams {
            faces,
            use_normal_flip,
            ..Default::default()
        })
    }

    /// [`extrude_region_ex`](Self::extrude_region_ex) with per-edge wall
    /// suppression (EXTRUDE.md §4.6). No side-wall face is built for an edge in
    /// `edges_exclude`; its duplicate is still made and stays. The original
    /// stays too, unless the edge has no face when its wall would be built: a
    /// mesh-boundary edge whose only face the delete pass removed. Then the
    /// original is killed, with each endpoint the kill leaves with no edge,
    /// and it drops out of the maps. Every non-excluded boundary edge builds
    /// its wall exactly as the plain region extrude does. Passing an empty
    /// `edges_exclude` is byte-for-byte identical to
    /// [`extrude_region_ex`](Self::extrude_region_ex).
    ///
    /// An excluded edge that is *interior* to the selection (every radial face
    /// selected) is a silent no-op for exclusion purposes: interior edges never
    /// get walls, so there is nothing to suppress (EXTRUDE.md §8.9).
    ///
    /// `use_keep_orig` selects the "shell"/"thicken" semantics of EXTRUDE.md
    /// §3.2: when clear (the default) each input face is replaced by its
    /// duplicate — the original face's loops are re-anchored onto the duplicate
    /// verts/edges so the original *becomes* the lifted cap. When set, both the
    /// original interior face *and* a freshly-built duplicate cap persist,
    /// joined by the same boundary side walls, and the delete pass is skipped.
    /// The kept originals are flipped per §6.1 before the walls are built, and
    /// every region edge keeps its kept face, so an exclude only suppresses
    /// the wall.
    ///
    /// As with [`extrude_region`](Self::extrude_region), each face's edges
    /// count as named in the delete decision (EXTRUDE.md §3.1); for a
    /// faces-only `geom`, use [`extrude_region_geom`](Self::extrude_region_geom).
    pub fn extrude_region_exclude(
        &mut self,
        faces: &[FaceKey],
        edges_exclude: &[EdgeKey],
        use_keep_orig: bool,
        use_normal_flip: bool,
    ) -> ExtrudeResult {
        self.run_operator_refreshing_normals(|mesh| {
            mesh.extrude_region_exclude_body(faces, edges_exclude, use_keep_orig, use_normal_flip)
        })
    }

    fn extrude_region_exclude_body(
        &mut self,
        faces: &[FaceKey],
        edges_exclude: &[EdgeKey],
        use_keep_orig: bool,
        use_normal_flip: bool,
    ) -> ExtrudeResult {
        self.extrude_region_faces_closure(&ExtrudeRegionParams {
            faces,
            edges_exclude,
            use_keep_orig,
            use_normal_flip,
            ..Default::default()
        })
    }

    /// Kept-original region extrude with the EXTRUDE.md §6.1 winding flip
    /// suppressed (`skip_input_flip`).
    ///
    /// Identical to
    /// [`extrude_region_exclude`](Self::extrude_region_exclude) with
    /// `use_keep_orig = true`, `use_normal_flip = false`, and no excluded
    /// edges — each input face is kept in place, a fresh duplicate cap and the
    /// boundary side walls are built — *except* that the kept originals are
    /// **not** put through the §6.1 cleanup flip. Their loop-cycle winding is
    /// preserved exactly as it was on input.
    ///
    /// This is the escape hatch chained operators (e.g. spin) want: they need
    /// both copies for the next iteration but manage the originals' orientation
    /// themselves, so the §6.1 flip — which would reverse the kept originals to
    /// face outward of the wall cavity — must not fire.
    ///
    /// As with [`extrude_region`](Self::extrude_region), each face's edges
    /// count as named in the delete decision (EXTRUDE.md §3.1); for a
    /// faces-only `geom`, use [`extrude_region_geom`](Self::extrude_region_geom).
    pub fn extrude_region_keep_orig_skip_input_flip(&mut self, faces: &[FaceKey]) -> ExtrudeResult {
        self.run_operator_refreshing_normals(|mesh| {
            mesh.extrude_region_keep_orig_skip_input_flip_body(faces)
        })
    }

    fn extrude_region_keep_orig_skip_input_flip_body(
        &mut self,
        faces: &[FaceKey],
    ) -> ExtrudeResult {
        self.extrude_region_faces_closure(&ExtrudeRegionParams {
            faces,
            use_keep_orig: true,
            skip_input_flip: true,
            ..Default::default()
        })
    }

    /// [`extrude_region_ex`](Self::extrude_region_ex) with the
    /// `use_normal_from_adjacent` winding cue exposed (EXTRUDE.md §5).
    ///
    /// The default region extrude derives each side-wall's winding from the
    /// *duplicated* face's loop direction across the boundary edge — i.e. from
    /// the lifted region itself. When `use_normal_from_adjacent` is set, the
    /// cue is the original edge's radial entry loop as it stands when the wall
    /// is built, after the delete pass and the kept-original flip (§5.1): the
    /// surround's loop once the originals are deleted, or the kept input
    /// face's when it is the entry. An edge left with no loop (a mesh-boundary
    /// edge whose input face was deleted) gives a fixed reversed cue; its wall
    /// reverses against the default only when the input face's loop on the
    /// edge started at the edge's first vert (§5.2). On a consistently wound mesh
    /// a surround loop or a kept, flipped input loop agrees with the default.
    /// `use_normal_flip` still flips whichever cue was chosen.
    ///
    /// This is the form chained operators (e.g. spin) want: successive
    /// iterations' walls stay wound consistently with the surround they grow
    /// out of, rather than with whatever orientation the duplicate sub-step
    /// happened to give the fresh cap.
    ///
    /// Topology (counts, incidence) is identical to
    /// [`extrude_region_ex`](Self::extrude_region_ex); only per-wall loop
    /// direction can change.
    ///
    /// As with [`extrude_region`](Self::extrude_region), each face's edges
    /// count as named in the delete decision (EXTRUDE.md §3.1); for a
    /// faces-only `geom`, use [`extrude_region_geom`](Self::extrude_region_geom).
    pub fn extrude_region_ex_normal_from_adjacent(
        &mut self,
        faces: &[FaceKey],
        use_normal_flip: bool,
        use_normal_from_adjacent: bool,
    ) -> ExtrudeResult {
        self.run_operator_refreshing_normals(|mesh| {
            mesh.extrude_region_ex_normal_from_adjacent_body(
                faces,
                use_normal_flip,
                use_normal_from_adjacent,
            )
        })
    }

    fn extrude_region_ex_normal_from_adjacent_body(
        &mut self,
        faces: &[FaceKey],
        use_normal_flip: bool,
        use_normal_from_adjacent: bool,
    ) -> ExtrudeResult {
        self.extrude_region_faces_closure(&ExtrudeRegionParams {
            faces,
            use_normal_flip,
            use_normal_from_adjacent,
            ..Default::default()
        })
    }

    /// [`extrude_region_ex`](Self::extrude_region_ex) with the
    /// `use_dissolve_ortho_edges` post-pass exposed (EXTRUDE.md §7).
    ///
    /// Runs the standard region extrude first, then — when
    /// `use_dissolve_ortho_edges` is set — cleans up any side wall that ended up
    /// lying in the plane of the extruded region. Such "fold walls" arise when a
    /// boundary edge's surround (un-extruded neighbour) face is itself roughly
    /// parallel to the extrude direction: its normal is then nearly
    /// perpendicular to the region's average normal, so the wall built on that
    /// edge would be a zero-thickness crease in the surface.
    ///
    /// The post-pass (§7): compute the average normal of the lifted caps; for
    /// each boundary edge whose surround face's normal is within `1e-4` (by
    /// absolute dot product) of perpendicular to that average, absorb the wall
    /// back into the surround by killing the shared original edge
    /// (join-face-kill-edge), then collapse any boundary vert that the absorption
    /// has reduced to an edge-pair vertex along its flagged candidate edge.
    ///
    /// With `use_dissolve_ortho_edges = false` this is byte-for-byte identical to
    /// [`extrude_region_ex`](Self::extrude_region_ex): the fold walls are
    /// retained as standalone faces.
    ///
    /// As with [`extrude_region`](Self::extrude_region), each face's edges
    /// count as named in the delete decision (EXTRUDE.md §3.1); for a
    /// faces-only `geom`, use [`extrude_region_geom`](Self::extrude_region_geom).
    pub fn extrude_region_ex_dissolve_ortho(
        &mut self,
        faces: &[FaceKey],
        use_normal_flip: bool,
        use_dissolve_ortho_edges: bool,
    ) -> ExtrudeResult {
        self.run_operator_refreshing_normals(|mesh| {
            mesh.extrude_region_ex_dissolve_ortho_body(
                faces,
                use_normal_flip,
                use_dissolve_ortho_edges,
            )
        })
    }

    fn extrude_region_ex_dissolve_ortho_body(
        &mut self,
        faces: &[FaceKey],
        use_normal_flip: bool,
        use_dissolve_ortho_edges: bool,
    ) -> ExtrudeResult {
        self.extrude_region_faces_closure(&ExtrudeRegionParams {
            faces,
            use_normal_flip,
            use_dissolve_ortho_edges,
            ..Default::default()
        })
    }

    /// EXTRUDE.md §7 ortho-edge dissolve post-pass. Runs after every pass has
    /// built its walls; absorbs every wall whose original edge's lone other
    /// face lies (nearly) in the plane of the extrude direction back into that
    /// face, then collapses the boundary verts the absorption strands as
    /// edge-pair vertices. `result` is the merged output of every routed pass,
    /// so walls the edge-only pass built are gated too (§7.2: every
    /// boundary-map entry). It kills elements `result` lists but creates
    /// none, so the caller can drop the dead ones by liveness alone.
    pub(super) fn dissolve_ortho_walls(&mut self, caps: &[FaceKey], result: &ExtrudeMixedResult) {
        // §7.1: average normal of the lifted cap set (the duplicate faces). In
        // the delete path the caps are the re-anchored original faces; with the
        // originals kept they are the fresh duplicates, whose normals are the
        // pre-flip input normals (§7.5). Fall back to +Z when the sum cancels
        // to zero.
        let mut avg_normal = Vec3::ZERO;
        for &cap in caps {
            avg_normal += self.face_compute_normal(cap);
        }
        let avg_normal = avg_normal.normalize_or_zero();
        let avg_normal = if avg_normal == Vec3::ZERO {
            Vec3::Z
        } else {
            avg_normal
        };

        let wall_set: std::collections::HashSet<FaceKey> =
            result.wall_faces.iter().copied().collect();

        // The wall's two vertical side edges run from an original boundary vert
        // up to its duplicate. §7.3 records the wall's *near-side* vertical as a
        // collapse-candidate edge; across all of a vert's flanking dissolved
        // walls, that vert's own vertical is always one such near-side, so
        // mapping each original vert to its vertical edge and flagging the
        // verticals of every dissolved wall reproduces the same flagged set.
        //
        // `vert_map`'s first column is the *original* vertex (see the
        // `vert_map_out` build), so an O(B) `old → dup` set is enough to find
        // each side edge's original endpoint without an inner endpoint scan.
        let dup_of_old: std::collections::HashMap<VertexKey, VertexKey> = result
            .vert_map
            .iter()
            .map(|&(old_v, dup_v)| (old_v, dup_v))
            .collect();
        let mut vertical_at_old: std::collections::HashMap<VertexKey, EdgeKey> =
            std::collections::HashMap::with_capacity(result.side_edges.len());
        for &side in &result.side_edges {
            let [a, b] = self.edge_vertices(side);
            // The original endpoint is whichever endpoint is a map key and pairs
            // with the duplicate at the far end; the other endpoint is the dup.
            if dup_of_old.get(&a) == Some(&b) {
                vertical_at_old.insert(a, side);
            } else if dup_of_old.get(&b) == Some(&a) {
                vertical_at_old.insert(b, side);
            }
        }

        // §7.2/§7.3: flag the candidate edges, append the candidate verts in
        // boundary-walk order (deduped), and queue the wall/surround join for
        // each ortho boundary edge. We snapshot the join work before performing
        // any kill so the radial walks read pre-merge topology.
        let mut candidate_edges: std::collections::HashSet<EdgeKey> =
            std::collections::HashSet::new();
        let mut candidate_verts: SmallVec<[VertexKey; 16]> = SmallVec::new();
        let mut joins: Vec<(FaceKey, FaceKey, EdgeKey)> = Vec::new();

        // §7.2 says walk the boundary-map. We iterate the full region edge_map
        // (every original/duplicate pair) instead, and recover the boundary
        // subset by the wall/surround radial test below. This is equivalent: an
        // edge interior to the selection has every radial face selected, so no
        // wall face is built on it and it can never present a (wall, surround)
        // pair — it is filtered out by the `match` that demands both. So is an
        // edge with two or more input faces plus a surround (§3.3): neither
        // interior nor walled, it has no wall on `e_old`. Only true boundary
        // edges carry both a wall and a non-wall (surround) face on `e_old`, so
        // iterating the full map visits exactly the boundary-map.
        for &(e_old, e_dup) in &result.edge_map {
            // §7.2: the gate applies only when `e_old` carried exactly one face
            // before its wall arrived. With the originals deleted that face is
            // the surround; a deleted mesh-boundary edge has only the wall and
            // is skipped. With the originals kept (§7.5) a surround edge also
            // carries the kept input face, so it has two and is never a
            // candidate, while a mesh-boundary edge's one face is the kept input
            // face itself.
            let mut wall_face: Option<FaceKey> = None;
            let mut surround_face: Option<FaceKey> = None;
            let mut non_wall_faces = 0usize;
            let mut radial = self.radial_loops(e_old);
            while let Some(l) = radial.next(self) {
                let face = self.loops.get(l).face;
                if wall_set.contains(&face) {
                    if wall_face.is_none() {
                        wall_face = Some(face);
                    }
                } else {
                    non_wall_faces += 1;
                    if surround_face.is_none() {
                        surround_face = Some(face);
                    }
                }
            }
            let (wall_face, surround_face) = match (wall_face, surround_face) {
                (Some(w), Some(s)) if non_wall_faces == 1 => (w, s),
                _ => continue,
            };

            // §7.2 perpendicularity gate: the surround face is "ortho" when its
            // normal is nearly perpendicular to the region's average normal.
            let surround_normal = self.face_compute_normal(surround_face);
            if surround_normal.dot(avg_normal).abs() >= 1e-4 {
                continue;
            }

            // §7.3: flag `e_old` (about to be killed by the join) and the
            // wall's vertical side edges as collapse-candidate edges; the
            // verticals survive the join and become the edge a §7.4 collapse is
            // taken along. Append both endpoints of `e_old` to the ordered
            // candidate-vert list, each at most once.
            let _ = e_dup;
            candidate_edges.insert(e_old);
            for v in self.edge_vertices(e_old) {
                if let Some(&vertical) = vertical_at_old.get(&v) {
                    candidate_edges.insert(vertical);
                }
                if !candidate_verts.contains(&v) {
                    candidate_verts.push(v);
                }
            }
            // §7.3: absorb the wall into the surround by killing `e_old`.
            joins.push((surround_face, wall_face, e_old));
        }

        // §7.3: perform the join-face-kill-edge merges. The surround survives
        // and absorbs the wall n-gon; `e_old` is killed.
        //
        // §7 describes each ortho wall's absorption independently: join the wall
        // with its surround across `e_old`. It does not describe two queued
        // ortho walls that share a single surround face — an earlier join that
        // grows the surround can invalidate a later join's manifold/single-
        // shared-edge precondition. When that happens the kernel join declines
        // (returns `None`); we honour §7's per-wall framing by skipping that
        // wall cleanly, leaving it intact rather than forcing a merge §7 never
        // sanctions. Shared-surround ortho walls are thus out of §7's scope.
        for (surround_face, wall_face, e_old) in joins {
            // A `None` return is the kernel declining the merge (a shared-surround
            // collision invalidated the precondition); leave that wall intact.
            let _declined_join_left_wall_intact =
                self.euler_join_face_kill_edge(surround_face, wall_face, e_old);
        }

        // §7.4: walk the candidate-vert list once and collapse each vert whose
        // *live* disk cycle now stands at exactly two edges — an edge-pair vert.
        // The live degree is the sole decision: there is no closed-versus-open
        // signal and no count of how many walls dissolved here. A vert that
        // still carries a surviving wall vertical, an un-dissolved cap edge, or
        // a third surround edge is degree ≥ 3 and is left untouched. The
        // candidate-edge flag is consulted only *after* the decision, to choose
        // *which* survivor the collapse runs along: the flagged survivor (the
        // wall's vertical) if either survivor is flagged, otherwise the vert's
        // first disk edge.
        //
        // The §7.4 degree-1/wire-fan endpoint collapse is out of scope for this
        // row; the edge-collapse kernel only fuses an exactly-degree-2 vert (see
        // §7.4), so a degree-≤1 candidate is left intact here.
        for &v in &candidate_verts {
            if self.vertices.try_get(v).is_none() {
                continue;
            }
            if self.vertex_disk_count_edges_capped(v, 3) != 2 {
                continue;
            }
            let incident: SmallVec<[EdgeKey; 2]> = self.vertex_disk_iter(v).collect();
            let kill_edge = incident
                .iter()
                .copied()
                .find(|e| candidate_edges.contains(e))
                .unwrap_or(incident[0]);
            self.vert_collapse_edge(kill_edge, v);
        }
    }

    /// The face/region pass. `params.edges` and `params.verts` are routed by
    /// the caller and never read here; `delete_decision` names the edges the
    /// delete decision tests (§3.1, §3.2).
    pub(super) fn extrude_region_impl(
        &mut self,
        params: &ExtrudeRegionParams<'_>,
        delete_decision: DeleteDecisionEdges<'_>,
    ) -> ExtrudeResult {
        let ExtrudeRegionParams {
            faces,
            edges_exclude,
            use_keep_orig,
            use_normal_flip,
            use_normal_from_adjacent,
            skip_input_flip,
            ..
        } = *params;
        // Mark the selection. Bit 0 = "in region".
        let sel = self.push_face_op_flag_layer();
        for &f in faces {
            self.face_op_flag_set(sel, f, 0);
        }

        // ---- Phase 1: collect per-face loop lists + the union of verts /
        //               edges those loops reference. Snapshot now because
        //               Phase 4 will mutate the radial cycles. ----
        let mut per_face_loops: SmallVec<[(FaceKey, SmallVec<[LoopKey; 8]>); 16]> = SmallVec::new();
        let vert_watermark = self.vertices.key_watermark();
        let edge_watermark = self.edges.key_watermark();
        // Slab-index keyed presence flags. Faster than HashSet for typical
        // meshes.
        let mut vert_in_region: Vec<bool> = vec![false; vert_watermark];
        let mut edge_in_region: Vec<bool> = vec![false; edge_watermark];
        let mut region_vert_count = 0usize;
        let mut region_edge_count = 0usize;
        // §4.6 wall suppression: edges named here keep their original/duplicate
        // pair but get no wall face. Slab-index keyed to match the region flags.
        let mut edge_excluded: Vec<bool> = vec![false; edge_watermark];
        for &e in edges_exclude {
            let slot = e.as_usize();
            if slot < edge_watermark {
                edge_excluded[slot] = true;
            }
        }
        for &f in faces {
            let mut loops: SmallVec<[LoopKey; 8]> = SmallVec::new();
            let mut it = self.face_loops(f);
            while let Some(l) = it.next(self) {
                loops.push(l);
                let v = self.loops.get(l).vertex;
                let e = self.loops.get(l).edge;
                region_vert_count += usize::from(!vert_in_region[v.as_usize()]);
                region_edge_count += usize::from(!edge_in_region[e.as_usize()]);
                vert_in_region[v.as_usize()] = true;
                edge_in_region[e.as_usize()] = true;
            }
            per_face_loops.push((f, loops));
        }

        // §3.2.1: one verdict for the whole call — whether any tested edge has
        // a face outside the input. It decides whether the delete pass runs.
        let mut any_external = false;

        // §3.1: only named edges are tested. A named edge on no input face has
        // only faces outside the input, so any face on it is external.
        let mut edge_named: Vec<bool> = Vec::new();
        if let DeleteDecisionEdges::Named(named) = delete_decision {
            if !named.is_empty() {
                edge_named = vec![false; edge_watermark];
            }
            for &e in named {
                let slot = e.as_usize();
                if slot >= edge_watermark {
                    continue;
                }
                edge_named[slot] = true;
                if !edge_in_region[slot] && self.edge_radial_entry(e).is_some() {
                    any_external = true;
                }
            }
        }
        let is_tested = |slot: usize| match delete_decision {
            DeleteDecisionEdges::FaceClosure => true,
            DeleteDecisionEdges::Named(_) => edge_named.get(slot).copied().unwrap_or(false),
        };

        // ---- Phase 2: classify each in-region edge from its radial as it
        //               stands before any surgery, and snapshot each selected
        //               loop's vertex: the duplicate face copies that loop's
        //               order, so it is the default winding cue (§5). ----
        struct EdgeInfo {
            is_boundary: bool,
            deletable: bool,
            selected_loop_verts: SmallVec<[(VertexKey, FaceKey); 4]>,
        }
        let mut edge_info: Vec<Option<EdgeInfo>> = (0..edge_watermark).map(|_| None).collect();
        for slot in 0..edge_watermark {
            if !edge_in_region[slot] {
                continue;
            }
            let e = EdgeKey::from_usize(slot);
            let mut selected_loop_verts: SmallVec<[(VertexKey, FaceKey); 4]> = SmallVec::new();
            let mut has_unselected = false;
            let mut radial = self.radial_loops(e);
            while let Some(l) = radial.next(self) {
                let lref = self.loops.get(l);
                if self.face_op_flag_test(sel, lref.face, 0) {
                    selected_loop_verts.push((lref.vertex, lref.face));
                } else {
                    has_unselected = true;
                }
            }
            // §3.3/§3.4: the wall depends on the input-face count alone, so
            // two input faces plus a surround leave an unwalled seam. Deletion
            // also needs every radial face to be input.
            let is_boundary = selected_loop_verts.len() < 2;
            let tested = is_tested(slot);
            any_external |= tested && has_unselected;
            edge_info[slot] = Some(EdgeInfo {
                is_boundary,
                deletable: tested && !has_unselected && !is_boundary,
                selected_loop_verts,
            });
        }

        // ---- Phase 3: build vert / edge duplicate maps. ----
        let mut vert_to_dup: Vec<VertexKey> =
            vec![VertexKey::from_usize(usize::MAX); vert_watermark];
        for slot in 0..vert_watermark {
            if !vert_in_region[slot] {
                continue;
            }
            let v_old = VertexKey::from_usize(slot);
            let dup = self.create_vertex(self.vertex_position(v_old));
            vert_to_dup[slot] = dup;
            self.vertex_attribs.copy_into(dup.as_usize(), slot);
            self.vertices.get_mut(dup).eflags =
                self.vertices.get(v_old).eflags & DUPLICATE_COPIED_FLAGS;
        }
        let mut edge_to_dup: Vec<EdgeKey> = vec![EdgeKey::NULL; edge_watermark];
        for slot in 0..edge_watermark {
            if !edge_in_region[slot] {
                continue;
            }
            let e_old = EdgeKey::from_usize(slot);
            let [v0, v1] = self.edge_vertices(e_old);
            let dup_v0 = vert_to_dup[v0.as_usize()];
            let dup_v1 = vert_to_dup[v1.as_usize()];
            let dup = self.create_edge([dup_v0, dup_v1], EdgeCreateFlags::NONE);
            edge_to_dup[slot] = dup;
            self.edge_attribs.copy_into(dup.as_usize(), slot);
            self.edges.get_mut(dup).eflags = self.edges.get(e_old).eflags & DUPLICATE_COPIED_FLAGS;
        }

        let do_loop_cd = !self.loop_attribs.is_empty();

        // ---- Phase 4: the delete pass (§3 step 4, §6) or the kept originals'
        //               duplicate caps.
        //
        // When the delete pass runs, each input face's loops are re-anchored
        // onto the duplicate verts/edges rather than killed and rebuilt: the
        // input face *becomes* its duplicate, keeping its key, loop data and
        // loop order. On each original edge that is exactly a radial removal,
        // so the original edges' cycles end as a face kill leaves them. Then
        // the tested interior edges go, then the verts that leaves with no
        // edge; an untested interior edge stays as a wire (§6).
        //
        // Otherwise (`use_keep_orig`, or no tested edge with a face outside the
        // input, §3.2.1) a fresh cap is built on the duplicates and the
        // originals stay. ----
        let keep_originals = use_keep_orig || !any_external;
        let mut cap_faces: Vec<FaceKey> = Vec::new();
        // Originals killed by the delete pass or by an exclude (§4.6), keyed by
        // their pre-surgery slot: freed keys may be reissued to the walls'
        // vertical edges, so liveness cannot tell them apart afterwards.
        let mut edge_deleted: Vec<bool> = vec![false; edge_watermark];
        let mut vert_deleted: Vec<bool> = vec![false; vert_watermark];
        if keep_originals {
            for (f, loops) in &per_face_loops {
                let mut cap_verts: SmallVec<[VertexKey; 8]> = SmallVec::new();
                let mut cap_edges: SmallVec<[EdgeKey; 8]> = SmallVec::new();
                for &l in loops {
                    let old_v = self.loops.get(l).vertex;
                    let old_e = self.loops.get(l).edge;
                    cap_verts.push(vert_to_dup[old_v.as_usize()]);
                    cap_edges.push(edge_to_dup[old_e.as_usize()]);
                }
                let cap = self.face_create(&cap_verts, &cap_edges, FaceCreateFlags::NONE);
                self.face_attribs.copy_into(cap.as_usize(), f.as_usize());
                self.faces.get_mut(cap).normal = self.faces.get(*f).normal;
                self.faces.get_mut(cap).eflags = self.faces.get(*f).eflags & DUPLICATE_COPIED_FLAGS;
                if do_loop_cd {
                    let mut cap_loop = self.faces.get(cap).first_edge_loop;
                    for &l_org in loops {
                        self.loop_attribs
                            .copy_into(cap_loop.as_usize(), l_org.as_usize());
                        cap_loop = self.loops.get(cap_loop).face_loop_links.next;
                    }
                }
                cap_faces.push(cap);
            }
        } else {
            for (f, loops) in &per_face_loops {
                // The input face becomes its own duplicate, which comes out
                // unselected (§3.4).
                self.faces.get_mut(*f).eflags.remove(ElementFlags::SELECTED);
                for &l in loops {
                    let old_e = self.loops.get(l).edge;
                    let old_v = self.loops.get(l).vertex;
                    let new_e = edge_to_dup[old_e.as_usize()];
                    let new_v = vert_to_dup[old_v.as_usize()];
                    self.edge_replace_in_face_loop(l, new_e);
                    self.loops.get_mut(l).vertex = new_v;
                }
            }

            let mut interior_endpoints: SmallVec<[VertexKey; 16]> = SmallVec::new();
            let mut is_interior_endpoint: Vec<bool> = vec![false; vert_watermark];
            for slot in 0..edge_watermark {
                let deletable = matches!(&edge_info[slot], Some(info) if info.deletable);
                if !deletable {
                    continue;
                }
                let e_old = EdgeKey::from_usize(slot);
                for v in self.edge_vertices(e_old) {
                    if !is_interior_endpoint[v.as_usize()] {
                        is_interior_endpoint[v.as_usize()] = true;
                        interior_endpoints.push(v);
                    }
                }
                self.edge_kill(e_old);
                edge_deleted[slot] = true;
            }
            for v in interior_endpoints {
                if self.vertex_disk_iter(v).next().is_none() {
                    self.vertex_kill(v);
                    vert_deleted[v.as_usize()] = true;
                }
            }
        }

        // ---- §6.1: flip the kept originals, loop cycle and stored normal,
        //      before any wall reads them. The flip swaps each face's loop in
        //      place on every edge, so the radial entries stay on the same
        //      faces. ----
        if keep_originals && !skip_input_flip {
            for &f in faces {
                self.euler_loop_reverse(f);
                let flipped = -self.faces.get(f).normal;
                self.faces.get_mut(f).normal = flipped;
            }
        }

        // ---- Phase 5: build wall quads (§4, §5). Every read of an original
        //               edge's radial here sees the mesh after the delete pass
        //               and the flip. Vertical edges are created lazily and
        //               shared across walls at the same source vertex (§4.5). ----
        let mut side_edge_at_v: Vec<EdgeKey> = vec![EdgeKey::NULL; vert_watermark];
        let vertical_marks = Some(self.vertical_edge_mark_layers());
        let mut wall_faces: Vec<FaceKey> = Vec::new();
        let mut vert_map_out: Vec<(VertexKey, VertexKey)> = Vec::new();
        let mut edge_map_out: Vec<(EdgeKey, EdgeKey)> = Vec::new();

        for slot in 0..edge_watermark {
            let info = match &edge_info[slot] {
                Some(info) if info.is_boundary => info,
                _ => continue,
            };
            let e_old = EdgeKey::from_usize(slot);
            // §4.6: an excluded edge builds no wall. One left with no face (a
            // mesh-boundary edge whose input face the delete pass took) loses
            // its original, and each endpoint that leaves with no edge; its
            // duplicate stays on the cap.
            if edge_excluded[slot] {
                if self.edge_radial_entry(e_old).is_none() {
                    let endpoints = self.edge_vertices(e_old);
                    self.edge_kill(e_old);
                    edge_deleted[slot] = true;
                    for v in endpoints {
                        if self.vertex_disk_iter(v).next().is_none() {
                            self.vertex_kill(v);
                            vert_deleted[v.as_usize()] = true;
                        }
                    }
                }
                continue;
            }
            let [v0_old, v1_old] = self.edge_vertices(e_old);
            let v0_new = vert_to_dup[v0_old.as_usize()];
            let v1_new = vert_to_dup[v1_old.as_usize()];
            let e_new = edge_to_dup[slot];

            // §5.1: the adjacent cue is the original edge's radial entry as it
            // stands now, whatever face it belongs to; with no loop left the cue
            // is fixed at reversed.
            let adjacent_reverse = match self.edge_radial_entry(e_old) {
                Some(entry) => self.loops.get(entry).vertex == v0_old,
                None => true,
            };

            for &(selected_vert, _) in &info.selected_loop_verts {
                debug_assert!(selected_vert == v0_old || selected_vert == v1_old);
                let reverse_wall = if use_normal_from_adjacent {
                    adjacent_reverse
                } else {
                    selected_vert != v0_old
                };
                let a_is_v0 = reverse_wall == use_normal_flip;
                let (v_a_old, v_b_old, v_a_new, v_b_new) = if a_is_v0 {
                    (v0_old, v1_old, v0_new, v1_new)
                } else {
                    (v1_old, v0_old, v1_new, v0_new)
                };

                let side_a = if side_edge_at_v[v_a_old.as_usize()].is_null() {
                    let e = self.create_vertical_edge(v_a_old, v_a_new, vertical_marks);
                    side_edge_at_v[v_a_old.as_usize()] = e;
                    e
                } else {
                    side_edge_at_v[v_a_old.as_usize()]
                };
                let side_b = if side_edge_at_v[v_b_old.as_usize()].is_null() {
                    let e = self.create_vertical_edge(v_b_old, v_b_new, vertical_marks);
                    side_edge_at_v[v_b_old.as_usize()] = e;
                    e
                } else {
                    side_edge_at_v[v_b_old.as_usize()]
                };

                let wall = self.face_create(
                    &[v_a_old, v_b_old, v_b_new, v_a_new],
                    &[e_old, side_b, e_new, side_a],
                    FaceCreateFlags::NONE,
                );

                // §4.3, §4.7: the source is the loop after the wall's own in
                // `e_old`'s radial cycle, read now that the wall has spliced in
                // after the entry. Its face gives the wall's face block and
                // stored normal; each column (original corner and the duplicate
                // corner above it) copies the source's corner at that column's
                // original vert. A wall alone on `e_old` keeps defaults.
                self.wall_copy_from_radial_successor(wall, v_a_old, v_b_old, do_loop_cd);

                wall_faces.push(wall);
            }
        }

        // Build the output maps in dense-index order. A map pairs a surviving
        // original with its duplicate, so an original the delete pass or an
        // exclude killed drops out. `geom_out` keeps every duplicate (§12).
        let mut geom_out = ExtrudeGeomOut {
            verts: Vec::with_capacity(region_vert_count),
            edges: Vec::with_capacity(region_edge_count),
            faces: if keep_originals {
                cap_faces.clone()
            } else {
                faces.to_vec()
            },
        };
        for slot in 0..vert_watermark {
            if !vert_in_region[slot] {
                continue;
            }
            geom_out.verts.push(vert_to_dup[slot]);
            if !vert_deleted[slot] {
                vert_map_out.push((VertexKey::from_usize(slot), vert_to_dup[slot]));
            }
        }
        for slot in 0..edge_watermark {
            if !edge_in_region[slot] {
                continue;
            }
            geom_out.edges.push(edge_to_dup[slot]);
            if !edge_deleted[slot] {
                edge_map_out.push((EdgeKey::from_usize(slot), edge_to_dup[slot]));
            }
        }

        let mut side_edges_out: Vec<EdgeKey> = Vec::new();
        for slot in 0..vert_watermark {
            let e = side_edge_at_v[slot];
            if !e.is_null() {
                side_edges_out.push(e);
            }
        }

        self.pop_face_op_flag_layer(sel);

        ExtrudeResult {
            vert_map: vert_map_out,
            edge_map: edge_map_out,
            side_edges: side_edges_out,
            wall_faces,
            cap_faces,
            geom_out,
        }
    }

    /// EXTRUDE.md §4.3 / §4.7 wall data, shared by the region and edge-only
    /// passes: the source face's face block, stored normal and smooth flag,
    /// and its corners' loop data when `copy_loop_data`. The wall stays
    /// visible whatever the source's hidden flag. `wall`'s first loop sits on
    /// the original edge, running from `v_a_old` to `v_b_old`, and must be
    /// read right after the wall is built.
    pub(super) fn wall_copy_from_radial_successor(
        &mut self,
        wall: FaceKey,
        v_a_old: VertexKey,
        v_b_old: VertexKey,
        copy_loop_data: bool,
    ) {
        let wall_loop_a_old = self.faces.get(wall).first_edge_loop;
        let source_loop = self.loop_radial_next(wall_loop_a_old);
        if source_loop == wall_loop_a_old {
            return;
        }
        let source_face = self.loops.get(source_loop).face;
        self.face_attribs
            .copy_into(wall.as_usize(), source_face.as_usize());
        let source = self.faces.get(source_face);
        let (source_normal, source_smooth) = (source.normal, source.eflags & ElementFlags::SMOOTH);
        let wall_face = self.faces.get_mut(wall);
        wall_face.normal = source_normal;
        wall_face.eflags |= source_smooth;
        if !copy_loop_data {
            return;
        }
        let source_loop_next = self.loops.get(source_loop).face_loop_links.next;
        let source_at_first = self.loops.get(source_loop).vertex;
        let source_at = |v: VertexKey| {
            if v == source_at_first {
                source_loop
            } else {
                source_loop_next
            }
        };
        let wall_loop_b_old = self.loops.get(wall_loop_a_old).face_loop_links.next;
        let wall_loop_b_new = self.loops.get(wall_loop_b_old).face_loop_links.next;
        let wall_loop_a_new = self.loops.get(wall_loop_b_new).face_loop_links.next;
        for (wall_loop, origin_vert) in [
            (wall_loop_a_old, v_a_old),
            (wall_loop_b_old, v_b_old),
            (wall_loop_b_new, v_b_old),
            (wall_loop_a_new, v_a_old),
        ] {
            self.loop_attribs
                .copy_into(wall_loop.as_usize(), source_at(origin_vert).as_usize());
        }
    }

    pub(super) fn vertical_edge_mark_layers(&self) -> VerticalEdgeMarkLayers {
        let attribs = self.edge_attribs();
        VerticalEdgeMarkLayers {
            seam: attribs.find(&AttributeKey::custom(SEAM_ATTRIBUTE)),
            sharp: attribs.find(&AttributeKey::custom(SHARP_ATTRIBUTE)),
        }
    }

    /// Create the vertical edge from `v_old` up to its duplicate `v_dup`.
    ///
    /// With `marks` (region extrude, EXTRUDE.md §4.4) it is a seam when any
    /// edge carrying two or more faces at `v_dup` is a seam, and sharp when
    /// any is sharp. Those edges are the duplicates of the region's
    /// multi-face edges at this column, so they hold the input's marks even
    /// when the delete pass removed the originals. Without `marks`
    /// (standalone edge-only) it keeps the creation defaults.
    pub(super) fn create_vertical_edge(
        &mut self,
        v_old: VertexKey,
        v_dup: VertexKey,
        marks: Option<VerticalEdgeMarkLayers>,
    ) -> EdgeKey {
        let (seam, sharp) = match marks {
            Some(layers) => self.vertical_edge_inferred_marks(v_dup, layers),
            None => (false, false),
        };
        let vertical = self.create_edge([v_old, v_dup], EdgeCreateFlags::NONE);
        if let (true, Some(layer)) = (seam, marks.and_then(|layers| layers.seam)) {
            self.edge_attribs.set_i32(layer, vertical.as_usize(), 1);
        }
        if let (true, Some(layer)) = (sharp, marks.and_then(|layers| layers.sharp)) {
            self.edge_attribs.set_i32(layer, vertical.as_usize(), 1);
        }
        vertical
    }

    fn vertical_edge_inferred_marks(
        &self,
        v_dup: VertexKey,
        layers: VerticalEdgeMarkLayers,
    ) -> (bool, bool) {
        if layers.seam.is_none() && layers.sharp.is_none() {
            return (false, false);
        }
        let is_marked = |layer: Option<ElementAttributeKey>, edge: EdgeKey| {
            layer.is_some_and(|layer| {
                self.edge_attribs
                    .get_i32(layer, edge.as_usize())
                    .unwrap_or(0)
                    != 0
            })
        };
        let mut seam = false;
        let mut sharp = false;
        for edge in self.vertex_disk_iter(v_dup) {
            let Some(head) = self.edges.get(edge).radial_link else {
                continue;
            };
            if self.loop_radial_next(head) == head {
                continue;
            }
            seam |= is_marked(layers.seam, edge);
            sharp |= is_marked(layers.sharp, edge);
        }
        (seam, sharp)
    }
}

#[cfg(test)]
mod tests {
    use std::collections::HashSet;

    use glam::Vec3;

    use crate::loopmesh::test_support::{create_face_from_verts, mesh_add_cube};
    use crate::loopmesh::*;

    fn unit_quad(mesh: &mut LoopMesh) -> FaceKey {
        let verts = [
            Vec3::new(0.0, 0.0, 0.0),
            Vec3::new(1.0, 0.0, 0.0),
            Vec3::new(1.0, 1.0, 0.0),
            Vec3::new(0.0, 1.0, 0.0),
        ];
        create_face_from_verts(mesh, &verts)
    }

    fn pos_key(p: Vec3) -> [u32; 3] {
        [p.x.to_bits(), p.y.to_bits(), p.z.to_bits()]
    }

    // Two N-cycles describe the same polygon with opposite winding iff one is
    // the reverse rotation of the other.
    fn cycles_are_reversed(a: &[Vec3], b: &[Vec3]) -> bool {
        let n = a.len();
        if b.len() != n {
            return false;
        }
        let rev: Vec<Vec3> = b.iter().rev().copied().collect();
        for shift in 0..n {
            if (0..n).all(|i| a[i] == rev[(i + shift) % n]) {
                return true;
            }
        }
        false
    }

    #[test]
    fn extrude_region_single_quad_isolated() {
        // A single quad sitting alone in the mesh — surround-free, so EXTRUDE.md
        // §3.2.1 keeps (and flips) the original even under use_keep_orig=false.
        // Result: 4 new verts + 4 wall quads + 1 duplicate cap + 1 kept original
        // = 6 faces.
        let mut mesh = LoopMesh::new();
        let verts = [
            Vec3::new(0.0, 0.0, 0.0),
            Vec3::new(1.0, 0.0, 0.0),
            Vec3::new(1.0, 1.0, 0.0),
            Vec3::new(0.0, 1.0, 0.0),
        ];
        let face = create_face_from_verts(&mut mesh, &verts);

        let result = mesh.extrude_region(&[face]);

        assert_eq!(result.vert_map.len(), 4, "4 boundary verts duplicated");
        assert_eq!(result.edge_map.len(), 4, "4 boundary edges duplicated");
        assert_eq!(
            result.side_edges.len(),
            4,
            "4 vertical edges, one per source vert"
        );
        assert_eq!(
            result.wall_faces.len(),
            4,
            "4 wall quads, one per boundary edge"
        );
        assert_eq!(
            result.cap_faces.len(),
            1,
            "surround-free input builds a separate duplicate cap"
        );

        assert_eq!(mesh.vertex_count(), 8);
        assert_eq!(mesh.face_count(), 6); // 4 walls + 1 cap + 1 kept original
        mesh.validate_topology();

        // Displace the new verts upward and verify the top cap still has the
        // expected normal direction.
        for &(_old, new_v) in &result.vert_map {
            let p = mesh.vertex_position(new_v);
            mesh.set_vertex_position(new_v, p + Vec3::new(0.0, 0.0, 1.0));
        }
        mesh.validate_topology();
    }

    #[test]
    fn extrude_region_isolated_face_keeps_boundary() {
        // After extrude, the source verts of an isolated (surround-free) face
        // are still referenced by the *wall* faces and the kept original; the
        // duplicate cap (§3.2.1) references the duplicates.
        let mut mesh = LoopMesh::new();
        let verts = [
            Vec3::new(0.0, 0.0, 0.0),
            Vec3::new(1.0, 0.0, 0.0),
            Vec3::new(1.0, 1.0, 0.0),
            Vec3::new(0.0, 1.0, 0.0),
        ];
        let face = create_face_from_verts(&mut mesh, &verts);
        let source_verts: Vec<VertexKey> = mesh.face_vert_keys(face);

        let result = mesh.extrude_region(&[face]);

        // The duplicate cap's perimeter uses the duplicated verts.
        let cap = result.cap_faces[0];
        let top_verts: Vec<VertexKey> = mesh.face_vert_keys(cap);
        for v in &top_verts {
            assert!(
                !source_verts.contains(v),
                "duplicate cap should reference duplicates, not source verts"
            );
        }
        // The original face is kept in place, still on the source verts.
        let kept_verts: Vec<VertexKey> = mesh.face_vert_keys(face);
        for v in &kept_verts {
            assert!(
                source_verts.contains(v),
                "kept original must stay on its source verts"
            );
        }
        // Wall faces collectively touch every source vert.
        let mut wall_verts = std::collections::HashSet::new();
        for &wf in &result.wall_faces {
            for v in mesh.face_vert_keys(wf) {
                wall_verts.insert(v);
            }
        }
        for v in &source_verts {
            assert!(
                wall_verts.contains(v),
                "wall faces must reference every source vert"
            );
        }
    }

    #[test]
    fn extrude_region_cube_top_face() {
        // Cube with the top face selected → the top face becomes a "lid" sitting
        // on 4 new walls. The cube's 5 unselected faces stay attached to the
        // original boundary edges.
        let mut mesh = LoopMesh::new();
        mesh_add_cube(&mut mesh);
        // mesh_add_cube creates faces in a known order; the first one is the
        // bottom (-Z). We'll pick the top (+Z) face by finding a face whose
        // normal points in +Z.
        mesh.all_indices_ensure();
        mesh.calc_face_normals();
        let mut top_face = None;
        let face_keys = mesh.face_keys();
        for &f in &face_keys {
            let n = mesh.face_normal(f);
            if n.z > 0.9 {
                top_face = Some(f);
                break;
            }
        }
        let top = top_face.expect("cube has a +Z face");

        let result = mesh.extrude_region(&[top]);

        assert_eq!(result.vert_map.len(), 4);
        assert_eq!(result.edge_map.len(), 4);
        assert_eq!(result.wall_faces.len(), 4);
        // Cube had 8 verts + 12 edges + 6 faces. After: +4 verts, +4 dup edges
        // + 4 side edges = +8 edges, +4 wall faces.
        assert_eq!(mesh.vertex_count(), 12);
        assert_eq!(mesh.edge_count(), 20);
        assert_eq!(mesh.face_count(), 10);
        mesh.validate_topology();
    }

    #[test]
    fn extrude_region_two_adjacent_cube_faces_deletes_interior_edge() {
        // Two adjacent faces of a cube selected. They share one edge, which is
        // interior to the selection (radial=2, both selected). Every other
        // selected edge has an unselected cube face on it → the selection is
        // surround-touching, so `any_external == true` and the delete pass runs
        // (EXTRUDE.md §3.2.1). Per §6 the interior shared edge is deleted along
        // with the rest of the interior; the originals are re-anchored into the
        // lifted caps.
        let mut mesh = LoopMesh::new();
        mesh_add_cube(&mut mesh);
        mesh.all_indices_ensure();
        mesh.calc_face_normals();

        // Pick two faces that share an edge: a +Z face and any face adjacent to
        // it. Find the +Z face, then a neighbour across one of its edges.
        let face_keys = mesh.face_keys();
        let mut top = None;
        for &f in &face_keys {
            if mesh.face_normal(f).z > 0.9 {
                top = Some(f);
                break;
            }
        }
        let top = top.expect("cube has a +Z face");
        // A neighbour face sharing one of top's edges, and that shared edge.
        let mut neighbour = None;
        let mut shared_edge = None;
        'outer: for e in mesh.face_edge_keys(top) {
            for l in mesh.edge_radial_iter(e).collect::<Vec<_>>() {
                let f = mesh.loop_face(l);
                if f != top {
                    neighbour = Some(f);
                    shared_edge = Some(e);
                    break 'outer;
                }
            }
        }
        let neighbour = neighbour.expect("top face has an adjacent face");
        let shared_edge = shared_edge.expect("top and neighbour share an edge");

        let [shared_a, shared_b] = mesh.edge_vertices(shared_edge);
        let edges_before = mesh.edge_count();
        let result = mesh.extrude_region(&[top, neighbour]);

        // Surround-touching → originals re-anchored, not kept.
        assert_eq!(
            result.cap_faces.len(),
            0,
            "delete pass runs: no separate caps"
        );
        // The interior shared edge's original is gone from the mesh.
        // The delete pass runs before the walls, which may reissue its key, so
        // look the edge up by its endpoints.
        assert!(
            mesh.query_edge_exists(shared_a, shared_b).is_none(),
            "interior shared edge must be deleted when the delete pass runs"
        );
        // It is also absent from the edge_map (only surviving originals appear).
        assert!(
            !result.edge_map.iter().any(|&(old, _)| old == shared_edge),
            "deleted interior original is dropped from the edge_map"
        );

        // Cube: 8v/12e/6f. The two-face region has 6 boundary verts (the four
        // shared-edge-row corners plus two more) — actually 6 of the 8 cube
        // verts touch the selection; all are boundary (each keeps a cube edge).
        // Net edges: +6 duplicate edges (7 region edges - 1 deleted interior),
        // +6 vertical edges (one per boundary vert), -1 deleted interior
        // original. Assert the interior edge truly removed one edge versus the
        // naive "keep everything" count by checking the shared edge is gone and
        // the count is internally consistent.
        assert!(mesh.edge_count() > edges_before, "duplication added edges");
        mesh.validate_topology();
    }

    #[test]
    fn extrude_region_two_adjacent_faces_shares_interior_edge() {
        // Two triangles sharing one edge, alone in the mesh. Both selected → the
        // selection is surround-free (the shared edge is interior, the four outer
        // edges are mesh-boundary). Per EXTRUDE.md §3.2.1 the originals are kept
        // (and flipped) and a duplicate cap is built for each triangle; the
        // shared interior edge keeps both original triangles on it, while its
        // duplicate carries both duplicate caps.
        let mut mesh = LoopMesh::new();
        let v0 = mesh.create_vertex(Vec3::new(0.0, 0.0, 0.0));
        let v1 = mesh.create_vertex(Vec3::new(1.0, 0.0, 0.0));
        let v2 = mesh.create_vertex(Vec3::new(1.0, 1.0, 0.0));
        let v3 = mesh.create_vertex(Vec3::new(0.0, 1.0, 0.0));
        let e01 = mesh.create_edge([v0, v1], EdgeCreateFlags::NONE);
        let e12 = mesh.create_edge([v1, v2], EdgeCreateFlags::NONE);
        let e02 = mesh.create_edge([v0, v2], EdgeCreateFlags::NONE);
        let e23 = mesh.create_edge([v2, v3], EdgeCreateFlags::NONE);
        let e30 = mesh.create_edge([v3, v0], EdgeCreateFlags::NONE);
        let f1 = mesh.face_create(&[v0, v1, v2], &[e01, e12, e02], FaceCreateFlags::NONE);
        let f2 = mesh.face_create(&[v0, v2, v3], &[e02, e23, e30], FaceCreateFlags::NONE);

        let result = mesh.extrude_region(&[f1, f2]);

        // 4 unique boundary verts (v0,v1,v2,v3) all duplicated; 5 edges
        // duplicated (e01, e12, e23, e30 boundary + e02 interior).
        assert_eq!(result.vert_map.len(), 4);
        assert_eq!(result.edge_map.len(), 5);
        // 4 boundary edges → 4 walls (each manifold radial=1 since they had
        // only 1 selected face on them; the unselected side is "outside the
        // mesh", i.e. boundary edges). The interior edge (e02, radial=2 both
        // selected) gets no wall.
        assert_eq!(result.wall_faces.len(), 4);
        // §3.2.1: surround-free → originals kept, a cap per triangle built.
        assert_eq!(result.cap_faces.len(), 2);
        mesh.validate_topology();

        // The original interior edge e02 keeps both kept original triangles.
        assert_eq!(
            mesh.edge_radial_iter(e02).count(),
            2,
            "surround-free input keeps its originals on the interior edge"
        );
    }

    #[test]
    fn extrude_region_two_input_pages_and_surround_leave_unwalled_seam() {
        // §3.3: a radial-3 spine with two input triangles and one surround is
        // neither deleted (it sees the surround) nor walled (two input faces).
        fn build_book(mesh: &mut LoopMesh) -> (EdgeKey, [FaceKey; 2]) {
            let spine_a = mesh.create_vertex(Vec3::new(0.0, 0.0, 0.0));
            let spine_b = mesh.create_vertex(Vec3::new(0.0, 0.0, 1.0));
            let spine = mesh.create_edge([spine_a, spine_b], EdgeCreateFlags::NONE);
            let mut pages = Vec::new();
            for apex_pos in [
                Vec3::new(1.0, 0.0, 0.5),
                Vec3::new(-1.0, 0.0, 0.5),
                Vec3::new(0.0, 1.0, 0.5),
            ] {
                let apex = mesh.create_vertex(apex_pos);
                let to_apex = mesh.create_edge([spine_b, apex], EdgeCreateFlags::NONE);
                let from_apex = mesh.create_edge([apex, spine_a], EdgeCreateFlags::NONE);
                pages.push(mesh.face_create(
                    &[spine_a, spine_b, apex],
                    &[spine, to_apex, from_apex],
                    FaceCreateFlags::NONE,
                ));
            }
            (spine, [pages[0], pages[1]])
        }

        let mut mesh = LoopMesh::new();
        let (spine, input) = build_book(&mut mesh);
        let result = mesh.extrude_region(&input);
        mesh.validate_topology();
        assert_eq!(
            result.wall_faces.len(),
            4,
            "only the four apex edges get walls"
        );
        assert!(
            result.cap_faces.is_empty(),
            "the surround sets any_external"
        );
        assert_eq!(
            (mesh.vertex_count(), mesh.edge_count(), mesh.face_count()),
            (9, 16, 7)
        );
        assert_eq!(
            mesh.edge_radial_iter(spine).count(),
            1,
            "the original spine keeps only the surround"
        );
        let spine_dup = result
            .edge_map
            .iter()
            .find(|&&(old, _)| old == spine)
            .map(|&(_, dup)| dup)
            .expect("the spine survives and is mapped");
        assert_eq!(mesh.edge_radial_iter(spine_dup).count(), 2);

        let mut mesh = LoopMesh::new();
        let (spine, input) = build_book(&mut mesh);
        let result = mesh.extrude_region_geom(&ExtrudeRegionParams {
            faces: &input,
            use_keep_orig: true,
            ..Default::default()
        });
        mesh.validate_topology();
        assert_eq!(result.wall_faces.len(), 4);
        assert_eq!(
            mesh.edge_radial_iter(spine).count(),
            3,
            "kept originals stay on the spine with no wall added"
        );
    }

    #[test]
    fn extrude_region_copies_vertex_customdata() {
        let mut mesh = LoopMesh::new();
        let verts = [
            Vec3::new(0.0, 0.0, 0.0),
            Vec3::new(1.0, 0.0, 0.0),
            Vec3::new(1.0, 1.0, 0.0),
            Vec3::new(0.0, 1.0, 0.0),
        ];
        let face = create_face_from_verts(&mut mesh, &verts);
        let source_verts = mesh.face_vert_keys(face);

        let color = mesh
            .register_vertex_attribute(ElementAttributeDesc::numeric(
                AttributeKey::custom("color"),
                AttrType::Vec3,
            ))
            .unwrap();
        let palette = [
            [1.0_f32, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
            [1.0, 1.0, 0.0],
        ];
        for (i, &v) in source_verts.iter().enumerate() {
            mesh.vertex_attribs_mut()
                .set_vec3(color, v.as_usize(), palette[i]);
        }

        let result = mesh.extrude_region(&[face]);

        // Every duplicate carries its source vertex's color exactly.
        for &(src, dup) in &result.vert_map {
            let src_val = mesh
                .vertex_attribs()
                .get_vec3(color, src.as_usize())
                .unwrap();
            let dup_val = mesh
                .vertex_attribs()
                .get_vec3(color, dup.as_usize())
                .unwrap();
            assert_eq!(src_val, dup_val);
        }
    }

    #[test]
    fn extrude_region_wall_loop_uv_sourced_from_surround() {
        // Two quads sharing edge v1–v2. Each face carries a distinct
        // per-corner UV. Extruding face 0 makes the shared edge a manifold
        // boundary whose surround is face 1; per EXTRUDE.md §4.3 the wall on
        // that edge sources all four corner UVs from face 1's two loops on
        // the edge (the duplicate-side corners take the same source as the
        // original-side corners). The mesh-boundary walls are pinned in
        // `extrude_region_mesh_boundary_wall_loop_uv_default_with_originals_deleted`.
        let mut mesh = LoopMesh::new();
        let v0 = mesh.create_vertex(Vec3::new(0.0, 0.0, 0.0));
        let v1 = mesh.create_vertex(Vec3::new(1.0, 0.0, 0.0));
        let v2 = mesh.create_vertex(Vec3::new(1.0, 1.0, 0.0));
        let v3 = mesh.create_vertex(Vec3::new(0.0, 1.0, 0.0));
        let v4 = mesh.create_vertex(Vec3::new(2.0, 0.0, 0.0));
        let v5 = mesh.create_vertex(Vec3::new(2.0, 1.0, 0.0));
        let e01 = mesh.create_edge([v0, v1], EdgeCreateFlags::NONE);
        let e12 = mesh.create_edge([v1, v2], EdgeCreateFlags::NONE);
        let e23 = mesh.create_edge([v2, v3], EdgeCreateFlags::NONE);
        let e30 = mesh.create_edge([v3, v0], EdgeCreateFlags::NONE);
        let e14 = mesh.create_edge([v1, v4], EdgeCreateFlags::NONE);
        let e45 = mesh.create_edge([v4, v5], EdgeCreateFlags::NONE);
        let e52 = mesh.create_edge([v5, v2], EdgeCreateFlags::NONE);
        let face0 = mesh.face_create(
            &[v0, v1, v2, v3],
            &[e01, e12, e23, e30],
            FaceCreateFlags::NONE,
        );
        let face1 = mesh.face_create(
            &[v1, v4, v5, v2],
            &[e14, e45, e52, e12],
            FaceCreateFlags::NONE,
        );

        let uv = mesh
            .register_loop_attribute(ElementAttributeDesc::numeric(
                AttributeKey::custom("uv"),
                AttrType::Vec2,
            ))
            .unwrap();

        // Give every corner of both faces a UV equal to its world XY, so the
        // gradient is non-trivial and distinct per corner.
        for &f in &[face0, face1] {
            for l in mesh.iter_face_loops(f).collect::<Vec<_>>() {
                let v = mesh.loop_vertex(l);
                let p = mesh.vertex_position(v);
                mesh.loop_attribs_mut()
                    .set_vec2(uv, l.as_usize(), [p.x, p.y]);
            }
        }

        // Capture face 1's (surround) loop UVs at the shared-edge endpoints.
        let mut surround_uv_at_v1 = None;
        let mut surround_uv_at_v2 = None;
        for l in mesh.iter_face_loops(face1).collect::<Vec<_>>() {
            let v = mesh.loop_vertex(l);
            let val = mesh.loop_attribs().get_vec2(uv, l.as_usize()).unwrap();
            if v == v1 {
                surround_uv_at_v1 = Some(val);
            } else if v == v2 {
                surround_uv_at_v2 = Some(val);
            }
        }
        let surround_uv_at_v1 = surround_uv_at_v1.unwrap();
        let surround_uv_at_v2 = surround_uv_at_v2.unwrap();

        let result = mesh.extrude_region(&[face0]);

        // The duplicates of v1 / v2.
        let mut v1_dup = None;
        let mut v2_dup = None;
        for &(src, dup) in &result.vert_map {
            if src == v1 {
                v1_dup = Some(dup);
            } else if src == v2 {
                v2_dup = Some(dup);
            }
        }
        let v1_dup = v1_dup.unwrap();
        let v2_dup = v2_dup.unwrap();

        // Find the wall on the shared edge: the wall face whose corner set
        // contains both v1 and v2 (its original-edge endpoints).
        let mut shared_wall = None;
        for &wf in &result.wall_faces {
            let verts = mesh.face_vert_keys(wf);
            if verts.contains(&v1) && verts.contains(&v2) {
                shared_wall = Some(wf);
                break;
            }
        }
        let shared_wall = shared_wall.expect("a wall sits on the shared edge");

        // Each of the four wall corners must carry the surround's UV at the
        // matching original endpoint — including the duplicate-side corners.
        for l in mesh.iter_face_loops(shared_wall).collect::<Vec<_>>() {
            let corner_vert = mesh.loop_vertex(l);
            let got = mesh.loop_attribs().get_vec2(uv, l.as_usize()).unwrap();
            let expected = if corner_vert == v1 || corner_vert == v1_dup {
                surround_uv_at_v1
            } else {
                assert!(corner_vert == v2 || corner_vert == v2_dup);
                surround_uv_at_v2
            };
            assert_eq!(
                got, expected,
                "shared-edge wall corner at {corner_vert:?} must source surround UV"
            );
        }

        // The surround UVs are non-zero, so this is a real propagation, not a
        // coincidental default.
        assert!(surround_uv_at_v1 != [0.0, 0.0] || surround_uv_at_v2 != [0.0, 0.0]);

        mesh.validate_topology();
    }

    #[test]
    fn extrude_region_normal_flip_reverses_wall_winding() {
        // use_normal_flip must reverse each side-wall's vertex cycle relative to
        // the default. Extrude the same isolated quad twice (default vs flipped)
        // and assert each wall's perimeter is the reverse cycle of its default
        // counterpart over the same original boundary edge. CanonicalMesh is
        // winding-insensitive, so this in-crate cycle check is what truly pins
        // the flag.
        let mut mesh_default = LoopMesh::new();
        let face_default = unit_quad(&mut mesh_default);
        let res_default = mesh_default.extrude_region(&[face_default]);

        let mut mesh_flip = LoopMesh::new();
        let face_flip = unit_quad(&mut mesh_flip);
        let res_flip = mesh_flip.extrude_region_ex(&[face_flip], true);

        // Same topology — only winding differs.
        assert_eq!(res_default.wall_faces.len(), res_flip.wall_faces.len());
        assert_eq!(res_default.wall_faces.len(), 4);

        // A wall's two lower (original) verts identify its boundary edge.
        // Positions are identical across both meshes, so match by position.
        let lower_pos = |mesh: &LoopMesh, wf: FaceKey| -> HashSet<[u32; 3]> {
            mesh.face_vert_keys(wf)
                .into_iter()
                .filter(|&v| mesh.vertex_position(v).z == 0.0)
                .map(|v| pos_key(mesh.vertex_position(v)))
                .collect()
        };

        for &wf_def in &res_default.wall_faces {
            let def_pos: Vec<Vec3> = mesh_default
                .face_vert_keys(wf_def)
                .iter()
                .map(|&v| mesh_default.vertex_position(v))
                .collect();
            let def_lower = lower_pos(&mesh_default, wf_def);

            let mut matched = false;
            for &wf_flip in &res_flip.wall_faces {
                if lower_pos(&mesh_flip, wf_flip) != def_lower {
                    continue;
                }
                let flip_pos: Vec<Vec3> = mesh_flip
                    .face_vert_keys(wf_flip)
                    .iter()
                    .map(|&v| mesh_flip.vertex_position(v))
                    .collect();
                assert!(
                    cycles_are_reversed(&def_pos, &flip_pos),
                    "flip wall must be the reverse cycle of the default wall"
                );
                matched = true;
                break;
            }
            assert!(matched, "every default wall has a flipped counterpart");
        }

        mesh_flip.validate_topology();
    }

    #[test]
    fn extrude_region_default_matches_ex_false() {
        // The convenience form must delegate to the _ex form with
        // use_normal_flip = false, producing identical wall windings.
        let mut mesh_a = LoopMesh::new();
        let face_a = unit_quad(&mut mesh_a);
        let res_a = mesh_a.extrude_region(&[face_a]);

        let mut mesh_b = LoopMesh::new();
        let face_b = unit_quad(&mut mesh_b);
        let res_b = mesh_b.extrude_region_ex(&[face_b], false);

        assert_eq!(res_a.wall_faces.len(), res_b.wall_faces.len());

        let lower_pos = |mesh: &LoopMesh, wf: FaceKey| -> HashSet<[u32; 3]> {
            mesh.face_vert_keys(wf)
                .into_iter()
                .filter(|&v| mesh.vertex_position(v).z == 0.0)
                .map(|v| pos_key(mesh.vertex_position(v)))
                .collect()
        };

        for &wf_a in &res_a.wall_faces {
            let a_pos: Vec<Vec3> = mesh_a
                .face_vert_keys(wf_a)
                .iter()
                .map(|&v| mesh_a.vertex_position(v))
                .collect();
            let a_lower = lower_pos(&mesh_a, wf_a);
            let mut matched = false;
            for &wf_b in &res_b.wall_faces {
                if lower_pos(&mesh_b, wf_b) != a_lower {
                    continue;
                }
                let b_pos: Vec<Vec3> = mesh_b
                    .face_vert_keys(wf_b)
                    .iter()
                    .map(|&v| mesh_b.vertex_position(v))
                    .collect();
                // Same winding: identical as a rotation (not reversed).
                let n = a_pos.len();
                let same_rotation =
                    (0..n).any(|shift| (0..n).all(|i| a_pos[i] == b_pos[(i + shift) % n]));
                assert!(
                    same_rotation,
                    "extrude_region must equal _ex(false) winding"
                );
                matched = true;
                break;
            }
            assert!(matched);
        }
    }

    #[test]
    fn extrude_region_exclude_one_perimeter_edge_suppresses_one_wall() {
        // EXTRUDE.md §4.6: an excluded boundary edge keeps its original and
        // duplicate edge pair but gets no wall face. Extruding an isolated quad
        // normally yields 4 walls; excluding one perimeter edge yields 3.
        let mut mesh = LoopMesh::new();
        let verts = [
            Vec3::new(0.0, 0.0, 0.0),
            Vec3::new(1.0, 0.0, 0.0),
            Vec3::new(1.0, 1.0, 0.0),
            Vec3::new(0.0, 1.0, 0.0),
        ];
        let face = create_face_from_verts(&mut mesh, &verts);
        let source_verts = mesh.face_vert_keys(face);
        let v0 = source_verts[0];
        let v1 = source_verts[1];
        let excluded_edge = mesh
            .query_edge_exists(v0, v1)
            .expect("perimeter edge v0-v1");

        let result = mesh.extrude_region_exclude(&[face], &[excluded_edge], false, false);

        assert_eq!(
            result.vert_map.len(),
            4,
            "all 4 boundary verts still duplicated"
        );
        assert_eq!(
            result.edge_map.len(),
            4,
            "all 4 boundary edges still duplicated, including the excluded one"
        );
        assert_eq!(
            result.wall_faces.len(),
            3,
            "the excluded edge contributes no wall face"
        );

        // The excluded edge's duplicate still exists (it's in edge_map).
        assert!(
            result.edge_map.iter().any(|(src, _)| *src == excluded_edge),
            "excluded edge is still duplicated"
        );
        // No wall face spans the excluded edge's two original verts.
        for &wf in &result.wall_faces {
            let wall_verts = mesh.face_vert_keys(wf);
            assert!(
                !(wall_verts.contains(&v0) && wall_verts.contains(&v1)),
                "no wall should sit on the excluded edge"
            );
        }
        mesh.validate_topology();
    }

    #[test]
    fn extrude_region_exclude_empty_matches_plain_region() {
        // An empty exclude set must produce exactly the plain-region result:
        // identical wall count and identical wall windings.
        let mut mesh_plain = LoopMesh::new();
        let face_plain = unit_quad(&mut mesh_plain);
        let res_plain = mesh_plain.extrude_region(&[face_plain]);

        let mut mesh_excl = LoopMesh::new();
        let face_excl = unit_quad(&mut mesh_excl);
        let res_excl = mesh_excl.extrude_region_exclude(&[face_excl], &[], false, false);

        assert_eq!(res_plain.vert_map.len(), res_excl.vert_map.len());
        assert_eq!(res_plain.edge_map.len(), res_excl.edge_map.len());
        assert_eq!(res_plain.side_edges.len(), res_excl.side_edges.len());
        assert_eq!(res_plain.wall_faces.len(), res_excl.wall_faces.len());
        assert_eq!(res_plain.wall_faces.len(), 4);

        let lower_pos = |mesh: &LoopMesh, wf: FaceKey| -> HashSet<[u32; 3]> {
            mesh.face_vert_keys(wf)
                .into_iter()
                .filter(|&v| mesh.vertex_position(v).z == 0.0)
                .map(|v| pos_key(mesh.vertex_position(v)))
                .collect()
        };

        for &wf_plain in &res_plain.wall_faces {
            let plain_pos: Vec<Vec3> = mesh_plain
                .face_vert_keys(wf_plain)
                .iter()
                .map(|&v| mesh_plain.vertex_position(v))
                .collect();
            let plain_lower = lower_pos(&mesh_plain, wf_plain);
            let mut matched = false;
            for &wf_excl in &res_excl.wall_faces {
                if lower_pos(&mesh_excl, wf_excl) != plain_lower {
                    continue;
                }
                let excl_pos: Vec<Vec3> = mesh_excl
                    .face_vert_keys(wf_excl)
                    .iter()
                    .map(|&v| mesh_excl.vertex_position(v))
                    .collect();
                let n = plain_pos.len();
                let same_rotation =
                    (0..n).any(|shift| (0..n).all(|i| plain_pos[i] == excl_pos[(i + shift) % n]));
                assert!(
                    same_rotation,
                    "empty-exclude wall must match plain wall winding"
                );
                matched = true;
                break;
            }
            assert!(matched, "every plain wall has an empty-exclude counterpart");
        }
        mesh_excl.validate_topology();
    }

    #[test]
    fn extrude_region_exclude_interior_edge_is_noop() {
        // EXTRUDE.md §8.9: excluding an interior edge (every radial face
        // selected) has no effect — interior edges never get walls.
        let mut mesh = LoopMesh::new();
        let v0 = mesh.create_vertex(Vec3::new(0.0, 0.0, 0.0));
        let v1 = mesh.create_vertex(Vec3::new(1.0, 0.0, 0.0));
        let v2 = mesh.create_vertex(Vec3::new(1.0, 1.0, 0.0));
        let v3 = mesh.create_vertex(Vec3::new(0.0, 1.0, 0.0));
        let e01 = mesh.create_edge([v0, v1], EdgeCreateFlags::NONE);
        let e12 = mesh.create_edge([v1, v2], EdgeCreateFlags::NONE);
        let e02 = mesh.create_edge([v0, v2], EdgeCreateFlags::NONE);
        let e23 = mesh.create_edge([v2, v3], EdgeCreateFlags::NONE);
        let e30 = mesh.create_edge([v3, v0], EdgeCreateFlags::NONE);
        let f1 = mesh.face_create(&[v0, v1, v2], &[e01, e12, e02], FaceCreateFlags::NONE);
        let f2 = mesh.face_create(&[v0, v2, v3], &[e02, e23, e30], FaceCreateFlags::NONE);

        // e02 is interior to the {f1, f2} selection.
        let result = mesh.extrude_region_exclude(&[f1, f2], &[e02], false, false);

        // Same as the no-exclude two-adjacent-faces case: 4 walls, 5 dup edges.
        assert_eq!(result.edge_map.len(), 5);
        assert_eq!(
            result.wall_faces.len(),
            4,
            "excluding an interior edge changes nothing"
        );
        mesh.validate_topology();
    }

    // Build two quads sharing edge v1–v2: face0 = {v0,v1,v2,v3}, face1 the
    // neighbour on the far side of v1–v2. Returns (mesh, face0, face1, v1, v2).
    fn two_quads_shared_edge(mesh: &mut LoopMesh) -> (FaceKey, FaceKey, VertexKey, VertexKey) {
        let v0 = mesh.create_vertex(Vec3::new(0.0, 0.0, 0.0));
        let v1 = mesh.create_vertex(Vec3::new(1.0, 0.0, 0.0));
        let v2 = mesh.create_vertex(Vec3::new(1.0, 1.0, 0.0));
        let v3 = mesh.create_vertex(Vec3::new(0.0, 1.0, 0.0));
        let v4 = mesh.create_vertex(Vec3::new(2.0, 0.0, 0.0));
        let v5 = mesh.create_vertex(Vec3::new(2.0, 1.0, 0.0));
        let e01 = mesh.create_edge([v0, v1], EdgeCreateFlags::NONE);
        let e12 = mesh.create_edge([v1, v2], EdgeCreateFlags::NONE);
        let e23 = mesh.create_edge([v2, v3], EdgeCreateFlags::NONE);
        let e30 = mesh.create_edge([v3, v0], EdgeCreateFlags::NONE);
        let e14 = mesh.create_edge([v1, v4], EdgeCreateFlags::NONE);
        let e45 = mesh.create_edge([v4, v5], EdgeCreateFlags::NONE);
        let e52 = mesh.create_edge([v5, v2], EdgeCreateFlags::NONE);
        let face0 = mesh.face_create(
            &[v0, v1, v2, v3],
            &[e01, e12, e23, e30],
            FaceCreateFlags::NONE,
        );
        let face1 = mesh.face_create(
            &[v1, v4, v5, v2],
            &[e14, e45, e52, e12],
            FaceCreateFlags::NONE,
        );
        (face0, face1, v1, v2)
    }

    // The vertex cycle of a wall, as positions.
    fn wall_cycle_pos(mesh: &LoopMesh, wf: FaceKey) -> Vec<Vec3> {
        mesh.face_vert_keys(wf)
            .iter()
            .map(|&v| mesh.vertex_position(v))
            .collect()
    }

    // Find the wall whose original-edge endpoints are exactly `a` and `b`.
    fn find_wall_on(mesh: &LoopMesh, walls: &[FaceKey], a: VertexKey, b: VertexKey) -> FaceKey {
        for &wf in walls {
            let verts = mesh.face_vert_keys(wf);
            if verts.contains(&a) && verts.contains(&b) {
                return wf;
            }
        }
        panic!("no wall on edge");
    }

    #[test]
    fn extrude_region_normal_from_adjacent_reverses_surround_edge_wall() {
        // EXTRUDE.md §5: with a real surround, `use_normal_from_adjacent` reads
        // the wall winding cue from the un-extruded neighbour's loop direction
        // rather than the duplicated face's. On the shared edge v1–v2 the
        // surround face's loop runs opposite the extruded face's loop, so the
        // adjacent-mode wall must be the *reverse* cycle of the default wall on
        // that same boundary edge. CanonicalMesh is winding-blind, so this
        // in-crate cycle check is the load-bearing pin.
        let mut mesh_def = LoopMesh::new();
        let (f0_def, _f1_def, v1, v2) = two_quads_shared_edge(&mut mesh_def);
        let res_def = mesh_def.extrude_region(&[f0_def]);
        let wall_def = find_wall_on(&mesh_def, &res_def.wall_faces, v1, v2);
        let def_pos = wall_cycle_pos(&mesh_def, wall_def);

        let mut mesh_adj = LoopMesh::new();
        let (f0_adj, _f1_adj, _v1, _v2) = two_quads_shared_edge(&mut mesh_adj);
        let res_adj = mesh_adj.extrude_region_ex_normal_from_adjacent(&[f0_adj], false, true);
        let wall_adj = find_wall_on(&mesh_adj, &res_adj.wall_faces, v1, v2);
        let adj_pos = wall_cycle_pos(&mesh_adj, wall_adj);

        // Same topology either way.
        assert_eq!(res_def.wall_faces.len(), res_adj.wall_faces.len());
        // Surround-edge wall: reversed cycle under the adjacent cue.
        assert!(
            cycles_are_reversed(&def_pos, &adj_pos),
            "surround-edge wall must reverse under use_normal_from_adjacent: \
             default {def_pos:?} vs adjacent {adj_pos:?}"
        );
        mesh_adj.validate_topology();
    }

    #[test]
    fn extrude_region_normal_from_adjacent_keeps_mesh_boundary_walls() {
        // EXTRUDE.md §5: a boundary edge with no surround (mesh-boundary) has no
        // neighbour loop to read, so `use_normal_from_adjacent` falls back to
        // the duplicate-face cue — those walls must wind identically to the
        // default. Pin this on the two mesh-boundary edges v0–v1 (bottom) and
        // v2–v3 (top) of the extruded face, which have no surround.
        let mut mesh_def = LoopMesh::new();
        let (f0_def, _f1, _v1, _v2) = two_quads_shared_edge(&mut mesh_def);
        let v0 = mesh_def.face_vert_keys(f0_def)[0];
        let v1 = mesh_def.face_vert_keys(f0_def)[1];
        let res_def = mesh_def.extrude_region(&[f0_def]);
        let wall_def = find_wall_on(&mesh_def, &res_def.wall_faces, v0, v1);
        let def_pos = wall_cycle_pos(&mesh_def, wall_def);

        let mut mesh_adj = LoopMesh::new();
        let (f0_adj, _f1b, _v1b, _v2b) = two_quads_shared_edge(&mut mesh_adj);
        let res_adj = mesh_adj.extrude_region_ex_normal_from_adjacent(&[f0_adj], false, true);
        let wall_adj = find_wall_on(&mesh_adj, &res_adj.wall_faces, v0, v1);
        let adj_pos = wall_cycle_pos(&mesh_adj, wall_adj);

        // Identical cycle (same rotation, not reversed): no surround to read.
        let n = def_pos.len();
        let same_rotation =
            (0..n).any(|shift| (0..n).all(|i| def_pos[i] == adj_pos[(i + shift) % n]));
        assert!(
            same_rotation,
            "mesh-boundary wall must keep the default winding under \
             use_normal_from_adjacent (no surround to read): \
             default {def_pos:?} vs adjacent {adj_pos:?}"
        );
        mesh_adj.validate_topology();
    }

    #[test]
    fn extrude_region_normal_from_adjacent_off_matches_ex() {
        // `use_normal_from_adjacent = false` must reproduce extrude_region_ex
        // exactly — identical wall windings on every boundary edge, surround or
        // not. Pin on the shared-edge fixture so a surround edge is involved.
        let mut mesh_ex = LoopMesh::new();
        let (f0_ex, _f1, v1, v2) = two_quads_shared_edge(&mut mesh_ex);
        let v0 = mesh_ex.face_vert_keys(f0_ex)[0];
        let res_ex = mesh_ex.extrude_region_ex(&[f0_ex], false);

        let mut mesh_off = LoopMesh::new();
        let (f0_off, _f1b, _v1, _v2) = two_quads_shared_edge(&mut mesh_off);
        let res_off = mesh_off.extrude_region_ex_normal_from_adjacent(&[f0_off], false, false);

        assert_eq!(res_ex.wall_faces.len(), res_off.wall_faces.len());
        for &(a, b) in &[(v0, v1), (v1, v2)] {
            let pos_ex = wall_cycle_pos(&mesh_ex, find_wall_on(&mesh_ex, &res_ex.wall_faces, a, b));
            let pos_off = wall_cycle_pos(
                &mesh_off,
                find_wall_on(&mesh_off, &res_off.wall_faces, a, b),
            );
            let n = pos_ex.len();
            let same_rotation =
                (0..n).any(|shift| (0..n).all(|i| pos_ex[i] == pos_off[(i + shift) % n]));
            assert!(
                same_rotation,
                "adjacent=false must match extrude_region_ex on edge {a:?}-{b:?}: \
                 {pos_ex:?} vs {pos_off:?}"
            );
        }
        mesh_off.validate_topology();
    }

    #[test]
    fn extrude_region_normal_from_adjacent_flip_reverses_adjacent_cue() {
        // §5: `use_normal_flip` flips whichever cue was chosen. With the
        // adjacent cue active, flipping must reverse the surround-edge wall
        // relative to the un-flipped adjacent result.
        let mut mesh_adj = LoopMesh::new();
        let (f0_adj, _f1, v1, v2) = two_quads_shared_edge(&mut mesh_adj);
        let res_adj = mesh_adj.extrude_region_ex_normal_from_adjacent(&[f0_adj], false, true);
        let adj_pos = wall_cycle_pos(
            &mesh_adj,
            find_wall_on(&mesh_adj, &res_adj.wall_faces, v1, v2),
        );

        let mut mesh_flip = LoopMesh::new();
        let (f0_flip, _f1b, _v1, _v2) = two_quads_shared_edge(&mut mesh_flip);
        let res_flip = mesh_flip.extrude_region_ex_normal_from_adjacent(&[f0_flip], true, true);
        let flip_pos = wall_cycle_pos(
            &mesh_flip,
            find_wall_on(&mesh_flip, &res_flip.wall_faces, v1, v2),
        );

        assert!(
            cycles_are_reversed(&adj_pos, &flip_pos),
            "use_normal_flip must reverse the adjacent-cued wall: \
             adjacent {adj_pos:?} vs adjacent+flip {flip_pos:?}"
        );
        mesh_flip.validate_topology();
    }

    #[test]
    fn extrude_region_wall_face_copies_source_face_attribs() {
        let mut mesh = LoopMesh::new();
        let verts = [
            Vec3::new(0.0, 0.0, 0.0),
            Vec3::new(1.0, 0.0, 0.0),
            Vec3::new(1.0, 1.0, 0.0),
            Vec3::new(0.0, 1.0, 0.0),
        ];
        let face = create_face_from_verts(&mut mesh, &verts);

        let mat = mesh
            .register_face_attribute(ElementAttributeDesc::numeric(
                AttributeKey::custom("material_color"),
                AttrType::Vec3,
            ))
            .unwrap();
        let source_color = [0.4_f32, 0.6, 0.8];
        mesh.face_attribs_mut()
            .set_vec3(mat, face.as_usize(), source_color);

        let result = mesh.extrude_region(&[face]);

        // Every wall face carries the source face's color.
        for &wf in &result.wall_faces {
            let got = mesh.face_attribs().get_vec3(mat, wf.as_usize()).unwrap();
            for i in 0..3 {
                assert!(
                    (got[i] - source_color[i]).abs() < 1e-6,
                    "wall face {wf:?}: got {got:?}, expected {source_color:?}"
                );
            }
        }
    }

    #[test]
    fn extrude_region_keep_orig_retains_original_and_cap() {
        // EXTRUDE.md §3.2 shell semantics: with use_keep_orig the original face
        // is NOT consumed into the cap. Both the original interior face and a
        // fresh duplicate cap persist, joined by the four side walls. So an
        // isolated quad goes from 1 face to 6: original + cap + 4 walls (versus
        // the default 5: re-anchored-original-as-cap + 4 walls).
        let mut mesh = LoopMesh::new();
        let face = unit_quad(&mut mesh);

        let result =
            mesh.extrude_region_exclude(&[face], &[], /* use_keep_orig */ true, false);

        assert_eq!(result.vert_map.len(), 4, "4 boundary verts duplicated");
        assert_eq!(result.edge_map.len(), 4, "4 boundary edges duplicated");
        assert_eq!(result.side_edges.len(), 4, "4 vertical edges");
        assert_eq!(result.wall_faces.len(), 4, "4 wall quads");
        assert_eq!(result.cap_faces.len(), 1, "1 fresh duplicate cap");

        // 8 verts (4 orig + 4 dup); 6 faces (original kept + cap + 4 walls).
        assert_eq!(mesh.vertex_count(), 8);
        assert_eq!(mesh.face_count(), 6);

        // The kept original still references the original (non-duplicated)
        // verts; the cap references only duplicates.
        let cap = result.cap_faces[0];
        let cap_verts = mesh.face_vert_keys(cap);
        let dup_verts: HashSet<VertexKey> = result.vert_map.iter().map(|&(_s, d)| d).collect();
        for v in &cap_verts {
            assert!(
                dup_verts.contains(v),
                "cap must reference only duplicate verts"
            );
        }
        let orig_verts = mesh.face_vert_keys(face);
        for v in &orig_verts {
            assert!(
                !dup_verts.contains(v),
                "kept original keeps its source verts"
            );
        }
        mesh.validate_topology();
    }

    #[test]
    fn extrude_region_keep_orig_vs_default_face_delta() {
        // The load-bearing delta: on a *surround-touching* input keep_orig keeps
        // the original alive while the default re-anchors (deletes) it. Per
        // EXTRUDE.md §3.2.1 the delta only exists when the input has a surround
        // on some edge — so the fixture must be surround-touching (the cube top),
        // not a surround-free isolated quad (where both settings coincide; that
        // coincidence is pinned in `extrude_region_surround_free_keeps_original`).
        let cube_top = |mesh: &mut LoopMesh| -> FaceKey {
            mesh_add_cube(mesh);
            mesh.all_indices_ensure();
            mesh.calc_face_normals();
            mesh.face_keys()
                .into_iter()
                .find(|&f| mesh.face_normal(f).z > 0.9)
                .expect("cube has a +Z face")
        };

        let mut mesh_default = LoopMesh::new();
        let f_default = cube_top(&mut mesh_default);
        mesh_default.extrude_region_exclude(&[f_default], &[], false, false);

        let mut mesh_keep = LoopMesh::new();
        let f_keep = cube_top(&mut mesh_keep);
        mesh_keep.extrude_region_exclude(&[f_keep], &[], true, false);

        // Default deletes the original top: 5 cube + 1 cap + 4 walls = 10.
        // keep_orig retains it: 6 cube + 1 cap + 4 walls = 11.
        assert_eq!(mesh_default.face_count(), 10);
        assert_eq!(mesh_keep.face_count(), 11);
        assert_eq!(mesh_keep.face_count(), mesh_default.face_count() + 1);
        // Vertex counts match — keep_orig adds no extra verts, only the cap face.
        assert_eq!(mesh_keep.vertex_count(), mesh_default.vertex_count());
        mesh_keep.validate_topology();
    }

    #[test]
    fn extrude_region_keep_orig_flips_original_normal() {
        // EXTRUDE.md §6.1: the kept original's winding is flipped so its normal
        // points outward of the wall cavity. An isolated quad in the XY plane
        // built CCW has +Z normal; after keep_orig extrude the kept original
        // must have a flipped (-Z) normal, while the fresh cap keeps the
        // original's +Z orientation.
        let mut mesh = LoopMesh::new();
        let face = unit_quad(&mut mesh);
        mesh.all_indices_ensure();
        mesh.calc_face_normals();
        let normal_before = mesh.face_normal(face);
        assert!(normal_before.z > 0.9, "unit quad starts +Z");

        let result =
            mesh.extrude_region_exclude(&[face], &[], /* use_keep_orig */ true, false);

        mesh.all_indices_ensure();
        mesh.calc_face_normals();
        let normal_after = mesh.face_normal(face);
        assert!(
            normal_after.z < -0.9,
            "kept original normal must be flipped per §6.1: got {normal_after:?}"
        );

        // The fresh cap keeps the original orientation (+Z): it is built in the
        // original's loop order and is not flipped.
        let cap_normal = mesh.face_normal(result.cap_faces[0]);
        assert!(
            cap_normal.z > 0.9,
            "duplicate cap keeps the original +Z orientation: got {cap_normal:?}"
        );
        mesh.validate_topology();
    }

    #[test]
    fn extrude_region_skip_input_flip_preserves_kept_original_winding() {
        // EXTRUDE.md §6.1 escape hatch: with skip_input_flip set, the kept
        // original is NOT put through the cleanup flip, so an isolated CCW (+Z)
        // quad keeps its +Z winding rather than flipping to -Z. The duplicate
        // cap and walls are built exactly as the plain kept-original path does.
        let mut mesh = LoopMesh::new();
        let face = unit_quad(&mut mesh);
        mesh.all_indices_ensure();
        mesh.calc_face_normals();
        assert!(mesh.face_normal(face).z > 0.9, "unit quad starts +Z");

        let result = mesh.extrude_region_keep_orig_skip_input_flip(&[face]);

        mesh.all_indices_ensure();
        mesh.calc_face_normals();
        let normal_after = mesh.face_normal(face);
        assert!(
            normal_after.z > 0.9,
            "skip_input_flip must preserve the kept original's +Z winding: got {normal_after:?}"
        );

        // The fresh cap keeps the original orientation (+Z) regardless of the
        // flip; topology is identical to the plain kept-original path.
        assert_eq!(result.cap_faces.len(), 1);
        let cap_normal = mesh.face_normal(result.cap_faces[0]);
        assert!(
            cap_normal.z > 0.9,
            "duplicate cap keeps the original +Z orientation: got {cap_normal:?}"
        );
        assert_eq!(result.wall_faces.len(), 4);
        // original + cap + 4 walls.
        assert_eq!(mesh.face_count(), 6);
        mesh.validate_topology();
    }

    #[test]
    fn extrude_region_skip_input_flip_contrasts_with_default_flip() {
        // The flag must be observable: the suppressed-flip kept original retains
        // its input winding while the default kept-original path (§6.1 flip
        // fires) reverses it. Same surround-free quad both ways.
        let mut mesh_suppressed = LoopMesh::new();
        let f_suppressed = unit_quad(&mut mesh_suppressed);
        mesh_suppressed.extrude_region_keep_orig_skip_input_flip(&[f_suppressed]);
        mesh_suppressed.all_indices_ensure();
        mesh_suppressed.calc_face_normals();
        let suppressed_normal = mesh_suppressed.face_normal(f_suppressed);

        let mut mesh_flipped = LoopMesh::new();
        let f_flipped = unit_quad(&mut mesh_flipped);
        mesh_flipped.extrude_region_exclude(
            &[f_flipped],
            &[],
            /* use_keep_orig */ true,
            /* use_normal_flip */ false,
        );
        mesh_flipped.all_indices_ensure();
        mesh_flipped.calc_face_normals();
        let flipped_normal = mesh_flipped.face_normal(f_flipped);

        assert!(
            suppressed_normal.z > 0.9,
            "suppressed: kept original keeps +Z, got {suppressed_normal:?}"
        );
        assert!(
            flipped_normal.z < -0.9,
            "default §6.1 flip fires: kept original is -Z, got {flipped_normal:?}"
        );
        // Topology (counts) is identical either way — only the kept original's
        // loop direction differs.
        assert_eq!(mesh_suppressed.face_count(), mesh_flipped.face_count());
        assert_eq!(mesh_suppressed.vertex_count(), mesh_flipped.vertex_count());
        assert_eq!(mesh_suppressed.edge_count(), mesh_flipped.edge_count());
    }

    #[test]
    fn extrude_region_keep_orig_with_edges_exclude_suppresses_wall() {
        // §3.2 + §4.6 interaction: keep_orig still honours edges_exclude. The
        // excluded boundary edge keeps its original/duplicate pair but builds no
        // wall, so the isolated quad yields original + cap + 3 walls = 5 faces.
        let mut mesh = LoopMesh::new();
        let face = unit_quad(&mut mesh);
        let source_verts = mesh.face_vert_keys(face);
        let v0 = source_verts[0];
        let v1 = source_verts[1];
        let excluded = mesh
            .query_edge_exists(v0, v1)
            .expect("perimeter edge v0-v1");

        let result = mesh.extrude_region_exclude(&[face], &[excluded], true, false);

        assert_eq!(result.wall_faces.len(), 3, "excluded edge builds no wall");
        assert_eq!(result.cap_faces.len(), 1);
        // original + cap + 3 walls.
        assert_eq!(mesh.face_count(), 5);
        // No wall sits on the excluded edge's endpoints.
        for &wf in &result.wall_faces {
            let wall_verts = mesh.face_vert_keys(wf);
            assert!(
                !(wall_verts.contains(&v0) && wall_verts.contains(&v1)),
                "no wall on the excluded edge"
            );
        }
        mesh.validate_topology();
    }

    // A folded strip for the §7 ortho-dissolve tests. The centre quad lies flat
    // in the XY plane (normal +Z). Its two side-shared edges (x=0 and x=1) each
    // carry a neighbour quad folded up into a vertical plane (normal ±X), so each
    // neighbour's normal is perpendicular to the centre's +Z. The centre quad's
    // other two edges (y=0, y=1) are mesh-boundary (no surround). Returns
    // (centre_face, left_neighbour, right_neighbour).
    fn folded_strip(mesh: &mut LoopMesh) -> (FaceKey, FaceKey, FaceKey) {
        // Centre quad in XY plane.
        let c0 = mesh.create_vertex(Vec3::new(0.0, 0.0, 0.0));
        let c1 = mesh.create_vertex(Vec3::new(1.0, 0.0, 0.0));
        let c2 = mesh.create_vertex(Vec3::new(1.0, 1.0, 0.0));
        let c3 = mesh.create_vertex(Vec3::new(0.0, 1.0, 0.0));
        // Far edge of the right neighbour (folded up in plane x=1).
        let r0 = mesh.create_vertex(Vec3::new(1.0, 0.0, 1.0));
        let r1 = mesh.create_vertex(Vec3::new(1.0, 1.0, 1.0));
        // Far edge of the left neighbour (folded up in plane x=0).
        let l0 = mesh.create_vertex(Vec3::new(0.0, 0.0, 1.0));
        let l1 = mesh.create_vertex(Vec3::new(0.0, 1.0, 1.0));

        let e_c01 = mesh.create_edge([c0, c1], EdgeCreateFlags::NONE);
        let e_c12 = mesh.create_edge([c1, c2], EdgeCreateFlags::NONE);
        let e_c23 = mesh.create_edge([c2, c3], EdgeCreateFlags::NONE);
        let e_c30 = mesh.create_edge([c3, c0], EdgeCreateFlags::NONE);
        let centre = mesh.face_create(
            &[c0, c1, c2, c3],
            &[e_c01, e_c12, e_c23, e_c30],
            FaceCreateFlags::NONE,
        );

        // Right neighbour shares edge c1–c2 (x=1).
        let e_c1r0 = mesh.create_edge([c1, r0], EdgeCreateFlags::NONE);
        let e_r01 = mesh.create_edge([r0, r1], EdgeCreateFlags::NONE);
        let e_r1c2 = mesh.create_edge([r1, c2], EdgeCreateFlags::NONE);
        let right = mesh.face_create(
            &[c1, r0, r1, c2],
            &[e_c1r0, e_r01, e_r1c2, e_c12],
            FaceCreateFlags::NONE,
        );

        // Left neighbour shares edge c3–c0 (x=0).
        let e_c3l1 = mesh.create_edge([c3, l1], EdgeCreateFlags::NONE);
        let e_l10 = mesh.create_edge([l1, l0], EdgeCreateFlags::NONE);
        let e_l0c0 = mesh.create_edge([l0, c0], EdgeCreateFlags::NONE);
        let left = mesh.face_create(
            &[c3, l1, l0, c0],
            &[e_c3l1, e_l10, e_l0c0, e_c30],
            FaceCreateFlags::NONE,
        );

        (centre, left, right)
    }

    #[test]
    fn extrude_region_dissolve_ortho_absorbs_coplanar_fold_walls() {
        // EXTRUDE.md §7: extruding the centre of a folded strip with
        // use_dissolve_ortho_edges = true absorbs the two in-plane fold walls
        // (on the side edges shared with the perpendicular neighbours) back into
        // those neighbours, leaving only the two mesh-boundary walls. So the face
        // count is strictly lower than the no-dissolve run.
        let mut mesh = LoopMesh::new();
        let (centre, _left, _right) = folded_strip(&mut mesh);

        let faces_before = mesh.face_count();
        let result = mesh.extrude_region_ex_dissolve_ortho(&[centre], false, true);

        // The centre face still has four boundary edges, so four walls were
        // built; two of them sat on perpendicular surrounds and were dissolved,
        // and the result lists only the two that survive.
        assert_eq!(
            result.wall_faces.len(),
            2,
            "the two joined walls leave the result"
        );
        for &wall in &result.wall_faces {
            assert!(mesh.faces.try_get(wall).is_some());
        }

        // Dissolve absorbs the two side walls into the two neighbour faces and
        // collapses the stranded boundary verts: strictly fewer faces than the
        // input plus the surviving (non-dissolved) walls. Starting faces: 3
        // (centre + 2 neighbours). After plain extrude that would be 3 - 1 (the
        // centre is re-anchored, no net change) + 4 walls = 7. Dissolving the two
        // side walls into the neighbours removes 2 faces → 5.
        assert!(
            mesh.face_count() < faces_before + 4,
            "ortho dissolve must remove some walls: got {} faces",
            mesh.face_count()
        );
        assert_eq!(
            mesh.face_count(),
            5,
            "centre cap + 2 neighbours (each absorbed a wall) + 2 retained walls"
        );
        mesh.validate_topology();
    }

    #[test]
    fn extrude_region_dissolve_ortho_off_keeps_coplanar_fold_walls() {
        // §7 contrast: with the flag off, the in-plane fold walls are retained as
        // standalone faces. This is the pin that distinguishes "correct dissolve"
        // from "never dissolve / always dissolve".
        let mut mesh = LoopMesh::new();
        let (centre, _left, _right) = folded_strip(&mut mesh);

        let result = mesh.extrude_region_ex_dissolve_ortho(&[centre], false, false);

        assert_eq!(result.wall_faces.len(), 4, "four walls built");
        // 3 input faces, centre re-anchored to cap (net 0), + 4 walls = 7.
        assert_eq!(
            mesh.face_count(),
            7,
            "no dissolve: all four walls retained alongside the 3 originals/cap"
        );
        // Every wall face is still alive.
        for &wf in &result.wall_faces {
            assert!(
                mesh.faces.try_get(wf).is_some(),
                "wall {wf:?} must survive when dissolve is off"
            );
        }
        mesh.validate_topology();
    }

    #[test]
    fn extrude_region_dissolve_ortho_keeps_nonperpendicular_walls() {
        // §7 perpendicularity gate: when no surround is perpendicular to the cap
        // normal, the dissolve fires on nothing. A flat (all-coplanar) strip has
        // neighbour normals parallel to the cap normal (+Z), so |dot| ≈ 1, well
        // above the 1e-4 threshold — every wall is kept, matching the plain
        // extrude.
        let mut mesh = LoopMesh::new();
        let v0 = mesh.create_vertex(Vec3::new(0.0, 0.0, 0.0));
        let v1 = mesh.create_vertex(Vec3::new(1.0, 0.0, 0.0));
        let v2 = mesh.create_vertex(Vec3::new(1.0, 1.0, 0.0));
        let v3 = mesh.create_vertex(Vec3::new(0.0, 1.0, 0.0));
        let v4 = mesh.create_vertex(Vec3::new(2.0, 0.0, 0.0));
        let v5 = mesh.create_vertex(Vec3::new(2.0, 1.0, 0.0));
        let e01 = mesh.create_edge([v0, v1], EdgeCreateFlags::NONE);
        let e12 = mesh.create_edge([v1, v2], EdgeCreateFlags::NONE);
        let e23 = mesh.create_edge([v2, v3], EdgeCreateFlags::NONE);
        let e30 = mesh.create_edge([v3, v0], EdgeCreateFlags::NONE);
        let e14 = mesh.create_edge([v1, v4], EdgeCreateFlags::NONE);
        let e45 = mesh.create_edge([v4, v5], EdgeCreateFlags::NONE);
        let e52 = mesh.create_edge([v5, v2], EdgeCreateFlags::NONE);
        let face0 = mesh.face_create(
            &[v0, v1, v2, v3],
            &[e01, e12, e23, e30],
            FaceCreateFlags::NONE,
        );
        let _face1 = mesh.face_create(
            &[v1, v4, v5, v2],
            &[e14, e45, e52, e12],
            FaceCreateFlags::NONE,
        );

        let result_dissolve_on = mesh.extrude_region_ex_dissolve_ortho(&[face0], false, true);

        // Coplanar surround (normal +Z, parallel to cap +Z) is NOT perpendicular,
        // so nothing dissolves: all 4 walls survive, just like plain extrude.
        assert_eq!(result_dissolve_on.wall_faces.len(), 4);
        for &wf in &result_dissolve_on.wall_faces {
            assert!(
                mesh.faces.try_get(wf).is_some(),
                "no wall should dissolve when the surround is parallel, not perpendicular"
            );
        }
        // 2 originals (one re-anchored cap + neighbour) + 4 walls = 6.
        assert_eq!(mesh.face_count(), 6);
        mesh.validate_topology();
    }

    #[test]
    fn extrude_region_dissolve_ortho_collapse_is_conservative() {
        // §7.4 conservatism clause: a candidate boundary vert is collapsed only
        // when the absorption has reduced it to a true edge-pair (degree-2)
        // vertex. In the folded strip every side vert (c0..c3) still anchors a
        // *retained* mesh-boundary wall after the two side walls dissolve, so it
        // keeps more than two incident edges and must be left in place — never
        // collapsed, which would corrupt the surviving walls. Pin that all four
        // side verts survive the dissolve and the mesh stays valid.
        let mut mesh = LoopMesh::new();
        // Re-derive the side verts by position after building the strip.
        let (centre, _l, _r) = folded_strip(&mut mesh);
        let side_positions = [
            Vec3::new(0.0, 0.0, 0.0),
            Vec3::new(1.0, 0.0, 0.0),
            Vec3::new(1.0, 1.0, 0.0),
            Vec3::new(0.0, 1.0, 0.0),
        ];

        mesh.extrude_region_ex_dissolve_ortho(&[centre], false, true);

        let live: HashSet<[u32; 3]> = mesh
            .vert_keys()
            .into_iter()
            .map(|v| pos_key(mesh.vertex_position(v)))
            .collect();
        for p in side_positions {
            assert!(
                live.contains(&pos_key(p)),
                "side vert at {p:?} anchors a retained wall and must not be \
                 collapsed by the conservative §7.4 stage"
            );
        }
        mesh.validate_topology();
    }

    #[test]
    fn extrude_region_dissolve_ortho_closed_cup_collapses_floor_corners() {
        // §7.4 closed-cup case (EXTRUDE.md §7.4 worked trace, §14): a "cup" —
        // a floor quad whose four edges each carry a perpendicular standing wall
        // — is *not* spared. Extruding the floor with dissolve on absorbs all
        // four walls into the perpendicular surrounds (each join kills the floor
        // edge it ran along), so every floor corner is driven to a live disk
        // degree of 2: its pre-existing cup vertical edge and the one new wall
        // vertical. The live-degree-≤-2 test fires at all four corners and each
        // floor corner fuses into its duplicate along the flagged wall vertical.
        // There is no "cup declines" exception — the discriminator is live
        // degree, not a closed/open distinction. Pin the vert count: starting
        // from 8 verts, the floor's 4 duplicates bring it to 12, and the 4
        // corner collapses bring it back to 8.
        let build_cup = |mesh: &mut LoopMesh| -> FaceKey {
            // Floor quad in XY plane (normal +Z).
            let f0 = mesh.create_vertex(Vec3::new(0.0, 0.0, 0.0));
            let f1 = mesh.create_vertex(Vec3::new(1.0, 0.0, 0.0));
            let f2 = mesh.create_vertex(Vec3::new(1.0, 1.0, 0.0));
            let f3 = mesh.create_vertex(Vec3::new(0.0, 1.0, 0.0));
            // Top rim verts directly above each floor corner.
            let t0 = mesh.create_vertex(Vec3::new(0.0, 0.0, 1.0));
            let t1 = mesh.create_vertex(Vec3::new(1.0, 0.0, 1.0));
            let t2 = mesh.create_vertex(Vec3::new(1.0, 1.0, 1.0));
            let t3 = mesh.create_vertex(Vec3::new(0.0, 1.0, 1.0));

            let e_f01 = mesh.create_edge([f0, f1], EdgeCreateFlags::NONE);
            let e_f12 = mesh.create_edge([f1, f2], EdgeCreateFlags::NONE);
            let e_f23 = mesh.create_edge([f2, f3], EdgeCreateFlags::NONE);
            let e_f30 = mesh.create_edge([f3, f0], EdgeCreateFlags::NONE);
            let floor = mesh.face_create(
                &[f0, f1, f2, f3],
                &[e_f01, e_f12, e_f23, e_f30],
                FaceCreateFlags::NONE,
            );

            // Four vertical side walls, each sharing one floor edge and standing
            // perpendicular to the floor (normal in the XY plane).
            let mut wall =
                |a: VertexKey, b: VertexKey, ta: VertexKey, tb: VertexKey, shared: EdgeKey| {
                    let e_a_ta = mesh.create_edge([a, ta], EdgeCreateFlags::NO_DUPLICATE);
                    let e_ta_tb = mesh.create_edge([ta, tb], EdgeCreateFlags::NO_DUPLICATE);
                    let e_tb_b = mesh.create_edge([tb, b], EdgeCreateFlags::NO_DUPLICATE);
                    mesh.face_create(
                        &[a, ta, tb, b],
                        &[e_a_ta, e_ta_tb, e_tb_b, shared],
                        FaceCreateFlags::NONE,
                    );
                };
            wall(f0, f1, t0, t1, e_f01);
            wall(f1, f2, t1, t2, e_f12);
            wall(f2, f3, t2, t3, e_f23);
            wall(f3, f0, t3, t0, e_f30);
            floor
        };

        let mut mesh_on = LoopMesh::new();
        let floor_on = build_cup(&mut mesh_on);
        // Cup starts with 8 verts (4 floor + 4 top rim).
        assert_eq!(mesh_on.vertex_count(), 8);
        let floor_corner_positions = [
            Vec3::new(0.0, 0.0, 0.0),
            Vec3::new(1.0, 0.0, 0.0),
            Vec3::new(1.0, 1.0, 0.0),
            Vec3::new(0.0, 1.0, 0.0),
        ];
        mesh_on.extrude_region_ex_dissolve_ortho(&[floor_on], false, true);

        // All four walls absorbed and all four floor corners collapsed into
        // their duplicates: 8 → 12 (floor duplicates) → 8 (corner collapses).
        assert_eq!(
            mesh_on.vertex_count(),
            8,
            "every floor corner must collapse: the cup is not spared (§7.4)"
        );
        // Each original floor-corner position is now occupied by the duplicate
        // (the collapse fuses the original up its vertical into the duplicate at
        // the same coordinate), but the *original* floor corners are gone — the
        // count being back to 8 with the rim still present pins this. Confirm
        // every floor corner position still resolves to exactly one live vert
        // (the surviving duplicate) and no floor edge survives uncollapsed.
        let live: HashSet<[u32; 3]> = mesh_on
            .vert_keys()
            .into_iter()
            .map(|v| pos_key(mesh_on.vertex_position(v)))
            .collect();
        for p in floor_corner_positions {
            assert!(
                live.contains(&pos_key(p)),
                "floor corner position {p:?} should still hold the surviving \
                 duplicate after the §7.4 collapse"
            );
        }
        mesh_on.validate_topology();
    }

    // A cap quad meeting two perpendicular surrounds at a single shared corner,
    // for the §7.4 live-collapse test. The cap lies flat in XY (normal +Z). Two
    // surrounds stand vertically and share the cap's corner `c0` *and* the
    // vertical edge c0–t0 rising from it. Surround A shares cap edge c0–c1
    // (folded up in the y=0 plane, normal ±Y); surround B shares cap edge c3–c0
    // (folded up in the x=0 plane, normal ±X). Both surround normals are
    // perpendicular to +Z. The cap's other two edges (c1–c2, c2–c3) are
    // mesh-boundary. Returns the cap face.
    fn corner_of_two_ortho_walls(mesh: &mut LoopMesh) -> FaceKey {
        let c0 = mesh.create_vertex(Vec3::new(0.0, 0.0, 0.0));
        let c1 = mesh.create_vertex(Vec3::new(1.0, 0.0, 0.0));
        let c2 = mesh.create_vertex(Vec3::new(1.0, 1.0, 0.0));
        let c3 = mesh.create_vertex(Vec3::new(0.0, 1.0, 0.0));
        // Shared vertical above the shared corner c0, plus one far vert per wall.
        let t0 = mesh.create_vertex(Vec3::new(0.0, 0.0, 1.0));
        let a1 = mesh.create_vertex(Vec3::new(1.0, 0.0, 1.0));
        let b1 = mesh.create_vertex(Vec3::new(0.0, 1.0, 1.0));

        let e_c01 = mesh.create_edge([c0, c1], EdgeCreateFlags::NONE);
        let e_c12 = mesh.create_edge([c1, c2], EdgeCreateFlags::NONE);
        let e_c23 = mesh.create_edge([c2, c3], EdgeCreateFlags::NONE);
        let e_c30 = mesh.create_edge([c3, c0], EdgeCreateFlags::NONE);
        let cap = mesh.face_create(
            &[c0, c1, c2, c3],
            &[e_c01, e_c12, e_c23, e_c30],
            FaceCreateFlags::NONE,
        );

        // Shared surround-surround vertical edge at the shared corner.
        let e_c0t0 = mesh.create_edge([c0, t0], EdgeCreateFlags::NONE);

        // Surround A on c0–c1 (y=0, XZ plane). Wound so its loop on the shared
        // edge runs c1->c0, opposite the cap's c0->c1 loop (a coherently-oriented
        // shared edge): c1 -> c0 -> t0 -> a1.
        let e_t0a1 = mesh.create_edge([t0, a1], EdgeCreateFlags::NONE);
        let e_a1c1 = mesh.create_edge([a1, c1], EdgeCreateFlags::NONE);
        mesh.face_create(
            &[c1, c0, t0, a1],
            &[e_c01, e_c0t0, e_t0a1, e_a1c1],
            FaceCreateFlags::NONE,
        );

        // Surround B on c3–c0 (x=0, YZ plane). Wound so its loop on the shared
        // edge runs c0->c3, opposite the cap's c3->c0 loop: c0 -> c3 -> b1 -> t0,
        // reusing the shared c0–t0 vertical.
        let e_c3b1 = mesh.create_edge([c3, b1], EdgeCreateFlags::NONE);
        let e_b1t0 = mesh.create_edge([b1, t0], EdgeCreateFlags::NONE);
        mesh.face_create(
            &[c0, c3, b1, t0],
            &[e_c30, e_c3b1, e_b1t0, e_c0t0],
            FaceCreateFlags::NONE,
        );

        cap
    }

    #[test]
    fn extrude_region_dissolve_ortho_live_collapse_shared_corner() {
        // §7.4 live-collapse case (EXTRUDE.md §7.4 worked trace, §14): the cap
        // meets two orthogonal surrounds at the single shared corner c0. With
        // valid normals both flanking walls dissolve; both joins kill the cap
        // edges at c0, leaving c0 with only the shared surround-surround vertical
        // and the one new wall vertical — live degree 2 — so it collapses,
        // fusing up its flagged wall vertical into its duplicate. The cap's other
        // two corners (c1, c3) each have one incident wall dissolved (so they
        // land on the candidate list) but retain a surviving mesh-boundary wall
        // vertical plus their other surround edge → live degree 3 → declined. c2
        // has no dissolved wall incident, so it never reaches the list. This one
        // fixture therefore exercises both the collapse branch and the declined
        // branch.
        let mut mesh = LoopMesh::new();
        let cap = corner_of_two_ortho_walls(&mut mesh);
        // 4 cap + t0 + a1 + b1 = 7 verts.
        assert_eq!(mesh.vertex_count(), 7);
        let shared_corner = Vec3::new(0.0, 0.0, 0.0);
        let declined_corners = [Vec3::new(1.0, 0.0, 0.0), Vec3::new(0.0, 1.0, 0.0)];

        mesh.extrude_region_ex_dissolve_ortho(&[cap], false, true);

        // 7 → 11 (4 cap duplicates) → 10 (the shared corner collapses once).
        assert_eq!(
            mesh.vertex_count(),
            10,
            "exactly the shared corner collapses; the two degree-3 corners do not"
        );

        let live: HashSet<[u32; 3]> = mesh
            .vert_keys()
            .into_iter()
            .map(|v| pos_key(mesh.vertex_position(v)))
            .collect();
        // The two declined corners survive (degree 3, kept by the live-degree
        // guard).
        for p in declined_corners {
            assert!(
                live.contains(&pos_key(p)),
                "declined degree-3 corner {p:?} must survive the §7.4 stage"
            );
        }
        // The shared corner position still resolves to a live vert: the
        // collapse fuses the original up into its duplicate at the same coord.
        assert!(
            live.contains(&pos_key(shared_corner)),
            "shared-corner position should hold the surviving duplicate after collapse"
        );
        mesh.validate_topology();
    }

    #[test]
    fn extrude_region_keep_orig_copies_cap_face_attribs() {
        // The fresh cap inherits the original face's attribs (parity with the
        // duplicate sub-operator's face-map copy).
        let mut mesh = LoopMesh::new();
        let face = unit_quad(&mut mesh);
        let mat = mesh
            .register_face_attribute(ElementAttributeDesc::numeric(
                AttributeKey::custom("material_color"),
                AttrType::Vec3,
            ))
            .unwrap();
        let source_color = [0.2_f32, 0.5, 0.9];
        mesh.face_attribs_mut()
            .set_vec3(mat, face.as_usize(), source_color);

        let result = mesh.extrude_region_exclude(&[face], &[], true, false);

        let cap = result.cap_faces[0];
        let got = mesh.face_attribs().get_vec3(mat, cap.as_usize()).unwrap();
        for i in 0..3 {
            assert!(
                (got[i] - source_color[i]).abs() < 1e-6,
                "cap face must copy the original's attribs: got {got:?}"
            );
        }
    }

    #[test]
    fn extrude_region_surround_free_keeps_original() {
        // EXTRUDE.md §3.2.1: the default `extrude_region` (use_keep_orig=false)
        // on a surround-free input (an isolated quad — no input edge has a
        // non-input face on its radial) does *not* delete the original. The
        // delete pass is gated on the global `any_external` verdict, which is
        // false here, so the original is kept (and flipped, §6.1) and a separate
        // duplicate cap is built. Discriminator: 4 walls + 1 cap + 1 kept
        // original = 6 faces, 8 verts. This is the same topology
        // use_keep_orig=true would give for this input.
        let mut mesh = LoopMesh::new();
        let face = unit_quad(&mut mesh);
        mesh.all_indices_ensure();
        mesh.calc_face_normals();
        let normal_before = mesh.face_normal(face);
        assert!(normal_before.z > 0.9, "unit quad starts +Z");

        let result = mesh.extrude_region(&[face]);

        assert_eq!(mesh.face_count(), 6, "4 walls + 1 cap + 1 kept original");
        assert_eq!(mesh.vertex_count(), 8, "4 original + 4 duplicate verts");
        assert_eq!(result.wall_faces.len(), 4);
        assert_eq!(
            result.cap_faces.len(),
            1,
            "surround-free input builds a separate duplicate cap rather than re-anchoring"
        );

        // §6.1 flip — load-bearing because CanonicalMesh is winding-blind, so an
        // un-flipped original would still A/B-match topologically. The kept
        // original must read -Z (flipped), the fresh cap keeps the original +Z.
        mesh.all_indices_ensure();
        mesh.calc_face_normals();
        let kept_normal = mesh.face_normal(face);
        assert!(
            kept_normal.z < -0.9,
            "surround-free kept original must be flipped per §6.1: got {kept_normal:?}"
        );
        let cap_normal = mesh.face_normal(result.cap_faces[0]);
        assert!(
            cap_normal.z > 0.9,
            "duplicate cap keeps the original +Z orientation: got {cap_normal:?}"
        );
        mesh.validate_topology();
    }

    #[test]
    fn extrude_region_surround_touching_deletes_original() {
        // EXTRUDE.md §3.2.1 contrast: a surround-touching input (the top face of
        // a cube — each of its four edges shares a side face) makes
        // `any_external == true`, so the default `extrude_region` deletes
        // (re-anchors) the original top. Discriminator: 5 remaining cube faces +
        // 1 cap + 4 walls = 10 faces — *not* 11. cap_faces is empty because the
        // original is re-anchored into the cap rather than duplicated.
        let mut mesh = LoopMesh::new();
        mesh_add_cube(&mut mesh);
        mesh.all_indices_ensure();
        mesh.calc_face_normals();
        let top = mesh
            .face_keys()
            .into_iter()
            .find(|&f| mesh.face_normal(f).z > 0.9)
            .expect("cube has a +Z face");

        let result = mesh.extrude_region(&[top]);

        assert_eq!(
            mesh.face_count(),
            10,
            "surround-touching input deletes its original: 5 cube + 1 cap + 4 walls"
        );
        assert_eq!(result.wall_faces.len(), 4);
        assert!(
            result.cap_faces.is_empty(),
            "surround-touching input re-anchors the original instead of duplicating a cap"
        );
        mesh.validate_topology();
    }

    // Topology snapshot keyed by element handle: two meshes built and edited
    // through identical calls must agree on every key, position and cycle.
    #[allow(clippy::type_complexity)]
    fn mesh_snapshot(
        mesh: &LoopMesh,
    ) -> (
        Vec<(VertexKey, [u32; 3])>,
        Vec<(EdgeKey, [VertexKey; 2])>,
        Vec<(FaceKey, Vec<VertexKey>)>,
    ) {
        let verts = mesh
            .vert_keys()
            .into_iter()
            .map(|v| (v, pos_key(mesh.vertex_position(v))))
            .collect();
        let edges = mesh
            .edge_keys()
            .into_iter()
            .map(|e| (e, mesh.edge_vertices(e)))
            .collect();
        let faces = mesh
            .face_keys()
            .into_iter()
            .map(|f| (f, mesh.face_vert_keys(f)))
            .collect();
        (verts, edges, faces)
    }

    fn cube_top_face(mesh: &mut LoopMesh) -> FaceKey {
        mesh_add_cube(mesh);
        mesh.all_indices_ensure();
        mesh.calc_face_normals();
        mesh.face_keys()
            .into_iter()
            .find(|&f| mesh.face_normal(f).z > 0.9)
            .expect("cube has a +Z face")
    }

    #[test]
    fn extrude_region_geom_default_faces_only_matches_extrude_region() {
        let mut mesh_wrapper = LoopMesh::new();
        let (f0_wrapper, _, _, _) = two_quads_shared_edge(&mut mesh_wrapper);
        let expected = mesh_wrapper.extrude_region(&[f0_wrapper]);

        // The wrapper names the face's edges (§3.1): the geom entry with the
        // face's closure must agree with it field for field.
        let mut mesh_entry = LoopMesh::new();
        let (f0_entry, _, _, _) = two_quads_shared_edge(&mut mesh_entry);
        let own_edges = mesh_entry.face_edge_keys(f0_entry);
        let got = mesh_entry.extrude_region_geom(&ExtrudeRegionParams {
            faces: &[f0_entry],
            edges: &own_edges,
            ..Default::default()
        });

        assert_eq!(got.vert_map, expected.vert_map);
        assert_eq!(got.edge_map, expected.edge_map);
        assert_eq!(got.side_edges, expected.side_edges);
        assert_eq!(got.wall_faces, expected.wall_faces);
        assert_eq!(got.cap_faces, expected.cap_faces);
        assert!(got.wire_edges.is_empty());
        assert_eq!(mesh_snapshot(&mesh_entry), mesh_snapshot(&mesh_wrapper));
        mesh_entry.validate_topology();

        // The faces-only entry tests no edge, so f0's surround never sets
        // `any_external`: f0 is kept beside a fresh cap, where the wrapper
        // re-anchors it.
        let mut mesh_faces_only = LoopMesh::new();
        let (f0_faces_only, _, _, _) = two_quads_shared_edge(&mut mesh_faces_only);
        let faces_only = mesh_faces_only.extrude_region_geom(&ExtrudeRegionParams {
            faces: &[f0_faces_only],
            ..Default::default()
        });
        mesh_faces_only.validate_topology();
        assert!(expected.cap_faces.is_empty());
        assert_eq!(faces_only.cap_faces.len(), 1);
        assert_eq!(mesh_faces_only.face_count(), mesh_wrapper.face_count() + 1);
        assert_ne!(
            mesh_snapshot(&mesh_faces_only),
            mesh_snapshot(&mesh_wrapper)
        );
    }

    fn is_rotation_of(cycle: &[VertexKey], reference: &[VertexKey]) -> bool {
        let n = reference.len();
        cycle.len() == n
            && (0..n).any(|shift| (0..n).all(|i| cycle[i] == reference[(i + shift) % n]))
    }

    // The kept input face after a run: its vert cycle against the input
    // cycle (`Some(true)` same rotation, `Some(false)` reversed) and its
    // computed normal.
    fn kept_face_orientation(
        mesh: &LoopMesh,
        face: FaceKey,
        input_cycle: &[VertexKey],
    ) -> (Option<bool>, Vec3) {
        let cycle = mesh.face_vert_keys(face);
        let reversed: Vec<VertexKey> = cycle.iter().rev().copied().collect();
        let orientation = if is_rotation_of(&cycle, input_cycle) {
            Some(true)
        } else if is_rotation_of(&reversed, input_cycle) {
            Some(false)
        } else {
            None
        };
        (orientation, mesh.face_compute_normal(face))
    }

    #[test]
    fn extrude_region_geom_keep_orig_adjacent_skip_flip_on_cube_top() {
        // Unreachable through any single-purpose wrapper: kept original, the
        // adjacent winding cue and the suppressed kept-original flip together.
        // Only the §6.1 flip is pinned here; the cue's reading is owned by
        // the order-alignment unit.
        let run = |skip_input_flip: bool| {
            let mut mesh = LoopMesh::new();
            let top = cube_top_face(&mut mesh);
            let input_cycle = mesh.face_vert_keys(top);
            let result = mesh.extrude_region_geom(&ExtrudeRegionParams {
                faces: &[top],
                use_keep_orig: true,
                use_normal_from_adjacent: true,
                skip_input_flip,
                ..Default::default()
            });

            assert_eq!(result.vert_map.len(), 4);
            assert_eq!(result.edge_map.len(), 4);
            assert_eq!(result.side_edges.len(), 4);
            assert_eq!(result.wall_faces.len(), 4);
            assert_eq!(result.cap_faces.len(), 1);
            assert!(result.wire_edges.is_empty());
            // 6 cube faces (top kept) + 4 walls + 1 cap.
            assert_eq!(mesh.vertex_count(), 12);
            assert_eq!(mesh.edge_count(), 20);
            assert_eq!(mesh.face_count(), 11);
            mesh.validate_topology();
            kept_face_orientation(&mesh, top, &input_cycle)
        };

        let (skipped_cycle, skipped_normal) = run(true);
        assert_eq!(
            skipped_cycle,
            Some(true),
            "skip_input_flip keeps the top's cycle"
        );
        assert!(
            skipped_normal.z > 0.9,
            "kept top still faces +Z: {skipped_normal:?}"
        );

        let (flipped_cycle, flipped_normal) = run(false);
        assert_eq!(
            flipped_cycle,
            Some(false),
            "without it the kept top is reversed"
        );
        assert!(
            flipped_normal.z < -0.9,
            "flipped top faces -Z: {flipped_normal:?}"
        );
    }

    #[test]
    fn extrude_region_geom_mixed_keep_orig_adjacent_skip_flip() {
        // Mixed geom with the three flags no mixed wrapper exposes: face 0 of
        // the two-quad strip, plus a disjoint wire edge and a loose vert. The
        // §6.1 flip is the contrast; the cue's reading is not pinned here.
        let run = |skip_input_flip: bool| {
            let mut mesh = LoopMesh::new();
            let (f0, _, _, _) = two_quads_shared_edge(&mut mesh);
            let input_cycle = mesh.face_vert_keys(f0);
            let wire_a = mesh.create_vertex(Vec3::new(4.0, 0.0, 0.0));
            let wire_b = mesh.create_vertex(Vec3::new(5.0, 0.0, 0.0));
            let wire = mesh.create_edge([wire_a, wire_b], EdgeCreateFlags::NONE);
            let loose = mesh.create_vertex(Vec3::new(7.0, 7.0, 0.0));

            let result = mesh.extrude_region_geom(&ExtrudeRegionParams {
                faces: &[f0],
                edges: &[wire],
                verts: &[loose],
                use_keep_orig: true,
                use_normal_from_adjacent: true,
                skip_input_flip,
                ..Default::default()
            });

            assert_eq!(
                result.vert_map.len(),
                7,
                "4 face corners + 2 wire ends + 1 loose"
            );
            assert_eq!(result.edge_map.len(), 5, "4 face edges + the wire");
            assert_eq!(result.side_edges.len(), 6);
            assert_eq!(result.wall_faces.len(), 5, "4 region walls + 1 wire wall");
            assert_eq!(result.cap_faces.len(), 1);
            assert_eq!(result.wire_edges.len(), 1);
            assert_eq!(mesh.vertex_count(), 16);
            assert_eq!(mesh.edge_count(), 20);
            // 2 quads (face 0 kept) + 1 cap + 5 walls.
            assert_eq!(mesh.face_count(), 8);
            mesh.validate_topology();
            kept_face_orientation(&mesh, f0, &input_cycle)
        };

        let (skipped_cycle, skipped_normal) = run(true);
        assert_eq!(
            skipped_cycle,
            Some(true),
            "skip_input_flip keeps face 0's cycle"
        );
        assert!(
            skipped_normal.z > 0.9,
            "kept face 0 still faces +Z: {skipped_normal:?}"
        );

        let (flipped_cycle, flipped_normal) = run(false);
        assert_eq!(
            flipped_cycle,
            Some(false),
            "without it kept face 0 is reversed"
        );
        assert!(
            flipped_normal.z < -0.9,
            "flipped face 0 faces -Z: {flipped_normal:?}"
        );
    }

    #[test]
    fn extrude_region_geom_edges_only_dissolve_ortho_absorbs_fold_wall() {
        // EXTRUDE.md §7.2 on an edge-only wall: the named edge's only face is
        // a standing quad outside the input. With no caps the average normal
        // falls back to +Z, the quad's normal is perpendicular to it, so the
        // wall joins into the quad and both ends of the killed edge, left at
        // degree 2, collapse up their verticals.
        let run = |use_dissolve_ortho_edges: bool| {
            let mut mesh = LoopMesh::new();
            let standing = create_face_from_verts(
                &mut mesh,
                &[
                    Vec3::new(0.0, 0.0, 0.0),
                    Vec3::new(1.0, 0.0, 0.0),
                    Vec3::new(1.0, 0.0, 1.0),
                    Vec3::new(0.0, 0.0, 1.0),
                ],
            );
            let foot = mesh
                .face_edge_keys(standing)
                .into_iter()
                .find(|&e| {
                    mesh.edge_vertices(e)
                        .iter()
                        .all(|&v| mesh.vertex_position(v).z == 0.0)
                })
                .expect("standing quad has a z = 0 edge");
            let result = mesh.extrude_region_geom(&ExtrudeRegionParams {
                edges: &[foot],
                use_dissolve_ortho_edges,
                ..Default::default()
            });
            // A joined wall leaves the result, and so do the foot edge and the
            // two collapsed foot verts with their verticals.
            let expected_lists = if use_dissolve_ortho_edges {
                (0, 0, 0, 0)
            } else {
                (1, 1, 2, 2)
            };
            assert_eq!(
                (
                    result.wall_faces.len(),
                    result.edge_map.len(),
                    result.vert_map.len(),
                    result.side_edges.len()
                ),
                expected_lists
            );
            assert_eq!(
                (result.geom_out.verts.len(), result.geom_out.edges.len()),
                (2, 1),
                "the dissolve kills no duplicate"
            );
            assert!(result.cap_faces.is_empty());
            mesh.validate_topology();
            (mesh.vertex_count(), mesh.edge_count(), mesh.face_count())
        };

        assert_eq!(
            run(false),
            (6, 7, 2),
            "flag off: the wall stands beside the quad"
        );
        assert_eq!(
            run(true),
            (4, 4, 1),
            "flag on: the wall joins the quad and both foot verts collapse"
        );
    }

    #[test]
    fn extrude_region_geom_keep_orig_dissolve_ortho_whole_open_box_cup() {
        // EXTRUDE.md §7.5: with every cup face kept, only the four rim edges
        // get walls, each rim wall's lone face is a cup side perpendicular to
        // the floor-dominated average normal, so all four join and every rim
        // vert collapses: 12 verts / 10 faces against 16 / 14 with it off.
        let mut mesh_off = LoopMesh::new();
        let cup_off = open_box_cup(&mut mesh_off);
        mesh_off.extrude_region_geom(&ExtrudeRegionParams {
            faces: &cup_off,
            use_keep_orig: true,
            ..Default::default()
        });
        assert_eq!(mesh_off.vertex_count(), 16);
        assert_eq!(mesh_off.face_count(), 14);

        let mut mesh_on = LoopMesh::new();
        let cup_on = open_box_cup(&mut mesh_on);
        mesh_on.extrude_region_geom(&ExtrudeRegionParams {
            faces: &cup_on,
            use_keep_orig: true,
            use_dissolve_ortho_edges: true,
            ..Default::default()
        });
        assert_eq!(mesh_on.vertex_count(), 12);
        assert_eq!(mesh_on.face_count(), 10);
        mesh_on.validate_topology();
    }

    // A floor quad (normal +Z) ringed by four standing walls, open at the top.
    // Returns the floor followed by the four walls.
    fn open_box_cup(mesh: &mut LoopMesh) -> Vec<FaceKey> {
        let f0 = mesh.create_vertex(Vec3::new(0.0, 0.0, 0.0));
        let f1 = mesh.create_vertex(Vec3::new(1.0, 0.0, 0.0));
        let f2 = mesh.create_vertex(Vec3::new(1.0, 1.0, 0.0));
        let f3 = mesh.create_vertex(Vec3::new(0.0, 1.0, 0.0));
        let t0 = mesh.create_vertex(Vec3::new(0.0, 0.0, 1.0));
        let t1 = mesh.create_vertex(Vec3::new(1.0, 0.0, 1.0));
        let t2 = mesh.create_vertex(Vec3::new(1.0, 1.0, 1.0));
        let t3 = mesh.create_vertex(Vec3::new(0.0, 1.0, 1.0));
        let e_f01 = mesh.create_edge([f0, f1], EdgeCreateFlags::NONE);
        let e_f12 = mesh.create_edge([f1, f2], EdgeCreateFlags::NONE);
        let e_f23 = mesh.create_edge([f2, f3], EdgeCreateFlags::NONE);
        let e_f30 = mesh.create_edge([f3, f0], EdgeCreateFlags::NONE);
        let mut faces = vec![mesh.face_create(
            &[f0, f1, f2, f3],
            &[e_f01, e_f12, e_f23, e_f30],
            FaceCreateFlags::NONE,
        )];
        for (a, b, ta, tb, shared) in [
            (f0, f1, t0, t1, e_f01),
            (f1, f2, t1, t2, e_f12),
            (f2, f3, t2, t3, e_f23),
            (f3, f0, t3, t0, e_f30),
        ] {
            let e_a_ta = mesh.create_edge([a, ta], EdgeCreateFlags::NO_DUPLICATE);
            let e_ta_tb = mesh.create_edge([ta, tb], EdgeCreateFlags::NO_DUPLICATE);
            let e_tb_b = mesh.create_edge([tb, b], EdgeCreateFlags::NO_DUPLICATE);
            faces.push(mesh.face_create(
                &[a, ta, tb, b],
                &[e_a_ta, e_ta_tb, e_tb_b, shared],
                FaceCreateFlags::NONE,
            ));
        }
        faces
    }

    // Every list of an extrude result, whichever result type carried it.
    struct ResultLists<'a> {
        vert_map: &'a [(VertexKey, VertexKey)],
        edge_map: &'a [(EdgeKey, EdgeKey)],
        side_edges: &'a [EdgeKey],
        wall_faces: &'a [FaceKey],
        cap_faces: &'a [FaceKey],
        wire_edges: &'a [EdgeKey],
        geom_out: &'a ExtrudeGeomOut,
    }

    impl<'a> From<&'a ExtrudeMixedResult> for ResultLists<'a> {
        fn from(result: &'a ExtrudeMixedResult) -> Self {
            Self {
                vert_map: &result.vert_map,
                edge_map: &result.edge_map,
                side_edges: &result.side_edges,
                wall_faces: &result.wall_faces,
                cap_faces: &result.cap_faces,
                wire_edges: &result.wire_edges,
                geom_out: &result.geom_out,
            }
        }
    }

    impl<'a> From<&'a ExtrudeResult> for ResultLists<'a> {
        fn from(result: &'a ExtrudeResult) -> Self {
            Self {
                vert_map: &result.vert_map,
                edge_map: &result.edge_map,
                side_edges: &result.side_edges,
                wall_faces: &result.wall_faces,
                cap_faces: &result.cap_faces,
                wire_edges: &[],
                geom_out: &result.geom_out,
            }
        }
    }

    // DoD clause 2 of the geom.out unit: every key of every list is live and in
    // its role. `caps` are the faces the slot must list; `loose_edges` and
    // `loose_verts` are the named loose elements whose duplicates join it.
    fn assert_keys_live_in_role<'a>(
        mesh: &LoopMesh,
        result: impl Into<ResultLists<'a>>,
        caps: &[FaceKey],
        loose_edges: &[EdgeKey],
        loose_verts: &[VertexKey],
    ) {
        let lists: ResultLists<'a> = result.into();
        let slot = lists.geom_out;
        let vert_live = |v: VertexKey| mesh.vertices.try_get(v).is_some();
        let edge_live = |e: EdgeKey| mesh.edges.try_get(e).is_some();
        let face_live = |f: FaceKey| mesh.faces.try_get(f).is_some();

        for &(original, duplicate) in lists.vert_map {
            assert!(vert_live(original), "vert_map original {original} is dead");
            assert!(
                vert_live(duplicate),
                "vert_map duplicate {duplicate} is dead"
            );
            assert_eq!(
                mesh.vertex_position(original),
                mesh.vertex_position(duplicate),
                "vert_map pairs coincide"
            );
        }
        for &(original, duplicate) in lists.edge_map {
            assert!(edge_live(original), "edge_map original {original} is dead");
            assert!(
                edge_live(duplicate),
                "edge_map duplicate {duplicate} is dead"
            );
        }
        for &e in lists.side_edges.iter().chain(lists.wire_edges) {
            assert!(edge_live(e), "side or wire edge {e} is dead");
        }
        for &f in lists.wall_faces.iter().chain(lists.cap_faces) {
            assert!(face_live(f), "wall or cap face {f} is dead");
        }
        for &v in &slot.verts {
            assert!(vert_live(v), "slot vert {v} is dead");
        }
        for &e in &slot.edges {
            assert!(edge_live(e), "slot edge {e} is dead");
        }
        for &f in &slot.faces {
            assert!(face_live(f), "slot face {f} is dead");
        }

        let slot_verts: HashSet<VertexKey> = slot.verts.iter().copied().collect();
        let slot_edges: HashSet<EdgeKey> = slot.edges.iter().copied().collect();
        let slot_faces: HashSet<FaceKey> = slot.faces.iter().copied().collect();
        assert_eq!(slot_verts.len(), slot.verts.len(), "slot verts repeat");
        assert_eq!(slot_edges.len(), slot.edges.len(), "slot edges repeat");
        assert_eq!(slot_faces.len(), slot.faces.len(), "slot faces repeat");

        // The slot faces are the caps.
        assert_eq!(slot_faces, caps.iter().copied().collect::<HashSet<_>>());

        // The slot verts are exactly the caps' verts, the named loose edges'
        // duplicate endpoints and the named loose verts' duplicates.
        let mut expected_verts: HashSet<VertexKey> = HashSet::new();
        let mut cap_edges: HashSet<EdgeKey> = HashSet::new();
        for &cap in caps {
            expected_verts.extend(mesh.face_vert_keys(cap));
            cap_edges.extend(mesh.face_edge_keys(cap));
        }
        for &(original, duplicate) in lists.edge_map {
            if loose_edges.contains(&original) {
                expected_verts.extend(mesh.edge_vertices(duplicate));
            }
        }
        for &(original, duplicate) in lists.vert_map {
            if loose_verts.contains(&original) {
                expected_verts.insert(duplicate);
            }
        }
        assert_eq!(slot_verts, expected_verts, "slot verts in their role");

        for &e in &slot.edges {
            for v in mesh.edge_vertices(e) {
                assert!(
                    slot_verts.contains(&v),
                    "slot edge {e} leaves the slot at {v}"
                );
            }
        }
        for e in &cap_edges {
            assert!(slot_edges.contains(e), "cap edge {e} missing from the slot");
        }

        for &(original, duplicate) in lists.vert_map {
            assert!(
                slot_verts.contains(&duplicate),
                "vert duplicate {duplicate} not in slot"
            );
            assert!(
                !slot_verts.contains(&original),
                "original {original} listed in slot"
            );
        }
        for &(original, duplicate) in lists.edge_map {
            assert!(
                slot_edges.contains(&duplicate),
                "edge duplicate {duplicate} not in slot"
            );
            assert!(
                !slot_edges.contains(&original),
                "original {original} listed in slot"
            );
        }

        for &wall in lists.wall_faces {
            assert!(!slot_faces.contains(&wall), "wall {wall} listed in slot");
        }
        for &e in lists.side_edges {
            assert!(!slot_edges.contains(&e), "vertical {e} listed in slot");
            let in_slot = mesh
                .edge_vertices(e)
                .iter()
                .filter(|v| slot_verts.contains(v))
                .count();
            assert_eq!(
                in_slot, 1,
                "vertical {e} joins an original to its duplicate"
            );
        }
        for &e in lists.wire_edges {
            assert!(
                !slot_edges.contains(&e),
                "isolated-vert wire {e} listed in slot"
            );
        }
    }

    #[test]
    fn extrude_region_geom_out_lfold_dissolve_keys_live_in_role() {
        // EXTRUDE.md §7.3–§7.4 on the L-fold: both surround walls join (their
        // cap edges c0–c1 and c3–c0 die) and c0 collapses up its vertical. The
        // result lists none of them; the slot is the four duplicates, four
        // duplicate edges and the re-anchored cap.
        let mut mesh = LoopMesh::new();
        let cap = corner_of_two_ortho_walls(&mut mesh);
        let cap_verts = mesh.face_vert_keys(cap);
        let shared_corner = cap_verts[0];
        let cap_edges = mesh.face_edge_keys(cap);
        let result = mesh.extrude_region_geom(&ExtrudeRegionParams {
            faces: &[cap],
            edges: &cap_edges,
            use_dissolve_ortho_edges: true,
            ..Default::default()
        });
        mesh.validate_topology();

        assert_eq!(
            (result.geom_out.verts.len(), result.geom_out.edges.len()),
            (4, 4)
        );
        assert_eq!(result.geom_out.faces, vec![cap]);
        assert_eq!(
            result.vert_map.len(),
            3,
            "the collapsed corner c0 is dropped"
        );
        assert!(!result.vert_map.iter().any(|&(v, _)| v == shared_corner));
        assert_eq!(
            result.edge_map.len(),
            2,
            "the two joined cap edges are dropped"
        );
        assert_eq!(
            result.wall_faces.len(),
            2,
            "the two joined walls are dropped"
        );
        assert_eq!(
            result.side_edges.len(),
            3,
            "c0's collapsed vertical is dropped"
        );
        assert_keys_live_in_role(&mesh, &result, &[cap], &[], &[]);
    }

    #[test]
    fn extrude_region_geom_out_lfold_same_with_and_without_dissolve() {
        // §7.3–§7.4 kill originals, walls and verticals only, never a duplicate.
        let run = |use_dissolve_ortho_edges: bool| {
            let mut mesh = LoopMesh::new();
            let cap = corner_of_two_ortho_walls(&mut mesh);
            let cap_edges = mesh.face_edge_keys(cap);
            let result = mesh.extrude_region_geom(&ExtrudeRegionParams {
                faces: &[cap],
                edges: &cap_edges,
                use_dissolve_ortho_edges,
                ..Default::default()
            });
            assert_keys_live_in_role(&mesh, &result, &[cap], &[], &[]);
            let positions: HashSet<[u32; 3]> = result
                .geom_out
                .verts
                .iter()
                .map(|&v| pos_key(mesh.vertex_position(v)))
                .collect();
            let slot = result.geom_out;
            (
                slot.verts.into_iter().collect::<HashSet<_>>(),
                slot.edges.into_iter().collect::<HashSet<_>>(),
                slot.faces,
                positions,
            )
        };
        let (verts_off, edges_off, faces_off, positions_off) = run(false);
        let (verts_on, edges_on, faces_on, positions_on) = run(true);
        assert_eq!(verts_off.len(), 4);
        assert_eq!(verts_on, verts_off);
        assert_eq!(edges_on, edges_off);
        assert_eq!(faces_on, faces_off);
        assert_eq!(positions_on, positions_off);
    }

    #[test]
    fn extrude_region_geom_out_open_box_cup_keep_orig_dissolve_keys_live_in_role() {
        // §7.5: all four rim walls join into the kept cup walls and every rim
        // vert collapses. The maps lose the rim verts and rim edges, the walls
        // and verticals are all gone, and the slot keeps every duplicate.
        let mut mesh = LoopMesh::new();
        let cup = open_box_cup(&mut mesh);
        let result = mesh.extrude_region_geom(&ExtrudeRegionParams {
            faces: &cup,
            use_keep_orig: true,
            use_dissolve_ortho_edges: true,
            ..Default::default()
        });
        mesh.validate_topology();
        assert_eq!(mesh.vertex_count(), 12);
        assert_eq!(mesh.face_count(), 10);

        assert_eq!(result.cap_faces.len(), 5);
        assert_eq!(
            (
                result.geom_out.verts.len(),
                result.geom_out.edges.len(),
                result.geom_out.faces.len()
            ),
            (8, 12, 5)
        );
        assert_eq!(result.vert_map.len(), 4, "the four rim verts are dropped");
        assert_eq!(result.edge_map.len(), 8, "the four rim edges are dropped");
        assert!(result.wall_faces.is_empty(), "every rim wall joined");
        assert!(result.side_edges.is_empty(), "every rim vertical collapsed");
        let caps = result.cap_faces.clone();
        assert_keys_live_in_role(&mesh, &result, &caps, &[], &[]);
    }

    #[test]
    fn extrude_region_geom_out_two_adjacent_cube_faces_has_fifteen_members() {
        // EXTRUDE.md §12: 6 duplicate verts, 7 duplicate edges (the seventh the
        // interior edge between the caps) and the 2 re-anchored caps.
        let mut mesh = LoopMesh::new();
        let top = cube_top_face(&mut mesh);
        let (neighbour, shared_edge) = mesh
            .face_edge_keys(top)
            .into_iter()
            .find_map(|e| {
                mesh.edge_face_keys(e)
                    .into_iter()
                    .find(|&f| f != top)
                    .map(|f| (f, e))
            })
            .expect("top face has a neighbour");
        let [shared_a, shared_b] = mesh.edge_vertices(shared_edge);

        let result = mesh.extrude_region(&[top, neighbour]);
        mesh.validate_topology();

        let slot = &result.geom_out;
        assert_eq!(
            (slot.verts.len(), slot.edges.len(), slot.faces.len()),
            (6, 7, 2)
        );
        let dup_of = |v: VertexKey| {
            result
                .vert_map
                .iter()
                .find(|&&(original, _)| original == v)
                .map(|&(_, duplicate)| duplicate)
                .expect("shared-edge endpoint is a boundary vert")
        };
        let interior_duplicate = mesh
            .query_edge_exists(dup_of(shared_a), dup_of(shared_b))
            .expect("the interior edge's duplicate joins the two caps");
        assert!(slot.edges.contains(&interior_duplicate));
        assert!(!result
            .edge_map
            .iter()
            .any(|&(original, _)| original == shared_edge));
        assert_keys_live_in_role(&mesh, &result, &[top, neighbour], &[], &[]);
    }

    #[test]
    fn extrude_region_geom_out_mixed_geom_holds_loose_duplicates() {
        // Face 0 of the strip with its closure, a disjoint wire edge and a loose
        // vert: 4 + 2 + 1 verts, 4 + 1 edges and face 0 re-anchored as the cap.
        let mut mesh = LoopMesh::new();
        let (f0, _, _, _) = two_quads_shared_edge(&mut mesh);
        let wire_a = mesh.create_vertex(Vec3::new(4.0, 0.0, 0.0));
        let wire_b = mesh.create_vertex(Vec3::new(5.0, 0.0, 0.0));
        let wire = mesh.create_edge([wire_a, wire_b], EdgeCreateFlags::NONE);
        let loose = mesh.create_vertex(Vec3::new(7.0, 7.0, 0.0));
        let mut edges = mesh.face_edge_keys(f0);
        edges.push(wire);
        let mut verts = mesh.face_vert_keys(f0);
        verts.extend([wire_a, wire_b, loose]);

        let result = mesh.extrude_region_geom(&ExtrudeRegionParams {
            faces: &[f0],
            edges: &edges,
            verts: &verts,
            ..Default::default()
        });
        mesh.validate_topology();

        let slot = &result.geom_out;
        assert_eq!(
            (slot.verts.len(), slot.edges.len(), slot.faces.len()),
            (7, 5, 1)
        );
        assert_eq!(result.wire_edges.len(), 1);
        assert_keys_live_in_role(&mesh, &result, &[f0], &[wire], &[loose]);
    }

    #[test]
    fn extrude_region_geom_out_cube_u_dissolve_keys_live_in_role() {
        // Top, +X and bottom of a cube with their closure. The caps' normals sum
        // to +X, so the walls on the ±Y sides are orthogonal and gated; each ±Y
        // face is the surround of three of them, so later joins into a grown
        // surround may be declined and the collapses may reap or weld. Whatever
        // the kernel decides, every listed key must be live and in its role.
        let mut mesh = LoopMesh::new();
        mesh_add_cube(&mut mesh);
        mesh.all_indices_ensure();
        mesh.calc_face_normals();
        let face_facing = |mesh: &LoopMesh, axis: Vec3| {
            mesh.face_keys()
                .into_iter()
                .find(|&f| mesh.face_normal(f).dot(axis) > 0.9)
                .expect("cube has a face on each axis")
        };
        let caps = [
            face_facing(&mesh, Vec3::Z),
            face_facing(&mesh, Vec3::X),
            face_facing(&mesh, -Vec3::Z),
        ];
        let mut edges: Vec<EdgeKey> = Vec::new();
        let mut verts: Vec<VertexKey> = Vec::new();
        for &cap in &caps {
            for e in mesh.face_edge_keys(cap) {
                if !edges.contains(&e) {
                    edges.push(e);
                }
            }
            for v in mesh.face_vert_keys(cap) {
                if !verts.contains(&v) {
                    verts.push(v);
                }
            }
        }

        let result = mesh.extrude_region_geom(&ExtrudeRegionParams {
            faces: &caps,
            edges: &edges,
            verts: &verts,
            use_dissolve_ortho_edges: true,
            ..Default::default()
        });
        mesh.validate_topology();

        assert_eq!(
            (
                result.geom_out.verts.len(),
                result.geom_out.edges.len(),
                result.geom_out.faces.len()
            ),
            (8, 10, 3)
        );
        assert_keys_live_in_role(&mesh, &result, &caps, &[], &[]);
    }

    // ---- parity#extrude-region-bmesh-order-alignment witnesses. Each names
    //      every input face's edges in `edges`, so the delete decision sees
    //      the same named set as the closure. ----

    // The vert a face's loop on `edge` starts at.
    fn face_loop_start_on(mesh: &LoopMesh, face: FaceKey, edge: EdgeKey) -> VertexKey {
        let l = mesh
            .face_edge_share_loop(face, edge)
            .expect("face uses the edge");
        mesh.loop_vertex(l)
    }

    fn duplicate_of_vert(result: &ExtrudeMixedResult, original: VertexKey) -> VertexKey {
        result
            .vert_map
            .iter()
            .find(|&&(o, _)| o == original)
            .map(|&(_, d)| d)
            .expect("vert is duplicated")
    }

    fn duplicate_of_edge(result: &ExtrudeMixedResult, original: EdgeKey) -> EdgeKey {
        result
            .edge_map
            .iter()
            .find(|&&(o, _)| o == original)
            .map(|&(_, d)| d)
            .expect("edge is duplicated")
    }

    // The wall face on `edge`: the face on it that is in `walls`.
    fn wall_on_edge(mesh: &LoopMesh, walls: &[FaceKey], edge: EdgeKey) -> FaceKey {
        mesh.edge_face_keys(edge)
            .into_iter()
            .find(|f| walls.contains(f))
            .expect("a wall sits on the edge")
    }

    // A unit cube whose +Z face `[4, 5, 6, 7]` is built after the four sides,
    // so on each of its edges the top's loop is the radial entry. Returns the
    // top face.
    fn cube_built_top_last(mesh: &mut LoopMesh) -> FaceKey {
        let positions = [
            Vec3::new(0.0, 0.0, 0.0),
            Vec3::new(1.0, 0.0, 0.0),
            Vec3::new(1.0, 1.0, 0.0),
            Vec3::new(0.0, 1.0, 0.0),
            Vec3::new(0.0, 0.0, 1.0),
            Vec3::new(1.0, 0.0, 1.0),
            Vec3::new(1.0, 1.0, 1.0),
            Vec3::new(0.0, 1.0, 1.0),
        ];
        let v: Vec<VertexKey> = positions.iter().map(|&p| mesh.create_vertex(p)).collect();
        for ring in [
            [0, 3, 2, 1],
            [0, 1, 5, 4],
            [1, 2, 6, 5],
            [2, 3, 7, 6],
            [3, 0, 4, 7],
        ] {
            mesh.face_create_verts(&ring.map(|i| v[i]), FaceCreateFlags::NONE);
        }
        mesh.face_create_verts(&[v[4], v[5], v[6], v[7]], FaceCreateFlags::NONE)
    }

    // A quad, a disjoint wire edge {4,5} and a loose vert 6: the compat
    // `face_with_loose_edge_and_vert` shape. Returns (face, wire, loose).
    fn face_with_loose_edge_and_vert(mesh: &mut LoopMesh) -> (FaceKey, EdgeKey, VertexKey) {
        let face = unit_quad(mesh);
        let wire_a = mesh.create_vertex(Vec3::new(3.0, 0.0, 0.0));
        let wire_b = mesh.create_vertex(Vec3::new(4.0, 0.0, 0.0));
        let wire = mesh.create_edge([wire_a, wire_b], EdgeCreateFlags::NONE);
        let loose = mesh.create_vertex(Vec3::new(6.0, 6.0, 0.0));
        (face, wire, loose)
    }

    // Per-corner UVs of the EXTRUDE.md §4.3 worked check: face 0 carries
    // (0,0),(1,0),(1,1),(0,1) at v0..v3, face 1 carries `face1_uv_at_v1` and
    // `face1_uv_at_v2` on the shared edge and (2,0),(2,1) at v4, v5.
    fn paint_two_quads_uv(
        mesh: &mut LoopMesh,
        face0: FaceKey,
        face1: FaceKey,
        face1_uv_at_v1: [f32; 2],
        face1_uv_at_v2: [f32; 2],
    ) -> ElementAttributeKey {
        let uv = mesh
            .register_loop_attribute(ElementAttributeDesc::numeric(
                AttributeKey::custom("uv"),
                AttrType::Vec2,
            ))
            .unwrap();
        let face0_uvs = [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]];
        let face1_uvs = [face1_uv_at_v1, [2.0, 0.0], [2.0, 1.0], face1_uv_at_v2];
        for (face, uvs) in [(face0, face0_uvs), (face1, face1_uvs)] {
            let loops: Vec<LoopKey> = mesh.iter_face_loops(face).collect();
            for (l, value) in loops.into_iter().zip(uvs) {
                mesh.loop_attribs_mut().set_vec2(uv, l.as_usize(), value);
            }
        }
        uv
    }

    // Each corner of `wall`, as (the original vert of its column, its UV).
    fn wall_corner_uvs(
        mesh: &LoopMesh,
        result: &ExtrudeMixedResult,
        wall: FaceKey,
        uv: ElementAttributeKey,
    ) -> Vec<(VertexKey, [f32; 2])> {
        mesh.iter_face_loops(wall)
            .map(|l| {
                let corner = mesh.loop_vertex(l);
                let column = result
                    .vert_map
                    .iter()
                    .find(|&&(_, d)| d == corner)
                    .map_or(corner, |&(o, _)| o);
                let value = mesh.loop_attribs().get_vec2(uv, l.as_usize()).unwrap();
                (column, value)
            })
            .collect()
    }

    #[test]
    fn extrude_region_adjacent_cue_reads_kept_unflipped_top_entry() {
        // EXTRUDE.md §5.2: the top is built last, so it is the entry on its four
        // edges. Kept and unflipped, its loops run the same way as the cap's,
        // so the adjacent cue reverses all four walls: each wall's loop on the
        // duplicate edge runs the same way as the cap's loop there, and its
        // loop on the original edge runs opposite the kept top's.
        let run = |use_normal_from_adjacent: bool| {
            let mut mesh = LoopMesh::new();
            let top = cube_built_top_last(&mut mesh);
            let edges = mesh.face_edge_keys(top);
            let verts = mesh.face_vert_keys(top);
            let result = mesh.extrude_region_geom(&ExtrudeRegionParams {
                faces: &[top],
                edges: &edges,
                verts: &verts,
                use_keep_orig: true,
                use_normal_from_adjacent,
                skip_input_flip: true,
                ..Default::default()
            });
            mesh.validate_topology();
            assert_eq!(result.wall_faces.len(), 4);
            assert_eq!(result.cap_faces.len(), 1);
            let cap = result.cap_faces[0];
            edges
                .iter()
                .map(|&e_old| {
                    let e_dup = duplicate_of_edge(&result, e_old);
                    let wall = wall_on_edge(&mesh, &result.wall_faces, e_old);
                    let wall_with_cap = face_loop_start_on(&mesh, wall, e_dup)
                        == face_loop_start_on(&mesh, cap, e_dup);
                    let wall_with_top = face_loop_start_on(&mesh, wall, e_old)
                        == face_loop_start_on(&mesh, top, e_old);
                    (wall_with_cap, wall_with_top)
                })
                .collect::<Vec<_>>()
        };
        assert_eq!(
            run(false),
            vec![(false, true); 4],
            "the default cue winds every wall against the cap"
        );
        assert_eq!(
            run(true),
            vec![(true, false); 4],
            "the adjacent cue reads the unflipped top and reverses every wall"
        );
    }

    #[test]
    fn extrude_region_named_wire_default_cue_not_reversed() {
        // EXTRUDE.md §8.3: a named wire edge has no loop on either edge, so with
        // `use_normal_from_adjacent` clear `reverse_wall` is false and the wall
        // is `[e_old.v1, e_old.v2, e_dup.v2, e_dup.v1]`; with it set, reversed.
        let run = |use_normal_from_adjacent: bool| {
            let mut mesh = LoopMesh::new();
            let (face, wire, loose) = face_with_loose_edge_and_vert(&mut mesh);
            let mut edges = mesh.face_edge_keys(face);
            edges.push(wire);
            let mut verts = mesh.face_vert_keys(face);
            verts.extend(mesh.edge_vertices(wire));
            verts.push(loose);
            let result = mesh.extrude_region_geom(&ExtrudeRegionParams {
                faces: &[face],
                edges: &edges,
                verts: &verts,
                use_normal_from_adjacent,
                ..Default::default()
            });
            mesh.validate_topology();
            let [wire_v1, wire_v2] = mesh.edge_vertices(wire);
            let wall = wall_on_edge(&mesh, &result.wall_faces, wire);
            let cycle = mesh.face_vert_keys(wall);
            let expected = [
                wire_v1,
                wire_v2,
                duplicate_of_vert(&result, wire_v2),
                duplicate_of_vert(&result, wire_v1),
            ];
            let reversed: Vec<VertexKey> = expected.iter().rev().copied().collect();
            if is_rotation_of(&cycle, &expected) {
                Some(false)
            } else if is_rotation_of(&cycle, &reversed) {
                Some(true)
            } else {
                None
            }
        };
        assert_eq!(
            run(false),
            Some(false),
            "flag clear: the wire wall is not reversed"
        );
        assert_eq!(run(true), Some(true), "flag set: the wire wall is reversed");
    }

    #[test]
    fn extrude_region_mesh_boundary_wall_loop_uv_default_with_originals_deleted() {
        // EXTRUDE.md §4.3 worked check, face 0 with its edges in `geom`: the
        // shared edge sends face 1 into the delete pass's `any_external`, so
        // face 0 is gone before the walls. Each mesh-boundary wall is alone on
        // its original edge and keeps default (zero) UVs at every corner; the
        // shared-edge wall sources face 1.
        let mut mesh = LoopMesh::new();
        let (face0, face1, v1, v2) = two_quads_shared_edge(&mut mesh);
        let uv = paint_two_quads_uv(&mut mesh, face0, face1, [1.0, 0.0], [1.0, 1.0]);
        let edges = mesh.face_edge_keys(face0);
        let verts = mesh.face_vert_keys(face0);
        let shared = mesh.query_edge_exists(v1, v2).unwrap();

        let result = mesh.extrude_region_geom(&ExtrudeRegionParams {
            faces: &[face0],
            edges: &edges,
            verts: &verts,
            ..Default::default()
        });
        mesh.validate_topology();
        assert!(result.cap_faces.is_empty(), "the delete pass ran");
        assert_eq!(result.wall_faces.len(), 4);

        for &e_old in &edges {
            let wall = wall_on_edge(&mesh, &result.wall_faces, e_old);
            for (column, value) in wall_corner_uvs(&mesh, &result, wall, uv) {
                let expected = if e_old != shared {
                    [0.0, 0.0]
                } else if column == v1 {
                    [1.0, 0.0]
                } else {
                    assert_eq!(column, v2);
                    [1.0, 1.0]
                };
                assert_eq!(value, expected, "wall on {e_old}, corner over {column}");
            }
        }
    }

    #[test]
    fn extrude_region_excluded_wire_kills_original_keeps_duplicate() {
        // EXTRUDE.md §4.6 / §8.3: an excluded wire has no face at wall time, so
        // its original is killed along with both endpoints, which are left with
        // no edge. The duplicate edge and its two verts stay, in `geom_out`; the
        // maps drop the killed originals' pairs.
        let mut mesh = LoopMesh::new();
        let (face, wire, loose) = face_with_loose_edge_and_vert(&mut mesh);
        let [wire_a, wire_b] = mesh.edge_vertices(wire);
        let mut edges = mesh.face_edge_keys(face);
        edges.push(wire);
        let mut verts = mesh.face_vert_keys(face);
        verts.extend([wire_a, wire_b, loose]);
        let vert_count = mesh.vertex_count();

        let result = mesh.extrude_region_geom(&ExtrudeRegionParams {
            faces: &[face],
            edges: &edges,
            verts: &verts,
            edges_exclude: &[wire],
            ..Default::default()
        });
        mesh.validate_topology();

        // Freed keys are reissued, so the original is told from the duplicate
        // by role: exactly one edge is left over the wire's span, and it is the
        // `geom_out` duplicate.
        let over_wire_span: Vec<EdgeKey> = mesh
            .edge_keys()
            .into_iter()
            .filter(|&e| {
                let xs = mesh.edge_vertices(e).map(|v| mesh.vertex_position(v).x);
                xs.contains(&3.0) && xs.contains(&4.0)
            })
            .collect();
        assert_eq!(over_wire_span.len(), 1, "one of the wire pair is killed");
        let survivor = over_wire_span[0];
        assert!(
            result.geom_out.edges.contains(&survivor),
            "the survivor is the duplicate"
        );
        for v in mesh.edge_vertices(survivor) {
            assert!(result.geom_out.verts.contains(&v));
        }
        assert!(mesh.edge_face_keys(survivor).is_empty());
        assert!(!result.edge_map.iter().any(|&(_, d)| d == survivor));
        assert!(!result
            .vert_map
            .iter()
            .any(|&(_, d)| mesh.edge_vertices(survivor).contains(&d)));
        assert_eq!(result.geom_out.edges.len(), 5);
        assert_eq!(result.geom_out.verts.len(), 7);
        // 4 quad + 1 loose originals, 7 duplicates.
        assert_eq!(mesh.vertex_count(), vert_count - 2 + 7);
        assert_eq!(result.wall_faces.len(), 4, "no wall on the wire");
    }

    #[test]
    fn extrude_region_excluded_mesh_boundary_edge_removed_with_originals_deleted() {
        // EXTRUDE.md §4.6: face 0 with its edges, `{0,1}` excluded. The delete
        // pass kills face 0 first, so `{0,1}` has no face at wall time and its
        // original is killed. v0 and v1 keep other edges and survive; the
        // duplicate of `{0,1}` stays on the cap.
        let mut mesh = LoopMesh::new();
        let (face0, _face1, v1, _v2) = two_quads_shared_edge(&mut mesh);
        let edges = mesh.face_edge_keys(face0);
        let verts = mesh.face_vert_keys(face0);
        let v0 = verts[0];
        let e01 = mesh.query_edge_exists(v0, v1).unwrap();

        let result = mesh.extrude_region_geom(&ExtrudeRegionParams {
            faces: &[face0],
            edges: &edges,
            verts: &verts,
            edges_exclude: &[e01],
            ..Default::default()
        });
        mesh.validate_topology();

        let dup = mesh
            .query_edge_exists(
                duplicate_of_vert(&result, v0),
                duplicate_of_vert(&result, v1),
            )
            .expect("the duplicate edge stays");
        assert!(
            mesh.query_edge_exists(v0, v1).is_none(),
            "the original is killed"
        );
        assert!(mesh.vertices.try_get(v0).is_some());
        assert!(mesh.vertices.try_get(v1).is_some());
        assert!(!result.edge_map.iter().any(|&(_, d)| d == dup));
        assert!(result.geom_out.edges.contains(&dup));
        assert_eq!(mesh.edge_face_keys(dup), vec![face0], "on the cap only");
        assert_eq!(result.wall_faces.len(), 3);
        assert_eq!(result.geom_out.edges.len(), 4);
    }

    #[test]
    fn extrude_region_keep_orig_shared_edge_wall_sources_kept_face() {
        // RADIAL_EDGE_STRUCTURE.md §8.6 trace: face 1 is the entry on `{1,2}`
        // and the flip of kept face 0 swaps face 0's loop in place, so face 1
        // stays the entry. The wall splices in after it, and its radial
        // successor, the source, is face 0. A seam on `{1,2}` separates the two
        // faces' values there.
        let mut mesh = LoopMesh::new();
        let (face0, face1, v1, v2) = two_quads_shared_edge(&mut mesh);
        let uv = paint_two_quads_uv(&mut mesh, face0, face1, [5.0, 0.0], [5.0, 1.0]);
        let edges = mesh.face_edge_keys(face0);
        let verts = mesh.face_vert_keys(face0);
        let shared = mesh.query_edge_exists(v1, v2).unwrap();

        let result = mesh.extrude_region_geom(&ExtrudeRegionParams {
            faces: &[face0],
            edges: &edges,
            verts: &verts,
            use_keep_orig: true,
            ..Default::default()
        });
        mesh.validate_topology();
        assert_eq!(result.cap_faces.len(), 1);

        let wall = wall_on_edge(&mesh, &result.wall_faces, shared);
        for (column, value) in wall_corner_uvs(&mesh, &result, wall, uv) {
            let expected = if column == v1 { [1.0, 0.0] } else { [1.0, 1.0] };
            assert_eq!(value, expected, "corner over {column} carries face 0's UV");
        }
    }

    #[test]
    fn extrude_region_corner_killed_by_excluded_wire_leaves_vert_map() {
        // Face 0 with its edges, plus a wire {v0, w}; `{0,1}`, `{3,0}` and the
        // wire are excluded. The delete pass leaves both region edges at v0
        // with no face, so the region pass kills them (§4.6) and v0 survives on
        // the wire. The routed pass then kills the wire and v0 with it, so v0
        // must leave the merged `vert_map` while its duplicate stays in
        // `geom_out`.
        let mut mesh = LoopMesh::new();
        let (face0, _face1, v1, _v2) = two_quads_shared_edge(&mut mesh);
        let verts = mesh.face_vert_keys(face0);
        let (v0, v3) = (verts[0], verts[3]);
        let e01 = mesh.query_edge_exists(v0, v1).unwrap();
        let e30 = mesh.query_edge_exists(v3, v0).unwrap();
        let w = mesh.create_vertex(Vec3::new(-1.0, 0.0, 0.0));
        let wire = mesh.create_edge([v0, w], EdgeCreateFlags::NONE);
        let mut edges = mesh.face_edge_keys(face0);
        edges.push(wire);
        let mut named_verts = verts.clone();
        named_verts.push(w);

        let result = mesh.extrude_region_geom(&ExtrudeRegionParams {
            faces: &[face0],
            edges: &edges,
            verts: &named_verts,
            edges_exclude: &[e01, e30, wire],
            ..Default::default()
        });
        mesh.validate_topology();

        for &(original, duplicate) in &result.vert_map {
            assert!(
                mesh.vertices.try_get(original).is_some(),
                "vert_map original {original} is dead"
            );
            assert!(mesh.vertices.try_get(duplicate).is_some());
        }
        assert!(!result.vert_map.iter().any(|&(o, _)| o == v0 || o == w));
        assert_eq!(result.vert_map.len(), 3, "v1, v2 and v3 survive");
        assert_eq!(result.geom_out.verts.len(), 5, "4 face duplicates + w's");
        assert_eq!(result.wall_faces.len(), 2);
    }

    // ---- parity#extrude-region-faces-only-geom witnesses: only the edges named
    //      in `geom` enter the delete decision (EXTRUDE.md §3.1, §3.2). ----

    // The cube's top and the side face sharing its first edge, with that edge.
    fn cube_top_and_front(mesh: &mut LoopMesh) -> (FaceKey, FaceKey, EdgeKey) {
        let top = cube_top_face(mesh);
        let shared = mesh.face_edge_keys(top)[0];
        let front = mesh
            .edge_face_keys(shared)
            .into_iter()
            .find(|&f| f != top)
            .expect("the top's edge has a side face");
        (top, front, shared)
    }

    #[test]
    fn extrude_region_geom_faces_only_cube_top_keeps_and_flips_original() {
        // §3.1: no edge is named, so none is tested and `any_external` stays
        // false: the top is kept and flipped beside its cap (§3.2.1, §6.1).
        let mut mesh = LoopMesh::new();
        let top = cube_top_face(&mut mesh);
        let input_cycle = mesh.face_vert_keys(top);
        let result = mesh.extrude_region_geom(&ExtrudeRegionParams {
            faces: &[top],
            ..Default::default()
        });
        mesh.validate_topology();

        // 6 cube faces (top kept) + 4 walls + 1 cap.
        assert_eq!(
            (mesh.vertex_count(), mesh.edge_count(), mesh.face_count()),
            (12, 20, 11)
        );
        assert_eq!(result.cap_faces.len(), 1);
        assert_eq!(result.wall_faces.len(), 4);
        assert_eq!(result.geom_out.faces, result.cap_faces);
        let (cycle, normal) = kept_face_orientation(&mesh, top, &input_cycle);
        assert_eq!(cycle, Some(false), "the kept top is reversed");
        assert!(normal.z < -0.9, "flipped top faces -Z: {normal:?}");
    }

    #[test]
    fn extrude_region_geom_faces_only_cube_top_skip_input_flip_keeps_winding() {
        let mut mesh = LoopMesh::new();
        let top = cube_top_face(&mut mesh);
        let input_cycle = mesh.face_vert_keys(top);
        let result = mesh.extrude_region_geom(&ExtrudeRegionParams {
            faces: &[top],
            skip_input_flip: true,
            ..Default::default()
        });
        mesh.validate_topology();

        assert_eq!(
            (mesh.vertex_count(), mesh.edge_count(), mesh.face_count()),
            (12, 20, 11)
        );
        assert_eq!(result.cap_faces.len(), 1);
        let (cycle, normal) = kept_face_orientation(&mesh, top, &input_cycle);
        assert_eq!(cycle, Some(true), "the kept top keeps its cycle");
        assert!(normal.z > 0.9, "kept top still faces +Z: {normal:?}");
    }

    #[test]
    fn extrude_region_geom_partially_named_interior_edge_survives_as_wire() {
        // Top and front with their six perimeter edges named. Each has a side
        // face, so the delete pass runs; the unnamed shared edge is never
        // tested, so it outlives both faces as a wire edge with its verts (§6).
        let run = |name_shared: bool| {
            let mut mesh = LoopMesh::new();
            let (top, front, shared) = cube_top_and_front(&mut mesh);
            let mut edges: Vec<EdgeKey> = Vec::new();
            for face in [top, front] {
                for e in mesh.face_edge_keys(face) {
                    if (e != shared || name_shared) && !edges.contains(&e) {
                        edges.push(e);
                    }
                }
            }
            assert_eq!(edges.len(), 6 + usize::from(name_shared));
            let shared_verts = mesh.edge_vertices(shared);
            let result = mesh.extrude_region_geom(&ExtrudeRegionParams {
                faces: &[top, front],
                edges: &edges,
                ..Default::default()
            });
            mesh.validate_topology();

            assert!(result.cap_faces.is_empty(), "both originals are deleted");
            assert_eq!(result.wall_faces.len(), 6);
            // A killed edge's key may be reissued to a vertical, so look the
            // shared edge up by its endpoints, which survive either way.
            for v in shared_verts {
                assert!(mesh.vertices.try_get(v).is_some());
            }
            let [shared_a, shared_b] = shared_verts;
            let shared_live = mesh.query_edge_exists(shared_a, shared_b) == Some(shared);
            if shared_live {
                assert!(mesh.edge_face_keys(shared).is_empty(), "left as a wire");
            }
            (
                (mesh.vertex_count(), mesh.edge_count(), mesh.face_count()),
                shared_live,
            )
        };

        assert_eq!(run(false), ((14, 25, 12), true));
        assert_eq!(run(true), ((14, 24, 12), false));
    }

    // Two quads sharing nothing: face 0 on x in [0, 1], face 1 on x in [2, 3].
    fn two_disjoint_quads(mesh: &mut LoopMesh) -> (FaceKey, FaceKey) {
        let face0 = unit_quad(mesh);
        let face1 = create_face_from_verts(
            mesh,
            &[
                Vec3::new(2.0, 0.0, 0.0),
                Vec3::new(3.0, 0.0, 0.0),
                Vec3::new(3.0, 1.0, 0.0),
                Vec3::new(2.0, 1.0, 0.0),
            ],
        );
        (face0, face1)
    }

    #[test]
    fn extrude_region_geom_named_edge_off_input_sets_any_external() {
        // §3.2: a named edge on no input face that has a face sees a face
        // outside the input, so the delete pass runs and face 0 goes, though
        // its own closure is surround-free. Without it face 0 is kept.
        let run = |name_extra: bool| {
            let mut mesh = LoopMesh::new();
            let (face0, face1) = two_disjoint_quads(&mut mesh);
            let mut edges = mesh.face_edge_keys(face0);
            if name_extra {
                edges.push(mesh.face_edge_keys(face1)[0]);
            }
            let result = mesh.extrude_region_geom(&ExtrudeRegionParams {
                faces: &[face0],
                edges: &edges,
                ..Default::default()
            });
            mesh.validate_topology();
            (
                (mesh.vertex_count(), mesh.face_count()),
                result.cap_faces.len(),
                result.wall_faces.len(),
            )
        };

        // Face 0 re-anchored as the cap, face 1, 4 region walls, 1 edge wall.
        assert_eq!(run(true), ((14, 7), 0, 5));
        // Kept face 0, face 1, the cap and 4 walls.
        assert_eq!(run(false), ((12, 7), 1, 4));
    }

    // A 4x4 quad grid on the unit lattice. Returns the vert grid, row-major,
    // and the centre 2x2 patch's faces.
    fn grid_with_centre_patch(mesh: &mut LoopMesh) -> (Vec<VertexKey>, Vec<FaceKey>) {
        let mut verts: Vec<VertexKey> = Vec::new();
        for row in 0..5 {
            for col in 0..5 {
                verts.push(mesh.create_vertex(Vec3::new(col as f32, row as f32, 0.0)));
            }
        }
        let mut patch: Vec<FaceKey> = Vec::new();
        for row in 0..4 {
            for col in 0..4 {
                let corner = row * 5 + col;
                let face = mesh.face_create_verts(
                    &[
                        verts[corner],
                        verts[corner + 1],
                        verts[corner + 6],
                        verts[corner + 5],
                    ],
                    FaceCreateFlags::NONE,
                );
                if (1..3).contains(&row) && (1..3).contains(&col) {
                    patch.push(face);
                }
            }
        }
        (verts, patch)
    }

    #[test]
    fn extrude_region_geom_unnamed_spoke_keeps_centre_vert() {
        // The centre 2x2 patch with every edge named but one spoke at the
        // centre. The perimeter's surround runs the delete pass; the three
        // named spokes go, the unnamed one stays as a wire, and the centre
        // vert survives on it (§3.2 vert test, §6).
        let run = |name_every_spoke: bool| {
            let mut mesh = LoopMesh::new();
            let (verts, patch) = grid_with_centre_patch(&mut mesh);
            let centre = verts[12];
            let kept_spoke = mesh
                .query_edge_exists(centre, verts[13])
                .expect("centre spoke");
            let mut edges: Vec<EdgeKey> = Vec::new();
            for &face in &patch {
                for e in mesh.face_edge_keys(face) {
                    if (e != kept_spoke || name_every_spoke) && !edges.contains(&e) {
                        edges.push(e);
                    }
                }
            }
            assert_eq!(edges.len(), 11 + usize::from(name_every_spoke));
            let result = mesh.extrude_region_geom(&ExtrudeRegionParams {
                faces: &patch,
                edges: &edges,
                ..Default::default()
            });
            mesh.validate_topology();

            assert!(result.cap_faces.is_empty(), "the patch is deleted");
            assert_eq!(result.wall_faces.len(), 8);
            let centre_live = mesh.vertices.try_get(centre).is_some()
                && mesh.query_edge_exists(centre, verts[13]) == Some(kept_spoke);
            if centre_live {
                assert_eq!(mesh.vert_edge_keys(centre), vec![kept_spoke]);
                assert!(mesh.edge_face_keys(kept_spoke).is_empty(), "left as a wire");
                assert!(result.vert_map.iter().any(|&(o, _)| o == centre));
            } else {
                assert!(!result.vert_map.iter().any(|&(o, _)| o == centre));
            }
            (
                (mesh.vertex_count(), mesh.edge_count(), mesh.face_count()),
                centre_live,
            )
        };

        assert_eq!(run(false), ((34, 57, 24), true));
        assert_eq!(run(true), ((33, 56, 24), false));
    }

    #[test]
    fn extrude_region_geom_faces_only_lfold_dissolve_ortho_is_noop() {
        // §7.5 on the faces-only entry: no edge is tested, so the cap is kept
        // and flipped. Its surround edges still carry it, and its
        // mesh-boundary edges carry only the cap, parallel to the lift, so no
        // wall passes the gate and the flag changes nothing.
        let run = |use_dissolve_ortho_edges: bool| {
            let mut mesh = LoopMesh::new();
            let cap = corner_of_two_ortho_walls(&mut mesh);
            mesh.calc_face_normals();
            let result = mesh.extrude_region_geom(&ExtrudeRegionParams {
                faces: &[cap],
                use_dissolve_ortho_edges,
                ..Default::default()
            });
            mesh.validate_topology();
            assert_eq!(result.cap_faces.len(), 1, "the cap is kept");
            assert_eq!(result.wall_faces.len(), 4);
            assert_eq!(result.side_edges.len(), 4);
            assert_eq!(
                (mesh.vertex_count(), mesh.edge_count(), mesh.face_count()),
                (11, 17, 8)
            );
            mesh_snapshot(&mesh)
        };

        assert_eq!(run(true), run(false));
    }

    #[test]
    fn extrude_region_wall_face_block_from_radial_successor() {
        // §4.3, §4.7: face 0 with its closure deletes face 0 before the walls.
        // The shared edge's wall copies face 1's whole face block, stored
        // normal included; the three mesh-boundary walls have no source and
        // keep the default colour and a zero normal.
        let mut mesh = LoopMesh::new();
        let (face0, face1, v1, v2) = two_quads_shared_edge(&mut mesh);
        let colour = mesh
            .register_face_attribute(ElementAttributeDesc::numeric(
                AttributeKey::custom("face_colour"),
                AttrType::Vec3,
            ))
            .unwrap();
        let colour0 = [0.9_f32, 0.1, 0.1];
        let colour1 = [0.1_f32, 0.2, 0.9];
        mesh.face_attribs_mut()
            .set_vec3(colour, face0.as_usize(), colour0);
        mesh.face_attribs_mut()
            .set_vec3(colour, face1.as_usize(), colour1);
        mesh.calc_face_normals();
        let normal1 = mesh.face_normal(face1);
        assert!(normal1.z > 0.9);

        let edges = mesh.face_edge_keys(face0);
        // The copied normal is a body-level value (`BMESH.md` §11.3): read it
        // from inside an outer operator, then check the refresh on return.
        mesh.run_operator_refreshing_normals(|mesh| {
            let result = mesh.extrude_region_geom(&ExtrudeRegionParams {
                faces: &[face0],
                edges: &edges,
                ..Default::default()
            });
            mesh.validate_topology();
            assert!(result.cap_faces.is_empty(), "face 0 is deleted");
            assert_eq!(result.wall_faces.len(), 4);

            let shared_wall = find_wall_on(&mesh, &result.wall_faces, v1, v2);
            for &wall in &result.wall_faces {
                let got_colour = mesh
                    .face_attribs()
                    .get_vec3(colour, wall.as_usize())
                    .unwrap();
                let got_normal = mesh.face_normal(wall);
                if wall == shared_wall {
                    assert_eq!(got_colour, colour1, "shared wall takes face 1's colour");
                    assert_eq!(got_normal, normal1, "shared wall takes face 1's normal");
                } else {
                    assert_eq!(got_colour, [0.0; 3], "boundary wall {wall:?} keeps default");
                    assert_eq!(got_normal, Vec3::ZERO, "boundary wall {wall:?} normal");
                }
            }
        });
        crate::loopmesh::test_support::assert_face_normals_refreshed(&mesh);
    }

    #[test]
    fn extrude_region_keep_orig_wall_normal_follows_kept_quad_flip() {
        // §4.7, §6.1 on an isolated quad: every wall's source is the kept quad
        // (§4.3 table). The flip negates its stored normal before the walls
        // copy it, so each wall carries -n; with `skip_input_flip` the quad
        // and its walls keep n. The cap carries n either way.
        let run = |skip_input_flip: bool| {
            let mut mesh = LoopMesh::new();
            let top = unit_quad(&mut mesh);
            mesh.calc_face_normals();
            let normal = mesh.face_normal(top);
            assert!(normal.z > 0.9);
            let edges = mesh.face_edge_keys(top);
            // The copied normals are body-level values (`BMESH.md` §11.3): read
            // them from inside an outer operator, then check the refresh.
            let kept = mesh.run_operator_refreshing_normals(|mesh| {
                let result = mesh.extrude_region_geom(&ExtrudeRegionParams {
                    faces: &[top],
                    edges: &edges,
                    use_keep_orig: true,
                    skip_input_flip,
                    ..Default::default()
                });
                mesh.validate_topology();
                assert_eq!(result.cap_faces.len(), 1);
                assert_eq!(mesh.face_normal(result.cap_faces[0]), normal);
                assert_eq!(result.wall_faces.len(), 4);
                let kept = mesh.face_normal(top);
                for &wall in &result.wall_faces {
                    assert_eq!(mesh.face_normal(wall), kept, "wall copies the kept quad");
                }
                kept
            });
            crate::loopmesh::test_support::assert_face_normals_refreshed(&mesh);
            (normal, kept)
        };

        let (normal, kept) = run(false);
        assert_eq!(kept, -normal, "the flip negates the stored normal");
        let (normal, kept) = run(true);
        assert_eq!(kept, normal);
    }

    fn vertical_at(mesh: &LoopMesh, side_edges: &[EdgeKey], v_old: VertexKey) -> EdgeKey {
        side_edges
            .iter()
            .copied()
            .find(|&e| mesh.edge_vertices(e).contains(&v_old))
            .expect("a vertical edge at the original vert")
    }

    #[test]
    fn extrude_region_vertical_marks_register_no_layer() {
        // §4.4: inference only ever writes a true mark, so a mesh with no seam
        // or sharp layer gains none.
        use super::super::join_triangles::{SEAM_ATTRIBUTE, SHARP_ATTRIBUTE};
        let mut mesh = LoopMesh::new();
        let (face0, face1, _, _) = two_quads_shared_edge(&mut mesh);
        let result = mesh.extrude_region(&[face0, face1]);
        mesh.validate_topology();
        assert_eq!(result.side_edges.len(), 6);
        let attribs = mesh.edge_attribs();
        assert!(attribs
            .find(&AttributeKey::custom(SEAM_ATTRIBUTE))
            .is_none());
        assert!(attribs
            .find(&AttributeKey::custom(SHARP_ATTRIBUTE))
            .is_none());
    }

    #[test]
    fn extrude_region_vertical_marks_from_multi_face_duplicates() {
        // §4.4 worked case: a seam + sharp shared edge marks the verticals at
        // its ends only when both faces are extruded (its duplicate then
        // carries two faces). Extruding face 0 alone marks nothing.
        for both in [true, false] {
            let mut mesh = LoopMesh::new();
            let (face0, face1, v1, v2) = two_quads_shared_edge(&mut mesh);
            let shared = mesh.query_edge_exists(v1, v2).unwrap();
            mesh.set_edge_seam(shared, true);
            mesh.set_edge_sharp(shared, true);
            let faces: &[FaceKey] = if both { &[face0, face1] } else { &[face0] };
            let result = mesh.extrude_region(faces);
            mesh.validate_topology();
            assert_eq!(result.side_edges.len(), if both { 6 } else { 4 });
            for &vertical in &result.side_edges {
                let at_shared = mesh
                    .edge_vertices(vertical)
                    .iter()
                    .any(|&v| v == v1 || v == v2);
                let expect = both && at_shared;
                assert_eq!(mesh.edge_seam(vertical), expect, "seam, both = {both}");
                assert_eq!(mesh.edge_sharp(vertical), expect, "sharp, both = {both}");
                assert!(!mesh.is_edge_hidden(vertical));
            }
        }
    }

    #[test]
    fn extrude_region_routed_wire_vertical_infers_marks() {
        // §4.4 through the mixed routing: the centre vert of a 2x2 patch is
        // interior, so its vertical is built by the edge-only pass for the
        // named wire on it. That vertical still reads the patch's duplicate
        // spokes (seam on 7-12); the wire's far end has none.
        let mut mesh = LoopMesh::new();
        let (verts, patch) = grid_with_centre_patch(&mut mesh);
        let (spoke_end, centre, opposite, beside) = (verts[7], verts[12], verts[17], verts[11]);
        let tip = mesh.create_vertex(Vec3::new(2.0, 2.0, 1.0));
        let wire = mesh.create_edge([centre, tip], EdgeCreateFlags::NONE);
        let spoke = mesh.query_edge_exists(spoke_end, centre).unwrap();
        mesh.set_edge_seam(spoke, true);
        let mut edges: Vec<EdgeKey> = Vec::new();
        for &face in &patch {
            for edge in mesh.face_edge_keys(face) {
                if !edges.contains(&edge) {
                    edges.push(edge);
                }
            }
        }
        edges.push(wire);
        let result = mesh.extrude_region_geom(&ExtrudeRegionParams {
            faces: &patch,
            edges: &edges,
            ..Default::default()
        });
        mesh.validate_topology();
        assert_eq!(result.side_edges.len(), 10);
        let marked = |v: VertexKey| mesh.edge_seam(vertical_at(&mesh, &result.side_edges, v));
        assert!(marked(centre), "routed vertical at the patch centre");
        assert!(marked(spoke_end), "region vertical at the seam spoke's end");
        assert!(!marked(tip));
        assert!(!marked(opposite));
        assert!(!marked(beside));
        for &vertical in &result.side_edges {
            assert!(!mesh.edge_sharp(vertical));
        }
        use super::super::join_triangles::SHARP_ATTRIBUTE;
        assert!(mesh
            .edge_attribs()
            .find(&AttributeKey::custom(SHARP_ATTRIBUTE))
            .is_none());
    }

    #[test]
    fn extrude_region_delete_path_header_flags() {
        // §3.4, §4.3 with the originals deleted: the shared-edge wall sources
        // the smooth surround, the mesh-boundary walls have no source and stay
        // flat; the re-anchored cap comes out unselected; a hidden boundary
        // vert and edge duplicate as hidden.
        let mut mesh = LoopMesh::new();
        let (face0, face1, v1, v2) = two_quads_shared_edge(&mut mesh);
        mesh.set_face_smooth(face1, true);
        mesh.faces
            .get_mut(face0)
            .eflags
            .insert(ElementFlags::SELECTED);
        let v0 = mesh.face_vert_keys(face0)[0];
        let e01 = mesh.query_edge_exists(v0, v1).unwrap();
        mesh.set_vert_hidden(v0, true);
        mesh.set_edge_hidden(e01, true);

        let result = mesh.extrude_region(&[face0]);
        mesh.validate_topology();
        assert!(result.cap_faces.is_empty());
        assert!(!mesh.face_flags(face0).contains(ElementFlags::SELECTED));
        assert!(!mesh.is_face_smooth(face0));
        let shared_wall = find_wall_on(&mesh, &result.wall_faces, v1, v2);
        for &wall in &result.wall_faces {
            assert_eq!(mesh.is_face_smooth(wall), wall == shared_wall);
            assert!(!mesh.is_face_hidden(wall));
        }
        let dup_v0 = result.vert_map.iter().find(|p| p.0 == v0).unwrap().1;
        let dup_e01 = result.edge_map.iter().find(|p| p.0 == e01).unwrap().1;
        assert!(mesh.is_vert_hidden(dup_v0));
        assert!(mesh.is_edge_hidden(dup_e01));
        for &(original, duplicate) in &result.vert_map {
            assert_eq!(mesh.is_vert_hidden(duplicate), original == v0);
        }
        for &vertical in &result.side_edges {
            assert!(!mesh.is_edge_hidden(vertical));
        }
    }

    #[test]
    fn extrude_region_keep_orig_header_flags() {
        // §3.4, §4.3 with the originals kept: the cap copies the smooth, hidden,
        // selected input's smooth and hidden but not its selection; every wall
        // sources the kept face (the shared edge's entry is face 1, built last)
        // so it is smooth but visible.
        let mut mesh = LoopMesh::new();
        let (face0, _face1, _, _) = two_quads_shared_edge(&mut mesh);
        mesh.set_face_smooth(face0, true);
        mesh.set_face_hidden(face0, true);
        mesh.faces
            .get_mut(face0)
            .eflags
            .insert(ElementFlags::SELECTED);
        let edges = mesh.face_edge_keys(face0);
        let result = mesh.extrude_region_geom(&ExtrudeRegionParams {
            faces: &[face0],
            edges: &edges,
            use_keep_orig: true,
            ..Default::default()
        });
        mesh.validate_topology();
        assert_eq!(result.cap_faces.len(), 1);
        let cap = result.cap_faces[0];
        assert!(mesh.is_face_smooth(cap));
        assert!(mesh.is_face_hidden(cap));
        assert!(!mesh.face_flags(cap).contains(ElementFlags::SELECTED));
        assert_eq!(result.wall_faces.len(), 4);
        for &wall in &result.wall_faces {
            assert!(mesh.is_face_smooth(wall));
            assert!(!mesh.is_face_hidden(wall));
            assert!(!mesh.face_flags(wall).contains(ElementFlags::SELECTED));
        }
    }
}
