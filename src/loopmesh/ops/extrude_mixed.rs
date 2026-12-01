use smallvec::SmallVec;

use super::extrude_region::VerticalEdgeMarks;
use crate::loopmesh::*;

/// Output of [`LoopMesh::extrude_region_geom`]. A mixed-input extrude routes
/// each input element by its kind (EXTRUDE.md §1/§2), so its output is the
/// union of the three per-kind sub-operator results: the region/face pass, the
/// edge-only pass for genuinely loose input edges, and the per-vertex pass for
/// isolated input verts.
///
/// As with [`ExtrudeResult`], no list names a dead element: a map leaves out a
/// pair whose original the delete pass or the §7 dissolve killed, and the
/// dissolve's joined walls and collapsed verticals leave their lists.
#[derive(Debug, Default)]
pub struct ExtrudeMixedResult {
    /// `(source, duplicate)` for every duplicated vertex, across all routed
    /// kinds. A vertex is duplicated at most once even when it is reachable
    /// through more than one input kind (a face's vert that is also named
    /// directly, say).
    pub vert_map: Vec<(VertexKey, VertexKey)>,
    /// `(source, duplicate)` for every duplicated edge, across the face and
    /// edge-only passes.
    pub edge_map: Vec<(EdgeKey, EdgeKey)>,
    /// Newly-created "vertical" edges connecting source verts to their
    /// duplicates around the face / edge walls.
    pub side_edges: Vec<EdgeKey>,
    /// Newly-created wall quad faces from the face pass and the edge-only pass.
    pub wall_faces: Vec<FaceKey>,
    /// Duplicate cap faces, populated whenever the region pass keeps its
    /// originals: `use_keep_orig`, or no named edge with a face outside the
    /// input (§3.1, §3.2.1).
    pub cap_faces: Vec<FaceKey>,
    /// Fresh wire edges joining each isolated input vert to its duplicate
    /// (§3.5). Empty when the input named no isolated verts.
    pub wire_edges: Vec<EdgeKey>,
    /// The `geom.out` slot (EXTRUDE.md §12): every duplicate across the routed
    /// kinds, interior ones included, plus the caps. Walls, vertical edges and
    /// `wire_edges` are not members.
    pub geom_out: ExtrudeGeomOut,
}

impl ExtrudeMixedResult {
    fn from_region(region: ExtrudeResult) -> Self {
        Self {
            vert_map: region.vert_map,
            edge_map: region.edge_map,
            side_edges: region.side_edges,
            wall_faces: region.wall_faces,
            cap_faces: region.cap_faces,
            wire_edges: Vec::new(),
            geom_out: region.geom_out,
        }
    }

    /// Drop every element the §7 dissolve killed from every list. The joins
    /// and collapses kill walls, original edges and verts, and may reap or weld
    /// further faces and edges on the side; the dissolve creates nothing, so a
    /// dead key cannot yet have been reissued and liveness alone finds them all.
    /// A map loses the pair whose original died.
    fn retain_live(&mut self, mesh: &LoopMesh) {
        let vert_live = |v: &VertexKey| mesh.vertices.try_get(*v).is_some();
        let edge_live = |e: &EdgeKey| mesh.edges.try_get(*e).is_some();
        let face_live = |f: &FaceKey| mesh.faces.try_get(*f).is_some();
        self.vert_map
            .retain(|(original, duplicate)| vert_live(original) && vert_live(duplicate));
        self.edge_map
            .retain(|(original, duplicate)| edge_live(original) && edge_live(duplicate));
        self.side_edges.retain(edge_live);
        self.wire_edges.retain(edge_live);
        self.wall_faces.retain(face_live);
        self.cap_faces.retain(face_live);
        self.geom_out.verts.retain(vert_live);
        self.geom_out.edges.retain(edge_live);
        self.geom_out.faces.retain(face_live);
    }

    /// The faces-only view, for wrappers that name no edges or verts and so
    /// can never produce a wire edge.
    pub(super) fn into_region_result(self) -> ExtrudeResult {
        debug_assert!(self.wire_edges.is_empty());
        ExtrudeResult {
            vert_map: self.vert_map,
            edge_map: self.edge_map,
            side_edges: self.side_edges,
            wall_faces: self.wall_faces,
            cap_faces: self.cap_faces,
            geom_out: self.geom_out,
        }
    }
}

/// Which edges the region pass's delete decision tests (EXTRUDE.md §3.1).
#[derive(Clone, Copy, Debug)]
pub(super) enum DeleteDecisionEdges<'a> {
    /// Every edge of a named face, as if `geom` named each face's edges: the
    /// faces-only wrappers' form, which needs no edge list.
    FaceClosure,
    /// Only these edges of `geom`. One on no input face that has a face
    /// makes the delete pass run, with `use_keep_orig` clear (§3.2).
    Named(&'a [EdgeKey]),
}

/// The whole slot set of region extrude (EXTRUDE.md §1) for
/// [`LoopMesh::extrude_region_geom`], bar the selection-history bookkeeping.
///
/// `Default` is the plain call: no input, nothing excluded, every flag clear.
/// Fill the `geom` slices and set flags with struct-update syntax; every
/// combination is accepted.
#[derive(Clone, Copy, Debug, Default)]
pub struct ExtrudeRegionParams<'a> {
    /// Faces of `geom`. Routed to the region pass, which duplicates and walls
    /// each face with its edges and verts (§2, §3.4). Naming a face does not
    /// name its edges: only `edges` enter the delete decision (§3.1), so with
    /// faces alone nothing is deleted and the kept originals are flipped
    /// (§6.1).
    pub faces: &'a [FaceKey],
    /// Edges of `geom`, the only edges the delete decision tests (§3.1,
    /// §3.2). One on a named face is owned by the region pass: it is deleted
    /// when every face on it is input, at least two, and the delete pass runs.
    /// Any other gets its own wall from the edge-only pass (§8.3, §10), and,
    /// if it has a face, makes the delete pass run with `use_keep_orig`
    /// clear.
    pub edges: &'a [EdgeKey],
    /// Verts of `geom`. A vert on no named face and no routed edge is linked
    /// to its duplicate by a wire edge (§3.5); any other is already covered.
    pub verts: &'a [VertexKey],
    /// Edges that get no wall (§4.6). One with no face when its wall would be
    /// built — a named wire edge, or a mesh-boundary region edge whose input
    /// face the delete pass removed — also has its *original* killed, with
    /// each endpoint left with no edge; its duplicate stays (§8.3). An
    /// interior region edge is a no-op (§8.9).
    pub edges_exclude: &'a [EdgeKey],
    /// Keep the original faces beside a fresh duplicate cap (§3.2, §6). They
    /// are kept anyway when no named edge has a face outside the input
    /// (§3.2.1).
    pub use_keep_orig: bool,
    /// Reverse every wall's winding (§4.2, §5).
    pub use_normal_flip: bool,
    /// Take each wall's winding cue from the original edge's radial entry
    /// loop as it stands when the wall is built, after the delete pass and
    /// the kept-original flip, instead of from the duplicate cap's loop; an
    /// original edge left with no loop gives a fixed reversed cue (§5, §5.1).
    /// With it clear, a named wire edge gets the unreversed cue (§8.3).
    pub use_normal_from_adjacent: bool,
    /// Absorb each wall whose original edge's lone other face is
    /// perpendicular to the average cap normal, then collapse the stranded
    /// edge-pair verts (§7).
    pub use_dissolve_ortho_edges: bool,
    /// Leave kept originals unflipped (§6.1).
    pub skip_input_flip: bool,
}

impl LoopMesh {
    /// Region extrude over a mixed `geom` set with every slot of EXTRUDE.md
    /// §1 exposed at once.
    ///
    /// Faces go to the region pass, directly named edges off those faces to
    /// the edge-only pass, and directly named verts off both to the per-vertex
    /// pass, sharing a duplicate at any vert two kinds reach (§2, §8.4); see
    /// [`extrude_region_mixed`](Self::extrude_region_mixed) for the routing.
    /// `use_keep_orig`, `use_normal_from_adjacent` and `skip_input_flip` act on
    /// the region pass, `use_normal_flip` and `edges_exclude` on both wall
    /// passes, and `use_dissolve_ortho_edges` on every wall built (§7).
    ///
    /// The geom is taken as given (§3.1): each named face is duplicated and
    /// walled with all its edges and verts, but only the edges in
    /// `params.edges` enter the delete decision. An interior edge that is not
    /// named survives the delete pass as a wire edge (§6). A faces-only call
    /// tests no edge, so it deletes nothing and keeps the originals, flipped
    /// unless `skip_input_flip` is set, whatever `use_keep_orig` says. The
    /// faces-only wrappers ([`extrude_region`](Self::extrude_region) and its
    /// siblings) instead give the result of naming each face's edges too.
    ///
    /// A call naming no edges and no verts runs the region pass alone, without
    /// building the routing tables; its result then has no wire edges.
    pub fn extrude_region_geom(&mut self, params: &ExtrudeRegionParams<'_>) -> ExtrudeMixedResult {
        self.run_operator_refreshing_normals(|mesh| mesh.extrude_region_geom_body(params))
    }

    fn extrude_region_geom_body(&mut self, params: &ExtrudeRegionParams<'_>) -> ExtrudeMixedResult {
        let out = if params.edges.is_empty() && params.verts.is_empty() {
            ExtrudeMixedResult::from_region(
                self.extrude_region_impl(params, DeleteDecisionEdges::Named(&[])),
            )
        } else {
            self.extrude_region_routed(params)
        };
        self.extrude_region_dissolve_ortho_step(params, out)
    }

    /// The faces-only wrappers' entry: `params.faces` with each face's edges
    /// taken as named, without building that list.
    pub(super) fn extrude_region_faces_closure(
        &mut self,
        params: &ExtrudeRegionParams<'_>,
    ) -> ExtrudeResult {
        debug_assert!(params.edges.is_empty() && params.verts.is_empty());
        let out = ExtrudeMixedResult::from_region(
            self.extrude_region_impl(params, DeleteDecisionEdges::FaceClosure),
        );
        self.extrude_region_dissolve_ortho_step(params, out)
            .into_region_result()
    }

    fn extrude_region_dissolve_ortho_step(
        &mut self,
        params: &ExtrudeRegionParams<'_>,
        mut out: ExtrudeMixedResult,
    ) -> ExtrudeMixedResult {
        if params.use_dissolve_ortho_edges {
            self.dissolve_ortho_walls(&out.geom_out.faces, &out);
            out.retain_live(self);
        }
        out
    }

    /// Extrude a **mixed selection** of faces, edges, and verts in one call,
    /// routing each element by its kind (EXTRUDE.md §1, §2).
    ///
    /// The geom slot of region extrude accepts all three element kinds at once.
    /// A named face is duplicated and walled with its edges and verts (§3.4),
    /// so an edge already on a selected face's boundary is **not** processed a
    /// second time as a free edge: it is owned by the face/region pass, which
    /// classifies it as a boundary or interior edge there. Likewise a vert
    /// already covered by an input face or input edge is **not** routed to the
    /// per-vertex pass.
    ///
    /// Only the edges in `edges` enter the delete decision (§3.1): naming a
    /// face does not name its edges. With faces alone nothing is deleted and
    /// the originals are kept and flipped (§6.1); an interior edge left
    /// unnamed survives as a wire edge when the delete pass runs (§6); and a
    /// named edge on no input face that has a face makes the delete pass run
    /// with `use_keep_orig` clear (§3.2). See [`extrude_region_geom`](Self::extrude_region_geom).
    ///
    /// Routing, with each named face owning the edges and verts it is
    /// duplicated with (§3.4):
    ///
    /// - **Faces** → the region pass (as in
    ///   [`extrude_region_exclude`](Self::extrude_region_exclude)), which lifts the selected patch, walls its open boundary, and (here)
    ///   already covers every edge and vert implied by those faces.
    /// - **Edges named directly that are not on any input face** → the
    ///   edge-only pass ([`extrude_edge_only`](Self::extrude_edge_only)): each
    ///   gets a wall quad spanning the original edge to its duplicate (§10).
    ///   A genuinely loose wire edge in this set is the §8.3 case.
    /// - **Verts named directly that are not on any input face or routed input
    ///   edge** → the per-vertex pass
    ///   ([`extrude_vert_indiv`](Self::extrude_vert_indiv)): each isolated vert
    ///   is duplicated and joined to its duplicate by a fresh wire edge (§3.5).
    ///
    /// The three passes operate on disjoint element sets after the de-dup, so
    /// composing them reproduces the single-buffer routing the guide describes.
    /// The merged result names every new element each pass produced.
    ///
    /// See `bmesh-guides/operators/EXTRUDE.md` §1–§2 (geom-slot routing)
    /// and §§3.5, 8.3, 8.5 for the de-duplication and isolated-element rules.
    pub fn extrude_region_mixed(
        &mut self,
        faces: &[FaceKey],
        edges: &[EdgeKey],
        verts: &[VertexKey],
    ) -> ExtrudeMixedResult {
        self.run_operator_refreshing_normals(|mesh| {
            mesh.extrude_region_mixed_body(faces, edges, verts)
        })
    }

    fn extrude_region_mixed_body(
        &mut self,
        faces: &[FaceKey],
        edges: &[EdgeKey],
        verts: &[VertexKey],
    ) -> ExtrudeMixedResult {
        self.extrude_region_geom(&ExtrudeRegionParams {
            faces,
            edges,
            verts,
            ..Default::default()
        })
    }

    /// [`extrude_region_mixed`](Self::extrude_region_mixed) with
    /// `edges_exclude`, `use_keep_orig` and `use_normal_flip` (EXTRUDE.md §4.6
    /// / §8.3). The flags apply to the face/region pass as in
    /// [`extrude_region_exclude`](Self::extrude_region_exclude); the edge-only
    /// pass honours `use_normal_flip`, and neither it nor the per-vertex pass
    /// has an interior to keep. Unlike that wrapper, only the edges in `edges`
    /// enter the delete decision (§3.1), as in
    /// [`extrude_region_mixed`](Self::extrude_region_mixed).
    ///
    /// An edge in `edges_exclude` gets no side wall built between its original
    /// and its duplicate. One with no face when its wall would be built has its
    /// **original** killed, along with each original endpoint the kill leaves
    /// with no edge (§4.6, §8.3); the duplicate edge and verts stay, in
    /// `geom_out`, and the maps drop the killed originals. That covers a
    /// **wire** edge routed to the edge-only pass, and a mesh-boundary edge of
    /// the region once the delete pass has removed its input face.
    ///
    /// Any other excluded edge keeps both its original and its duplicate and
    /// only skips the wall: a region edge that still has a face (a surround,
    /// or the kept input face), or a face-bounded loose edge routed to the
    /// edge-only pass. An excluded edge naming an interior region edge is a
    /// silent no-op (§8.9).
    pub fn extrude_region_mixed_ex_exclude(
        &mut self,
        faces: &[FaceKey],
        edges: &[EdgeKey],
        verts: &[VertexKey],
        edges_exclude: &[EdgeKey],
        use_keep_orig: bool,
        use_normal_flip: bool,
    ) -> ExtrudeMixedResult {
        self.run_operator_refreshing_normals(|mesh| {
            mesh.extrude_region_mixed_ex_exclude_body(
                faces,
                edges,
                verts,
                edges_exclude,
                use_keep_orig,
                use_normal_flip,
            )
        })
    }

    fn extrude_region_mixed_ex_exclude_body(
        &mut self,
        faces: &[FaceKey],
        edges: &[EdgeKey],
        verts: &[VertexKey],
        edges_exclude: &[EdgeKey],
        use_keep_orig: bool,
        use_normal_flip: bool,
    ) -> ExtrudeMixedResult {
        self.extrude_region_geom(&ExtrudeRegionParams {
            faces,
            edges,
            verts,
            edges_exclude,
            use_keep_orig,
            use_normal_flip,
            ..Default::default()
        })
    }

    /// Mixed routing for [`extrude_region_geom`](Self::extrude_region_geom)
    /// once `geom` names an edge or a vert.
    fn extrude_region_routed(&mut self, params: &ExtrudeRegionParams<'_>) -> ExtrudeMixedResult {
        let ExtrudeRegionParams {
            faces,
            edges,
            verts,
            edges_exclude,
            use_normal_flip,
            use_normal_from_adjacent,
            ..
        } = *params;
        let vert_watermark = self.vertices.key_watermark();
        let edge_watermark = self.edges.key_watermark();

        // Routing ownership: the region pass duplicates each named face with its
        // edges and verts (§3.4), so an edge or vert of a named face is owned
        // there and must not be re-extruded by the edge / vert passes.
        let mut vert_on_face: Vec<bool> = vec![false; vert_watermark];
        let mut edge_on_face: Vec<bool> = vec![false; edge_watermark];
        for &f in faces {
            let mut it = self.face_loops(f);
            while let Some(l) = it.next(self) {
                let v = self.loops.get(l).vertex;
                let e = self.loops.get(l).edge;
                vert_on_face[v.as_usize()] = true;
                edge_on_face[e.as_usize()] = true;
            }
        }

        // Excluded edges that belong to an input face's boundary are owned by
        // the region pass, which applies §4.6 to them (§8.9 for an interior
        // one). Routed (non-face) excluded edges are handled by the edge-only
        // pass below.
        let mut face_excluded: SmallVec<[EdgeKey; 8]> = SmallVec::new();
        for &e in edges_exclude {
            let slot = e.as_usize();
            if slot < edge_watermark && edge_on_face[slot] {
                face_excluded.push(e);
            }
        }

        // Edges to route to the edge-only pass: named directly, not on any
        // input face. Dedup so a doubly-named edge routes once.
        let mut edge_seen: Vec<bool> = vec![false; edge_watermark];
        let mut routed_edges: SmallVec<[EdgeKey; 16]> = SmallVec::new();
        for &e in edges {
            let slot = e.as_usize();
            if slot >= edge_watermark || edge_on_face[slot] || edge_seen[slot] {
                continue;
            }
            edge_seen[slot] = true;
            routed_edges.push(e);
        }

        // Verts owned by a routed edge are not isolated.
        let mut vert_on_routed_edge: Vec<bool> = vec![false; vert_watermark];
        for &e in &routed_edges {
            let [v0, v1] = self.edge_vertices(e);
            vert_on_routed_edge[v0.as_usize()] = true;
            vert_on_routed_edge[v1.as_usize()] = true;
        }

        // §3.5 isolated verts: named directly, on no input face and no routed
        // edge. Dedup against the prior kinds and against each other.
        let mut vert_seen: Vec<bool> = vec![false; vert_watermark];
        let mut routed_verts: SmallVec<[VertexKey; 16]> = SmallVec::new();
        for &v in verts {
            let slot = v.as_usize();
            if slot >= vert_watermark
                || vert_on_face[slot]
                || vert_on_routed_edge[slot]
                || vert_seen[slot]
            {
                continue;
            }
            vert_seen[slot] = true;
            routed_verts.push(v);
        }

        let mut out = ExtrudeMixedResult::default();

        // §8.4 cross-kind vert-dup ledger: a vertex shared between an input
        // face and a directly-named wire edge must be duplicated exactly once,
        // with the face region's wall and the edge's wall meeting at that
        // single duplicate corner and sharing one vertical edge. The region
        // pass seeds the ledger; the edge-only pass then reuses the seeded
        // duplicate and vertical edge instead of minting parallel ones. Sized
        // to the pre-pass watermark — the only verts that can be shared across
        // kinds are originals, which sit below it.
        let mut ledger = ExtrudeVertDupLedger::new(vert_watermark);

        if !faces.is_empty() {
            let region = self.extrude_region_impl(
                &ExtrudeRegionParams {
                    edges_exclude: &face_excluded,
                    ..*params
                },
                DeleteDecisionEdges::Named(edges),
            );
            // Seed the ledger from the region result: each duplicated source
            // vert, plus the vertical edge the region lifted at it (if any —
            // an interior region vert has no wall and thus no vertical edge,
            // which correctly yields no seed). Found via the §4.5 reuse
            // predicate "does an edge already exist between v_old and v_dup?".
            for &(src, dup) in &region.vert_map {
                ledger.record_dup(src, dup);
                if let Some(vertical) = self.query_edge_exists(src, dup) {
                    ledger.record_side_edge(src, vertical);
                }
            }
            out.vert_map.extend(region.vert_map);
            out.edge_map.extend(region.edge_map);
            out.side_edges.extend(region.side_edges);
            out.wall_faces.extend(region.wall_faces);
            out.cap_faces.extend(region.cap_faces);
            out.geom_out = region.geom_out;
        }

        // The routed edges' walls come after the region pass's delete and flip
        // (§3 steps 4–6). Neither touches a routed edge, which is on no input
        // face, so its radial reads the same at wall time either way.
        if !routed_edges.is_empty() {
            let edge_res = self.extrude_edge_only_seeded_exclude(
                &routed_edges,
                edges_exclude,
                use_normal_flip,
                use_normal_from_adjacent,
                VerticalEdgeMarks::InferFromRegion,
                &mut ledger,
            );
            // The seeded pass reuses any cross-kind shared corner's duplicate
            // and vertical edge, so its side_edges already exclude the
            // doubly-counted entries. Its vert_map still lists a shared corner,
            // which the merge below drops: the region pass's entry stands.
            // The pass's §8.3 kill can take a region corner the region pass
            // mapped: one left only on the excluded wire once its own edges
            // were excluded. Nothing mints a vert between that kill and here,
            // so a dead original has not been reissued and liveness finds it.
            // The routed edges are on no input face, so no region edge is
            // killed and `edge_map` needs no filter.
            out.vert_map
                .retain(|&(original, _)| self.vertices.try_get(original).is_some());
            // Both maps' sources are originals, below the pre-pass watermark,
            // so `vert_seen` can serve as the merge's membership once the
            // isolated-vert bits it holds are cleared.
            let mut vert_mapped = vert_seen;
            for &v in &routed_verts {
                vert_mapped[v.as_usize()] = false;
            }
            for &(src, _) in &out.vert_map {
                vert_mapped[src.as_usize()] = true;
            }
            for (src, dup) in edge_res.vert_map {
                if !vert_mapped[src.as_usize()] {
                    vert_mapped[src.as_usize()] = true;
                    out.vert_map.push((src, dup));
                }
            }
            out.edge_map.extend(edge_res.edge_map);
            out.side_edges.extend(edge_res.side_edges);
            out.wall_faces.extend(edge_res.wall_faces);
            out.cap_faces.extend(edge_res.cap_faces);
            // The pass lists only the duplicates it minted, so a shared corner
            // stays in the region pass's share of `geom_out`.
            out.geom_out.verts.extend(edge_res.geom_out.verts);
            out.geom_out.edges.extend(edge_res.geom_out.edges);
        }

        if !routed_verts.is_empty() {
            let vert_res = self.extrude_vert_indiv(&routed_verts);
            // §8.7: the duplicate joins `geom_out`, the wire to it does not.
            out.geom_out
                .verts
                .extend(vert_res.vert_map.iter().map(|&(_, duplicate)| duplicate));
            out.vert_map.extend(vert_res.vert_map);
            out.wire_edges.extend(vert_res.wire_edges);
        }

        out
    }
}

#[cfg(test)]
mod tests {
    use glam::Vec3;

    use crate::loopmesh::test_support::create_face_from_verts;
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

    // The compat fixture shape: a quad face (verts 0..3), a disjoint wire edge
    // {4,5}, and a single loose vert 6.
    fn face_loose_edge_and_vert(mesh: &mut LoopMesh) -> (FaceKey, EdgeKey, VertexKey) {
        let face = unit_quad(mesh);
        let v4 = mesh.create_vertex(Vec3::new(3.0, 0.0, 0.0));
        let v5 = mesh.create_vertex(Vec3::new(4.0, 0.0, 0.0));
        let wire = mesh.create_edge([v4, v5], EdgeCreateFlags::NONE);
        let loose = mesh.create_vertex(Vec3::new(6.0, 6.0, 0.0));
        (face, wire, loose)
    }

    // §8.4 shared-corner shape: a quad (verts 0..3) plus a wire edge {v1, v4}
    // whose v1 endpoint is the quad's corner vert 1. The wire edge is named
    // directly; the quad is named as a face. The corner vert is reachable
    // through both kinds.
    fn quad_with_wire_at_corner(mesh: &mut LoopMesh) -> (FaceKey, EdgeKey, VertexKey) {
        let face = unit_quad(mesh);
        let corner = mesh.face_vert_keys(face)[1];
        let v4 = mesh.create_vertex(Vec3::new(2.0, 0.0, 0.0));
        let wire = mesh.create_edge([corner, v4], EdgeCreateFlags::NONE);
        (face, wire, corner)
    }

    #[test]
    fn mixed_shared_corner_vert_duplicated_once() {
        // §8.4: a corner vertex that is both on an input face and an endpoint
        // of a directly-named wire edge must be duplicated exactly ONCE. The
        // region pass and the edge-only pass meet at that single duplicate
        // corner. Naive composition would duplicate it twice (one per pass).
        let mut mesh = LoopMesh::new();
        let (face, wire, corner) = quad_with_wire_at_corner(&mut mesh);

        // Pre-state: 4 quad verts + 1 wire tip = 5 verts.
        assert_eq!(mesh.vertex_count(), 5);

        let result = mesh.extrude_region_mixed(&[face], &[wire], &[]);

        // Verts duplicated: 4 quad verts + the wire tip v4. The shared corner
        // is counted once (it is one of the 4 quad verts). So 5 duplicates,
        // 10 verts total — NOT 6 duplicates / 11 verts.
        assert_eq!(mesh.vertex_count(), 10, "shared corner duplicated once");
        assert_eq!(
            result.vert_map.len(),
            5,
            "5 unique source verts duplicated (corner not double-counted)"
        );
        // The corner appears in the merged vert_map exactly once.
        let corner_entries = result
            .vert_map
            .iter()
            .filter(|&&(s, _)| s == corner)
            .count();
        assert_eq!(corner_entries, 1, "corner has a single duplicate entry");
        mesh.validate_topology();
    }

    #[test]
    fn mixed_vert_map_merge_keeps_order_and_uniqueness() {
        // Two wire edges {c1, tip} and {c2, tip} meet the quad at corners c1
        // and c2, so both corners reach the merge from the region pass and
        // again from the edge pass, and the tip reaches the edge pass twice.
        // The region's entries come first in its own order, then the edge
        // pass's new source, then the isolated vert; each source once.
        let mut mesh = LoopMesh::new();
        let face = unit_quad(&mut mesh);
        let corners = mesh.face_vert_keys(face);
        let tip = mesh.create_vertex(Vec3::new(2.0, 2.0, 0.0));
        let wire_a = mesh.create_edge([corners[1], tip], EdgeCreateFlags::NONE);
        let wire_b = mesh.create_edge([corners[2], tip], EdgeCreateFlags::NONE);
        let loose = mesh.create_vertex(Vec3::new(5.0, 5.0, 0.0));

        let result =
            mesh.extrude_region_mixed(&[face], &[wire_a, wire_b], &[corners[1], tip, loose]);

        let sources: Vec<VertexKey> = result.vert_map.iter().map(|&(s, _)| s).collect();
        let mut expected = corners.to_vec();
        expected.extend([tip, loose]);
        assert_eq!(sources, expected);

        let duplicates: std::collections::HashSet<VertexKey> =
            result.vert_map.iter().map(|&(_, d)| d).collect();
        assert_eq!(
            duplicates.len(),
            result.vert_map.len(),
            "one duplicate each"
        );
        assert_eq!(mesh.vertex_count(), 12);
        mesh.validate_topology();
    }

    #[test]
    fn mixed_shared_corner_shares_single_vertical_edge() {
        // §8.4 / §4.5: the face region's wall and the wire edge's wall that
        // meet at the shared corner must reuse the SAME vertical edge between
        // the corner and its single duplicate — not two parallel verticals.
        let mut mesh = LoopMesh::new();
        let (face, wire, corner) = quad_with_wire_at_corner(&mut mesh);

        let result = mesh.extrude_region_mixed(&[face], &[wire], &[]);

        let corner_dup = result
            .vert_map
            .iter()
            .find(|&&(s, _)| s == corner)
            .map(|&(_, d)| d)
            .expect("corner is duplicated");

        // Exactly one edge spans corner -> its duplicate (the shared vertical).
        let verticals: Vec<EdgeKey> = mesh
            .vert_edge_keys(corner)
            .into_iter()
            .filter(|&e| {
                let [x, y] = mesh.edge_vertices(e);
                (x == corner && y == corner_dup) || (x == corner_dup && y == corner)
            })
            .collect();
        assert_eq!(
            verticals.len(),
            1,
            "single shared vertical edge at the cross-kind corner"
        );
        let shared_vertical = verticals[0];

        // That single vertical is referenced by walls from BOTH passes: the
        // wire edge's wall and at least one of the face region's walls at the
        // corner. Count walls in the merged result that use it.
        let walls_using: usize = result
            .wall_faces
            .iter()
            .filter(|&&wf| mesh.face_edge_keys(wf).contains(&shared_vertical))
            .count();
        assert!(
            walls_using >= 2,
            "the shared vertical is reused by walls from both passes (got {walls_using})"
        );

        // It must appear once in the merged side_edges list, not twice.
        let side_count = result
            .side_edges
            .iter()
            .filter(|&&e| e == shared_vertical)
            .count();
        assert_eq!(side_count, 1, "shared vertical reported once in side_edges");
        mesh.validate_topology();
    }

    #[test]
    fn mixed_all_three_kinds_route_independently() {
        // Face → region (4 walls + cap), wire edge → edge-only (1 wall),
        // loose vert → vert-indiv (1 wire edge). The three sets are disjoint
        // so the merged result is the exact union of the three passes.
        let mut mesh = LoopMesh::new();
        let (face, wire, loose) = face_loose_edge_and_vert(&mut mesh);

        let result = mesh.extrude_region_mixed(&[face], &[wire], &[loose]);

        // 4 face verts + 2 edge endpoints + 1 loose vert duplicated.
        assert_eq!(result.vert_map.len(), 7);
        // 4 face boundary edges + 1 wire edge duplicated.
        assert_eq!(result.edge_map.len(), 5);
        // 4 walls from the face, 1 wall from the wire edge.
        assert_eq!(result.wall_faces.len(), 5);
        // 4 face verticals + 2 wire verticals.
        assert_eq!(result.side_edges.len(), 6);
        // One wire edge from the isolated vert.
        assert_eq!(result.wire_edges.len(), 1);
        // The face is surround-free (all its edges mesh-boundary), so per
        // EXTRUDE.md §3.2.1 the region pass keeps the original and builds a
        // separate duplicate cap.
        assert_eq!(result.cap_faces.len(), 1);

        // Total faces: kept original + duplicate cap + 5 walls = 7.
        assert_eq!(mesh.face_count(), 7);
        mesh.validate_topology();
    }

    #[test]
    fn mixed_face_and_edge_subset() {
        // Face + a disjoint wire edge, no loose vert. The vert list being empty
        // means no per-vertex pass runs.
        let mut mesh = LoopMesh::new();
        let (face, wire, _loose) = face_loose_edge_and_vert(&mut mesh);

        let result = mesh.extrude_region_mixed(&[face], &[wire], &[]);

        assert_eq!(result.vert_map.len(), 6, "4 face verts + 2 edge endpoints");
        assert_eq!(result.edge_map.len(), 5);
        assert_eq!(result.wall_faces.len(), 5);
        assert_eq!(result.wire_edges.len(), 0, "no isolated verts named");
        mesh.validate_topology();
    }

    #[test]
    fn mixed_edge_on_selected_face_not_double_walled() {
        // §2 / §8.5 de-dup: an edge that is part of a selected face's boundary
        // must NOT be re-routed to the edge-only pass. Naming such an edge
        // explicitly alongside its owning face yields the same result as the
        // face alone — the face/region pass owns it as a boundary edge.
        let mut mesh_named = LoopMesh::new();
        let face_named = unit_quad(&mut mesh_named);
        // A boundary edge of the face (v0–v1).
        let fv = mesh_named.face_vert_keys(face_named);
        let boundary_edge = mesh_named
            .query_edge_exists(fv[0], fv[1])
            .expect("perimeter edge v0-v1");
        let result_named = mesh_named.extrude_region_mixed(&[face_named], &[boundary_edge], &[]);

        let mut mesh_plain = LoopMesh::new();
        let face_plain = unit_quad(&mut mesh_plain);
        let result_plain = mesh_plain.extrude_region_mixed(&[face_plain], &[], &[]);

        // Naming the boundary edge changed nothing: same wall / edge counts.
        assert_eq!(result_named.wall_faces.len(), result_plain.wall_faces.len());
        assert_eq!(
            result_named.wall_faces.len(),
            4,
            "exactly 4 walls, no extra"
        );
        assert_eq!(result_named.edge_map.len(), result_plain.edge_map.len());
        assert_eq!(result_named.edge_map.len(), 4);
        assert_eq!(mesh_named.face_count(), mesh_plain.face_count());
        // Surround-free face → §3.2.1 keeps the original: 1 kept + 1 cap + 4
        // walls = 6.
        assert_eq!(mesh_named.face_count(), 6);
        mesh_named.validate_topology();
    }

    #[test]
    fn mixed_vert_on_selected_face_not_individually_extruded() {
        // A vert that already belongs to a selected face is owned by the region
        // pass and must not be routed to the per-vertex pass (which would add a
        // stray wire edge). Naming such a vert is a no-op for the vert pass.
        let mut mesh = LoopMesh::new();
        let face = unit_quad(&mut mesh);
        let corner = mesh.face_vert_keys(face)[0];

        let result = mesh.extrude_region_mixed(&[face], &[], &[corner]);

        // No isolated wire edge: the corner is covered by the face.
        assert_eq!(
            result.wire_edges.len(),
            0,
            "face-owned vert is not isolated"
        );
        assert_eq!(result.vert_map.len(), 4, "only the 4 face verts duplicated");
        assert_eq!(result.wall_faces.len(), 4);
        mesh.validate_topology();
    }

    #[test]
    fn mixed_vert_on_routed_edge_not_individually_extruded() {
        // A vert that is an endpoint of a routed (edge-only) input edge is not
        // isolated, so naming it does not trigger a separate vert-indiv wire.
        let mut mesh = LoopMesh::new();
        let v0 = mesh.create_vertex(Vec3::new(0.0, 0.0, 0.0));
        let v1 = mesh.create_vertex(Vec3::new(1.0, 0.0, 0.0));
        let wire = mesh.create_edge([v0, v1], EdgeCreateFlags::NONE);

        let result = mesh.extrude_region_mixed(&[], &[wire], &[v0]);

        assert_eq!(result.wall_faces.len(), 1, "one wall from the wire edge");
        assert_eq!(result.wire_edges.len(), 0, "edge endpoint is not isolated");
        assert_eq!(
            result.vert_map.len(),
            2,
            "both edge endpoints duplicated once"
        );
        mesh.validate_topology();
    }

    #[test]
    fn mixed_excluded_wire_edge_kills_original() {
        // §4.6 / §8.3: a faceless wire edge routed through the mixed input AND
        // named in edges_exclude has its *original* killed, plus both original
        // endpoints, which the kill leaves with no edge. The duplicate wire
        // pair stays, in `geom_out`; no wall is built for it.
        let mut mesh = LoopMesh::new();
        let (face, wire, _loose) = face_loose_edge_and_vert(&mut mesh);
        let [wire_a, wire_b] = mesh.edge_vertices(wire);

        // Pre-state: 4 quad verts + 2 wire verts + 1 loose vert = 7 verts.
        assert_eq!(mesh.vertex_count(), 7);

        let result =
            mesh.extrude_region_mixed_ex_exclude(&[face], &[wire], &[], &[wire], false, false);
        mesh.validate_topology();

        // 7 - 2 killed originals + 6 duplicates.
        assert_eq!(mesh.vertex_count(), 11);
        assert_eq!(
            result.vert_map.len(),
            4,
            "the killed wire endpoints leave the map"
        );
        assert!(!result
            .vert_map
            .iter()
            .any(|&(original, _)| original == wire_a || original == wire_b));
        assert_eq!(result.edge_map.len(), 4, "the killed wire leaves the map");
        assert_eq!(result.wall_faces.len(), 4, "4 face walls, no wire wall");
        // Surround-free face → §3.2.1 keeps the original: 1 kept + 1 cap + 4
        // walls.
        assert_eq!(mesh.face_count(), 6);

        // One faceless edge is left over the wire's span: the duplicate.
        let faceless: Vec<EdgeKey> = mesh
            .edge_keys()
            .into_iter()
            .filter(|&e| mesh.edge_face_keys(e).is_empty())
            .collect();
        assert_eq!(faceless.len(), 1);
        assert!(result.geom_out.edges.contains(&faceless[0]));
        for v in mesh.edge_vertices(faceless[0]) {
            assert!(result.geom_out.verts.contains(&v));
        }
    }

    #[test]
    fn mixed_non_excluded_wire_edge_lifts_duplicate() {
        // Contrast with the excluded case: the SAME fixture and wire edge with
        // an EMPTY edges_exclude lifts the wire into a duplicate pair + wall,
        // so the result has strictly more verts and faces than the kill case.
        let mut mesh = LoopMesh::new();
        let (face, wire, _loose) = face_loose_edge_and_vert(&mut mesh);

        assert_eq!(mesh.vertex_count(), 7);

        let result = mesh.extrude_region_mixed_ex_exclude(&[face], &[wire], &[], &[], false, false);

        // 4 quad verts + 2 wire-endpoint verts duplicated = 6 dups, 13 verts.
        assert_eq!(
            mesh.vertex_count(),
            13,
            "wire endpoints duplicated when not excluded"
        );
        assert_eq!(result.vert_map.len(), 6);
        // 4 face walls + 1 wire wall.
        assert_eq!(result.wall_faces.len(), 5, "wire contributes a wall");
        // Surround-free face → §3.2.1 keeps the original: 1 kept + 1 cap + 4
        // face walls + 1 wire wall = 7 faces.
        assert_eq!(mesh.face_count(), 7);
        mesh.validate_topology();
    }

    #[test]
    fn mixed_excluded_face_boundary_edge_suppresses_wall_only() {
        // §4.6 / §8.9: an excluded edge that is on the input face's boundary is
        // owned by the region pass. The exclusion suppresses that one wall but
        // keeps the duplicate region intact (no kill — the edge is not wire).
        let mut mesh = LoopMesh::new();
        let face = unit_quad(&mut mesh);
        let fv = mesh.face_vert_keys(face);
        let boundary = mesh
            .query_edge_exists(fv[0], fv[1])
            .expect("perimeter edge v0-v1");

        let result =
            mesh.extrude_region_mixed_ex_exclude(&[face], &[], &[], &[boundary], false, false);

        // 3 walls instead of 4: the excluded boundary edge builds no wall.
        assert_eq!(result.wall_faces.len(), 3, "one wall suppressed");
        // All four quad verts still duplicated (no kill).
        assert_eq!(result.vert_map.len(), 4);
        // Surround-free face → §3.2.1 keeps the original: 1 kept + 1 cap + 3
        // walls = 5 faces.
        assert_eq!(mesh.face_count(), 5);
        mesh.validate_topology();
    }

    #[test]
    fn mixed_empty_exclude_matches_plain_mixed() {
        // An empty edges_exclude reproduces extrude_region_mixed exactly.
        let mut mesh_a = LoopMesh::new();
        let (face_a, wire_a, loose_a) = face_loose_edge_and_vert(&mut mesh_a);
        let res_a = mesh_a.extrude_region_mixed(&[face_a], &[wire_a], &[loose_a]);

        let mut mesh_b = LoopMesh::new();
        let (face_b, wire_b, loose_b) = face_loose_edge_and_vert(&mut mesh_b);
        let res_b = mesh_b.extrude_region_mixed_ex_exclude(
            &[face_b],
            &[wire_b],
            &[loose_b],
            &[],
            false,
            false,
        );

        assert_eq!(res_a.vert_map.len(), res_b.vert_map.len());
        assert_eq!(res_a.edge_map.len(), res_b.edge_map.len());
        assert_eq!(res_a.wall_faces.len(), res_b.wall_faces.len());
        assert_eq!(res_a.wire_edges.len(), res_b.wire_edges.len());
        assert_eq!(mesh_a.vertex_count(), mesh_b.vertex_count());
        assert_eq!(mesh_a.face_count(), mesh_b.face_count());
        mesh_b.validate_topology();
    }

    #[test]
    fn mixed_empty_input_is_noop() {
        let mut mesh = LoopMesh::new();
        let _ = unit_quad(&mut mesh);
        let before = (mesh.vertex_count(), mesh.edge_count(), mesh.face_count());

        let result = mesh.extrude_region_mixed(&[], &[], &[]);

        assert_eq!(result.vert_map.len(), 0);
        assert_eq!(result.edge_map.len(), 0);
        assert_eq!(result.wall_faces.len(), 0);
        assert_eq!(result.wire_edges.len(), 0);
        assert_eq!(
            (mesh.vertex_count(), mesh.edge_count(), mesh.face_count()),
            before
        );
        mesh.validate_topology();
    }
}
