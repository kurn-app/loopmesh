use std::collections::HashSet;

use std::f32::consts::{PI, TAU};

use glam::Vec3;

use crate::loopmesh::*;

/// The two knobs of [`LoopMesh::contextual_create`], mirroring the operator's
/// BMOP slot parameters
/// ([`CONTEXTUAL_CREATE.md`](../../../../bmesh-guides/operators/CONTEXTUAL_CREATE.md)
/// §1). Both are stamped **only** on faces the operator makes directly — the
/// vert-cloud n-gon (§10) and the edge-net fill caps (§6); the dissolve (§7)
/// and edgeloop-fill (§8) paths inherit or leave defaults.
#[derive(Copy, Clone, Debug, Default)]
pub struct ContextualCreateParams {
    /// Material index stamped on the §6 edge-net-fill caps and the §10
    /// vert-cloud n-gon (§1).
    pub mat_nr: i32,
    /// Smooth header bit stamped on the same directly-created / edge-net-filled
    /// faces as `mat_nr` (§1).
    pub use_smooth: bool,
}

/// Output of [`LoopMesh::contextual_create`]
/// ([`CONTEXTUAL_CREATE.md`](../../../../bmesh-guides/operators/CONTEXTUAL_CREATE.md)
/// §1). `faces` carries the face(s) a fill / dissolve branch produced; `edges`
/// carries **only** the stand-alone edge the two-vert branch (§4) makes — edges
/// created incidentally as the sides of a new face are not reported here.
#[derive(Clone, Debug, Default)]
pub struct ContextualCreateResult {
    faces: Vec<FaceKey>,
    edges: Vec<EdgeKey>,
}

impl ContextualCreateResult {
    /// The `faces.out` slot — the created / dissolved faces (§1).
    pub fn faces(&self) -> &[FaceKey] {
        &self.faces
    }
    /// The `edges.out` slot — only the two-vert branch's stand-alone edge (§1 / §4).
    pub fn edges(&self) -> &[EdgeKey] {
        &self.edges
    }
    pub fn is_empty(&self) -> bool {
        self.faces.is_empty() && self.edges.is_empty()
    }
}

impl LoopMesh {
    /// Build the single most-appropriate piece of geometry from a mixed
    /// selection — the *make edge / face* dispatcher. It counts the selected
    /// verts / edges / faces (`totv` / `tote` / `totf`) and routes to one of
    /// several sub-behaviours, most of which **delegate** to an existing fill /
    /// dissolve operator; only the two-vert edge (§4 / §5) and the vert-cloud
    /// n-gon (§10) touch the mesh directly. The routing — the guard predicates
    /// and their order — is the whole substance of the operator.
    ///
    /// Algorithm in
    /// [`CONTEXTUAL_CREATE.md`](../../../../bmesh-guides/operators/CONTEXTUAL_CREATE.md):
    /// §3 counts and tags the selection, then the §1.1 cascade fires the first
    /// matching guard — §4 two-vert edge (terminal), §5 isolated-vert closure
    /// (falls through to §6), §6 edge-net prepare + fill, §7 dissolve a face
    /// region, §8 edgeloop-fill fallback, §10 the last-resort vert-cloud n-gon.
    /// The disabled select-history branch (§9) is omitted, so the cascade goes
    /// §8 → §10 directly.
    pub fn contextual_create(
        &mut self,
        geom: &[GeomKey],
        params: ContextualCreateParams,
    ) -> ContextualCreateResult {
        self.run_operator_refreshing_normals(|mesh| mesh.contextual_create_body(geom, params))
    }

    fn contextual_create_body(
        &mut self,
        geom: &[GeomKey],
        params: ContextualCreateParams,
    ) -> ContextualCreateResult {
        let mut result = ContextualCreateResult::default();

        // §3 — count and de-duplicate the selection into its three kinds. Every
        // downstream guard is a predicate over the triple (totv, tote, totf);
        // `edges` doubles as the working net the fill branches consume.
        let mut verts: Vec<VertexKey> = Vec::new();
        let mut edges: Vec<EdgeKey> = Vec::new();
        let mut faces: Vec<FaceKey> = Vec::new();
        let mut seen_verts: HashSet<VertexKey> = HashSet::new();
        let mut seen_edges: HashSet<EdgeKey> = HashSet::new();
        let mut seen_faces: HashSet<FaceKey> = HashSet::new();
        for entry in geom {
            match *entry {
                GeomKey::Vert(v) => {
                    if seen_verts.insert(v) {
                        verts.push(v);
                    }
                }
                GeomKey::Edge(e) => {
                    if seen_edges.insert(e) {
                        edges.push(e);
                    }
                }
                GeomKey::Face(f) => {
                    if seen_faces.insert(f) {
                        faces.push(f);
                    }
                }
            }
        }
        let totv = verts.len();
        // §3 — the count of *selected* edges. `edges` is later reassigned to the
        // prepared net (§6), which can be larger than the selection,
        // so §8's `tote > 2` guard must key off this dedicated counter, not
        // `edges.len()`. Its only sanctioned increment is §5's `+2` chain closure.
        let mut tote = edges.len();
        let totf = faces.len();

        // §4 — two verts make an edge. Terminal: report the (no-duplicate) edge
        // in edges.out and return; faces.out stays empty.
        if totv == 2 && tote == 0 && totf == 0 {
            let edge = self.create_edge([verts[0], verts[1]], EdgeCreateFlags::NO_DUPLICATE);
            result.edges.push(edge);
            return result;
        }

        // §5 — an isolated vert closes an open chain. The `totv == tote + 2`
        // signature is an open chain plus one free vert; when the consistency
        // scan finds exactly one free vert and two chain endpoints, fold the
        // free vert in with two edges, then **fall through** to §6. A failed
        // scan just skips the edit and lets the cascade continue.
        if totf == 0 && totv >= 4 && totv == tote + 2 {
            if let Some((free, endpoint_a, endpoint_b)) =
                self.contextual_create_chain_closure(&verts, &edges)
            {
                edges.push(self.create_edge([free, endpoint_a], EdgeCreateFlags::NO_DUPLICATE));
                edges.push(self.create_edge([free, endpoint_b], EdgeCreateFlags::NO_DUPLICATE));
                // §5 — the two chain-closure edges are the only sanctioned bump
                // to the selected-edge count the §8 guard reads.
                tote += 2;
            }
        }

        // §6 — edge-net prepare then fill. Prepare bridges open chains into a
        // closed net (a branch-rejected input reports empty, in which case the
        // fill acts on the original edges — §11); the fill caps every enclosed
        // cycle with one n-gon, stamped with the caller's knobs.
        if !edges.is_empty() {
            // §3 — each sub-operator takes its elements in storage order. An edge
            // §5 or prepare adds may refill a freed slot ahead of the selected
            // ones, so the net is ordered again after each.
            edges.sort_unstable_by_key(|edge| edge.as_usize());
            let prepared = self.edgenet_prepare(&edges);
            if !prepared.is_empty() {
                edges = prepared.edges().to_vec();
                edges.sort_unstable_by_key(|edge| edge.as_usize());
            }
            let fill = self.edgenet_fill(
                &edges,
                &EdgenetFillParams {
                    mat_nr: params.mat_nr,
                    use_smooth: params.use_smooth,
                    // §6 — an effectively unbounded `sides`; edge-net fill never
                    // reads it anyway (it is inert there).
                    sides: usize::MAX,
                },
            );
            if !fill.is_empty() {
                result.faces = fill.faces().to_vec();
                return result;
            }
            // Nothing was capped — §8 inherits the net as it stands.
        }

        // §7 — dissolve a face region. Run even on a single face: a lone face
        // has no selected neighbour to merge with, so dissolve produces nothing
        // and the cascade falls through to a no-op (§11).
        if !faces.is_empty() {
            faces.sort_unstable_by_key(|face| face.as_usize());
            let dissolved = self.dissolve_faces(&faces, DissolveFacesOptions::default());
            if !dissolved.region.is_empty() {
                result.faces = dissolved.region;
                return result;
            }
        }

        // §8 — edgeloop fill caps a closed loop that edge-net fill refuses.
        // Inherits / leaves default material (the caller's knobs are *not*
        // stamped here, §1).
        // §8 guards on `tote` (the §3 selected-edge count, +2 if §5 fired), not
        // the working net `edges`, which §6's prepare may have grown past `tote`.
        if tote > 2 {
            let filled = self.edgeloop_fill(&edges, &EdgeloopFillParams::default());
            if !filled.is_empty() {
                result.faces = filled.faces().to_vec();
                return result;
            }
        }

        // §9 — the select-history line is disabled; the cascade skips it.

        // §10 — the vert-cloud n-gon, last resort. A loose cloud of three or
        // more verts that no fill or dissolve consumed is angular-sorted about
        // its centroid and capped with one stamped n-gon.
        if totv > 2 {
            let face = self.contextual_create_vert_cloud_ngon(&verts, params);
            result.faces.push(face);
            return result;
        }

        // §11 — no branch matched (zero / one vert, and nothing else): no-op.
        result
    }

    /// §5 consistency scan. Classify each selected vert by how many **selected**
    /// edges touch it: zero → the free vert (at most one), one → an open-chain
    /// endpoint (at most two), two → an interior vert, three or more → a branch
    /// that cancels the closure. Returns the free vert and the two endpoints
    /// only when the shape is exactly one free vert plus two endpoints.
    fn contextual_create_chain_closure(
        &self,
        verts: &[VertexKey],
        edges: &[EdgeKey],
    ) -> Option<(VertexKey, VertexKey, VertexKey)> {
        let selected_edges: HashSet<EdgeKey> = edges.iter().copied().collect();
        let mut free: Option<VertexKey> = None;
        let mut endpoints: Vec<VertexKey> = Vec::with_capacity(2);
        for &vertex in verts {
            let selected_degree = self
                .iter_disk_edges(vertex)
                .filter(|edge| selected_edges.contains(edge))
                .count();
            match selected_degree {
                0 => {
                    if free.is_some() {
                        return None;
                    }
                    free = Some(vertex);
                }
                1 => {
                    if endpoints.len() == 2 {
                        return None;
                    }
                    endpoints.push(vertex);
                }
                2 => {}
                _ => return None,
            }
        }
        match (free, endpoints.as_slice()) {
            (Some(free), [endpoint_a, endpoint_b]) => Some((free, *endpoint_a, *endpoint_b)),
            _ => None,
        }
    }

    /// §10 — cap a loose vert cloud with one n-gon. Sort the verts clockwise
    /// about the §10.1 reference normal, starting at the vert farthest from the
    /// centroid (§10.2) — a rotational order, not a hull — then build one n-gon
    /// over the sorted ring, its boundary edges no-duplicate and its winding
    /// picked by the §10.3 radial-entry vote, stamp the caller's material /
    /// smooth, and pull each corner's loop data from the faces across its two
    /// sides (`FACE_ATTRIBUTE_FILL.md` §4.5) — the caller's stamp survives.
    fn contextual_create_vert_cloud_ngon(
        &mut self,
        verts: &[VertexKey],
        params: ContextualCreateParams,
    ) -> FaceKey {
        let (reference_normal, centroid, far_vert) =
            self.contextual_create_cloud_reference_normal(verts);

        let project = |offset: Vec3| offset - reference_normal * offset.dot(reference_normal);
        let start_direction = project(self.vertex_position(far_vert) - centroid);
        let mut keyed: Vec<(f32, VertexKey)> = verts
            .iter()
            .map(|&vertex| {
                let offset = project(self.vertex_position(vertex) - centroid);
                (
                    cloud_clockwise_key(start_direction, offset, reference_normal),
                    vertex,
                )
            })
            .collect();
        keyed.sort_unstable_by(|lhs, rhs| lhs.0.total_cmp(&rhs.0));

        // Ring edge i joins s[i-1] → s[i], minted closing edge first. The face
        // starts at the last sorted vert so its loop i runs along ring edge i.
        let count = keyed.len();
        let mut ring_verts: Vec<VertexKey> = Vec::with_capacity(count);
        let mut ring_edges: Vec<EdgeKey> = Vec::with_capacity(count);
        for index in 0..count {
            let previous = keyed[(index + count - 1) % count].1;
            ring_verts.push(previous);
            ring_edges
                .push(self.create_edge([previous, keyed[index].1], EdgeCreateFlags::NO_DUPLICATE));
        }

        // §10.3 vote: only each ring edge's radial-entry loop counts. Edges just
        // minted above carry no face, so voting after the mint is equivalent.
        let mut with_votes = 0usize;
        let mut against_votes = 0usize;
        for (&ring_edge, &edge_start) in ring_edges.iter().zip(&ring_verts) {
            if let Some(entry) = self.edge_radial_entry(ring_edge) {
                if self.loop_vertex(entry) == edge_start {
                    with_votes += 1;
                } else {
                    against_votes += 1;
                }
            }
        }
        if with_votes > against_votes {
            // s[0], s[n-1], …, s[1]: ring_verts[k] holds s[k-1], so s[0] is
            // ring_verts[1]; the face's k-th side is ring edge (n-k) mod n.
            ring_verts = (0..count)
                .map(|step| ring_verts[(count + 1 - step) % count])
                .collect();
            ring_edges = (0..count)
                .map(|step| ring_edges[(count - step) % count])
                .collect();
        }

        let face = self.face_create(&ring_verts, &ring_edges, FaceCreateFlags::NO_DUPLICATE);
        self.set_face_material_index(face, params.mat_nr);
        self.set_face_smooth(face, params.use_smooth);

        // §10 step 3 — inherit per-corner loop data only (UVs / colours); the
        // face-domain material / smooth stamp above is left intact.
        if !self.loop_attribs.is_empty() {
            let cap_set: HashSet<FaceKey> = std::iter::once(face).collect();
            self.holes_fill_copy_loop_data(face, &cap_set);
        }

        face
    }

    /// §10.1 — the reference normal from the centroid and up to four extreme
    /// verts, all in single precision and in input order. Every pick keeps its
    /// running best unless strictly beaten, so ties go to the earliest vert;
    /// on a mirror-symmetric cloud that tie is what fixes the normal's sign.
    /// Returns `(reference_normal, centroid, far_vert)`.
    fn contextual_create_cloud_reference_normal(
        &self,
        verts: &[VertexKey],
    ) -> (Vec3, Vec3, VertexKey) {
        const NON_EMPTY: &str = "the vert cloud has more than two verts";
        let position = |vertex: VertexKey| self.vertex_position(vertex);
        let weight = 1.0 / verts.len() as f32;
        let centroid = verts
            .iter()
            .fold(Vec3::ZERO, |sum, &vertex| sum + position(vertex) * weight);

        let far_vert = first_max_by(verts, None, |vertex| {
            (position(vertex) - centroid).length_squared()
        })
        .expect(NON_EMPTY);
        let far_direction = LoopMesh::normalize_or_zero(position(far_vert) - centroid);
        let perpendicular = |vertex: VertexKey| {
            let offset = position(vertex) - centroid;
            offset - far_direction * offset.dot(far_direction)
        };
        let side_vert = first_max_by(verts, Some(far_vert), |vertex| {
            perpendicular(vertex).length_squared()
        })
        .expect(NON_EMPTY);

        let reference_normal = if verts.len() == 3 {
            LoopMesh::normalize_or_zero(
                (position(far_vert) - centroid).cross(position(side_vert) - centroid),
            )
        } else {
            let side_direction = LoopMesh::normalize_or_zero(perpendicular(side_vert));
            let far_opposite = first_min_by(verts, Some(far_vert), |vertex| {
                position(vertex).dot(far_direction)
            })
            .expect(NON_EMPTY);
            let side_opposite = first_min_by(verts, Some(side_vert), |vertex| {
                position(vertex).dot(side_direction)
            })
            .expect(NON_EMPTY);
            LoopMesh::normalize_or_zero(
                (position(far_vert) - position(far_opposite))
                    .cross(position(side_vert) - position(side_opposite)),
            )
        };
        (reference_normal, centroid, far_vert)
    }
}

/// §10.1 — the first vert in `verts` order (skipping `skip`) whose `measure`
/// is strictly greatest; a later equal value never replaces it.
fn first_max_by(
    verts: &[VertexKey],
    skip: Option<VertexKey>,
    measure: impl Fn(VertexKey) -> f32,
) -> Option<VertexKey> {
    first_strictly_better_by(verts, skip, measure, |value, best| value > best)
}

/// §10.1 — the first vert in `verts` order (skipping `skip`) whose `measure`
/// is strictly least; a later equal value never replaces it.
fn first_min_by(
    verts: &[VertexKey],
    skip: Option<VertexKey>,
    measure: impl Fn(VertexKey) -> f32,
) -> Option<VertexKey> {
    first_strictly_better_by(verts, skip, measure, |value, best| value < best)
}

fn first_strictly_better_by(
    verts: &[VertexKey],
    skip: Option<VertexKey>,
    measure: impl Fn(VertexKey) -> f32,
    is_better: impl Fn(f32, f32) -> bool,
) -> Option<VertexKey> {
    let mut best: Option<(f32, VertexKey)> = None;
    for &vertex in verts {
        if Some(vertex) == skip {
            continue;
        }
        let value = measure(vertex);
        if best.is_none_or(|(best_value, _)| is_better(value, best_value)) {
            best = Some((value, vertex));
        }
    }
    best.map(|(_, vertex)| vertex)
}

/// §10.2 — the clockwise sort key of in-plane offset `offset` against
/// `start_direction`, seen from the tip of `reference_normal`. The half-chord
/// arcsine keeps the start vert at exactly 0; a zero `offset` (a vert on the
/// centroid) normalizes to zero and lands on the first arm, keying π/3.
fn cloud_clockwise_key(start_direction: Vec3, offset: Vec3, reference_normal: Vec3) -> f32 {
    let start_unit = LoopMesh::normalize_or_zero(start_direction);
    let offset_unit = LoopMesh::normalize_or_zero(offset);
    let theta = if start_unit.dot(offset_unit) >= 0.0 {
        2.0 * ((start_unit - offset_unit).length() / 2.0).min(1.0).asin()
    } else {
        PI - 2.0 * ((start_unit + offset_unit).length() / 2.0).min(1.0).asin()
    };
    if start_direction.cross(offset).dot(reference_normal) > 0.0 {
        TAU - theta
    } else {
        theta
    }
}

#[cfg(test)]
mod tests {
    use std::f32::consts::TAU;

    use glam::Vec3;

    use super::ContextualCreateParams;
    use crate::loopmesh::test_support::{corner_id, distinct_corner_mesh};
    use crate::loopmesh::*;

    /// Build `n` verts on a circle of `radius` in the z=0 plane, returning them
    /// in angular order.
    fn ring_verts(mesh: &mut LoopMesh, n: usize, radius: f32) -> Vec<VertexKey> {
        (0..n)
            .map(|i| {
                let theta = (i as f32) * TAU / (n as f32);
                mesh.create_vertex(Vec3::new(radius * theta.cos(), radius * theta.sin(), 0.0))
            })
            .collect()
    }

    #[test]
    fn two_verts_make_one_edge() {
        // §4 — exactly two verts, nothing else: one edge, no face, reported in
        // edges.out.
        let mut mesh = LoopMesh::new();
        let a = mesh.create_vertex(Vec3::new(0.0, 0.0, 0.0));
        let b = mesh.create_vertex(Vec3::new(1.0, 0.0, 0.0));

        let out = mesh.contextual_create(&[a.into(), b.into()], ContextualCreateParams::default());

        assert_eq!(mesh.vertex_count(), 2, "no vertex created");
        assert_eq!(mesh.edge_count(), 1, "exactly one edge created");
        assert_eq!(mesh.face_count(), 0, "the two-vert branch makes no face");
        assert_eq!(
            out.edges().len(),
            1,
            "the new edge is reported in edges.out"
        );
        assert!(out.faces().is_empty(), "faces.out stays empty");
        assert!(
            mesh.query_edge_exists(a, b).is_some(),
            "the two verts are joined"
        );
        mesh.validate_topology();
    }

    #[test]
    fn already_edged_pair_reuses_edge() {
        // §4 / §11 — two verts already joined: the no-duplicate guarantee reuses
        // the edge, the mesh gains nothing, but edges.out still names it.
        let mut mesh = LoopMesh::new();
        let a = mesh.create_vertex(Vec3::new(0.0, 0.0, 0.0));
        let b = mesh.create_vertex(Vec3::new(1.0, 0.0, 0.0));
        let existing = mesh.create_edge([a, b], EdgeCreateFlags::NO_DUPLICATE);

        let out = mesh.contextual_create(&[a.into(), b.into()], ContextualCreateParams::default());

        assert_eq!(mesh.edge_count(), 1, "no parallel edge minted");
        assert_eq!(out.edges(), &[existing], "the reused edge is reported");
        mesh.validate_topology();
    }

    #[test]
    fn isolated_vert_closes_chain_and_fills() {
        // §5 → §6 — an open 3-edge chain (v0..v3) plus one free vert v4:
        // totv == tote + 2 (5 == 3 + 2). The scan folds v4 in with two edges,
        // closing a pentagon that §6 caps with one face.
        let mut mesh = LoopMesh::new();
        let v0 = mesh.create_vertex(Vec3::new(0.0, 0.0, 0.0));
        let v1 = mesh.create_vertex(Vec3::new(1.0, 0.0, 0.0));
        let v2 = mesh.create_vertex(Vec3::new(1.0, 1.0, 0.0));
        let v3 = mesh.create_vertex(Vec3::new(0.0, 1.0, 0.0));
        let v4 = mesh.create_vertex(Vec3::new(-0.5, 0.5, 0.0));
        let e0 = mesh.create_edge([v0, v1], EdgeCreateFlags::NO_DUPLICATE);
        let e1 = mesh.create_edge([v1, v2], EdgeCreateFlags::NO_DUPLICATE);
        let e2 = mesh.create_edge([v2, v3], EdgeCreateFlags::NO_DUPLICATE);

        let geom = [
            v0.into(),
            v1.into(),
            v2.into(),
            v3.into(),
            v4.into(),
            e0.into(),
            e1.into(),
            e2.into(),
        ];
        let out = mesh.contextual_create(&geom, ContextualCreateParams::default());

        assert_eq!(
            mesh.edge_count(),
            5,
            "two closure edges added to the three chain edges"
        );
        assert!(
            mesh.query_edge_exists(v4, v0).is_some(),
            "free vert wired to one endpoint"
        );
        assert!(
            mesh.query_edge_exists(v4, v3).is_some(),
            "free vert wired to the other endpoint"
        );
        assert_eq!(out.faces().len(), 1, "the closed pentagon caps to one face");
        assert_eq!(mesh.face_len(out.faces()[0]), 5, "a pentagon cap");
        assert_eq!(mesh.face_count(), 1);
        mesh.validate_topology();
    }

    #[test]
    fn closed_loop_fills_ngon() {
        // §6 — a closed pentagon wire loop caps to one n-gon; no vert or edge
        // created (the loop is reused).
        let mut mesh = LoopMesh::new();
        let verts = ring_verts(&mut mesh, 5, 1.0);
        let loop_edges: Vec<EdgeKey> = (0..5)
            .map(|i| {
                mesh.create_edge(
                    [verts[i], verts[(i + 1) % 5]],
                    EdgeCreateFlags::NO_DUPLICATE,
                )
            })
            .collect();
        let geom: Vec<GeomKey> = loop_edges.iter().map(|&e| e.into()).collect();

        let out = mesh.contextual_create(&geom, ContextualCreateParams::default());

        assert_eq!(out.faces().len(), 1, "closed loop caps to one n-gon");
        assert_eq!(mesh.vertex_count(), 5, "no vertex created");
        assert_eq!(mesh.edge_count(), 5, "no edge created (loop reused)");
        assert_eq!(mesh.face_count(), 1);
        assert_eq!(
            mesh.face_len(out.faces()[0]),
            5,
            "the cap spans all five corners"
        );
        mesh.validate_topology();
    }

    #[test]
    fn open_chain_prepare_bridges_then_fills() {
        // §6 — a single open 3-edge chain (no free vert, so §5 declines): the
        // edge-net prepare pre-pass bridges its two ends, then the fill caps the
        // closed quad. Contextual create fills it where bare edge-net fill would
        // not.
        let mut mesh = LoopMesh::new();
        let v0 = mesh.create_vertex(Vec3::new(0.0, 0.0, 0.0));
        let v1 = mesh.create_vertex(Vec3::new(1.0, 0.0, 0.0));
        let v2 = mesh.create_vertex(Vec3::new(1.0, 1.0, 0.0));
        let v3 = mesh.create_vertex(Vec3::new(0.0, 1.0, 0.0));
        let chain: Vec<GeomKey> = [
            mesh.create_edge([v0, v1], EdgeCreateFlags::NO_DUPLICATE),
            mesh.create_edge([v1, v2], EdgeCreateFlags::NO_DUPLICATE),
            mesh.create_edge([v2, v3], EdgeCreateFlags::NO_DUPLICATE),
        ]
        .iter()
        .map(|&e| e.into())
        .collect();

        let out = mesh.contextual_create(&chain, ContextualCreateParams::default());

        assert_eq!(
            out.faces().len(),
            1,
            "the prepare-bridged chain caps to one face"
        );
        assert_eq!(mesh.edge_count(), 4, "one bridge edge added by prepare");
        assert!(
            mesh.query_edge_exists(v0, v3).is_some(),
            "the chain ends are bridged"
        );
        assert_eq!(mesh.face_len(out.faces()[0]), 4, "a quad cap");
        mesh.validate_topology();
    }

    fn build_two_quads(mesh: &mut LoopMesh) -> Vec<EdgeKey> {
        let v0 = mesh.create_vertex(Vec3::new(0.0, 0.0, 0.0));
        let v1 = mesh.create_vertex(Vec3::new(1.0, 0.0, 0.0));
        let v2 = mesh.create_vertex(Vec3::new(2.0, 0.0, 0.0));
        let v3 = mesh.create_vertex(Vec3::new(0.0, 1.0, 0.0));
        let v4 = mesh.create_vertex(Vec3::new(1.0, 1.0, 0.0));
        let v5 = mesh.create_vertex(Vec3::new(2.0, 1.0, 0.0));
        mesh.face_create_verts(&[v0, v1, v4, v3], FaceCreateFlags::NO_DUPLICATE);
        mesh.face_create_verts(&[v1, v2, v5, v4], FaceCreateFlags::NO_DUPLICATE);
        [(v0, v1), (v1, v2), (v2, v5), (v5, v4), (v4, v3), (v3, v0)]
            .iter()
            .map(|&(a, b)| mesh.query_edge_exists(a, b).unwrap())
            .collect()
    }

    #[test]
    fn edgenet_declines_on_overlap_so_edgeloop_fill_is_reached() {
        // The load-bearing routing pin for §8: the enclosing hexagon of the
        // two-quad region overlaps the already-faced surface, so §6 edge-net fill
        // must **decline** (its minimal-cycle walk is blocked by the faced edges)
        // and §8 edgeloop fill must succeed — proven here on independent meshes so
        // the two sub-op calls don't share state.
        let mut net_mesh = LoopMesh::new();
        let net_ring = build_two_quads(&mut net_mesh);
        let net = net_mesh.edgenet_fill(
            &net_ring,
            &EdgenetFillParams {
                mat_nr: 0,
                use_smooth: false,
                sides: usize::MAX,
            },
        );
        assert!(
            net.is_empty(),
            "§6 edge-net fill declines on the overlapping ring"
        );

        let mut loop_mesh = LoopMesh::new();
        let loop_ring = build_two_quads(&mut loop_mesh);
        let filled = loop_mesh.edgeloop_fill(&loop_ring, &EdgeloopFillParams::default());
        assert_eq!(filled.faces().len(), 1, "§8 edgeloop fill caps the ring");
    }

    #[test]
    fn edge_loop_around_surface_edgeloop_fills_shadow_ngon() {
        // §6 declines / §8 fills — two adjacent coplanar quads share the interior
        // edge v1-v4; the six *outer* boundary edges form an enclosing hexagon
        // that overlaps the already-faced two-quad region. Edge-net fill (§6)
        // declines on that overlap, the cascade falls through §7, and edgeloop
        // fill (§8) caps the ring with one shadow n-gon. No vert / edge created;
        // +1 face.
        let mut mesh = LoopMesh::new();
        let outer_edges = build_two_quads(&mut mesh);
        assert_eq!(mesh.edge_count(), 7, "two quads share one interior edge");
        assert_eq!(mesh.face_count(), 2);

        // The six outer boundary edges (the hexagon); the interior v1-v4 is left
        // unselected.
        let geom: Vec<GeomKey> = outer_edges.iter().map(|&e| e.into()).collect();

        let out = mesh.contextual_create(&geom, ContextualCreateParams::default());

        assert_eq!(
            out.faces().len(),
            1,
            "§8 edgeloop fill caps the ring with one n-gon"
        );
        assert_eq!(
            mesh.face_len(out.faces()[0]),
            6,
            "the shadow cap spans the hexagon"
        );
        assert_eq!(mesh.vertex_count(), 6, "no vertex created");
        assert_eq!(mesh.edge_count(), 7, "no edge created (the ring is reused)");
        assert_eq!(
            mesh.face_count(),
            3,
            "the shadow n-gon is added over the two quads"
        );
        mesh.validate_topology();
    }

    #[test]
    fn single_face_is_noop() {
        // §7 / §11 — dissolve runs even on a lone face, finds no selected
        // neighbour to merge with, produces nothing, and the cascade ends a
        // no-op. The mesh is unchanged.
        let mut mesh = LoopMesh::new();
        let verts = ring_verts(&mut mesh, 4, 1.0);
        let face = mesh.face_create_verts(&verts, FaceCreateFlags::NO_DUPLICATE);

        let out = mesh.contextual_create(&[face.into()], ContextualCreateParams::default());

        assert!(out.is_empty(), "single-face dispatch is a no-op");
        assert_eq!(mesh.vertex_count(), 4, "mesh unchanged: verts");
        assert_eq!(mesh.edge_count(), 4, "mesh unchanged: edges");
        assert_eq!(
            mesh.face_count(),
            1,
            "mesh unchanged: the one face survives"
        );
        mesh.validate_topology();
    }

    #[test]
    fn vert_cloud_stamps_caller_material_and_smooth() {
        // §10 — a loose five-vert coplanar cloud caps to one n-gon with five
        // boundary edges, stamped with the caller's material / smooth.
        let mut mesh = LoopMesh::new();
        let verts = ring_verts(&mut mesh, 5, 1.0);
        let geom: Vec<GeomKey> = verts.iter().map(|&v| v.into()).collect();

        let out = mesh.contextual_create(
            &geom,
            ContextualCreateParams {
                mat_nr: 6,
                use_smooth: true,
            },
        );

        assert_eq!(out.faces().len(), 1, "the cloud caps to one n-gon");
        let cap = out.faces()[0];
        assert_eq!(mesh.face_len(cap), 5, "a pentagon over all five verts");
        assert_eq!(mesh.vertex_count(), 5, "no vertex created");
        assert_eq!(mesh.edge_count(), 5, "five boundary edges created");
        assert_eq!(mesh.face_count(), 1);
        assert_eq!(mesh.face_material_index(cap), 6, "caller material stamped");
        assert!(mesh.is_face_smooth(cap), "caller smooth stamped");
        mesh.validate_topology();
    }

    #[test]
    fn vert_cloud_zero_stamp_is_default_and_flat() {
        // §10 — the zero contrast that makes the stamp pin meaningful: mat_nr 0 /
        // use_smooth false → default material, flat.
        let mut mesh = LoopMesh::new();
        let verts = ring_verts(&mut mesh, 5, 1.0);
        let geom: Vec<GeomKey> = verts.iter().map(|&v| v.into()).collect();

        let out = mesh.contextual_create(
            &geom,
            ContextualCreateParams {
                mat_nr: 0,
                use_smooth: false,
            },
        );

        assert_eq!(out.faces().len(), 1);
        let cap = out.faces()[0];
        assert_eq!(mesh.face_material_index(cap), 0, "default material slot 0");
        assert!(!mesh.is_face_smooth(cap), "default cap is flat");
        assert_eq!(mesh.edge_count(), 5);
        mesh.validate_topology();
    }

    fn face_vertex_cycle(mesh: &LoopMesh, face: FaceKey) -> Vec<VertexKey> {
        mesh.iter_face_loops(face)
            .map(|corner| mesh.loop_vertex(corner))
            .collect()
    }

    #[test]
    fn free_cloud_winds_clockwise_about_reference_normal() {
        // §10.1 — an asymmetric cloud with no picking ties: a = p0 (farthest
        // from c), b = p3, a_opp = p2, b_opp = p1, so
        // nor = (p0 − p2) × (p3 − p1) = −Z. §10.2 sorts clockwise about −Z
        // from p0: p0, p1, p2, p3. §10.3 builds the face from s[n−1] in sorted
        // order, closing edge first, so the face normal is −nor = +Z.
        let mut mesh = LoopMesh::new();
        let p0 = mesh.create_vertex(Vec3::new(3.0, 0.0, 0.0));
        let p1 = mesh.create_vertex(Vec3::new(0.0, 1.0, 0.0));
        let p2 = mesh.create_vertex(Vec3::new(-1.0, 0.0, 0.0));
        let p3 = mesh.create_vertex(Vec3::new(0.0, -2.0, 0.0));

        // Listed out of sorted order: the sort, not `geom`, decides the ring.
        let out = mesh.contextual_create(
            &[p2.into(), p0.into(), p3.into(), p1.into()],
            ContextualCreateParams::default(),
        );

        let cap = out.faces()[0];
        assert_eq!(
            face_vertex_cycle(&mesh, cap),
            vec![p3, p0, p1, p2],
            "face starts at s[n-1] and follows the sort"
        );
        assert!(mesh.face_normal(cap).z > 0.99, "face normal is −nor = +Z");
        let edge_order: Vec<[VertexKey; 2]> = mesh
            .edge_keys()
            .into_iter()
            .map(|edge| mesh.edge_vertices(edge))
            .collect();
        assert_eq!(
            edge_order,
            vec![[p3, p0], [p0, p1], [p1, p2], [p2, p3]],
            "ring edges minted closing edge first, each from s[i-1]"
        );
        mesh.validate_topology();
    }

    #[test]
    fn free_pentagon_cloud_winds_against_its_listing() {
        // §10.3 worked example — five verts listed counter-clockwise on the unit
        // circle; the reference picks give nor = +Z and the cap runs
        // 0° → 288° → 216° → 144° → 72°, face normal −Z.
        let mut mesh = LoopMesh::new();
        let verts = ring_verts(&mut mesh, 5, 1.0);
        let geom: Vec<GeomKey> = verts.iter().map(|&v| v.into()).collect();

        let out = mesh.contextual_create(&geom, ContextualCreateParams::default());

        let cap = out.faces()[0];
        assert!(mesh.face_normal(cap).z < -0.99, "face normal is −Z");
        let cycle = face_vertex_cycle(&mesh, cap);
        let start = cycle.iter().position(|&v| v == verts[0]).unwrap();
        let from_zero: Vec<VertexKey> = (0..5).map(|i| cycle[(start + i) % 5]).collect();
        assert_eq!(
            from_zero,
            vec![verts[0], verts[4], verts[3], verts[2], verts[1]]
        );
        mesh.validate_topology();
    }

    #[test]
    fn side_vert_tie_goes_to_earliest_in_input_order() {
        // §10.1 — the kite's centroid is exactly the origin, so `(−1, ±1)` tie
        // exactly for `side_vert` and the earlier one in `geom` wins. Listing
        // them in the other order flips the reference normal, so the cap.
        let build = |plus_first: bool| {
            let mut mesh = LoopMesh::new();
            let far = mesh.create_vertex(Vec3::new(3.0, 0.0, 0.0));
            let plus = mesh.create_vertex(Vec3::new(-1.0, 1.0, 0.0));
            let minus = mesh.create_vertex(Vec3::new(-1.0, -1.0, 0.0));
            let back = mesh.create_vertex(Vec3::new(-1.0, 0.0, 0.0));
            let geom: Vec<GeomKey> = if plus_first {
                vec![far.into(), plus.into(), minus.into(), back.into()]
            } else {
                vec![far.into(), minus.into(), plus.into(), back.into()]
            };
            let out = mesh.contextual_create(&geom, ContextualCreateParams::default());
            let cap = out.faces()[0];
            mesh.validate_topology();
            (
                face_vertex_cycle(&mesh, cap),
                mesh.face_normal(cap),
                [far, plus, minus, back],
            )
        };

        // +y first: reference normal +Z, clockwise sort far, minus, back, plus.
        let (cycle, normal, [far, plus, minus, back]) = build(true);
        assert_eq!(cycle, vec![plus, far, minus, back]);
        assert!(normal.z < -0.99, "face normal is −Z");

        // −y first: reference normal −Z, sort far, plus, back, minus.
        let (cycle, normal, [far, plus, minus, back]) = build(false);
        assert_eq!(cycle, vec![minus, far, plus, back]);
        assert!(normal.z > 0.99, "face normal is +Z");
    }

    #[test]
    fn centroid_vert_keys_pi_over_three() {
        // §10.2 — a vert on the centroid has a zero in-plane offset and keys
        // π/3, after `far_vert` (0) and before `minus` (3π/4). Reference normal
        // is +Z (`plus` wins the exact `side_vert` tie), so `plus` keys 5π/4.
        assert_eq!(
            super::cloud_clockwise_key(Vec3::X, Vec3::ZERO, Vec3::Z),
            2.0 * 0.5f32.asin()
        );
        assert_eq!(
            super::cloud_clockwise_key(Vec3::X, Vec3::X * 2.0, Vec3::Z),
            0.0
        );

        let mut mesh = LoopMesh::new();
        let far = mesh.create_vertex(Vec3::new(2.0, 0.0, 0.0));
        let plus = mesh.create_vertex(Vec3::new(-1.0, 1.0, 0.0));
        let minus = mesh.create_vertex(Vec3::new(-1.0, -1.0, 0.0));
        let centre = mesh.create_vertex(Vec3::ZERO);
        let out = mesh.contextual_create(
            &[far.into(), plus.into(), minus.into(), centre.into()],
            ContextualCreateParams::default(),
        );

        let cap = out.faces()[0];
        assert_eq!(
            face_vertex_cycle(&mesh, cap),
            vec![plus, far, centre, minus]
        );
        mesh.validate_topology();
    }

    /// A unit quad `0(0,0) 1(1,0) 2(1,1) 3(0,1)` plus loose verts `4(2.3,-0.2)`
    /// and `5(2.0,1.4)`. The cloud `{1, 2, 4, 5}` sorts to `s = 4, 1, 2, 5`, so
    /// ring edge `e_2` is the quad's edge `1–2`, its sorted direction `1 → 2`.
    fn attached_cloud(quad_runs_one_to_two: bool) -> (LoopMesh, [VertexKey; 6]) {
        let mut mesh = LoopMesh::new();
        let corners = [
            Vec3::new(0.0, 0.0, 0.0),
            Vec3::new(1.0, 0.0, 0.0),
            Vec3::new(1.0, 1.0, 0.0),
            Vec3::new(0.0, 1.0, 0.0),
            Vec3::new(2.3, -0.2, 0.0),
            Vec3::new(2.0, 1.4, 0.0),
        ];
        let v = corners.map(|position| mesh.create_vertex(position));
        let quad = if quad_runs_one_to_two {
            [v[0], v[1], v[2], v[3]]
        } else {
            [v[0], v[3], v[2], v[1]]
        };
        mesh.face_create_verts(&quad, FaceCreateFlags::NO_DUPLICATE);
        (mesh, v)
    }

    fn cloud_cap(mesh: &mut LoopMesh, cloud: [VertexKey; 4]) -> Vec<VertexKey> {
        let geom: Vec<GeomKey> = cloud.iter().map(|&vertex| vertex.into()).collect();
        let out = mesh.contextual_create(&geom, ContextualCreateParams::default());
        assert_eq!(out.faces().len(), 1, "the cloud caps to one n-gon");
        mesh.validate_topology();
        face_vertex_cycle(mesh, out.faces()[0])
    }

    #[test]
    fn attached_cloud_with_vote_reverses_cap() {
        // §10.3 — the quad runs `1 → 2`, the sorted direction of `e_2`: one
        // `with`, no `against`, so the cap is `s[0], s[n−1], …, s[1]`.
        let (mut mesh, v) = attached_cloud(true);
        let cycle = cloud_cap(&mut mesh, [v[1], v[2], v[4], v[5]]);
        assert_eq!(cycle, vec![v[4], v[5], v[2], v[1]], "reversed sort");
        assert_eq!(mesh.edge_count(), 7, "the quad's edge 1–2 is reused");
    }

    #[test]
    fn attached_cloud_against_vote_keeps_sorted_cap() {
        // §10.3 — the quad runs `2 → 1`: one `against`, so the sorted cycle
        // from `s[n−1]` stands.
        let (mut mesh, v) = attached_cloud(false);
        let cycle = cloud_cap(&mut mesh, [v[1], v[2], v[4], v[5]]);
        assert_eq!(cycle, vec![v[5], v[4], v[1], v[2]], "sorted cycle");
    }

    #[test]
    fn attached_cloud_tied_vote_keeps_sorted_cap() {
        // §10.3 — the quad votes `with` on `e_2`; a triangle running `1 → 4`
        // votes `against` on `e_1` (sorted `4 → 1`). A tie keeps the sort.
        let (mut mesh, v) = attached_cloud(true);
        let below = mesh.create_vertex(Vec3::new(1.5, -1.0, 0.0));
        mesh.face_create_verts(&[v[1], v[4], below], FaceCreateFlags::NO_DUPLICATE);
        let cycle = cloud_cap(&mut mesh, [v[1], v[2], v[4], v[5]]);
        assert_eq!(cycle, vec![v[5], v[4], v[1], v[2]], "sorted cycle");
    }

    #[test]
    fn attached_cloud_corner_takes_incoming_side_donor() {
        // §10 step 3 — the tied-vote cap `5, 4, 1, 2` has the triangle across side
        // `4 → 1` and the quad across `1 → 2`. Vertex 1 is not its first corner, so
        // the incoming side's triangle supplies it. Vertex 5 has no donor.
        const QUAD: usize = 0;
        const TRIANGLE: usize = 1;
        const CALLER_MATERIAL: i32 = 7;
        let mut fixture = distinct_corner_mesh(
            &[
                [0.0, 0.0, 0.0],
                [1.0, 0.0, 0.0],
                [1.0, 1.0, 0.0],
                [0.0, 1.0, 0.0],
                [2.3, -0.2, 0.0],
                [2.0, 1.4, 0.0],
                [1.5, -1.0, 0.0],
            ],
            &[&[0, 1, 2, 3], &[1, 4, 6]],
            &[],
        );
        let geom = [1, 2, 4, 5].map(|vertex: usize| GeomKey::from(fixture.verts[vertex]));

        let out = fixture.mesh.contextual_create(
            &geom,
            ContextualCreateParams {
                mat_nr: CALLER_MATERIAL,
                use_smooth: false,
            },
        );

        let cap = out.faces()[0];
        let cap_verts = [5, 4, 1, 2];
        assert_eq!(
            face_vertex_cycle(&fixture.mesh, cap),
            cap_verts.map(|vertex| fixture.verts[vertex])
        );
        assert_eq!(
            fixture.face_data(cap, &cap_verts),
            (
                CALLER_MATERIAL,
                vec![
                    0,
                    corner_id(TRIANGLE, 4),
                    corner_id(TRIANGLE, 1),
                    corner_id(QUAD, 2)
                ]
            )
        );
        fixture.mesh.validate_topology();
    }

    #[test]
    fn three_verts_make_triangle() {
        // §11 — the minimal cloud: three loose verts fall through to §10 and
        // make a triangle.
        let mut mesh = LoopMesh::new();
        let a = mesh.create_vertex(Vec3::new(0.0, 0.0, 0.0));
        let b = mesh.create_vertex(Vec3::new(1.0, 0.0, 0.0));
        let c = mesh.create_vertex(Vec3::new(0.5, 1.0, 0.0));

        let out = mesh.contextual_create(
            &[a.into(), b.into(), c.into()],
            ContextualCreateParams::default(),
        );

        assert_eq!(out.faces().len(), 1, "three verts cap to one triangle");
        assert_eq!(mesh.face_len(out.faces()[0]), 3);
        assert_eq!(mesh.edge_count(), 3, "three boundary edges");
        mesh.validate_topology();
    }

    #[test]
    fn zero_or_one_vert_is_noop() {
        // §11 — no branch precondition matches zero or one selected vert.
        let mut mesh = LoopMesh::new();
        let out_empty = mesh.contextual_create(&[], ContextualCreateParams::default());
        assert!(out_empty.is_empty(), "empty selection is a no-op");

        let a = mesh.create_vertex(Vec3::new(0.0, 0.0, 0.0));
        let out_one = mesh.contextual_create(&[a.into()], ContextualCreateParams::default());
        assert!(out_one.is_empty(), "one vert is a no-op");
        assert_eq!(mesh.vertex_count(), 1);
        assert_eq!(mesh.edge_count(), 0);
        assert_eq!(mesh.face_count(), 0);
        mesh.validate_topology();
    }

    /// §6 — prepare seeds its chain at the earliest edge in storage order, so the
    /// bridge runs `0 → 3` although the selection lists the far end first.
    #[test]
    fn prepare_takes_the_net_in_storage_order() {
        let mut mesh = LoopMesh::new();
        let verts = [(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)]
            .map(|(x, y)| mesh.create_vertex(Vec3::new(x, y, 0.0)));
        let wires = [(0, 1), (1, 2), (2, 3)].map(|(from, to)| {
            mesh.create_edge([verts[from], verts[to]], EdgeCreateFlags::NO_DUPLICATE)
        });
        let geom: Vec<GeomKey> = wires.iter().rev().map(|&edge| edge.into()).collect();

        let out = mesh.contextual_create(&geom, ContextualCreateParams::default());

        assert_eq!(out.faces().len(), 1);
        assert_eq!(
            face_vertex_cycle(&mesh, out.faces()[0]),
            [1, 2, 3, 0].map(|index| verts[index])
        );
        let bridge = mesh.query_edge_exists(verts[0], verts[3]).unwrap();
        assert_eq!(mesh.edge_vertices(bridge), [verts[0], verts[3]]);
        mesh.validate_topology();
    }

    /// §7 — the merged face takes its material, winding and first corner from the
    /// region's earliest face in storage order. The two quads wind against each
    /// other and the selection lists the later one first.
    #[test]
    fn dissolve_takes_the_faces_in_storage_order() {
        let mut mesh = LoopMesh::new();
        let verts = [
            (0.0, 0.0),
            (1.0, 0.0),
            (2.0, 0.0),
            (0.0, 1.0),
            (1.0, 1.0),
            (2.0, 1.0),
        ]
        .map(|(x, y)| mesh.create_vertex(Vec3::new(x, y, 0.0)));
        let [first, second] = [([0, 1, 4, 3], 1), ([4, 5, 2, 1], 2)].map(|(corners, material)| {
            let face = mesh.face_create_verts(
                &corners.map(|index: usize| verts[index]),
                FaceCreateFlags::NO_DUPLICATE,
            );
            mesh.set_face_material_index(face, material);
            face
        });

        let out = mesh.contextual_create(
            &[second.into(), first.into()],
            ContextualCreateParams::default(),
        );

        assert_eq!(out.faces().len(), 1);
        let merged = out.faces()[0];
        assert_eq!(
            face_vertex_cycle(&mesh, merged),
            [0, 1, 2, 5, 4, 3].map(|index| verts[index])
        );
        assert_eq!(mesh.face_material_index(merged), 1);
        mesh.validate_topology();
    }

    /// §8 — prepare's bridge `0-5` refills a freed slot ahead of every wire, so
    /// the loop's walk starts there although the bridge is the newest edge. The
    /// triangle on alternate corners makes edge-net fill refuse the hexagon.
    #[test]
    fn edgeloop_fill_takes_a_bridge_in_a_freed_slot_first() {
        let mut mesh = LoopMesh::new();
        let verts = ring_verts(&mut mesh, 6, 1.0);
        let doomed = mesh.create_edge([verts[1], verts[4]], EdgeCreateFlags::NO_DUPLICATE);
        mesh.face_create_verts(
            &[verts[0], verts[2], verts[4]],
            FaceCreateFlags::NO_DUPLICATE,
        );
        let wires = [(1, 0), (1, 2), (2, 3), (3, 4), (4, 5)].map(|(from, to)| {
            mesh.create_edge([verts[from], verts[to]], EdgeCreateFlags::NO_DUPLICATE)
        });
        mesh.edge_kill(doomed);
        let geom = wires.map(GeomKey::from);

        let out = mesh.contextual_create(&geom, ContextualCreateParams::default());

        let bridge = mesh.query_edge_exists(verts[0], verts[5]).unwrap();
        assert_eq!(bridge, doomed, "the bridge refills the freed slot");
        assert_eq!(mesh.edge_vertices(bridge), [verts[0], verts[5]]);
        assert_eq!(out.faces().len(), 1);
        assert_eq!(
            face_vertex_cycle(&mesh, out.faces()[0]),
            [5, 0, 1, 2, 3, 4].map(|index| verts[index])
        );
        mesh.validate_topology();
    }
}
