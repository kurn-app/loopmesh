use smallvec::SmallVec;

use crate::loopmesh::math::lerp_one_term;
use crate::loopmesh::*;

impl LoopMesh {
    /// Parameterized edge split. Splits `edge` at a vertex positioned at
    /// `lerp(near_vertex.pos, far_endpoint.pos, fac)`, where `fac == 0`
    /// places the new vertex on top of `near_vertex` and `fac == 1` on
    /// top of the far endpoint. Returns `(new_vertex, new_edge)` — same
    /// shape as the underlying SEMV call.
    pub fn edge_split(
        &mut self,
        edge: EdgeKey,
        near_vertex: VertexKey,
        fac: f32,
    ) -> (VertexKey, EdgeKey) {
        let far = self
            .edges
            .get(edge)
            .other_vertex(near_vertex)
            .expect("near_vertex must belong to edge");
        let p_near = self.vertex_position(near_vertex);
        let p_far = self.vertex_position(far);

        // Pre-SEMV loop-attrib snapshot. For each loop on `edge`'s radial,
        // record (l, l.face_loop_links.next, is_at_near_side). SEMV inserts
        // a new loop between l and l.next in the face cycle — that's the
        // loop we need to interpolate, sourced from the original `l` and
        // `l_next`. Skipped entirely if no loop attribs are registered
        // (zero-cost fast path for the common case).
        let do_loop_interp = !self.loop_attribs.is_empty();
        let mut loop_snap: SmallVec<[(LoopKey, LoopKey, bool); 4]> = SmallVec::new();
        if do_loop_interp {
            let mut it = self.radial_loops(edge);
            while let Some(l) = it.next(self) {
                let lref = self.loops.get(l);
                let l_next = lref.face_loop_links.next;
                let is_at_near = lref.vertex == near_vertex;
                loop_snap.push((l, l_next, is_at_near));
            }
        }

        let (v_new, e_new) = self.euler_split_edge_make_vert(near_vertex, edge);
        self.set_vertex_position(v_new, lerp_one_term(p_near, p_far, fac));

        // v_new takes the vertex-pair blend of near/far at `fac`; e_new copies
        // the split edge's data.
        self.interpolate_vertex_pair(v_new, near_vertex, far, fac);
        self.edge_attribs
            .copy_into(e_new.as_usize(), edge.as_usize());

        // Post-SEMV loop interp. SEMV inserts a new loop at v_new between
        // each snapshotted `l` and its `l_next`. The new loop is reachable
        // as `l.face_loop_links.next` after SEMV runs. When `l` sits at
        // near_vertex, the new loop is `fac` of the way from `l` toward
        // `l_next`, so weights are (1-fac, l), (fac, l_next). When `l` sits
        // at far, the weights reverse.
        if do_loop_interp {
            for (l, l_next, is_at_near) in loop_snap {
                let l_new = self.loops.get(l).face_loop_links.next;
                let (w_l, w_next) = if is_at_near {
                    (1.0 - fac, fac)
                } else {
                    (fac, 1.0 - fac)
                };
                let src = [(w_l, l.as_usize()), (w_next, l_next.as_usize())];
                self.loop_attribs.interpolate_into(l_new.as_usize(), &src);
            }
        }

        (v_new, e_new)
    }

    /// Uniformly subdivides `edge` into `numcuts + 1` segments, returning the
    /// `numcuts` new vertices in order from `near_vertex` toward the far
    /// endpoint of `edge`.
    ///
    /// `numcuts == 0` returns an empty Vec. `numcuts == 1` returns a single
    /// midpoint.
    pub fn edge_split_n(
        &mut self,
        edge: EdgeKey,
        near_vertex: VertexKey,
        numcuts: u32,
    ) -> Vec<VertexKey> {
        let mut out = Vec::with_capacity(numcuts as usize);
        // After each SEMV with `current_near` as tail: `edge` (= current_edge)
        // still spans (far, new_vertex), so we keep splitting it but re-anchor
        // the named near vertex to the freshly created vertex so subsequent
        // `fac` values continue to march toward `far`.
        let mut current_edge = edge;
        let mut current_near = near_vertex;
        for i in 0..numcuts {
            // Remaining segment from current_near→far has (numcuts - i + 1)
            // sub-segments; the next cut sits 1/(numcuts - i + 1) of the way.
            let fac = 1.0_f32 / (numcuts as f32 - i as f32 + 1.0);
            let (v_new, _e_new) = self.edge_split(current_edge, current_near, fac);
            out.push(v_new);
            current_near = v_new;
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use crate::loopmesh::*;
    use glam::Vec3;

    const NEAR_ROW: [(u32, f32); 2] = [(0, 0.0), (1, 0.5)];
    const FAR_ROW: [(u32, f32); 2] = [(2, 0.0), (3, 0.75)];

    struct Split {
        vertex_row: Vec<(u32, f32)>,
        mask: f32,
        label: Option<String>,
        corner_row: Vec<(u32, f32)>,
    }

    /// Split a triangle's `v0 -> v1` edge at `factor`, `v0` near. Both
    /// endpoints' deform rows hold a member at zero, the far endpoint's dense
    /// `mask` is infinite, and the corners at the endpoints carry rows in an
    /// ordinary loop family. A string `label`, which no blend writes, names
    /// each endpoint.
    fn split_at(factor: f32) -> Split {
        let mut mesh = LoopMesh::new();
        let v0 = mesh.create_vertex(Vec3::ZERO);
        let v1 = mesh.create_vertex(Vec3::X);
        let v2 = mesh.create_vertex(Vec3::Y);
        let e0 = mesh.create_edge([v0, v1], EdgeCreateFlags::NONE);
        let e1 = mesh.create_edge([v1, v2], EdgeCreateFlags::NONE);
        let e2 = mesh.create_edge([v2, v0], EdgeCreateFlags::NONE);
        let face = mesh.face_create(&[v0, v1, v2], &[e0, e1, e2], FaceCreateFlags::NONE);

        let deform = mesh
            .register_vertex_sparse_family(SparseFamilyDesc::deform())
            .unwrap();
        let mask = mesh
            .register_vertex_attribute(ElementAttributeDesc::numeric("mask", AttrType::F32))
            .unwrap();
        let corners = mesh
            .register_loop_sparse_family(SparseFamilyDesc::summing("corners"))
            .unwrap();
        let label = mesh
            .register_vertex_attribute(ElementAttributeDesc::string("label"))
            .unwrap();
        for (vertex, name) in [(v0, "near"), (v1, "far")] {
            assert!(mesh.vertex_attribs_mut().set_string(
                label,
                vertex.as_usize(),
                Some(name.to_string())
            ));
        }
        for (vertex, row, mask_value) in [(v0, NEAR_ROW, 0.25), (v1, FAR_ROW, f32::INFINITY)] {
            for (index, value) in row {
                let member = SparseMember::new(deform, index);
                assert!(mesh
                    .vertex_attribs_mut()
                    .set_sparse(member, vertex.as_usize(), value));
            }
            mesh.vertex_attribs_mut()
                .set_f32(mask, vertex.as_usize(), mask_value);
        }
        let face_loops: Vec<LoopKey> = mesh.iter_face_loops(face).collect();
        for corner in face_loops {
            let entries: &[(u32, f32)] = match mesh.loop_vertex(corner) {
                vertex if vertex == v0 => &[(0, 0.0), (4, 0.4)],
                vertex if vertex == v1 => &[(5, 0.5)],
                _ => &[],
            };
            for &(index, value) in entries {
                let member = SparseMember::new(corners, index);
                assert!(mesh
                    .loop_attribs_mut()
                    .set_sparse(member, corner.as_usize(), value));
            }
        }

        let (v_new, _) = mesh.edge_split(e0, v0, factor);

        let new_corner = mesh
            .iter_face_loops(face)
            .find(|&corner| mesh.loop_vertex(corner) == v_new)
            .unwrap();
        Split {
            vertex_row: mesh
                .vertex_attribs()
                .sparse_row(deform, v_new.as_usize())
                .to_vec(),
            mask: mesh
                .vertex_attribs()
                .get_f32(mask, v_new.as_usize())
                .unwrap(),
            label: mesh
                .vertex_attribs()
                .get_string(label, v_new.as_usize())
                .map(str::to_string),
            corner_row: mesh
                .loop_attribs()
                .sparse_row(corners, new_corner.as_usize())
                .to_vec(),
        }
    }

    #[test]
    fn edge_split_copies_the_endpoint_vertex_at_the_ends_of_its_range() {
        for factor in [0.0, -0.25] {
            let split = split_at(factor);
            assert_eq!(split.vertex_row, NEAR_ROW, "factor {factor}");
            // A blend would give 1 * 0.25 + 0 * inf = NaN.
            assert_eq!(split.mask, 0.25, "factor {factor}");
        }
        for factor in [1.0, 1.5] {
            let split = split_at(factor);
            assert_eq!(split.vertex_row, FAR_ROW, "factor {factor}");
            assert_eq!(split.mask, f32::INFINITY, "factor {factor}");
        }

        let split = split_at(0.5);
        assert_eq!(split.vertex_row, [(1, 0.25), (3, 0.375)]);
    }

    /// A layer no blend writes shows the ends copy outright: a blend at
    /// weights `(1, 0)` would leave the minted default.
    #[test]
    fn edge_split_copies_unblended_vertex_layers_only_at_the_ends() {
        assert_eq!(split_at(0.0).label.as_deref(), Some("near"));
        assert_eq!(split_at(1.0).label.as_deref(), Some("far"));
        assert_eq!(split_at(0.5).label, None);
    }

    #[test]
    fn edge_split_still_blends_corner_data_at_the_ends() {
        assert_eq!(split_at(0.0).corner_row, [(4, 0.4)]);
        assert_eq!(split_at(1.0).corner_row, [(5, 0.5)]);
        assert_eq!(split_at(0.5).corner_row, [(4, 0.2), (5, 0.25)]);
    }
}
