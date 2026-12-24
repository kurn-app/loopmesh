use crate::loopmesh::*;

impl LoopMesh {
    /// Rotates an interior edge. The edge must be 2-manifold (exactly two
    /// loops on its radial cycle). The new diagonal connecting the "opposite"
    /// corners is created first, then the two faces sharing the edge are joined
    /// and their union is split along it.
    ///
    /// `ccw` controls which pair of corners becomes the new diagonal: the new
    /// edge joins the corner reached by stepping **forward** around *each* of the
    /// two faces from the shared edge (`ccw=true`), or **backward** around each
    /// (`ccw=false`). Both faces are stepped the same way, so the pair is a
    /// property of the faces' winding and does not depend on which radial loop
    /// the walk happened to yield first. On two triangles the two directions
    /// coincide — a triangle pair has only one other diagonal.
    ///
    /// The new edge takes every attribute layer of the old one and every element
    /// flag except selection: it is always created unselected. Its key is never
    /// the old edge's, which is dead on return.
    ///
    /// Returns the new edge, or `None` with the mesh unchanged if the rotation is
    /// refused: an edge without exactly two loops on two different faces, faces
    /// that offer no two distinct corners to connect, an edge already joining
    /// those corners, or a pair of faces that [`Self::faces_join_pair`] does not
    /// join.
    pub fn edge_rotate(&mut self, edge: EdgeKey, ccw: bool) -> Option<EdgeKey> {
        // Precondition: exactly two loops on the radial cycle.
        let radial: Vec<LoopKey> = self.edge_radial_iter(edge).collect();
        if radial.len() != 2 {
            return None;
        }
        let l_a = radial[0];
        let l_b = radial[1];
        let f_a = self.loops.get(l_a).face;
        let f_b = self.loops.get(l_b).face;
        if f_a == f_b {
            return None;
        }

        let (corner_a, corner_b) = self.rotate_corner_pair(edge, l_a, l_b, ccw)?;

        // Refuse if the diagonal already exists (would create a duplicate edge).
        if self.query_edge_exists(corner_a, corner_b).is_some() {
            return None;
        }

        // The join is the *composed* one
        // (`RADIAL_EDGE_STRUCTURE.md` §9's "Face join"), not the raw Euler
        // primitive: the merged face is a construction, so the surviving
        // perimeter edges take its loop as their radial entry. Substituting the
        // Euler join reaches the same topology with different radial entries —
        // observable at radial ≥ 3.
        //
        // `RADIAL_EDGE_STRUCTURE.md` §9, "Edge rotate": the join's first face
        // `J` (whose per-face data and stored normal the union copies) is the
        // entry face for a backward step and the other face for a forward one.
        // The split runs from `J`'s new-diagonal corner to the other face's, so
        // the union's handle keeps the run from `J`'s corner; `corner_a` is the
        // entry loop's corner, so a forward step swaps the pair.
        let (donor, absorbed) = if ccw { (f_b, f_a) } else { (f_a, f_b) };
        let (split_from, split_to) = if ccw {
            (corner_b, corner_a)
        } else {
            (corner_a, corner_b)
        };
        // Both halves keep `J`'s normal and per-face data from the join and
        // the split, but each input face's own element flags come back: `J`'s
        // on the new half (the one on the new diagonal's radial entry), the
        // other face's on the half that keeps the union's handle.
        let first_flags = self.faces.get(donor).eflags;
        let second_flags = self.faces.get(absorbed).eflags;
        // The join's refusals are the last ones left, so they are settled here,
        // before the new edge exists.
        let doomed_loops = self.euler_join_doomed_loops(donor, absorbed, edge)?;

        // The new edge comes first, while `edge` is alive to be copied (§9, "The
        // new edge's data").
        let new_edge = self.create_edge([split_from, split_to], EdgeCreateFlags::NONE);
        self.edge_attribs
            .copy_into(new_edge.as_usize(), edge.as_usize());
        let mut copied_flags = self.edges.get(edge).eflags;
        copied_flags.remove(ElementFlags::SELECTED);
        self.edges.get_mut(new_edge).eflags = copied_flags;

        let merged = self.faces_join_pair_at_loops(donor, absorbed, edge, doomed_loops);
        // Neighbouring corners of the union would already be joined by an edge,
        // which was refused above, and the reuse lookup can only find `new_edge`.
        let (new_face, split_edge) = self
            .face_split_reusing(merged, split_from, split_to, true)
            .expect("the new diagonal's corners are not neighbours on the union");
        debug_assert_eq!(split_edge, new_edge);
        self.faces.get_mut(new_face).eflags = first_flags;
        self.faces.get_mut(merged).eflags = second_flags;
        Some(new_edge)
    }

    /// The corner each of the edge's two radial loops contributes to the new
    /// diagonal. From a loop on the shared edge, stepping *forward* around its
    /// face lands on the corner just past the edge (the loop two steps on);
    /// stepping *backward* lands on the corner just before it (the previous
    /// loop). Applied identically to both loops, so swapping the two loops only
    /// swaps the returned pair — never the diagonal it names.
    fn rotate_corner_pair(
        &self,
        edge: EdgeKey,
        l_a: LoopKey,
        l_b: LoopKey,
        ccw: bool,
    ) -> Option<(VertexKey, VertexKey)> {
        let [v1, v2] = self.edges.get(edge).vertices;
        let corner_of = |l: LoopKey| -> Option<VertexKey> {
            let links = self.loops.get(l).face_loop_links;
            let corner_loop = if ccw {
                self.loops.get(links.next).face_loop_links.next
            } else {
                links.prev
            };
            let corner = self.loops.get(corner_loop).vertex;
            // A face with fewer than three corners has no off-edge corner to
            // rotate onto.
            (corner != v1 && corner != v2).then_some(corner)
        };
        let corner_a = corner_of(l_a)?;
        let corner_b = corner_of(l_b)?;
        if corner_a == corner_b {
            return None;
        }
        Some((corner_a, corner_b))
    }

    /// Compute the corner pair the rotation of `edge` (with direction `ccw`)
    /// would connect — the endpoints of the "other diagonal" of the union
    /// quad. Returns `None` if the edge is not 2-manifold or the geometry does
    /// not yield a well-defined diagonal. This is the read-only counterpart of
    /// the corner selection inside [`Self::edge_rotate`], exposed so the
    /// rotate-edges operator can run its eligibility guards without committing
    /// the surgery.
    pub(crate) fn edge_rotate_diagonal(
        &self,
        edge: EdgeKey,
        ccw: bool,
    ) -> Option<(VertexKey, VertexKey)> {
        let mut radial = self.edge_radial_iter(edge);
        let l_a = radial.next()?;
        let l_b = radial.next()?;
        if radial.next().is_some() {
            return None;
        }
        if self.loops.get(l_a).face == self.loops.get(l_b).face {
            return None;
        }
        self.rotate_corner_pair(edge, l_a, l_b, ccw)
    }
}

#[cfg(test)]
mod tests {
    use crate::loopmesh::*;

    /// Two quads sharing `v1–v2`. `second_face_first` swaps the order the faces are
    /// created in, which swaps which of the shared edge's two loops is its radial
    /// entry — and so which loop a radial walk yields first.
    fn two_quads(second_face_first: bool) -> (LoopMesh, EdgeKey, [VertexKey; 6]) {
        let mut mesh = LoopMesh::new();
        let v0 = mesh.create_vertex(Vec3::new(0.0, 0.0, 0.0));
        let v1 = mesh.create_vertex(Vec3::new(1.0, 0.0, 0.0));
        let v2 = mesh.create_vertex(Vec3::new(1.0, 1.0, 0.0));
        let v3 = mesh.create_vertex(Vec3::new(0.0, 1.0, 0.0));
        let v4 = mesh.create_vertex(Vec3::new(2.0, 0.0, 0.0));
        let v5 = mesh.create_vertex(Vec3::new(2.0, 1.0, 0.0));

        let e01 = mesh.create_edge([v0, v1], EdgeCreateFlags::NONE);
        let shared = mesh.create_edge([v1, v2], EdgeCreateFlags::NONE);
        let e23 = mesh.create_edge([v2, v3], EdgeCreateFlags::NONE);
        let e30 = mesh.create_edge([v3, v0], EdgeCreateFlags::NONE);
        let e14 = mesh.create_edge([v1, v4], EdgeCreateFlags::NONE);
        let e45 = mesh.create_edge([v4, v5], EdgeCreateFlags::NONE);
        let e52 = mesh.create_edge([v5, v2], EdgeCreateFlags::NONE);

        // Left quad crosses the shared edge v1 -> v2; right quad crosses it v2 -> v1.
        let mut left = |mesh: &mut LoopMesh| {
            mesh.face_create(
                &[v0, v1, v2, v3],
                &[e01, shared, e23, e30],
                FaceCreateFlags::NONE,
            );
        };
        let mut right = |mesh: &mut LoopMesh| {
            mesh.face_create(
                &[v1, v4, v5, v2],
                &[e14, e45, e52, shared],
                FaceCreateFlags::NONE,
            );
        };
        if second_face_first {
            right(&mut mesh);
            left(&mut mesh);
        } else {
            left(&mut mesh);
            right(&mut mesh);
        }
        (mesh, shared, [v0, v1, v2, v3, v4, v5])
    }

    fn endpoints(mesh: &LoopMesh, edge: EdgeKey) -> [VertexKey; 2] {
        let [a, b] = mesh.edge_vertices(edge);
        if a.as_usize() <= b.as_usize() {
            [a, b]
        } else {
            [b, a]
        }
    }

    /// RADIAL_EDGE_STRUCTURE.md §9 / ROTATE_EDGES.md §1: the direction flag steps
    /// *forward* (ccw) or *backward* (cw) around **each** adjacent face from the shared
    /// edge. Both faces are stepped the same way, so the corner pair is a property of
    /// the faces' winding — not of which loop the radial walk yielded first. Building
    /// the two quads in either order re-seats the shared edge's radial entry onto the
    /// other face's loop; the rotation must still land on the same diagonal.
    #[test]
    fn rotation_lands_the_same_diagonal_whichever_face_was_built_first() {
        for ccw in [true, false] {
            let mut landed: Vec<[usize; 2]> = Vec::new();
            for second_face_first in [false, true] {
                let (mut mesh, shared, [v0, _v1, _v2, v3, v4, v5]) = two_quads(second_face_first);
                let expected = if ccw { [v3, v4] } else { [v0, v5] };
                let new_edge = mesh.edge_rotate(shared, ccw).expect("manifold quad pair");
                let got = endpoints(&mesh, new_edge);
                assert_eq!(
                    got.map(|v| v.as_usize()),
                    {
                        let mut e = expected.map(|v| v.as_usize());
                        e.sort();
                        e
                    },
                    "ccw={ccw}, second_face_first={second_face_first}",
                );
                landed.push(got.map(|v| v.as_usize()));
                mesh.validate_topology();
            }
            assert_eq!(landed[0], landed[1]);
        }
    }

    /// The two directions connect **different** corner pairs on a quad union — the flag
    /// is part of the operator's identity (§9, "Direction and guards"). The read-only
    /// [`LoopMesh::edge_rotate_diagonal`] must agree with what the surgery commits.
    #[test]
    fn ccw_and_cw_name_different_diagonals_and_the_preview_agrees() {
        let (mut mesh, shared, [v0, _v1, _v2, v3, v4, v5]) = two_quads(false);

        let preview_ccw = mesh.edge_rotate_diagonal(shared, true).expect("2-manifold");
        let preview_cw = mesh
            .edge_rotate_diagonal(shared, false)
            .expect("2-manifold");
        assert_ne!(preview_ccw, preview_cw);

        let mut sorted = |(a, b): (VertexKey, VertexKey)| {
            let mut pair = [a.as_usize(), b.as_usize()];
            pair.sort();
            pair
        };
        let mut expect_ccw = [v3.as_usize(), v4.as_usize()];
        expect_ccw.sort();
        let mut expect_cw = [v0.as_usize(), v5.as_usize()];
        expect_cw.sort();
        assert_eq!(sorted(preview_ccw), expect_ccw);
        assert_eq!(sorted(preview_cw), expect_cw);

        let new_edge = mesh.edge_rotate(shared, true).expect("manifold quad pair");
        assert_eq!(
            endpoints(&mesh, new_edge).map(|v| v.as_usize()),
            expect_ccw,
            "the committed rotation lands where the preview said it would",
        );
    }

    /// A triangle pair has only one other diagonal, so both directions name it — the
    /// forward and backward steps meet at the same apex.
    #[test]
    fn triangle_pair_has_one_diagonal_for_both_directions() {
        let mut mesh = LoopMesh::new();
        let a = mesh.create_vertex(Vec3::new(0.0, 0.0, 0.0));
        let b = mesh.create_vertex(Vec3::new(1.0, 0.0, 0.0));
        let c = mesh.create_vertex(Vec3::new(1.0, 1.0, 0.0));
        let d = mesh.create_vertex(Vec3::new(0.0, 1.0, 0.0));

        let ab = mesh.create_edge([a, b], EdgeCreateFlags::NONE);
        let bc = mesh.create_edge([b, c], EdgeCreateFlags::NONE);
        let ca = mesh.create_edge([c, a], EdgeCreateFlags::NONE);
        let cd = mesh.create_edge([c, d], EdgeCreateFlags::NONE);
        let da = mesh.create_edge([d, a], EdgeCreateFlags::NONE);
        mesh.face_create(&[a, b, c], &[ab, bc, ca], FaceCreateFlags::NONE);
        mesh.face_create(&[a, c, d], &[ca, cd, da], FaceCreateFlags::NONE);

        let ccw = mesh.edge_rotate_diagonal(ca, true).expect("2-manifold");
        let cw = mesh.edge_rotate_diagonal(ca, false).expect("2-manifold");
        let normalise = |(x, y): (VertexKey, VertexKey)| {
            let mut pair = [x.as_usize(), y.as_usize()];
            pair.sort();
            pair
        };
        assert_eq!(normalise(ccw), normalise(cw));
        let mut expected = [b.as_usize(), d.as_usize()];
        expected.sort();
        assert_eq!(normalise(ccw), expected);
    }

    /// `RADIAL_EDGE_STRUCTURE.md` §9's "Edge rotate" worked example:
    /// `t0 = [0, 1, 2]` then `t1 = [0, 2, 3]` on `e = {0, 2}`, so `t1` holds
    /// the entry. The join's first face `J` is `t1` for `ccw = false` and `t0`
    /// for `ccw = true`; the split runs from `J`'s corner, so the half keeping
    /// `J`'s handle and the new half start where the table says. Both carry
    /// `J`'s stored normal unrecomputed (vertex 3 is lifted so the two
    /// triangles' normals differ); the new half, which holds the new
    /// diagonal's radial entry, takes `J`'s element flags and the kept half
    /// the other face's.
    #[test]
    fn rotation_follows_the_worked_example_for_both_directions() {
        for ccw in [false, true] {
            let mut mesh = LoopMesh::new();
            let positions = [
                Vec3::new(0.0, 0.0, 0.0),
                Vec3::new(1.0, 0.0, 0.0),
                Vec3::new(1.0, 1.0, 0.0),
                Vec3::new(0.0, 1.0, 0.5),
            ];
            let verts: Vec<VertexKey> = positions.iter().map(|&p| mesh.create_vertex(p)).collect();
            let edge = |mesh: &mut LoopMesh, a: usize, b: usize| {
                mesh.create_edge([verts[a], verts[b]], EdgeCreateFlags::NO_DUPLICATE)
            };
            let (e01, e12, e20) = (
                edge(&mut mesh, 0, 1),
                edge(&mut mesh, 1, 2),
                edge(&mut mesh, 2, 0),
            );
            let (e23, e30) = (edge(&mut mesh, 2, 3), edge(&mut mesh, 3, 0));
            let t0 = mesh.face_create(
                &[verts[0], verts[1], verts[2]],
                &[e01, e12, e20],
                FaceCreateFlags::NONE,
            );
            let t1 = mesh.face_create(
                &[verts[0], verts[2], verts[3]],
                &[e20, e23, e30],
                FaceCreateFlags::NONE,
            );
            mesh.calc_face_normals();
            mesh.set_face_smooth(t0, true);
            mesh.set_face_hidden(t1, true);
            assert_eq!(mesh.loop_face(mesh.edge_radial_entry(e20).unwrap()), t1);
            assert!(mesh.face_normal(t0).angle_between(mesh.face_normal(t1)) > 0.2);

            let (first, second) = if ccw { (t0, t1) } else { (t1, t0) };
            let first_normal = mesh.face_normal(first);
            let first_flags = mesh.face_flags(first);
            let second_flags = mesh.face_flags(second);
            let (kept_corners, new_corners) = if ccw {
                ([1, 2, 3], [0, 1, 3])
            } else {
                ([3, 0, 1], [2, 3, 1])
            };

            let new_edge = mesh.edge_rotate(e20, ccw).expect("manifold triangle pair");
            let new_half = mesh.loop_face(mesh.edge_radial_entry(new_edge).unwrap());
            let faces = mesh.edge_face_keys(new_edge);
            assert_eq!(faces.len(), 2);
            assert!(faces.contains(&first), "the union keeps J's handle");
            assert_ne!(new_half, first);

            let corners = |mesh: &LoopMesh, face: FaceKey| -> Vec<usize> {
                mesh.face_vert_keys(face)
                    .iter()
                    .map(|vertex| verts.iter().position(|v| v == vertex).unwrap())
                    .collect()
            };
            assert_eq!(corners(&mesh, first), kept_corners, "ccw={ccw}");
            assert_eq!(corners(&mesh, new_half), new_corners, "ccw={ccw}");
            for face in [first, new_half] {
                assert_eq!(mesh.face_normal(face), first_normal, "ccw={ccw}");
            }
            assert_eq!(mesh.face_flags(new_half), first_flags, "ccw={ccw}");
            assert_eq!(mesh.face_flags(first), second_flags, "ccw={ccw}");
            mesh.validate_topology();
        }
    }

    /// The four layers the data tests put on an edge: seam, sharp, crease and
    /// a named integer.
    type EdgeLayers = (bool, bool, f32, i32);

    fn edge_layers(mesh: &LoopMesh, weight: ElementAttributeKey, edge: EdgeKey) -> EdgeLayers {
        (
            mesh.edge_seam(edge),
            mesh.edge_sharp(edge),
            mesh.edge_crease(edge),
            mesh.edge_attribs()
                .get_i32(weight, edge.as_usize())
                .expect("an i32 layer"),
        )
    }

    /// §9, *The new edge's data*: every edge layer is copied from the rotated
    /// edge, and the union's perimeter edges keep their own.
    #[test]
    fn rotated_edge_passes_every_layer_to_its_replacement() {
        let observed = [false, true].map(|ccw| {
            let (mut mesh, shared, _) = two_quads(false);
            let perimeter: Vec<EdgeKey> = mesh
                .edge_keys()
                .into_iter()
                .filter(|&edge| edge != shared)
                .collect();
            let weight = mesh
                .register_edge_attribute(ElementAttributeDesc::numeric(
                    AttributeKey::custom("weight"),
                    AttrType::I32,
                ))
                .unwrap();
            mesh.set_edge_seam(shared, true);
            mesh.set_edge_sharp(shared, true);
            mesh.set_edge_crease(shared, 0.75);
            mesh.edge_attribs_mut()
                .set_i32(weight, shared.as_usize(), 7);

            let new_edge = mesh.edge_rotate(shared, ccw).expect("manifold quad pair");
            mesh.validate_topology();
            for edge in perimeter {
                assert_eq!(edge_layers(&mesh, weight, edge), (false, false, 0.0, 0));
            }
            edge_layers(&mesh, weight, new_edge)
        });
        assert_eq!(
            observed,
            [(true, true, 0.75, 7); 2],
            "(seam, sharp, crease, weight) on the new edge, ccw false then true"
        );
    }

    /// §9, *The new edge's data*: every flag is copied except selection.
    #[test]
    fn rotated_edge_passes_every_flag_but_selection_to_its_replacement() {
        let copied = ElementFlags::HIDDEN
            | ElementFlags::SMOOTH
            | ElementFlags::TAG0
            | ElementFlags::TAG1
            | ElementFlags::TAG2;
        let observed = [false, true].map(|ccw| {
            let (mut mesh, shared, _) = two_quads(false);
            mesh.edges.get_mut(shared).eflags = copied | ElementFlags::SELECTED;
            let new_edge = mesh.edge_rotate(shared, ccw).expect("manifold quad pair");
            mesh.edges.get(new_edge).eflags
        });
        assert_eq!(observed, [copied; 2], "ccw false then true");
    }

    /// §9: the new edge is created from `J`'s corner to `K`'s, while the old
    /// edge still holds its storage slot. The right quad was built second, so
    /// it is `J` for a backward step and `K` for a forward one.
    #[test]
    fn replacement_is_stored_from_the_first_faces_corner_in_a_slot_of_its_own() {
        let observed = [false, true].map(|ccw| {
            let (mut mesh, shared, [v0, _, _, v3, v4, v5]) = two_quads(false);
            let new_edge = mesh.edge_rotate(shared, ccw).expect("manifold quad pair");
            let expected = if ccw { [v3, v4] } else { [v5, v0] };
            (
                mesh.edges.get(new_edge).vertices == expected,
                new_edge != shared,
            )
        });
        assert_eq!(
            observed,
            [(true, true); 2],
            "(stored endpoints in order, a key of its own), ccw false then true"
        );
    }

    /// Every refusal returns `None` with the edge count, the disk cycles and
    /// the clean edge index as they were, whichever step refuses.
    #[test]
    fn refused_rotation_leaves_the_edges_untouched() {
        // Each row: the faces, and an extra wire edge if there is one. The
        // edge to rotate is always 0–1.
        let rows: [(&str, &[&[usize]], Option<[usize; 2]>); 5] = [
            ("boundary edge", &[&[0, 1, 2]], None),
            ("opposite-wound pair", &[&[0, 1, 2], &[0, 1, 3]], None),
            (
                "diagonal already joined",
                &[&[0, 1, 2], &[1, 0, 3]],
                Some([2, 3]),
            ),
            (
                "both faces on the same corners",
                &[&[0, 1, 2], &[1, 0, 2]],
                None,
            ),
            // Vertices 2, 3 and 4 lie on both faces, off the shared edge, and
            // no edge joins either pair of corners.
            (
                "faces that meet again",
                &[&[0, 1, 2, 3, 4, 5], &[1, 0, 6, 10, 2, 7, 3, 8, 4, 9]],
                None,
            ),
        ];
        for (name, faces, wire) in rows {
            for ccw in [false, true] {
                let mut mesh = LoopMesh::new();
                let verts: Vec<VertexKey> = (0..11)
                    .map(|index| {
                        let angle = index as f32 * 0.5;
                        mesh.create_vertex(Vec3::new(angle.cos(), angle.sin(), 0.0))
                    })
                    .collect();
                for corners in faces {
                    let corners: Vec<VertexKey> =
                        corners.iter().map(|&corner| verts[corner]).collect();
                    mesh.face_create_verts(&corners, FaceCreateFlags::NONE);
                }
                if let Some([start, end]) = wire {
                    mesh.create_edge([verts[start], verts[end]], EdgeCreateFlags::NONE);
                }
                let shared = mesh.query_edge_exists(verts[0], verts[1]).unwrap();
                mesh.all_indices_ensure();
                let edges_and_disks = |mesh: &LoopMesh| {
                    let disks: Vec<Vec<EdgeKey>> = verts
                        .iter()
                        .map(|&vertex| mesh.iter_disk_edges(vertex).collect())
                        .collect();
                    (mesh.edge_count(), disks)
                };
                let before = edges_and_disks(&mesh);

                assert_eq!(mesh.edge_rotate(shared, ccw), None, "{name}, ccw={ccw}");
                assert_eq!(edges_and_disks(&mesh), before, "{name}, ccw={ccw}");
                assert!(!mesh.is_edges_index_dirty(), "{name}, ccw={ccw}");
                assert_eq!(mesh.face_count(), faces.len(), "{name}, ccw={ccw}");
                mesh.validate_topology();
            }
        }
    }
}
