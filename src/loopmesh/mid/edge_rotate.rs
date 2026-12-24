use crate::loopmesh::*;

impl LoopMesh {
    /// Rotates an interior edge. The edge must be 2-manifold (exactly two
    /// loops on its radial cycle). The new diagonal connecting the "opposite"
    /// corners is created first, then the two faces sharing the edge are joined
    /// and their union is split along it.
    ///
    /// `ccw` controls which pair of corners becomes the new diagonal. The face on
    /// the edge's radial entry is stepped **forward** from the shared edge
    /// (`ccw=true`) or **backward** (`ccw=false`), and the other face gives its
    /// corner beside the edge's other end. On two faces that wind consistently
    /// that is the same step around both, so the pair does not depend on which
    /// face holds the entry. On two triangles the two directions coincide — a
    /// triangle pair has only one other diagonal.
    ///
    /// Two faces that wind against each other across the edge rotate too, and
    /// the two results wind against each other across the new edge.
    ///
    /// The new edge takes every attribute layer of the old one and every element
    /// flag except selection: it is always created unselected. Its key is never
    /// the old edge's, which is dead on return.
    ///
    /// Neither input face survives. The key of the face on the edge's radial
    /// entry is dead on return, and the other face's key names one of the two new
    /// faces. Read the new faces from the returned edge.
    ///
    /// Returns the new edge, or `None` with the mesh unchanged if the rotation is
    /// refused: an edge without exactly two loops on two different faces, faces
    /// that continue from one end of the edge to the same corner or offer no two
    /// distinct corners to connect, an edge already joining those corners, or a
    /// pair of faces that [`Self::faces_join_pair`] would not join for a reason
    /// other than their winding.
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

        let (corner_a, corner_b) = self.rotate_corner_pair(l_a, l_b, ccw)?;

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
        // before the new edge exists and before either face is reversed.
        let [donor_loop, absorbed_loop] =
            self.euler_join_doomed_loops_any_winding(donor, absorbed, edge)?;
        let opposite_wound = self.loop_vertex(donor_loop) == self.loop_vertex(absorbed_loop);

        // The new edge comes first, while `edge` is alive to be copied (§9, "The
        // new edge's data").
        let new_edge = self.create_edge([split_from, split_to], EdgeCreateFlags::NONE);
        self.edge_attribs
            .copy_into(new_edge.as_usize(), edge.as_usize());
        let mut copied_flags = self.edges.get(edge).eflags;
        copied_flags.remove(ElementFlags::SELECTED);
        self.edges.get_mut(new_edge).eflags = copied_flags;

        // §9, "Opposite-wound inputs": the absorbed face is reversed so that the
        // union winds as `J`. Its next loop then takes the place on `edge` (§8.6).
        let absorbed_loop = if opposite_wound {
            let arriving_loop = self.loop_next(absorbed_loop);
            self.euler_loop_reverse(absorbed);
            arriving_loop
        } else {
            absorbed_loop
        };
        let merged =
            self.faces_join_pair_at_loops(donor, absorbed, edge, [donor_loop, absorbed_loop]);
        // Neighbouring corners of the union would already be joined by an edge,
        // which was refused above, and the reuse lookup can only find `new_edge`.
        let (new_face, split_edge) = self
            .face_split_reusing(merged, split_from, split_to, true)
            .expect("the new diagonal's corners are not neighbours on the union");
        debug_assert_eq!(split_edge, new_edge);
        self.faces.get_mut(new_face).eflags = first_flags;
        self.faces.get_mut(merged).eflags = second_flags;

        if opposite_wound {
            // The kept half ends wound as the absorbed face was, so the copy of
            // `J`'s normal it stores is negated.
            self.euler_loop_reverse(merged);
            let flipped_normal = -self.faces.get(merged).normal;
            self.faces.get_mut(merged).normal = flipped_normal;
            if ccw {
                // The entry is the loop before the stored head, so stepping the
                // head on by one moves the entry on to the edge's other loop.
                if let Some(head) = self.edges.get(new_edge).radial_link {
                    self.edges.get_mut(new_edge).radial_link = Some(self.loop_radial_next(head));
                }
            }
        }
        Some(new_edge)
    }

    /// The corner each of the edge's two radial loops contributes to the new
    /// diagonal, the entry loop's first (§9, "Direction"), or `None` if the two
    /// faces fail the shape test of §9's "Refusals".
    ///
    /// The entry face's corner is the one just past the edge for a *forward*
    /// step (`ccw`) and the one just before it for a *backward* one. The other
    /// face's is its corner beside the edge's other end: the same step when the
    /// two faces wind consistently, the opposite one when they do not.
    fn rotate_corner_pair(
        &self,
        entry_loop: LoopKey,
        other_loop: LoopKey,
        ccw: bool,
    ) -> Option<(VertexKey, VertexKey)> {
        // The corners just before and just past the edge on one face, or `None`
        // for a face with fewer than three corners, which has none off the edge.
        let corners_beside = |edge_loop: LoopKey| -> Option<(VertexKey, VertexKey)> {
            let end_loop = self.loop_next(edge_loop);
            let past_loop = self.loop_next(end_loop);
            (past_loop != edge_loop).then(|| {
                (
                    self.loop_vertex(self.loop_prev(edge_loop)),
                    self.loop_vertex(past_loop),
                )
            })
        };
        // The entry loop runs from the edge's start to its end.
        let (entry_at_start, entry_at_end) = corners_beside(entry_loop)?;
        let (other_before, other_past) = corners_beside(other_loop)?;
        let opposite_wound = self.loop_vertex(entry_loop) == self.loop_vertex(other_loop);
        let (other_at_start, other_at_end) = if opposite_wound {
            (other_before, other_past)
        } else {
            (other_past, other_before)
        };

        if entry_at_start == other_at_start || entry_at_end == other_at_end {
            return None;
        }
        let (entry_corner, other_corner) = if ccw {
            (entry_at_end, other_at_start)
        } else {
            (entry_at_start, other_at_end)
        };
        (entry_corner != other_corner).then_some((entry_corner, other_corner))
    }

    /// Compute the corner pair the rotation of `edge` (with direction `ccw`)
    /// would connect — the endpoints of the "other diagonal" of the union
    /// quad, the corner of the face on the radial entry first. Returns `None` if
    /// the edge is not 2-manifold or its faces do not yield a well-defined
    /// diagonal, whichever way they wind. This is the read-only counterpart of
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
        self.rotate_corner_pair(l_a, l_b, ccw)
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
    /// edge. Two faces that wind consistently are stepped the same way, so the corner
    /// pair does not depend on which loop the radial walk yielded first. Building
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
    /// the union's handle and the new half start where the table says. Both carry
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
            let kept_half = faces.into_iter().find(|&face| face != new_half).unwrap();

            let corners = |mesh: &LoopMesh, face: FaceKey| -> Vec<usize> {
                mesh.face_vert_keys(face)
                    .iter()
                    .map(|vertex| verts.iter().position(|v| v == vertex).unwrap())
                    .collect()
            };
            assert_eq!(corners(&mesh, kept_half), kept_corners, "ccw={ccw}");
            assert_eq!(corners(&mesh, new_half), new_corners, "ccw={ccw}");
            for face in [kept_half, new_half] {
                assert_eq!(mesh.face_normal(face), first_normal, "ccw={ccw}");
            }
            assert_eq!(mesh.face_flags(new_half), first_flags, "ccw={ccw}");
            assert_eq!(mesh.face_flags(kept_half), second_flags, "ccw={ccw}");
            mesh.validate_topology();
        }
    }

    /// The corners of the face in each slot as indices into `verts`, from its
    /// first loop, or `None` for a free slot.
    fn corners_by_slot(mesh: &LoopMesh, verts: &[VertexKey]) -> Vec<Option<Vec<usize>>> {
        (0..mesh.faces.key_watermark())
            .map(|slot| {
                let face = FaceKey::from_usize(slot);
                mesh.faces.try_get(face)?;
                let corners = mesh.face_vert_keys(face);
                Some(
                    corners
                        .iter()
                        .map(|corner| verts.iter().position(|vertex| vertex == corner).unwrap())
                        .collect(),
                )
            })
            .collect()
    }

    /// §9, *Storage slots*: `t0` and `t1` sit in slots 1 and 2 behind another
    /// face, and `{0, 2}` and then `{1, 3}` rotate. Without a free slot the first
    /// union takes slot 3. With slot 0 freed beforehand it takes that one, and
    /// everything else stays the same.
    #[test]
    fn rotated_faces_take_the_slots_the_table_gives() {
        const OTHER: [usize; 3] = [4, 5, 6];
        const FIRST: [usize; 3] = [0, 1, 2];
        const SECOND: [usize; 3] = [0, 2, 3];
        const SECOND_OPPOSITE: [usize; 3] = [0, 3, 2];
        // After each rotation: the corners in slots 1, 2 and 3, and the slot of
        // the face on the new diagonal's radial entry.
        type Slots = ([Option<[usize; 3]>; 3], usize);
        let rows: [([usize; 3], bool, [Slots; 2]); 4] = [
            (
                SECOND,
                false,
                [
                    ([Some([2, 3, 1]), None, Some([3, 0, 1])], 1),
                    ([None, Some([2, 3, 0]), Some([1, 2, 0])], 3),
                ],
            ),
            (
                SECOND,
                true,
                [
                    ([Some([0, 1, 3]), None, Some([1, 2, 3])], 1),
                    ([None, Some([2, 3, 0]), Some([1, 2, 0])], 3),
                ],
            ),
            (
                SECOND_OPPOSITE,
                false,
                [
                    ([Some([0, 3, 1]), None, Some([3, 1, 2])], 1),
                    ([None, Some([0, 2, 3]), Some([1, 0, 2])], 3),
                ],
            ),
            (
                SECOND_OPPOSITE,
                true,
                [
                    ([Some([0, 1, 3]), None, Some([1, 3, 2])], 3),
                    ([Some([3, 0, 2]), Some([0, 2, 1]), None], 2),
                ],
            ),
        ];
        let mut observed = Vec::new();
        let mut expected = Vec::new();
        for (second_face, ccw, after) in rows {
            for slot_0_freed in [false, true] {
                let case = (second_face, ccw, slot_0_freed);
                let mut mesh = LoopMesh::new();
                let verts: Vec<VertexKey> = [
                    (0.0, 0.0),
                    (1.0, 0.0),
                    (1.0, 1.0),
                    (0.0, 1.0),
                    (5.0, 0.0),
                    (6.0, 0.0),
                    (6.0, 1.0),
                ]
                .iter()
                .map(|&(x, y)| mesh.create_vertex(Vec3::new(x, y, 0.0)))
                .collect();
                let [other, _, _] = [OTHER, FIRST, second_face].map(|corners| {
                    mesh.face_create_verts(&corners.map(|v| verts[v]), FaceCreateFlags::NONE)
                });
                if slot_0_freed {
                    mesh.face_kill(other);
                }
                for ([from, to], ([slot_1, slot_2, slot_3], entry_slot)) in
                    [[0, 2], [1, 3]].into_iter().zip(after)
                {
                    let edge = mesh.query_edge_exists(verts[from], verts[to]).unwrap();
                    let rotated = mesh.edge_rotate(edge, ccw).expect("two triangles");
                    mesh.validate_topology();
                    let entry_face = mesh.loop_face(mesh.edge_radial_entry(rotated).unwrap());
                    observed.push((case, corners_by_slot(&mesh, &verts), entry_face.as_usize()));
                    let (slots, entry_slot) = if slot_0_freed {
                        (vec![slot_3, slot_1, slot_2], entry_slot % 3)
                    } else {
                        (vec![Some(OTHER), slot_1, slot_2, slot_3], entry_slot)
                    };
                    let slots = slots
                        .into_iter()
                        .map(|corners| corners.map(|corners| corners.to_vec()))
                        .collect();
                    expected.push((case, slots, entry_slot));
                }
            }
        }
        assert_eq!(
            observed, expected,
            "((second face, ccw, slot 0 freed), corners by slot, entry's slot)"
        );
    }

    /// §9, *The faces' data*: both halves carry `J`'s layers, whatever the slots
    /// they take held before. Neither has an operator flag, not even one set on
    /// all three faces: a new face starts with none.
    #[test]
    fn rotated_faces_carry_nothing_of_the_faces_whose_slots_they_take() {
        const MARKED: u8 = 3;
        let observed = [false, true].map(|ccw| {
            let mut mesh = LoopMesh::new();
            let verts = [
                (0.0, 0.0),
                (1.0, 0.0),
                (1.0, 1.0),
                (0.0, 1.0),
                (5.0, 0.0),
                (6.0, 0.0),
                (6.0, 1.0),
            ]
            .map(|(x, y)| mesh.create_vertex(Vec3::new(x, y, 0.0)));
            let faces = [[4, 5, 6], [0, 1, 2], [0, 2, 3]].map(|corners| {
                mesh.face_create_verts(&corners.map(|v: usize| verts[v]), FaceCreateFlags::NONE)
            });
            let weight = mesh
                .register_face_attribute(ElementAttributeDesc::numeric(
                    AttributeKey::custom("weight"),
                    AttrType::I32,
                ))
                .unwrap();
            let label = mesh
                .register_face_attribute(ElementAttributeDesc::string(AttributeKey::custom(
                    "label",
                )))
                .unwrap();
            let family = mesh
                .register_face_sparse_family(SparseFamilyDesc::summing("groups"))
                .unwrap();
            let group = mesh
                .face_attribs_mut()
                .sparse_member(family, "group")
                .unwrap();
            let marks = mesh.push_face_op_flag_layer();
            for (face, (value, name)) in faces.into_iter().zip([(7, "dead"), (8, "t0"), (9, "t1")])
            {
                mesh.face_attribs_mut()
                    .set_i32(weight, face.as_usize(), value);
                mesh.face_attribs_mut()
                    .set_string(label, face.as_usize(), Some(name.to_string()));
                mesh.face_attribs_mut()
                    .set_sparse(group, face.as_usize(), value as f32);
                mesh.face_op_flag_set(marks, face, MARKED);
            }
            mesh.set_face_hidden(faces[0], true);
            mesh.face_kill(faces[0]);

            let shared = mesh.query_edge_exists(verts[0], verts[2]).unwrap();
            mesh.edge_rotate(shared, ccw).expect("two triangles");

            let halves: Vec<_> = mesh
                .face_keys()
                .into_iter()
                .map(|face| {
                    let layers = mesh.face_attribs();
                    (
                        layers.get_i32(weight, face.as_usize()),
                        layers
                            .get_string(label, face.as_usize())
                            .map(|name| name.to_string()),
                        layers.sparse_row(family, face.as_usize()).to_vec(),
                        mesh.face_flags(face),
                        mesh.face_op_flag_test(marks, face, MARKED),
                    )
                })
                .collect();
            mesh.pop_face_op_flag_layer(marks);
            halves
        });
        let expected = [(9, "t1"), (8, "t0")].map(|(value, name)| {
            vec![
                (
                    Some(value),
                    Some(name.to_string()),
                    vec![(0, value as f32)],
                    ElementFlags::NONE,
                    false
                );
                2
            ]
        });
        assert_eq!(
            observed, expected,
            "(weight, label, sparse row, flags, operator flag) of each half, ccw false then true"
        );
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

    /// One output face of an opposite-wound rotation. `corner_sources` holds
    /// each corner's layer value, `10 * face + vertex` over the input faces.
    #[derive(Debug, PartialEq)]
    struct RotatedHalf {
        corners: Vec<usize>,
        corner_sources: Vec<i32>,
        flags: ElementFlags,
        normal: Vec3,
        material: i32,
    }

    /// §9's *Opposite-wound inputs* table: `t0 = [0, 1, 2]` then
    /// `t1 = [0, 3, 2]` on `e = {0, 2}`, so both loops on `e` start at 2 and
    /// `t1` holds the entry. Vertex 3 is lifted, so the two stored normals are
    /// not parallel and neither half's is its own geometric one.
    ///
    /// Faces `X` and `Y` join `t0` on `{1, 2}`, a side of the kept half either
    /// way. The join seats the union there as the entry, after `Y`, and the kept
    /// half's reversal must hold that place in the cycle (§8.6): detaching and
    /// re-appending its loop would read kept, `Y`, `X`.
    #[test]
    fn opposite_wound_pair_follows_the_table_for_both_directions() {
        let mut expected = Vec::new();
        let observed = [false, true].map(|ccw| {
            let mut mesh = LoopMesh::new();
            let verts = [
                Vec3::new(0.0, 0.0, 0.0),
                Vec3::new(1.0, 0.0, 0.0),
                Vec3::new(1.0, 1.0, 0.0),
                Vec3::new(0.0, 1.0, 0.5),
            ]
            .map(|position| mesh.create_vertex(position));
            let [t0, t1] = [[0, 1, 2], [0, 3, 2]].map(|corners| {
                mesh.face_create_verts(&corners.map(|v| verts[v]), FaceCreateFlags::NONE)
            });
            let [face_x, face_y] = [1.0, 2.0].map(|height| {
                let apex = mesh.create_vertex(Vec3::new(2.0, 0.5, height));
                mesh.face_create_verts(&[verts[1], verts[2], apex], FaceCreateFlags::NONE)
            });
            let side = mesh.query_edge_exists(verts[1], verts[2]).unwrap();
            assert_eq!(mesh.edge_face_keys(side), [face_y, t0, face_x]);
            mesh.calc_face_normals();
            mesh.set_face_smooth(t0, true);
            mesh.set_face_hidden(t1, true);
            mesh.set_face_material_index(t0, 3);
            mesh.set_face_material_index(t1, 4);
            let source = mesh
                .register_loop_attribute(ElementAttributeDesc::numeric(
                    AttributeKey::custom("source"),
                    AttrType::I32,
                ))
                .unwrap();
            let vertex_index = |vertex: VertexKey| verts.iter().position(|&v| v == vertex).unwrap();
            for (face_index, face) in [t0, t1].into_iter().enumerate() {
                for corner in mesh.face_loop_keys(face) {
                    let value =
                        10 * face_index as i32 + vertex_index(mesh.loop_vertex(corner)) as i32;
                    mesh.loop_attribs_mut()
                        .set_i32(source, corner.as_usize(), value);
                }
            }
            let shared = mesh.query_edge_exists(verts[0], verts[2]).unwrap();
            assert_eq!(mesh.loop_face(mesh.edge_radial_entry(shared).unwrap()), t1);
            let [n0, n1] = [t0, t1].map(|face| mesh.face_normal(face));
            assert!(n0.cross(n1).length() > 0.2, "the pair is folded");
            let [flags_0, flags_1] = [t0, t1].map(|face| mesh.face_flags(face));

            // The kept half, the new half, whether the kept one holds the new
            // diagonal's radial entry, and the radial walk of `{1, 2}`.
            expected.push(Some(if ccw {
                (
                    RotatedHalf {
                        corners: vec![1, 3, 2],
                        corner_sources: vec![1, 13, 12],
                        flags: flags_1,
                        normal: -n0,
                        material: 3,
                    },
                    RotatedHalf {
                        corners: vec![0, 1, 3],
                        corner_sources: vec![0, 1, 13],
                        flags: flags_0,
                        normal: n0,
                        material: 3,
                    },
                    true,
                    vec!["kept", "X", "Y"],
                )
            } else {
                (
                    RotatedHalf {
                        corners: vec![3, 1, 2],
                        corner_sources: vec![13, 1, 2],
                        flags: flags_0,
                        normal: -n1,
                        material: 4,
                    },
                    RotatedHalf {
                        corners: vec![0, 3, 1],
                        corner_sources: vec![10, 13, 1],
                        flags: flags_1,
                        normal: n1,
                        material: 4,
                    },
                    false,
                    vec!["kept", "X", "Y"],
                )
            }));

            let rotated = mesh.edge_rotate(shared, ccw);
            mesh.validate_topology();
            rotated.map(|new_edge| {
                // The new half takes the slot of the face off the entry.
                let new_half = t0;
                let faces = mesh.edge_face_keys(new_edge);
                assert_eq!(faces.len(), 2);
                assert!(faces.contains(&new_half));
                let kept = faces.into_iter().find(|&face| face != new_half).unwrap();
                let describe = |face: FaceKey| {
                    let loops = mesh.face_loop_keys(face);
                    RotatedHalf {
                        corners: loops
                            .iter()
                            .map(|&corner| vertex_index(mesh.loop_vertex(corner)))
                            .collect(),
                        corner_sources: loops
                            .iter()
                            .map(|&corner| {
                                mesh.loop_attribs()
                                    .get_i32(source, corner.as_usize())
                                    .unwrap()
                            })
                            .collect(),
                        flags: mesh.face_flags(face),
                        normal: mesh.face_normal(face),
                        material: mesh.face_material_index(face),
                    }
                };
                let entry_face = mesh.loop_face(mesh.edge_radial_entry(new_edge).unwrap());
                let side_walk: Vec<&str> = mesh
                    .edge_face_keys(side)
                    .iter()
                    .map(|&face| match face {
                        _ if face == kept => "kept",
                        _ if face == face_x => "X",
                        _ if face == face_y => "Y",
                        _ => "other",
                    })
                    .collect();
                (
                    describe(kept),
                    describe(new_half),
                    entry_face == kept,
                    side_walk,
                )
            })
        });
        assert_eq!(
            observed.as_slice(),
            expected,
            "(kept half, new half, kept half holds the entry, walk of 1-2), ccw false then true"
        );
    }

    /// §9, *Direction*: the new diagonal's ends sit beside different ends of
    /// the edge however the faces wind. Quads `[0, 1, 2, 3]` and
    /// `[1, 2, 5, 4]` both run 1 → 2, and the second holds the entry. The
    /// preview names the entry face's corner first; the edge is stored from
    /// `J`'s corner, the entry face's only for a backward step.
    #[test]
    fn opposite_wound_quads_connect_corners_beside_different_ends() {
        let observed = [false, true].map(|ccw| {
            let mut mesh = LoopMesh::new();
            let verts = [
                Vec3::new(0.0, 0.0, 0.0),
                Vec3::new(1.0, 0.0, 0.0),
                Vec3::new(1.0, 1.0, 0.0),
                Vec3::new(0.0, 1.0, 0.0),
                Vec3::new(2.0, 0.0, 0.0),
                Vec3::new(2.0, 1.0, 0.0),
            ]
            .map(|position| mesh.create_vertex(position));
            for corners in [[0, 1, 2, 3], [1, 2, 5, 4]] {
                mesh.face_create_verts(&corners.map(|v| verts[v]), FaceCreateFlags::NONE);
            }
            let shared = mesh.query_edge_exists(verts[1], verts[2]).unwrap();
            let vertex_index = |vertex: VertexKey| verts.iter().position(|&v| v == vertex).unwrap();
            let preview = mesh
                .edge_rotate_diagonal(shared, ccw)
                .map(|(entry, other)| [entry, other].map(vertex_index));
            let rotated = mesh.edge_rotate(shared, ccw);
            mesh.validate_topology();
            let stored = rotated.map(|new_edge| mesh.edge_vertices(new_edge).map(vertex_index));
            (preview, stored)
        });
        assert_eq!(
            observed,
            [(Some([4, 3]), Some([4, 3])), (Some([5, 0]), Some([0, 5])),],
            "(preview, stored endpoints), ccw false then true"
        );
    }

    /// Every refusal returns `None` with the edge count, the disk cycles, the
    /// faces' windings and the clean edge and loop indices as they were,
    /// whichever step refuses.
    #[test]
    fn refused_rotation_leaves_the_mesh_untouched() {
        // Each row: the faces, and an extra wire edge if there is one. The
        // edge to rotate is always 0–1.
        let rows: [(&str, &[&[usize]], Option<[usize; 2]>); 7] = [
            ("boundary edge", &[&[0, 1, 2]], None),
            (
                "opposite-wound pair, diagonal already joined",
                &[&[0, 1, 2], &[0, 1, 3]],
                Some([2, 3]),
            ),
            // Both faces of the next two rows continue from 0 to 3, so they
            // share that edge too. Each has a direction whose corners no edge
            // joins.
            (
                "faces on the same next corner",
                &[&[0, 1, 2, 3], &[1, 0, 3, 4, 5]],
                None,
            ),
            (
                "opposite-wound faces on the same next corner",
                &[&[0, 1, 2, 3], &[0, 1, 5, 4, 3]],
                None,
            ),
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
                let face_keys: Vec<FaceKey> = faces
                    .iter()
                    .map(|corners| {
                        let corners: Vec<VertexKey> =
                            corners.iter().map(|&corner| verts[corner]).collect();
                        mesh.face_create_verts(&corners, FaceCreateFlags::NONE)
                    })
                    .collect();
                if let Some([start, end]) = wire {
                    mesh.create_edge([verts[start], verts[end]], EdgeCreateFlags::NONE);
                }
                let shared = mesh.query_edge_exists(verts[0], verts[1]).unwrap();
                mesh.all_indices_ensure();
                let topology = |mesh: &LoopMesh| {
                    let disks: Vec<Vec<EdgeKey>> = verts
                        .iter()
                        .map(|&vertex| mesh.iter_disk_edges(vertex).collect())
                        .collect();
                    let windings: Vec<Vec<VertexKey>> = face_keys
                        .iter()
                        .map(|&face| mesh.face_vert_keys(face).to_vec())
                        .collect();
                    (mesh.edge_count(), disks, windings)
                };
                let before = topology(&mesh);

                assert_eq!(mesh.edge_rotate(shared, ccw), None, "{name}, ccw={ccw}");
                assert_eq!(mesh.face_count(), faces.len(), "{name}, ccw={ccw}");
                assert_eq!(topology(&mesh), before, "{name}, ccw={ccw}");
                assert!(!mesh.is_edges_index_dirty(), "{name}, ccw={ccw}");
                assert!(!mesh.is_loops_index_dirty(), "{name}, ccw={ccw}");
                mesh.validate_topology();
            }
        }
    }
}
