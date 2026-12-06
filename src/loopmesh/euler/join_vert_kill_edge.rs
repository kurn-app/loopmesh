use smallvec::SmallVec;

use crate::loopmesh::*;

/// Behaviour switches for [`LoopMesh::euler_join_vert_kill_edge_with`]
/// (`RADIAL_EDGE_STRUCTURE.md` §8.5).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct JoinVertKillEdgeFlags {
    /// Free `v_kill` at the end. When `false` it is left alive with no edges,
    /// for the caller to free.
    pub delete: bool,
    /// Before moving each edge `(v_kill, x)` onto `v_target`, look for an edge
    /// that already joins `v_target` and `x`, and splice the moved edge into
    /// it. When `false` the two are left as parallel edges.
    pub check_double: bool,
    /// After every edge has moved, kill each face that lost a corner and fell
    /// below three sides. Its edges stay.
    pub kill_degenerate_faces: bool,
}

impl JoinVertKillEdgeFlags {
    /// The bare kernel: free `v_kill`, merge no edges, kill no faces.
    pub const KERNEL: Self = Self {
        delete: true,
        check_double: false,
        kill_degenerate_faces: false,
    };
}

impl LoopMesh {
    /// Collapses edge `e_kill`, merging `v_kill` onto the other endpoint
    /// `v_target`, with [`JoinVertKillEdgeFlags::KERNEL`]: no edge merging and
    /// no face cleanup. See [`Self::euler_join_vert_kill_edge_with`].
    pub fn euler_join_vert_kill_edge(
        &mut self,
        e_kill: EdgeKey,
        v_kill: VertexKey,
    ) -> Option<VertexKey> {
        self.euler_join_vert_kill_edge_with(e_kill, v_kill, JoinVertKillEdgeFlags::KERNEL)
    }

    /// Collapses edge `e_kill`, merging `v_kill` onto the other endpoint
    /// `v_target` (`RADIAL_EDGE_STRUCTURE.md` §8.5). The loops on `e_kill` are
    /// removed, so every face that used it loses a corner; `e_kill` is freed;
    /// then `v_kill`'s other edges move to `v_target` one at a time, in disk
    /// order. `flags` decides whether moved edges merge into existing twins,
    /// whether faces left below three sides are killed, and whether `v_kill`
    /// is freed. Returns `v_target`.
    ///
    /// Unlike [`Self::euler_join_edge_kill_vert`] this works for any valence of
    /// `v_kill`. A face that keeps three or more corners but now visits
    /// `v_target` twice is left in place, and duplicate faces are not removed.
    ///
    /// Returns `None`, changing nothing, if `v_kill` is not an endpoint of
    /// `e_kill`.
    ///
    /// # Preconditions
    ///
    /// No edge other than `e_kill` may join its two endpoints: such an edge,
    /// including the other side of a 2-gon on `e_kill`, would become a
    /// self-loop and corrupt the surviving vertex's disk cycle. And no face
    /// may have every corner on `e_kill`, since it would be left with none.
    /// Both are checked only in debug builds, so the kernel stays as cheap as
    /// the collapse itself; [`Self::edge_collapse_with`] checks them in every
    /// build and is the entry point for callers that cannot guarantee them.
    pub fn euler_join_vert_kill_edge_with(
        &mut self,
        e_kill: EdgeKey,
        v_kill: VertexKey,
        flags: JoinVertKillEdgeFlags,
    ) -> Option<VertexKey> {
        let v_target = self.edges.get(e_kill).other_vertex(v_kill)?;
        debug_assert!(
            !self.edge_has_parallel(e_kill),
            "euler_join_vert_kill_edge: another edge joins the collapsed edge's endpoints"
        );
        debug_assert!(
            !self.edge_holds_every_corner_of_a_face(e_kill),
            "euler_join_vert_kill_edge: a face has every corner on the collapsed edge"
        );

        // 1. For every loop on e_kill's radial cycle: splice it out of its
        //    face cycle, fix neighbour vertex pointers, decrement face.len,
        //    and note the faces that drop below three sides.
        let radial_loops: SmallVec<[LoopKey; 4]> = if self.edges.get(e_kill).radial_link.is_some() {
            self.edge_radial_iter(e_kill).collect()
        } else {
            SmallVec::new()
        };
        let mut degenerate_faces: SmallVec<[FaceKey; 4]> = SmallVec::new();
        for &l_kill in &radial_loops {
            let l_kill_face = self.loops.get(l_kill).face;
            let l_kill_prev = self.loops.get(l_kill).face_loop_links.prev;
            let l_kill_next = self.loops.get(l_kill).face_loop_links.next;

            if self.loops.get(l_kill_next).vertex == v_kill {
                self.loops.get_mut(l_kill_next).vertex = v_target;
            }

            self.loops.get_mut(l_kill_prev).face_loop_links.next = l_kill_next;
            self.loops.get_mut(l_kill_next).face_loop_links.prev = l_kill_prev;

            if self.faces.get(l_kill_face).first_edge_loop == l_kill {
                self.faces.get_mut(l_kill_face).first_edge_loop = l_kill_next;
            }
            self.faces.get_mut(l_kill_face).len -= 1;
            if flags.kill_degenerate_faces
                && self.faces.get(l_kill_face).len < 3
                && !degenerate_faces.contains(&l_kill_face)
            {
                degenerate_faces.push(l_kill_face);
            }

            self.face_loop_disconnect_edge(l_kill);
            self.remove_loop_slab_entry(l_kill);
        }

        // 2. Kill the edge — its radial is now empty so edge_kill will only
        //    touch the two disk cycles and free the slab entry.
        self.edge_kill(e_kill);

        // 3. Move v_kill's remaining edges onto v_target, one per round, always
        //    taking v_kill's current disk anchor. The twin lookup runs before
        //    the move, so it can find an edge an earlier round moved but cannot
        //    find the moving edge itself.
        while let Some(moving_edge) = self.vertices.get(v_kill).disk_loop_start {
            let twin = if flags.check_double {
                let far_vertex = self.edges.get(moving_edge).other_vertex(v_kill).unwrap();
                self.query_edge_exists(v_target, far_vertex)
            } else {
                None
            };
            self.edge_replace_vertex_raw(moving_edge, v_kill, v_target);
            if let Some(twin) = twin {
                let spliced = self.edge_splice(twin, moving_edge);
                debug_assert!(
                    spliced,
                    "a moved edge and its twin must share both endpoints"
                );
            }
        }

        // 4. Kill the faces step 1 left below three sides, now that their
        //    loops sit on the merged edges. Their edges stay.
        for face in degenerate_faces {
            self.face_kill(face);
        }

        // 5. Free v_kill.
        if flags.delete {
            self.remove_vertex_slab_entry(v_kill);
        }

        Some(v_target)
    }

    /// Whether some face has every one of its corners on `edge`'s radial
    /// cycle, so collapsing `edge` would leave it with none (a 2-gon whose two
    /// sides are both `edge`).
    ///
    /// Only a face no longer than the radial cycle can qualify, so ordinary
    /// faces skip the per-face count and the common case stays O(radial).
    pub(crate) fn edge_holds_every_corner_of_a_face(&self, edge: EdgeKey) -> bool {
        if self.edges.get(edge).radial_link.is_none() {
            return false;
        }
        let radial_length = self.edge_radial_iter(edge).count();
        self.edge_radial_iter(edge).any(|corner| {
            let face = self.loops.get(corner).face;
            let face_length = self.faces.get(face).len as usize;
            face_length <= radial_length
                && self
                    .edge_radial_iter(edge)
                    .filter(|&other| self.loops.get(other).face == face)
                    .count()
                    >= face_length
        })
    }
}

#[cfg(test)]
mod tests {
    use crate::loopmesh::test_support::mesh_add_cube;
    use crate::loopmesh::*;

    /// JVKE on a cube interior edge should collapse it into a 5-face wedge.
    #[test]
    fn test_euler_join_vert_kill_edge_cube() {
        let mut mesh = LoopMesh::new();
        mesh_add_cube(&mut mesh);
        let pre_v = mesh.vertex_count();
        let pre_e = mesh.edge_count();
        let pre_f = mesh.face_count();

        // Pick any cube edge; collapse it (v_kill is its first endpoint).
        let e_kill = mesh.edge_keys()[0];
        let v_kill = mesh.edge_vertices(e_kill)[0];
        let v_target_expected = mesh.edge_vertices(e_kill)[1];

        let v_target = mesh.euler_join_vert_kill_edge(e_kill, v_kill);
        assert_eq!(v_target, Some(v_target_expected));

        // The cube has 8 verts / 12 edges / 6 faces. Collapsing one edge kills
        // one vert and that edge; the two quads on it become triangles, so the
        // face count is unchanged.
        assert_eq!(mesh.vertex_count(), pre_v - 1, "v_kill killed");
        assert_eq!(mesh.edge_count(), pre_e - 1, "only the collapsed edge dies");
        assert_eq!(
            mesh.face_count(),
            pre_f,
            "face count unchanged (degenerate-face cleanup is opt-in)"
        );

        // Every surviving edge mentions v_target, never v_kill.
        for e in mesh.edge_keys() {
            let [a, b] = mesh.edge_vertices(e);
            assert_ne!(a, v_kill);
            assert_ne!(b, v_kill);
        }
        // Every surviving loop's vertex is never v_kill.
        for l in mesh.loop_keys() {
            assert_ne!(mesh.loop_vertex(l), v_kill);
        }
        mesh.validate_topology();
    }

    #[cfg(debug_assertions)]
    #[test]
    #[should_panic(expected = "a face has every corner on the collapsed edge")]
    fn euler_join_vert_kill_edge_debug_asserts_on_a_face_with_every_corner_on_the_edge() {
        use glam::Vec3;
        let mut mesh = LoopMesh::new();
        let survivor = mesh.create_vertex(Vec3::ZERO);
        let doomed = mesh.create_vertex(Vec3::X);
        let apex = mesh.create_vertex(Vec3::Y);
        let side = mesh.create_edge([survivor, doomed], EdgeCreateFlags::NONE);
        let right = mesh.create_edge([doomed, apex], EdgeCreateFlags::NONE);
        let left = mesh.create_edge([apex, survivor], EdgeCreateFlags::NONE);
        mesh.face_create(
            &[survivor, doomed, apex],
            &[side, right, left],
            FaceCreateFlags::NONE,
        );
        mesh.edge_collapse(side, doomed).unwrap();
        let two_gon_edge = mesh.edge_keys()[0];
        mesh.euler_join_vert_kill_edge(two_gon_edge, apex);
    }

    #[cfg(debug_assertions)]
    #[test]
    #[should_panic(expected = "another edge joins the collapsed edge's endpoints")]
    fn euler_join_vert_kill_edge_debug_asserts_on_a_parallel_edge() {
        use glam::Vec3;
        let mut mesh = LoopMesh::new();
        let survivor = mesh.create_vertex(Vec3::ZERO);
        let doomed = mesh.create_vertex(Vec3::X);
        let collapsed = mesh.create_edge([survivor, doomed], EdgeCreateFlags::NONE);
        mesh.create_edge([survivor, doomed], EdgeCreateFlags::NONE);
        mesh.euler_join_vert_kill_edge(collapsed, doomed);
    }
}
