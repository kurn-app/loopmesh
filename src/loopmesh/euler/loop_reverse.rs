use smallvec::SmallVec;

use crate::loopmesh::*;

impl LoopMesh {
    /// Reverses the winding of `face`'s loop cycle in place
    /// (RADIAL_EDGE_STRUCTURE.md §8.6). Loop vertices stay fixed; each loop
    /// moves onto the edge its predecessor held and takes that loop's radial
    /// slot, and `next`/`prev` swap. The face's `first_edge_loop` is unchanged.
    ///
    /// The swap is not a removal followed by an append: the face keeps its
    /// position in every radial cycle, and an edge's entry (or stored head)
    /// that was the face's departing loop passes to the arriving one, so the
    /// entry stays on the same face.
    pub fn euler_loop_reverse(&mut self, face: FaceKey) {
        let first = self.faces.get(face).first_edge_loop;
        let loops: SmallVec<[LoopKey; 8]> = self.face_loop_iter(first).collect();
        let count = loops.len();
        if count < 2 {
            return;
        }

        // Every loop's edge and radial links, read before any slot is rewritten:
        // loop i's own slot is taken by loop i+1 in the same pass.
        let before: SmallVec<[(EdgeKey, DoubleLinks<LoopKey>); 8]> = loops
            .iter()
            .map(|&l| {
                let lref = self.loops.get(l);
                (lref.edge, lref.edge_radial_links)
            })
            .collect();

        for index in 0..count {
            let arriving = loops[index];
            let departing_index = (index + count - 1) % count;
            let departing = loops[departing_index];
            let (edge, radial) = before[departing_index];
            if edge.is_null() {
                let arriving_loop = self.loops.get_mut(arriving);
                arriving_loop.edge = EdgeKey::NULL;
                arriving_loop.edge_radial_links = DoubleLinks {
                    next: arriving,
                    prev: arriving,
                };
                continue;
            }

            // The radial neighbours belong to other faces (a face uses each
            // edge once), so no snapshot entry still to be read is disturbed.
            if radial.next == departing {
                self.loops.get_mut(arriving).edge_radial_links = DoubleLinks {
                    next: arriving,
                    prev: arriving,
                };
            } else {
                debug_assert!(
                    self.loops.get(radial.prev).face != face
                        && self.loops.get(radial.next).face != face,
                    "face {face:?} uses edge {edge:?} more than once"
                );
                self.loops.get_mut(arriving).edge_radial_links = radial;
                self.loops.get_mut(radial.prev).edge_radial_links.next = arriving;
                self.loops.get_mut(radial.next).edge_radial_links.prev = arriving;
            }
            if self.edges.get(edge).radial_link == Some(departing) {
                self.edges.get_mut(edge).radial_link = Some(arriving);
            }
            self.loops.get_mut(arriving).edge = edge;
        }

        for &l in &loops {
            let old = self.loops.get(l).face_loop_links;
            self.loops.get_mut(l).face_loop_links = DoubleLinks {
                next: old.prev,
                prev: old.next,
            };
        }
        self.flags |= LoopMeshFlags::LOOPS_INDEX_DIRTY;
    }
}

#[cfg(test)]
mod tests {
    use glam::Vec3;

    use crate::loopmesh::test_support::create_face_from_verts;
    use crate::loopmesh::*;

    /// euler_loop_reverse should flip face winding while keeping vertex set
    /// and edge set unchanged.
    #[test]
    fn test_euler_loop_reverse_quad() {
        let mut mesh = LoopMesh::new();
        let verts = [
            Vec3::new(0.0, 0.0, 0.0),
            Vec3::new(2.0, 0.0, 0.0),
            Vec3::new(2.0, 1.0, 0.0),
            Vec3::new(0.0, 1.0, 0.0),
        ];
        let face = create_face_from_verts(&mut mesh, &verts);
        let before: Vec<VertexKey> = mesh.face_vert_keys(face);
        let edges_before: std::collections::HashSet<EdgeKey> =
            mesh.face_edge_keys(face).into_iter().collect();

        mesh.euler_loop_reverse(face);

        let after: Vec<VertexKey> = mesh.face_vert_keys(face);
        let edges_after: std::collections::HashSet<EdgeKey> =
            mesh.face_edge_keys(face).into_iter().collect();

        assert_eq!(after.len(), before.len());
        assert_eq!(edges_before, edges_after, "edge set must be preserved");

        // Same starting vertex (first_edge_loop unchanged), then traversal in
        // reverse direction:  before = [a, b, c, d] -> after = [a, d, c, b].
        assert_eq!(after[0], before[0]);
        for i in 1..before.len() {
            assert_eq!(after[i], before[before.len() - i], "loop position {i}");
        }

        // Each edge's radial cycle still references the face (we didn't drop
        // it from the radial during the reattach).
        for e in mesh.face_edge_keys(face) {
            let radial_faces = mesh.edge_face_keys(e);
            assert_eq!(radial_faces.len(), 1);
            assert_eq!(radial_faces[0], face);
        }

        // Reversing twice should restore the original sequence.
        mesh.euler_loop_reverse(face);
        let restored = mesh.face_vert_keys(face);
        assert_eq!(restored, before);
    }

    /// RADIAL_EDGE_STRUCTURE.md §8.6: the flip swaps the face's loop on each
    /// edge in place. On a radial-3 spine every page keeps its place in the
    /// traversal and the entry stays on the same face, whichever page is
    /// flipped: the stored head (the first page), a middle page, or the entry.
    #[test]
    fn loop_reverse_keeps_radial_positions_and_entry_face() {
        for flipped_page in 0..3 {
            let mut mesh = LoopMesh::new();
            let spine_a = mesh.create_vertex(Vec3::new(0.0, 0.0, 0.0));
            let spine_b = mesh.create_vertex(Vec3::new(0.0, 1.0, 0.0));
            let pages: Vec<FaceKey> = (0..3)
                .map(|i| {
                    let tip = mesh.create_vertex(Vec3::new(1.0 + i as f32, 0.5, 0.0));
                    mesh.face_create_verts(&[spine_a, spine_b, tip], FaceCreateFlags::NONE)
                })
                .collect();
            let spine = mesh.query_edge_exists(spine_a, spine_b).unwrap();
            let traversal = |mesh: &LoopMesh| -> Vec<FaceKey> {
                mesh.edge_radial_iter(spine)
                    .map(|l| mesh.loop_face(l))
                    .collect()
            };
            let before = traversal(&mesh);
            assert_eq!(before, vec![pages[2], pages[0], pages[1]]);

            let page = pages[flipped_page];
            let corner_before = mesh.loop_vertex(mesh.face_edge_share_loop(page, spine).unwrap());
            mesh.all_indices_ensure();
            mesh.euler_loop_reverse(page);
            mesh.validate_topology();
            assert!(
                mesh.is_loops_index_dirty(),
                "the flipped face's loops come in a new order"
            );

            assert_eq!(
                traversal(&mesh),
                before,
                "flipping page {flipped_page} must not move any page on the spine"
            );
            let corner_after = mesh.loop_vertex(mesh.face_edge_share_loop(page, spine).unwrap());
            assert_ne!(
                corner_after, corner_before,
                "the flipped page's loop on the spine starts at the other endpoint"
            );
        }
    }
}
