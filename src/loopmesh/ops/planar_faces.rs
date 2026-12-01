use std::collections::HashMap;

use glam::Vec3;

use crate::loopmesh::math::lerp_one_term;
use crate::loopmesh::*;

/// Squared distance within which a vertex's target counts as on its current
/// position (PLANAR_FACES.md §5.1 / §5.3). Such a vertex is left untouched (it
/// still re-marks its faces); an iteration in which every target is within the
/// band breaks the loop.
const MOVE_EPSILON_SQ: f32 = 1e-10;

impl LoopMesh {
    /// Iteratively flatten `faces` toward their own plane (PLANAR_FACES.md §2 / §4).
    ///
    /// A **position-only** relaxation (`ΔV = ΔE = ΔF = 0`, no Euler operator):
    /// every element identity, incidence, loop cycle, and customdata byte survives
    /// unchanged — only the position layer changes. No stored face or vertex
    /// normal is written, during the call or on return: every moved element keeps
    /// the stored normal it had before, and a caller that needs current normals
    /// refreshes them afterwards. The declared `geom.out` slot is never
    /// populated, so there is nothing to return (§1.1).
    ///
    /// Each selected **non-triangle** face contributes a point-and-normal plane:
    /// the point is the face's length-weighted median center, **frozen** at the
    /// input geometry and reused every iteration (§3.2 / §4.3); the orientation is
    /// the face's **stored normal as the caller left it**, also fixed for the whole
    /// call, so each face's plane never moves (§4.1 / §4.3). A stale stored normal
    /// gives a plane that is not the face's geometric one. Triangles are
    /// **skipped on side count** (not planarity): they contribute no plane, their
    /// verts are not registered, and they are never marked (§3.1) — a coplanar
    /// quad, by contrast, stays in the working set and simply does not move.
    ///
    /// One pass projects every selected face's verts orthogonally onto that face's
    /// plane, folds each projection into the vertex's running **arithmetic mean**
    /// over its incident selected faces (§4.2), then lerps every vertex from its
    /// **current** position toward that mean by `factor` (§5.1). Every vertex in
    /// the pass's target map, moved or not, re-marks the non-triangle faces
    /// incident to it for the next pass (§5.2), so every working face is flattened
    /// on every pass. The loop breaks the first pass in which every target is
    /// within epsilon of its vertex's position (§5.3). `factor` is not clamped
    /// to `[0, 1]` — `factor = 0` is a no-op, `factor > 1` overshoots. `iterations
    /// <= 0` and empty input are no-ops (§7).
    ///
    /// See `bmesh-guides/operators/PLANAR_FACES.md` for the full algorithm
    /// and parity contract.
    pub fn planar_faces(&mut self, faces: &[FaceKey], iterations: i32, factor: f32) {
        if faces.is_empty() || iterations <= 0 {
            return;
        }

        // §3.1 — build the working set. A face of exactly three sides is skipped
        // on its side count (it is already planar); every face with four or more
        // sides enters the set with its frozen plane center (§3.2). The center is
        // computed once here, from the input geometry, and never recomputed.
        let mut working_faces: Vec<FaceKey> = Vec::new();
        let mut centers: Vec<Vec3> = Vec::new();
        let mut working_index: HashMap<FaceKey, usize> = HashMap::new();
        for &face in faces {
            if self.face_len(face) <= 3 {
                continue;
            }
            if working_index.contains_key(&face) {
                continue;
            }
            working_index.insert(face, working_faces.len());
            centers.push(self.face_plane_center(face));
            working_faces.push(face);
        }
        if working_faces.is_empty() {
            return;
        }

        // The marked set: parallel to `working_faces`, every working face starts
        // marked "to flatten" (§3.1). The flatten phase walks the working faces and
        // acts only on those currently marked; every vertex in the target map
        // re-marks its incident working faces for the next pass (§5.2). Re-marks
        // on faces outside the working set are inert (the flatten phase never
        // visits them), so we track marks only on working faces and look them up
        // by `working_index`.
        let mut marked: Vec<bool> = vec![true; working_faces.len()];

        let mut targets: HashMap<VertexKey, (Vec3, u32)> = HashMap::new();

        for _ in 0..iterations {
            // §5.1 flatten phase — accumulate every marked working face's
            // projections into the per-vertex running mean, then clear its mark.
            targets.clear();
            for index in 0..working_faces.len() {
                if !marked[index] {
                    continue;
                }
                let face = working_faces[index];
                let normal = self.face_normal(face);
                let center = centers[index];
                let plane_d = -normal.dot(center);
                for loop_key in self.face_loop_keys(face) {
                    let vert = self.loops.get(loop_key).vertex;
                    let position = self.vertex_position(vert);
                    let side = normal.dot(position) + plane_d;
                    let projected = position - normal * side;
                    let entry = targets.entry(vert).or_insert((Vec3::ZERO, 0));
                    entry.1 += 1;
                    entry.0 += (projected - entry.0) / entry.1 as f32;
                }
                marked[index] = false;
            }

            // §5.1 apply phase — lerp every vertex whose mean target differs from
            // its current position by more than epsilon. `changed` records that a
            // target was off its position, so `factor = 0` still sets it. All
            // projections above were read before any vertex moved, so the pass is
            // order-independent.
            let mut changed = false;
            for (&vert, &(target, _)) in &targets {
                let position = self.vertex_position(vert);
                let off_position = (target - position).length_squared() > MOVE_EPSILON_SQ;
                if off_position {
                    self.set_vertex_position(vert, lerp_one_term(position, target, factor));
                    changed = true;
                }
                // §5.2 — re-marking is unconditional: a face whose verts all stayed
                // put is still flattened next pass, so shared verts keep averaging
                // every incident face's projection.
                self.mark_working_faces_of_vertex(vert, &working_index, &mut marked);
            }

            // §5.3 early-out — a pass with every target on its position breaks.
            if !changed {
                break;
            }
        }
    }

    /// Mark "to flatten" every working face incident to `vert` (§5.2). Faces
    /// outside the working set are never visited by the flatten phase, so their
    /// marks would be inert and are not tracked.
    fn mark_working_faces_of_vertex(
        &self,
        vert: VertexKey,
        working_index: &HashMap<FaceKey, usize>,
        marked: &mut [bool],
    ) {
        let mut disk = self.disk_edges(vert);
        while let Some(edge) = disk.next(self) {
            let mut radial = self.radial_loops(edge);
            while let Some(loop_key) = radial.next(self) {
                let face = self.loops.get(loop_key).face;
                if let Some(&index) = working_index.get(&face) {
                    marked[index] = true;
                }
            }
        }
    }

    /// The face's length-weighted median center (PLANAR_FACES.md §3.2): each loop
    /// vertex weighted by the sum of the lengths of its two incident face edges,
    /// the center the weighted mean of the vertex positions. A zero total weight
    /// (an all-coincident face) yields the accumulated point rather than a
    /// divide-by-zero.
    pub(crate) fn face_plane_center(&self, face: FaceKey) -> Vec3 {
        let loops = self.face_loop_keys(face);
        let count = loops.len();
        if count == 0 {
            return Vec3::ZERO;
        }
        let mut accumulated = Vec3::ZERO;
        let mut total_weight = 0.0f32;
        for current in 0..count {
            let previous = if current == 0 { count - 1 } else { current - 1 };
            let next = if current + 1 == count { 0 } else { current + 1 };
            let position = self.vertex_position(self.loops.get(loops[current]).vertex);
            let previous_position = self.vertex_position(self.loops.get(loops[previous]).vertex);
            let next_position = self.vertex_position(self.loops.get(loops[next]).vertex);
            let weight =
                (position - previous_position).length() + (next_position - position).length();
            accumulated += position * weight;
            total_weight += weight;
        }
        if total_weight != 0.0 {
            accumulated / total_weight
        } else {
            accumulated
        }
    }
}

#[cfg(test)]
mod tests {
    use glam::Vec3;

    use crate::loopmesh::*;

    fn assert_close(a: Vec3, b: Vec3) {
        assert!(
            (a - b).length() < 1e-4,
            "expected {b:?}, got {a:?} (delta {})",
            (a - b).length()
        );
    }

    /// Build a single n-gon face from the given corner positions, wound in order.
    fn ngon(mesh: &mut LoopMesh, positions: &[Vec3]) -> (Vec<VertexKey>, FaceKey) {
        let verts: Vec<VertexKey> = positions.iter().map(|&p| mesh.create_vertex(p)).collect();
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
        (verts, face)
    }

    /// A regular pentagon in the `z = 0` plane with its first vertex (the apex)
    /// lifted by `ridge` along `+z`, forming a shallow tent. Returns the verts and
    /// the face; the apex is `verts[0]`.
    fn nonplanar_pentagon(mesh: &mut LoopMesh, ridge: f32) -> (Vec<VertexKey>, FaceKey) {
        let mut positions = Vec::new();
        for i in 0..5 {
            let angle = std::f32::consts::TAU * i as f32 / 5.0 + std::f32::consts::FRAC_PI_2;
            positions.push(Vec3::new(angle.cos(), angle.sin(), 0.0));
        }
        positions[0].z = ridge;
        ngon(mesh, &positions)
    }

    /// §2 / §4: the headline flatten. With the stored normal current at the call,
    /// one `factor = 1` pass drops every vertex onto the plane through the frozen
    /// center with that stored normal, so the face ends planar: its normal
    /// recomputed from the new positions is the stored one, which the call left
    /// as it was.
    #[test]
    fn flattens_nonplanar_pentagon() {
        let mut mesh = LoopMesh::new();
        let (verts, face) = nonplanar_pentagon(&mut mesh, 0.6);
        let apex_before = mesh.vertex_position(verts[0]);
        let stored_normal = mesh.face_normal(face);
        let center = mesh.face_plane_center(face);

        mesh.planar_faces(&[face], 10, 1.0);

        assert!(
            (mesh.vertex_position(verts[0]) - apex_before).length() > 1e-3,
            "apex should have dropped toward the plane"
        );
        assert_eq!(mesh.face_normal(face), stored_normal);

        for &v in &verts {
            let distance = stored_normal.dot(mesh.vertex_position(v) - center).abs();
            assert!(
                distance < 1e-5,
                "vertex {v:?} should lie on the stored plane (dist {distance})"
            );
        }

        // Planarity measured independently of the stored normal: the normal
        // recomputed from the flattened positions, through their centroid.
        let recomputed = mesh.face_compute_normal(face);
        assert!(recomputed.dot(stored_normal) > 1.0 - 1e-5);
        let positions: Vec<Vec3> = verts.iter().map(|&v| mesh.vertex_position(v)).collect();
        let centroid =
            positions.iter().fold(Vec3::ZERO, |acc, &p| acc + p) / positions.len() as f32;
        for p in &positions {
            assert!(
                recomputed.dot(*p - centroid).abs() < 1e-5,
                "vertex {p:?} should lie on the recomputed plane (dist {})",
                recomputed.dot(*p - centroid).abs()
            );
        }
        assert_eq!(
            (mesh.vertex_count(), mesh.edge_count(), mesh.face_count()),
            (5, 5, 1)
        );
        mesh.validate_topology();
    }

    /// §1.1 / §4.3: the plane normal is the stored one as the caller left it, even
    /// when stale. The apex is raised after the stored normals were set, so the
    /// stored face normal no longer matches the corners; each pass pulls every
    /// vertex toward the plane through the frozen center with that stale normal,
    /// shrinking its distance by `1 - factor` each pass, and no stored face or
    /// vertex normal is written.
    #[test]
    fn projects_onto_stale_stored_normal() {
        let mut mesh = LoopMesh::new();
        let (verts, face) = nonplanar_pentagon(&mut mesh, 0.6);
        for &v in &verts {
            mesh.vert_normal_update(v);
        }
        let apex = mesh.vertex_position(verts[0]);
        mesh.set_vertex_position(verts[0], apex + Vec3::new(0.0, 0.0, 0.8));

        let stale_face_normal = mesh.face_normal(face);
        let stale_vertex_normals: Vec<Vec3> =
            verts.iter().map(|&v| mesh.vertex_normal(v)).collect();
        let geometric_normal = mesh.face_compute_normal(face);
        assert!(
            stale_face_normal.dot(geometric_normal) < 0.99,
            "fixture must leave the stored normal stale"
        );
        let center = mesh.face_plane_center(face);
        let signed_distance =
            |mesh: &LoopMesh, v: VertexKey| stale_face_normal.dot(mesh.vertex_position(v) - center);
        let distances_before: Vec<f32> = verts.iter().map(|&v| signed_distance(&mesh, v)).collect();
        assert!(
            distances_before.iter().any(|d| d.abs() > 0.1),
            "fixture must start well off the stale plane"
        );

        // With `factor < 1` a refreshed normal would pivot the plane after the
        // first pass; against the fixed stale plane each pass instead scales every
        // vertex's signed distance by exactly `1 - factor`.
        let factor = 0.5;
        let passes = 4;
        mesh.planar_faces(&[face], passes, factor);

        let scale = (1.0 - factor).powi(passes);
        for (index, &v) in verts.iter().enumerate() {
            let expected = distances_before[index] * scale;
            let distance = signed_distance(&mesh, v);
            assert!(
                (distance - expected).abs() < 1e-5,
                "vertex {v:?}: distance to the stale plane {distance}, expected {expected}"
            );
        }
        assert_eq!(mesh.face_normal(face), stale_face_normal);
        let vertex_normals_after: Vec<Vec3> =
            verts.iter().map(|&v| mesh.vertex_normal(v)).collect();
        assert_eq!(vertex_normals_after, stale_vertex_normals);
        mesh.validate_topology();
    }

    /// §7: `factor = 0` is a no-op — every position stays at its input.
    #[test]
    fn factor_zero_is_noop() {
        let mut mesh = LoopMesh::new();
        let (verts, face) = nonplanar_pentagon(&mut mesh, 0.6);
        let before: Vec<Vec3> = verts.iter().map(|&v| mesh.vertex_position(v)).collect();

        mesh.planar_faces(&[face], 8, 0.0);

        for (i, &v) in verts.iter().enumerate() {
            assert_close(mesh.vertex_position(v), before[i]);
        }
        mesh.validate_topology();
    }

    /// §7: `iterations = 0` is a no-op — zero passes run.
    #[test]
    fn iterations_zero_is_noop() {
        let mut mesh = LoopMesh::new();
        let (verts, face) = nonplanar_pentagon(&mut mesh, 0.6);
        let before: Vec<Vec3> = verts.iter().map(|&v| mesh.vertex_position(v)).collect();

        mesh.planar_faces(&[face], 0, 1.0);

        for (i, &v) in verts.iter().enumerate() {
            assert_close(mesh.vertex_position(v), before[i]);
        }
        mesh.validate_topology();
    }

    /// §7: empty input is a no-op.
    #[test]
    fn empty_input_is_noop() {
        let mut mesh = LoopMesh::new();
        let (verts, _face) = nonplanar_pentagon(&mut mesh, 0.6);
        let before: Vec<Vec3> = verts.iter().map(|&v| mesh.vertex_position(v)).collect();

        mesh.planar_faces(&[], 8, 1.0);

        for (i, &v) in verts.iter().enumerate() {
            assert_close(mesh.vertex_position(v), before[i]);
        }
        mesh.validate_topology();
    }

    /// §4.2 / §4.3 / §6: connected-patch convergence. Two quads share an edge:
    /// the left one is a non-planar saddle, the right one is planar but tilted
    /// against it. Each face's plane is fixed for the call (frozen center, stored
    /// normal), so the shared-edge verts, pulled toward the mean of a projection
    /// onto each plane, creep toward the line where the two planes meet. That is
    /// slow at this dihedral angle, hence the many passes; the patch relaxes and
    /// no stored normal changes.
    #[test]
    fn converges_twisted_quad_pair() {
        let mut mesh = LoopMesh::new();
        // Two quads sharing the edge (b, c). Left quad a-b-c-d, right quad b-e-f-c.
        let twist = 0.4;
        let a = mesh.create_vertex(Vec3::new(-2.0, -1.0, twist));
        let b = mesh.create_vertex(Vec3::new(0.0, -1.0, -twist));
        let c = mesh.create_vertex(Vec3::new(0.0, 1.0, twist));
        let d = mesh.create_vertex(Vec3::new(-2.0, 1.0, -twist));
        let e = mesh.create_vertex(Vec3::new(2.0, -1.0, -twist));
        let f = mesh.create_vertex(Vec3::new(2.0, 1.0, twist));

        let make_quad = |mesh: &mut LoopMesh, vs: [VertexKey; 4]| -> FaceKey {
            let edges: Vec<EdgeKey> = (0..4)
                .map(|i| mesh.create_edge([vs[i], vs[(i + 1) % 4]], EdgeCreateFlags::NO_DUPLICATE))
                .collect();
            let face = mesh.face_create(&vs, &edges, FaceCreateFlags::NONE);
            mesh.face_calc_normal(face);
            face
        };
        let left = make_quad(&mut mesh, [a, b, c, d]);
        let right = make_quad(&mut mesh, [b, e, f, c]);

        // Planarity measure: max abs signed distance of each face's corners to the
        // plane through their centroid, with the normal recomputed from the
        // current positions (the stored normal stays at its input value).
        let planarity = |mesh: &LoopMesh, face: FaceKey| -> f32 {
            let normal = mesh.face_compute_normal(face);
            let positions: Vec<Vec3> = mesh
                .face_vert_keys(face)
                .iter()
                .map(|&v| mesh.vertex_position(v))
                .collect();
            let centroid =
                positions.iter().fold(Vec3::ZERO, |acc, &p| acc + p) / positions.len() as f32;
            positions
                .iter()
                .map(|p| normal.dot(*p - centroid).abs())
                .fold(0.0f32, f32::max)
        };

        let before = planarity(&mesh, left).max(planarity(&mesh, right));
        assert!(before > 0.1, "fixture must start non-planar");
        let stored_normals = [mesh.face_normal(left), mesh.face_normal(right)];

        mesh.planar_faces(&[left, right], 200, 0.5);

        let after = planarity(&mesh, left).max(planarity(&mesh, right));
        assert!(
            after < before * 0.1,
            "patch should have relaxed: before {before}, after {after}"
        );
        assert_eq!(
            [mesh.face_normal(left), mesh.face_normal(right)],
            stored_normals
        );
        assert_eq!(
            (mesh.vertex_count(), mesh.edge_count(), mesh.face_count()),
            (6, 7, 2)
        );
        mesh.validate_topology();
    }

    /// §6: a folded patch of individually planar quads is a no-op. Two flat quads
    /// share an edge and fold along it into a roof; each quad already lies on its
    /// own plane, so every projection is the identity and nothing moves.
    #[test]
    fn folded_planar_quads_is_noop() {
        let mut mesh = LoopMesh::new();
        // Left flat quad in a tilted plane, right flat quad in another — they share
        // the crease edge (b, c) on the y-axis. Each quad is planar on its own.
        let a = mesh.create_vertex(Vec3::new(-1.0, -1.0, 1.0));
        let b = mesh.create_vertex(Vec3::new(0.0, -1.0, 0.0));
        let c = mesh.create_vertex(Vec3::new(0.0, 1.0, 0.0));
        let d = mesh.create_vertex(Vec3::new(-1.0, 1.0, 1.0));
        let e = mesh.create_vertex(Vec3::new(1.0, -1.0, 1.0));
        let f = mesh.create_vertex(Vec3::new(1.0, 1.0, 1.0));

        let make_quad = |mesh: &mut LoopMesh, vs: [VertexKey; 4]| -> FaceKey {
            let edges: Vec<EdgeKey> = (0..4)
                .map(|i| mesh.create_edge([vs[i], vs[(i + 1) % 4]], EdgeCreateFlags::NO_DUPLICATE))
                .collect();
            let face = mesh.face_create(&vs, &edges, FaceCreateFlags::NONE);
            mesh.face_calc_normal(face);
            face
        };
        let left = make_quad(&mut mesh, [a, b, c, d]);
        let right = make_quad(&mut mesh, [b, e, f, c]);

        let verts = [a, b, c, d, e, f];
        let before: Vec<Vec3> = verts.iter().map(|&v| mesh.vertex_position(v)).collect();

        mesh.planar_faces(&[left, right], 20, 0.5);

        for (i, &v) in verts.iter().enumerate() {
            assert_close(mesh.vertex_position(v), before[i]);
        }
        mesh.validate_topology();
    }

    /// §3.1 / §7: triangle skip on side count. A non-planar pentagon and a triangle
    /// are both selected; the triangle's verts that are not shared with the
    /// pentagon must be unchanged (the triangle contributes no plane), while the
    /// pentagon flattens.
    #[test]
    fn skips_triangle_in_input_set() {
        let mut mesh = LoopMesh::new();
        // A non-planar pentagon, plus a disjoint triangle whose verts the pentagon
        // does not share.
        let (pent_verts, pentagon) = nonplanar_pentagon(&mut mesh, 0.6);

        let t0 = mesh.create_vertex(Vec3::new(5.0, 0.0, 0.5));
        let t1 = mesh.create_vertex(Vec3::new(6.0, 0.0, -0.5));
        let t2 = mesh.create_vertex(Vec3::new(5.5, 1.0, 0.3));
        let tri_verts = [t0, t1, t2];
        let tri_edges: Vec<EdgeKey> = (0..3)
            .map(|i| {
                mesh.create_edge(
                    [tri_verts[i], tri_verts[(i + 1) % 3]],
                    EdgeCreateFlags::NO_DUPLICATE,
                )
            })
            .collect();
        let triangle = mesh.face_create(&tri_verts, &tri_edges, FaceCreateFlags::NONE);
        mesh.face_calc_normal(triangle);

        let tri_before: Vec<Vec3> = tri_verts.iter().map(|&v| mesh.vertex_position(v)).collect();
        let apex_before = mesh.vertex_position(pent_verts[0]);

        mesh.planar_faces(&[pentagon, triangle], 10, 1.0);

        // Triangle verts untouched — the triangle was skipped on side count.
        for (i, &v) in tri_verts.iter().enumerate() {
            assert_close(mesh.vertex_position(v), tri_before[i]);
        }
        // Pentagon flattened — its apex moved.
        assert!(
            (mesh.vertex_position(pent_verts[0]) - apex_before).length() > 1e-3,
            "pentagon apex should have flattened"
        );
        mesh.validate_topology();
    }

    /// §7: a coplanar quad is in the working set (skip is on side count, not
    /// planarity) but does not move — every projection equals the input.
    #[test]
    fn coplanar_quad_is_noop() {
        let mut mesh = LoopMesh::new();
        let (verts, face) = ngon(
            &mut mesh,
            &[
                Vec3::new(0.0, 0.0, 0.0),
                Vec3::new(1.0, 0.0, 0.0),
                Vec3::new(1.0, 1.0, 0.0),
                Vec3::new(0.0, 1.0, 0.0),
            ],
        );
        let before: Vec<Vec3> = verts.iter().map(|&v| mesh.vertex_position(v)).collect();

        mesh.planar_faces(&[face], 8, 1.0);

        for (i, &v) in verts.iter().enumerate() {
            assert_close(mesh.vertex_position(v), before[i]);
        }
        mesh.validate_topology();
    }
}
