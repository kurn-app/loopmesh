//! Shared fixtures for the unit tests in the `loopmesh` child modules —
//! `euler` / `mid` / `ops` (operators) and `radial` / `normals` / `index`
//! (kernel). Compiled only under `#[cfg(test)]`.

use glam::Vec3;

use crate::loopmesh::*;

/// Build a single n-gon face from a ring of positions, creating the
/// perimeter verts and edges. Returns the face key.
pub(crate) fn create_face_from_verts(mesh: &mut LoopMesh, coords: &[Vec3]) -> FaceKey {
    let mut verts = vec![];
    for v in coords {
        verts.push(mesh.create_vertex(*v));
    }
    let mut edges = vec![];
    for i in 0..(verts.len() - 1) {
        edges.push(mesh.create_edge([verts[i], verts[i + 1]], EdgeCreateFlags::NONE));
    }
    edges.push(mesh.create_edge([verts[verts.len() - 1], verts[0]], EdgeCreateFlags::NONE));

    mesh.face_create(&verts, &edges, FaceCreateFlags::NONE)
}

/// Build a unit cube (8 verts, 12 edges, 6 quad faces). Used by tests that
/// need a closed manifold solid.
pub(crate) fn mesh_add_cube(mesh: &mut LoopMesh) {
    let v0 = mesh.create_vertex(Vec3::new(1.0, -1.0, -1.0));
    let v1 = mesh.create_vertex(Vec3::new(-1.0, -1.0, -1.0));
    let v2 = mesh.create_vertex(Vec3::new(-1.0, 1.0, -1.0));
    let v3 = mesh.create_vertex(Vec3::new(1.0, 1.0, -1.0));
    let v4 = mesh.create_vertex(Vec3::new(1.0, -1.0, 1.0));
    let v5 = mesh.create_vertex(Vec3::new(-1.0, -1.0, 1.0));
    let v6 = mesh.create_vertex(Vec3::new(-1.0, 1.0, 1.0));
    let v7 = mesh.create_vertex(Vec3::new(1.0, 1.0, 1.0));

    let e0 = mesh.create_edge([v0, v1], EdgeCreateFlags::NONE);
    let e1 = mesh.create_edge([v1, v2], EdgeCreateFlags::NONE);
    let e2 = mesh.create_edge([v2, v3], EdgeCreateFlags::NONE);
    let e3 = mesh.create_edge([v3, v0], EdgeCreateFlags::NONE);

    let e4 = mesh.create_edge([v4, v5], EdgeCreateFlags::NONE);
    let e5 = mesh.create_edge([v5, v6], EdgeCreateFlags::NONE);
    let e6 = mesh.create_edge([v6, v7], EdgeCreateFlags::NONE);
    let e7 = mesh.create_edge([v7, v4], EdgeCreateFlags::NONE);

    let e8 = mesh.create_edge([v0, v4], EdgeCreateFlags::NONE);
    let e9 = mesh.create_edge([v1, v5], EdgeCreateFlags::NONE);
    let e10 = mesh.create_edge([v2, v6], EdgeCreateFlags::NONE);
    let e11 = mesh.create_edge([v3, v7], EdgeCreateFlags::NONE);

    mesh.face_create(&[v0, v1, v2, v3], &[e0, e1, e2, e3], FaceCreateFlags::NONE); // Front
    mesh.face_create(&[v1, v5, v6, v2], &[e9, e5, e10, e1], FaceCreateFlags::NONE); // Right
    mesh.face_create(&[v5, v4, v7, v6], &[e4, e7, e6, e5], FaceCreateFlags::NONE); // Back
    mesh.face_create(&[v4, v0, v3, v7], &[e8, e3, e11, e7], FaceCreateFlags::NONE); // Left
    mesh.face_create(
        &[v3, v2, v6, v7],
        &[e2, e10, e6, e11],
        FaceCreateFlags::NONE,
    ); // Top
    mesh.face_create(&[v0, v4, v5, v1], &[e8, e4, e9, e0], FaceCreateFlags::NONE);
    // Bottom
}

/// Every live face's stored normal equals the one computed from its corners,
/// as a flagged operator leaves the mesh on return (`BMESH.md` §11.3).
pub(crate) fn assert_face_normals_refreshed(mesh: &LoopMesh) {
    let mut faces = mesh.mesh_faces();
    while let Some(face) = faces.next(mesh) {
        assert_eq!(
            mesh.face_normal(face),
            mesh.face_compute_normal(face),
            "face {face:?} stored normal is not the refreshed one"
        );
    }
}

/// The value [`distinct_corner_mesh`] gives source face `face`'s corner at
/// vertex `vertex`.
pub(crate) fn corner_id(face: usize, vertex: usize) -> i32 {
    100 * (face as i32 + 1) + vertex as i32
}

/// The material [`distinct_corner_mesh`] gives source face `face`.
pub(crate) fn source_material(face: usize) -> i32 {
    face as i32 + 1
}

/// A mesh whose sources can be told apart: every face outside `destinations`
/// has its own material and a distinct integer loop value on each corner, so a
/// copied value names the corner it came from. Destinations keep the defaults.
pub(crate) struct DistinctCornerMesh {
    pub(crate) mesh: LoopMesh,
    pub(crate) verts: Vec<VertexKey>,
    pub(crate) faces: Vec<FaceKey>,
    pub(crate) corner_layer: ElementAttributeKey,
}

pub(crate) fn distinct_corner_mesh(
    positions: &[[f32; 3]],
    face_verts: &[&[usize]],
    destinations: &[usize],
) -> DistinctCornerMesh {
    let mut mesh = LoopMesh::new();
    let corner_layer = mesh
        .register_loop_attribute(ElementAttributeDesc::numeric(
            AttributeKey::custom("corner_id"),
            AttrType::I32,
        ))
        .expect("corner layer registers");
    let verts: Vec<VertexKey> = positions
        .iter()
        .map(|&position| mesh.create_vertex(Vec3::from(position)))
        .collect();
    let mut faces = Vec::with_capacity(face_verts.len());
    for (index, ring) in face_verts.iter().enumerate() {
        let ring_keys: Vec<VertexKey> = ring.iter().map(|&vertex| verts[vertex]).collect();
        let face = mesh.face_create_verts(&ring_keys, FaceCreateFlags::NO_DUPLICATE);
        faces.push(face);
        if destinations.contains(&index) {
            continue;
        }
        mesh.set_face_material_index(face, source_material(index));
        for (face_loop, &vertex) in mesh.face_loop_keys(face).into_iter().zip(ring.iter()) {
            mesh.loop_attribs_mut().set_i32(
                corner_layer,
                face_loop.as_usize(),
                corner_id(index, vertex),
            );
        }
    }
    DistinctCornerMesh {
        mesh,
        verts,
        faces,
        corner_layer,
    }
}

impl DistinctCornerMesh {
    /// `face`'s material and its corner values at `ring`'s vertices, in the
    /// order `ring` lists them. `ring` must name all of `face`'s vertices.
    pub(crate) fn face_data(&self, face: FaceKey, ring: &[usize]) -> (i32, Vec<i32>) {
        let face_loops = self.mesh.face_loop_keys(face);
        assert_eq!(face_loops.len(), ring.len(), "the ring names every corner");
        let values = ring
            .iter()
            .map(|&vertex| {
                let corner = face_loops
                    .iter()
                    .find(|&&face_loop| self.mesh.loop_vertex(face_loop) == self.verts[vertex])
                    .expect("the face has a corner at the vertex");
                self.mesh
                    .loop_attribs()
                    .get_i32(self.corner_layer, corner.as_usize())
                    .expect("corner value read-back")
            })
            .collect();
        (self.mesh.face_material_index(face), values)
    }
}
