use std::collections::{
    hash_map::{Entry, HashMap},
    HashSet,
};

use glam::{Vec2, Vec3};

use crate::loopmesh::*;
use crate::triangulate::{self, axis_dominant_basis, beautify_polygon, ear_clip};

/// Order a vertex-key pair so the two orientations of an undirected edge give
/// the same key.
fn unordered_pair(a: VertexKey, b: VertexKey) -> (VertexKey, VertexKey) {
    if a.as_usize() <= b.as_usize() {
        (a, b)
    } else {
        (b, a)
    }
}

/// Axis-aligned 2D bounding box of a component's projected vertices,
/// used by the §1.2.3 hole-coalesce pass.
#[derive(Copy, Clone, Debug)]
struct BoundingBox2D {
    min: Vec2,
    max: Vec2,
}

impl BoundingBox2D {
    fn empty() -> Self {
        Self {
            min: Vec2::splat(f32::INFINITY),
            max: Vec2::splat(f32::NEG_INFINITY),
        }
    }

    fn expand(&mut self, p: Vec2) {
        self.min = self.min.min(p);
        self.max = self.max.max(p);
    }

    fn union(&mut self, other: &BoundingBox2D) {
        self.min = self.min.min(other.min);
        self.max = self.max.max(other.max);
    }

    fn overlaps(&self, other: &BoundingBox2D) -> bool {
        self.min.x <= other.max.x
            && other.min.x <= self.max.x
            && self.min.y <= other.max.y
            && other.min.y <= self.max.y
    }

    fn area(&self) -> f32 {
        let extent = (self.max - self.min).max(Vec2::ZERO);
        extent.x * extent.y
    }
}

/// Twice the signed area of a polygon, positive when it runs counter-clockwise.
/// Measured from its first corner, so that a small polygon far from the origin
/// keeps its sign.
fn twice_signed_area(polygon: &[Vec2]) -> f32 {
    let origin = polygon[0];
    polygon[1..]
        .windows(2)
        .map(|side| (side[0] - origin).perp_dot(side[1] - origin))
        .sum()
}

/// Triangulate a bridged keyhole polygon (§1.2.4) — a simple polygon whose
/// vertex sequence may repeat the two bridge endpoints — by ear-clipping with a
/// **full** interior-vertex rejection test. Unlike the single-loop ear-clip,
/// every candidate ear is checked against *all* remaining vertices (not only
/// reflex ones), which is what keeps any ear from escaping across the hole: a
/// hole-loop vertex inside a candidate triangle always rejects it. Emits index
/// triples into `coords`.
///
/// Accepts a polygon of either winding, and every triangle turns the way the
/// polygon does: facing them along the fill normal (§3.3) is the caller's job.
/// Produces *a* valid triangulation of the region-with-holes (§1.1 "any valid
/// triangulation"), leaving the hole empty.
fn triangle_fill_ear_clip_with_holes(coords: &[Vec2], out_tris: &mut Vec<[u32; 3]>) {
    let n = coords.len();
    if n < 3 {
        return;
    }

    // Signed area: positive ⇒ CCW. The interior of a convex corner is on the
    // left for a CCW polygon, on the right for CW; `interior_sign` carries that
    // so the ear/inclusion tests work for either winding.
    let interior_sign = if twice_signed_area(coords) >= 0.0 {
        1.0
    } else {
        -1.0
    };

    let cross = |o: Vec2, a: Vec2, b: Vec2| (a.x - o.x) * (b.y - o.y) - (a.y - o.y) * (b.x - o.x);
    // Strict point-in-triangle (apex `b`, neighbours `a`,`c`) for the polygon's
    // winding. A point shared with a triangle corner is treated as outside so a
    // repeated bridge vertex never rejects its own ear.
    let point_in_tri = |p: Vec2, a: Vec2, b: Vec2, c: Vec2| {
        let d1 = interior_sign * cross(a, b, p);
        let d2 = interior_sign * cross(b, c, p);
        let d3 = interior_sign * cross(c, a, p);
        d1 > 1e-9 && d2 > 1e-9 && d3 > 1e-9
    };

    let mut next: Vec<usize> = (0..n).map(|i| (i + 1) % n).collect();
    let mut prev: Vec<usize> = (0..n).map(|i| (i + n - 1) % n).collect();
    let mut remaining = n;
    let mut cursor = 0usize;
    let mut guard = 0usize;
    let guard_limit = n * n + n;

    while remaining > 3 {
        guard += 1;
        if guard > guard_limit {
            break;
        }
        let i_prev = prev[cursor];
        let i_next = next[cursor];
        let a = coords[i_prev];
        let b = coords[cursor];
        let c = coords[i_next];

        // Convex (an ear must turn toward the interior) and non-degenerate.
        let turn = interior_sign * cross(a, b, c);
        let is_convex = turn > 1e-12;

        let mut is_ear = is_convex;
        if is_ear {
            // Full inclusion test: reject if any *other* remaining vertex lies
            // strictly inside the candidate triangle (§1.2.4 hole guard).
            let mut probe = next[i_next];
            while probe != i_prev {
                if probe != cursor
                    && coords[probe] != a
                    && coords[probe] != b
                    && coords[probe] != c
                    && point_in_tri(coords[probe], a, b, c)
                {
                    is_ear = false;
                    break;
                }
                probe = next[probe];
            }
        }

        if is_ear {
            out_tris.push([i_prev as u32, cursor as u32, i_next as u32]);
            next[i_prev] = i_next;
            prev[i_next] = i_prev;
            remaining -= 1;
            cursor = i_prev;
            guard = 0;
        } else {
            cursor = i_next;
        }
    }

    if remaining == 3 {
        let i_prev = prev[cursor];
        let i_next = next[cursor];
        out_tris.push([i_prev as u32, cursor as u32, i_next as u32]);
    }
}

/// Projected bounding box of a single loop, for the §1.2.3 outer-loop ordering.
fn loop_box(
    mesh: &LoopMesh,
    loop_verts: &[VertexKey],
    project: &impl Fn(&LoopMesh, VertexKey) -> Vec2,
) -> BoundingBox2D {
    let mut bbox = BoundingBox2D::empty();
    for &v in loop_verts {
        bbox.expand(project(mesh, v));
    }
    bbox
}

/// §3.2 step 4: a fill normal, supplied or derived, whose squared length is not
/// above this, NaN included, is replaced by +Z.
const MIN_FILL_NORMAL_LEN_SQ: f32 = 1e-35;

/// The zero guard of §3.2 step 4, for a supplied vector and a derived sum
/// alike.
fn normalize_or_plus_z(vector: Vec3) -> Vec3 {
    let length_squared = vector.length_squared();
    // Tested with `>` so that a NaN length falls to +Z as well.
    if length_squared > MIN_FILL_NORMAL_LEN_SQ {
        vector / length_squared.sqrt()
    } else {
        Vec3::Z
    }
}

/// The input edges met so far at one vertex while the corners of §3.1 are
/// gathered.
struct InputEdgesAtVertex {
    /// Distinct input edges at the vertex, saturating at three: a corner asks
    /// only whether there are exactly two.
    edge_count: u8,
    /// The first two of them in buffer order, each with its far end.
    first_two: [(EdgeKey, VertexKey); 2],
}

impl InputEdgesAtVertex {
    fn with_first(edge: EdgeKey, far_end: VertexKey) -> Self {
        Self {
            edge_count: 1,
            first_two: [(edge, far_end); 2],
        }
    }

    /// Count `edge` unless the buffer has named it before: a corner counts
    /// members of the input set, not buffer entries.
    fn record(&mut self, edge: EdgeKey, far_end: VertexKey) {
        let already_counted = self
            .first_two
            .iter()
            .take(self.edge_count as usize)
            .any(|&(counted_edge, _)| counted_edge == edge);
        if already_counted {
            return;
        }
        if let Some(slot) = self.first_two.get_mut(self.edge_count as usize) {
            *slot = (edge, far_end);
        }
        self.edge_count = (self.edge_count + 1).min(3);
    }
}

/// Parameters for [`LoopMesh::triangle_fill`], mirroring the operator's BMOP
/// slot knobs.
///
/// Algorithm in
/// [`TRIANGLE_FILL.md`](../../../../bmesh-guides/operators/TRIANGLE_FILL.md)
/// §1.
#[derive(Copy, Clone, Debug, Default)]
pub struct TriangleFillParams {
    /// When set, run the beautify edge-rotation pass after the raw fill (§6):
    /// rotate the fill's interior diagonals toward a Delaunay-like
    /// triangulation, before the §7 dissolve (so beautify runs before dissolve
    /// when both flags are set). Applied to the whole fill region — the
    /// single-loop (no-holes) fill and the bridged with-holes/keyhole fill
    /// (§1.2.4) alike; on the keyhole, the region's loop edges, hole rims, and
    /// the zero-width bridge slit are protected so only genuine interior
    /// diagonals rotate and no diagonal escapes into the hole.
    pub use_beauty: bool,
    /// When set, dissolve the fill's new interior edges into larger n-gons
    /// after the fill (§7).
    pub use_dissolve: bool,
    /// Projection-plane normal, which is also the side the fill faces (§1/§3).
    /// It need not be unit length.
    ///
    /// `None` (the default) and an exactly zero vector (every component `0.0`
    /// or `-0.0`) both derive the normal from the input geometry (§3), and the
    /// §4 winding vote may then flip the fill. Any other vector counts as
    /// supplied and skips the vote, however small it is. A supplied vector is
    /// normalised when its squared length, computed in `f32`, is above `1e-35`;
    /// a shorter one, or one with a NaN component, is replaced by +Z (§3.2
    /// step 4).
    pub normal: Option<Vec3>,
}

/// The `geom.out` of [`LoopMesh::triangle_fill`]: every **new** interior edge
/// and **new** fill face the operator created (§1). Input boundary edges are
/// never reported. After a dissolve pass the surviving joined faces and
/// surviving fill edges are reported.
#[derive(Clone, Debug, Default)]
pub struct TriangleFillResult {
    edges: Vec<EdgeKey>,
    faces: Vec<FaceKey>,
}

impl TriangleFillResult {
    pub fn edges(&self) -> &[EdgeKey] {
        &self.edges
    }
    pub fn faces(&self) -> &[FaceKey] {
        &self.faces
    }
    pub fn is_empty(&self) -> bool {
        self.edges.is_empty() && self.faces.is_empty()
    }
}

impl LoopMesh {
    /// Span the empty region bounded by an undirected set of `edges` with
    /// triangles (§1). The operator never creates a vertex (every corner is
    /// an existing input endpoint, §2) and never deletes an input edge.
    ///
    /// Algorithm in
    /// [`TRIANGLE_FILL.md`](../../../../bmesh-guides/operators/TRIANGLE_FILL.md):
    /// the fill is a planar triangulation of the bounded region (§1.1 — the
    /// contract is *any* valid triangulation, optionally beautified), the
    /// projection plane comes from the derived or supplied normal (§3), the
    /// faces across the input boundary edges vote once on the winding of the
    /// whole call (§4), each triangle is materialised with the no-double edge
    /// discipline (§5), and — when `params.use_dissolve` is set — the new
    /// interior edges are JFKE-joined back into n-gons (§7).
    ///
    /// A `params.normal` that is not exactly zero skips the §4 winding vote, and
    /// the fill faces it, or +Z when it is too short to normalise or NaN;
    /// [`TriangleFillParams::normal`] has the details.
    ///
    /// **Scope:** a single simple closed loop rides the fast path
    /// ([`Self::triangle_fill_order_single_loop`] → ear-clip). An edge set
    /// that is *not* one simple closed loop — multiple disjoint loops, an
    /// annulus/hole, an open chain, or loose edges (§8) — is handled by the
    /// region-discovery path (§1.2): connected-component labelling (§1.2.1),
    /// loose-edge / dangling-chain trim (§1.2.2), bounding-box coalescing of
    /// components into fill regions (§1.2.3), and a with-holes fill that leaves
    /// an enclosed inner loop empty (§1.2.4). Multiple disjoint regions are
    /// triangulated independently in the one call and share its normal and its
    /// §4 vote; loose edges create nothing.
    ///
    /// **`use_beauty`:** when set, the beautify post-pass (§6) rotates the
    /// fill's interior diagonals toward a Delaunay-like triangulation before the
    /// §7 dissolve. Applied to the whole fill region — both the single-loop
    /// (no-holes) fill and the bridged with-holes/keyhole fill (§1.2.4); on the
    /// keyhole, loop edges, hole rims, and the bridge slit are protected so only
    /// interior diagonals rotate.
    pub fn triangle_fill(
        &mut self,
        edges: &[EdgeKey],
        params: &TriangleFillParams,
    ) -> TriangleFillResult {
        self.run_operator_refreshing_normals(|mesh| mesh.triangle_fill_body(edges, params))
    }

    fn triangle_fill_body(
        &mut self,
        edges: &[EdgeKey],
        params: &TriangleFillParams,
    ) -> TriangleFillResult {
        let mut result = TriangleFillResult::default();

        // §8: fewer than three edges can bound no region.
        if edges.len() < 3 {
            return result;
        }

        // §3 — one fill normal for the whole call, supplied or derived from
        // every input edge, so disjoint regions share a projection and a
        // default facing.
        let (fill_normal, normal_was_derived) = match params.normal {
            // Compared by component: the squared length of a tiny non-zero
            // vector underflows to zero.
            Some(supplied) if supplied != Vec3::ZERO => (normalize_or_plus_z(supplied), false),
            _ => (self.triangle_fill_derive_normal(edges), true),
        };

        // Every region is triangulated before any face is created: the §4 vote
        // is over all of them and must see only the faces the call started with.
        let mut fill_triangles: Vec<[VertexKey; 3]> = Vec::new();
        let mut bridge_pairs: Vec<(VertexKey, VertexKey)> = Vec::new();
        if let Some(loop_verts) = self.triangle_fill_order_single_loop(edges) {
            // Fast path: the whole edge set is one simple closed loop.
            self.triangle_fill_region(
                &[loop_verts],
                fill_normal,
                params,
                &mut fill_triangles,
                &mut bridge_pairs,
            );
        } else {
            // §1.2 region-discovery path: multiple loops, an annulus/hole, an
            // open chain, or loose edges. Decompose the net into regions, trim
            // dangling edges, and fill each region (holes left empty).
            for region_loops in self.triangle_fill_discover_regions(edges, fill_normal) {
                self.triangle_fill_region(
                    &region_loops,
                    fill_normal,
                    params,
                    &mut fill_triangles,
                    &mut bridge_pairs,
                );
            }
        }

        if fill_triangles.is_empty() {
            return result;
        }

        // Every edge the fill need not report as new. It starts as the input
        // edges, which pre-existed and must survive the dissolve pass (§7), and
        // is exactly those while the vote reads it. The capacity also holds the
        // interior edges of any region with at most one hole.
        let mut accounted_edges: HashSet<EdgeKey> = HashSet::with_capacity(2 * edges.len());
        accounted_edges.extend(edges.iter().copied());

        // §4 — one decision for the call, and only for a derived normal.
        if normal_was_derived && self.triangle_fill_winding_vote(&accounted_edges, &fill_triangles)
        {
            for triangle in &mut fill_triangles {
                triangle.swap(1, 2);
            }
        }

        // §5 — materialise each triangle with no-double edge creation. An edge
        // is interior iff it is not one of the input edges.
        let mut interior_edges: Vec<EdgeKey> = Vec::new();
        let mut created_faces: Vec<FaceKey> = Vec::with_capacity(fill_triangles.len());
        for triangle in &fill_triangles {
            let face = self.face_create_verts(triangle, FaceCreateFlags::NO_DUPLICATE);
            created_faces.push(face);
            for edge in self.face_edge_keys(face) {
                if accounted_edges.insert(edge) {
                    interior_edges.push(edge);
                }
            }
        }

        if params.use_dissolve {
            // Seed the survivor set with *every* fill face just created, so a
            // face whose edges are never visited as a manifold interior edge
            // (e.g. the lone triangle of a 3-edge loop) is still reported in
            // geom.out (§1/§7).
            //
            // §7/§8 — the §1.2.4 bridge edges, which join a hole rim into the
            // outer boundary, are protected from the pass. JFKE-joining across
            // one would merge the hole rim into the outer disk and fill the
            // hole; keeping it as a surviving slit edge leaves the dissolved
            // annulus with its hole empty (χ = 0). Only a region with holes has
            // any.
            let protected_edges: HashSet<EdgeKey> = bridge_pairs
                .iter()
                .filter_map(|&(outer_vertex, hole_vertex)| {
                    self.query_edge_exists(outer_vertex, hole_vertex)
                })
                .collect();
            self.triangle_fill_dissolve(
                &interior_edges,
                created_faces,
                &protected_edges,
                &mut result,
            );
        } else {
            result.faces = created_faces;
            result.edges = interior_edges;
        }

        result
    }

    /// Triangulate one region — an outer loop plus zero or more enclosed hole
    /// loops (§1.2.4) — appending its triangles, wound to face the fill normal
    /// (§3.3), and its bridge pairs to the caller's accumulators. Creates no
    /// face: the winding is settled only by the call-wide §4 vote. The fill is a
    /// planar triangulation of the outer-with-holes region; a hole is bridged
    /// into the outer boundary so the band between them is tiled while the hole
    /// stays empty.
    ///
    /// `region_loops[0]` is the outer loop; `region_loops[1..]` are holes. A
    /// single-loop region (no holes) is the §1.1 simple-polygon case.
    fn triangle_fill_region(
        &self,
        region_loops: &[Vec<VertexKey>],
        fill_normal: Vec3,
        params: &TriangleFillParams,
        fill_triangles: &mut Vec<[VertexKey; 3]>,
        bridge_pairs: &mut Vec<(VertexKey, VertexKey)>,
    ) {
        let outer = &region_loops[0];
        if outer.len() < 3 {
            return;
        }

        // This frame's third axis is `+fill_normal` (`axis_u × axis_w =
        // fill_normal`), the opposite of the one §3.3 describes, whose third
        // axis is `-n` and whose sweep emits clockwise triangles. Here a
        // triangle must wind counter-clockwise in the projection to face `+n`.
        let (axis_u, axis_w) = axis_dominant_basis(fill_normal);
        let project = |mesh: &LoopMesh, v: VertexKey| {
            let p = mesh.vertex_position(v);
            Vec2::new(axis_u.dot(p), axis_w.dot(p))
        };

        // §1.2.4 — bridge each hole loop into the outer boundary, yielding a
        // single simple-polygon vertex sequence whose triangulation leaves the
        // hole empty. With no holes this is just the outer loop verbatim.
        let has_holes = region_loops.len() > 1;
        let (sweep_verts, region_bridges) = self.triangle_fill_bridge_holes(region_loops, &project);
        let projected: Vec<Vec2> = sweep_verts.iter().map(|&v| project(self, v)).collect();

        let mut tris: Vec<[u32; 3]> = Vec::with_capacity(sweep_verts.len());
        if has_holes {
            // A bridged keyhole is a simple polygon, but its repeated bridge
            // vertices and zero-width slit defeat the single-loop ear-clip's
            // convex-skip fast path (§1.2.4 needs the interior-vertex test to
            // run against *every* candidate, not only reflex ones). Use the
            // full-inclusion triangulator so no ear escapes across the hole.
            triangle_fill_ear_clip_with_holes(&projected, &mut tris);
        } else {
            ear_clip(&projected, 0, &mut tris);
        }
        if tris.is_empty() {
            return;
        }

        // §6 — beautify post-pass: rotate the fill's interior diagonals toward
        // a Delaunay-like triangulation before any faces are materialised. Only
        // which interior diagonals exist changes; the boundary edges and the
        // vertex set are untouched. Mutating `tris` here (before face creation,
        // hence before the §7 dissolve in `triangle_fill`) is what satisfies
        // §6's "beautify before dissolve" ordering.
        if params.use_beauty {
            if has_holes {
                // The bridged keyhole is one polygon, but its sequence repeats
                // the two bridge endpoints and carries a zero-width slit, so the
                // simple-polygon index-adjacency perimeter rule is unsafe (it
                // could rotate a diagonal into the slit or across the hole).
                // Drive beautify with an explicit boundary predicate over the
                // region's *actual* loop edges (outer loop + every hole rim),
                // keyed on VertexKey so a vertex repeated at several sweep
                // indices is protected at all of them. Beautify then only
                // rotates genuine interior diagonals (§6).
                let boundary_pairs = self.triangle_fill_boundary_pairs(region_loops);
                let is_boundary = |a: u32, b: u32| {
                    let va = sweep_verts[a as usize];
                    let vb = sweep_verts[b as usize];
                    // A repeated bridge vertex at two distinct sweep indices is
                    // a zero-width slit edge — always fixed.
                    va == vb || boundary_pairs.contains(&unordered_pair(va, vb))
                };
                triangulate::beautify_polygon_protected(&projected, &mut tris, is_boundary);
            } else {
                beautify_polygon(&projected, &mut tris);
            }
        }

        // §3.3 — turn the triangles over when they face away from the fill
        // normal. In a region that does not cross itself they all share one
        // turn, but which one depends on the triangulator: `ear_clip` returns
        // them clockwise from either walk of the loop, and a bridged region's
        // follow its chain. So the turn is read off the triangles themselves.
        // This follows beautify, whose choice among equal-cost swaps depends on
        // the triangles' corner order. A region with no projected area has no
        // side to turn and keeps its walk order.
        let twice_facing_area: f32 = tris
            .iter()
            .map(|tri| twice_signed_area(&tri.map(|corner| projected[corner as usize])))
            .sum();
        if twice_facing_area < 0.0 {
            for tri in &mut tris {
                tri.swap(1, 2);
            }
        }

        // A bridge introduces the same vertex twice in `sweep_verts`; a triangle
        // that would collapse onto a repeated vertex is degenerate (zero area
        // in the band) and is dropped rather than creating a self-edge. It
        // takes no vote with it: its two remaining sides are one edge run both
        // ways, which cancel.
        fill_triangles.reserve(tris.len());
        fill_triangles.extend(
            tris.iter()
                .map(|tri| tri.map(|corner| sweep_verts[corner as usize]))
                .filter(|&[first, second, third]| {
                    first != second && second != third && third != first
                }),
        );
        bridge_pairs.extend(region_bridges);
    }

    /// §1.2.4 — splice every hole loop of a region into its outer loop with a
    /// bridge diagonal, producing a single simple-polygon vertex sequence. The
    /// bridge re-enters the outer chain so the band between outer and hole is
    /// fillable while the hole interior is left empty. Each hole is wound
    /// opposite to the outer loop (in projection) so the bridged polygon stays
    /// simple.
    ///
    /// Returns the spliced chain and, for each hole, the undirected VertexKey
    /// pair of its bridge endpoints (outer vertex, hole vertex). Those pairs are
    /// the bridge/slit edges the §7 dissolve must protect: a bridge separates the
    /// band from the hole, so joining across it would merge the hole rim into the
    /// outer disk and fill the hole (§8 requires the hole to stay empty).
    fn triangle_fill_bridge_holes(
        &self,
        region_loops: &[Vec<VertexKey>],
        project: &impl Fn(&LoopMesh, VertexKey) -> Vec2,
    ) -> (Vec<VertexKey>, Vec<(VertexKey, VertexKey)>) {
        let mut chain: Vec<VertexKey> = region_loops[0].clone();
        let mut bridge_pairs: Vec<(VertexKey, VertexKey)> = Vec::new();
        if region_loops.len() == 1 {
            return (chain, bridge_pairs);
        }

        let outer_ccw = self.triangle_fill_loop_is_ccw(&chain, project);
        for hole in &region_loops[1..] {
            if hole.len() < 3 {
                continue;
            }
            // Wind the hole opposite to the outer loop so the bridged polygon
            // is simple (the band stays on one side of the bridge).
            let mut hole_seq = hole.clone();
            if self.triangle_fill_loop_is_ccw(&hole_seq, project) == outer_ccw {
                hole_seq.reverse();
            }

            // Bridge at the closest outer/hole vertex pair (a short bridge is
            // the least likely to cross the band geometry).
            let (outer_index, hole_index) =
                self.triangle_fill_closest_pair(&chain, &hole_seq, project);
            bridge_pairs.push(unordered_pair(chain[outer_index], hole_seq[hole_index]));

            // Splice: ... outer[outer_index], hole[hole_index..], hole[hole_index],
            // outer[outer_index] ... — the repeated outer and hole vertices are
            // the two bridge endpoints, traversed out along the bridge, around
            // the hole, and back.
            let mut spliced: Vec<VertexKey> = Vec::with_capacity(chain.len() + hole_seq.len() + 2);
            spliced.extend_from_slice(&chain[..=outer_index]);
            for offset in 0..hole_seq.len() {
                spliced.push(hole_seq[(hole_index + offset) % hole_seq.len()]);
            }
            spliced.push(hole_seq[hole_index]);
            spliced.extend_from_slice(&chain[outer_index..]);
            chain = spliced;
        }
        (chain, bridge_pairs)
    }

    /// Collect every region-boundary edge as an undirected VertexKey pair: the
    /// outer loop's edges and every hole rim's edges (§1.2.4). The §6 beautify
    /// pass treats these as fixed — it may rotate only genuine interior
    /// diagonals, never a loop edge — which is what keeps a rotation from
    /// escaping the region or covering a hole.
    fn triangle_fill_boundary_pairs(
        &self,
        region_loops: &[Vec<VertexKey>],
    ) -> std::collections::HashSet<(VertexKey, VertexKey)> {
        let mut pairs = std::collections::HashSet::new();
        for loop_verts in region_loops {
            let n = loop_verts.len();
            if n < 2 {
                continue;
            }
            for i in 0..n {
                let a = loop_verts[i];
                let b = loop_verts[(i + 1) % n];
                pairs.insert(unordered_pair(a, b));
            }
        }
        pairs
    }

    /// True when the loop runs counter-clockwise in the projection plane.
    fn triangle_fill_loop_is_ccw(
        &self,
        loop_verts: &[VertexKey],
        project: &impl Fn(&LoopMesh, VertexKey) -> Vec2,
    ) -> bool {
        let projected: Vec<Vec2> = loop_verts.iter().map(|&v| project(self, v)).collect();
        twice_signed_area(&projected) > 0.0
    }

    /// Index pair `(outer_index, hole_index)` minimising the projected
    /// distance between an outer-loop vertex and a hole-loop vertex — the
    /// bridge endpoints for [`Self::triangle_fill_bridge_holes`].
    fn triangle_fill_closest_pair(
        &self,
        outer: &[VertexKey],
        hole: &[VertexKey],
        project: &impl Fn(&LoopMesh, VertexKey) -> Vec2,
    ) -> (usize, usize) {
        let mut best = (0usize, 0usize);
        let mut best_dist = f32::INFINITY;
        for (oi, &ov) in outer.iter().enumerate() {
            let op = project(self, ov);
            for (hi, &hv) in hole.iter().enumerate() {
                let dist = op.distance_squared(project(self, hv));
                if dist < best_dist {
                    best_dist = dist;
                    best = (oi, hi);
                }
            }
        }
        best
    }

    /// §1.2.1–§1.2.3 — decompose the input edge net into fill regions. Each
    /// returned region is a list of closed loops: index 0 the outer loop, the
    /// rest enclosed holes. Loose edges and dangling chains (§1.2.2) are
    /// trimmed and contribute no region.
    fn triangle_fill_discover_regions(
        &self,
        edges: &[EdgeKey],
        fill_normal: Vec3,
    ) -> Vec<Vec<Vec<VertexKey>>> {
        // §1.2.2 — iterative leaf-trim: repeatedly drop every edge incident to
        // a valence-1 vertex until only edges that lie on a cycle survive.
        let mut surviving: Vec<EdgeKey> = Vec::new();
        let mut degree: HashMap<VertexKey, u32> = HashMap::new();
        for &edge in edges {
            let [v0, v1] = self.edge_vert_keys(edge);
            if v0 == v1 {
                continue;
            }
            surviving.push(edge);
            *degree.entry(v0).or_default() += 1;
            *degree.entry(v1).or_default() += 1;
        }
        let mut changed = true;
        while changed {
            changed = false;
            let mut kept: Vec<EdgeKey> = Vec::with_capacity(surviving.len());
            for &edge in &surviving {
                let [v0, v1] = self.edge_vert_keys(edge);
                if degree[&v0] == 1 || degree[&v1] == 1 {
                    *degree.get_mut(&v0).unwrap() -= 1;
                    *degree.get_mut(&v1).unwrap() -= 1;
                    changed = true;
                } else {
                    kept.push(edge);
                }
            }
            surviving = kept;
        }
        if surviving.is_empty() {
            return Vec::new();
        }

        // §1.2.1 — connected-component labelling over the surviving cycle
        // edges, then order each component into its closed loops.
        let mut component_of: HashMap<VertexKey, usize> = HashMap::new();
        let mut adjacency: HashMap<VertexKey, smallvec::SmallVec<[VertexKey; 4]>> = HashMap::new();
        for &edge in &surviving {
            let [v0, v1] = self.edge_vert_keys(edge);
            adjacency.entry(v0).or_default().push(v1);
            adjacency.entry(v1).or_default().push(v0);
        }
        let mut component_loops: Vec<Vec<Vec<VertexKey>>> = Vec::new();
        let mut stack: Vec<VertexKey> = Vec::new();
        for &edge in &surviving {
            let [seed, _] = self.edge_vert_keys(edge);
            if component_of.contains_key(&seed) {
                continue;
            }
            let component_index = component_loops.len();
            let mut component_verts: Vec<VertexKey> = Vec::new();
            stack.push(seed);
            component_of.insert(seed, component_index);
            while let Some(v) = stack.pop() {
                component_verts.push(v);
                for &neighbour in &adjacency[&v] {
                    if !component_of.contains_key(&neighbour) {
                        component_of.insert(neighbour, component_index);
                        stack.push(neighbour);
                    }
                }
            }
            let loops = self.triangle_fill_extract_loops(&component_verts, &adjacency);
            component_loops.push(loops);
        }

        // §1.2.3 — coalesce components whose 2D bounding boxes overlap into one
        // region (no point-in-polygon / nesting test), boxed in the fill plane.
        self.triangle_fill_coalesce_regions(component_loops, fill_normal)
    }

    /// Order one component's vertices into its constituent closed loops. A
    /// component is usually one loop; a figure-eight or multi-cycle component
    /// yields several. Each loop walks degree-2 chains; higher-degree junctions
    /// pick an unused incident edge.
    fn triangle_fill_extract_loops(
        &self,
        component_verts: &[VertexKey],
        adjacency: &HashMap<VertexKey, smallvec::SmallVec<[VertexKey; 4]>>,
    ) -> Vec<Vec<VertexKey>> {
        // Track unused undirected edges as a multiset of neighbour slots.
        let mut remaining: HashMap<VertexKey, Vec<VertexKey>> = HashMap::new();
        for &v in component_verts {
            remaining.insert(v, adjacency[&v].to_vec());
        }
        let take_edge =
            |remaining: &mut HashMap<VertexKey, Vec<VertexKey>>, from: VertexKey, to: VertexKey| {
                if let Some(slots) = remaining.get_mut(&from) {
                    if let Some(pos) = slots.iter().position(|&n| n == to) {
                        slots.swap_remove(pos);
                    }
                }
                if let Some(slots) = remaining.get_mut(&to) {
                    if let Some(pos) = slots.iter().position(|&n| n == from) {
                        slots.swap_remove(pos);
                    }
                }
            };

        let mut loops: Vec<Vec<VertexKey>> = Vec::new();
        for &start in component_verts {
            while !remaining[&start].is_empty() {
                let mut loop_verts: Vec<VertexKey> = vec![start];
                let first_step = remaining[&start][0];
                take_edge(&mut remaining, start, first_step);
                let mut next = first_step;
                while next != start {
                    loop_verts.push(next);
                    let following = remaining
                        .get(&next)
                        .and_then(|slots| slots.first().copied());
                    let Some(following) = following else {
                        break;
                    };
                    take_edge(&mut remaining, next, following);
                    next = following;
                }
                if loop_verts.len() >= 3 && next == start {
                    loops.push(loop_verts);
                }
            }
        }
        loops
    }

    /// §1.2.3 — group components into regions by transitive 2D bounding-box
    /// overlap. The region's loops are concatenated with the largest-box loop
    /// first (the outer loop); the rest are treated as holes by the fill.
    fn triangle_fill_coalesce_regions(
        &self,
        component_loops: Vec<Vec<Vec<VertexKey>>>,
        fill_normal: Vec3,
    ) -> Vec<Vec<Vec<VertexKey>>> {
        let component_count = component_loops.len();

        let (axis_u, axis_w) = axis_dominant_basis(fill_normal);
        let project = |mesh: &LoopMesh, v: VertexKey| {
            let p = mesh.vertex_position(v);
            Vec2::new(axis_u.dot(p), axis_w.dot(p))
        };

        let mut boxes: Vec<BoundingBox2D> = vec![BoundingBox2D::empty(); component_count];
        for (i, loops) in component_loops.iter().enumerate() {
            for loop_verts in loops {
                for &v in loop_verts {
                    boxes[i].expand(project(self, v));
                }
            }
        }

        // Union-find by transitive box overlap.
        let mut target: Vec<usize> = (0..component_count).collect();
        fn find(target: &mut [usize], mut i: usize) -> usize {
            while target[i] != i {
                target[i] = target[target[i]];
                i = target[i];
            }
            i
        }
        for a in 0..component_count {
            for b in (a + 1)..component_count {
                if boxes[a].overlaps(&boxes[b]) {
                    let ra = find(&mut target, a);
                    let rb = find(&mut target, b);
                    if ra != rb {
                        target[rb] = ra;
                        let merged = boxes[rb];
                        boxes[ra].union(&merged);
                    }
                }
            }
        }

        // Gather each region's loops; order so the largest-box loop is first
        // (the outer boundary, with the rest as holes).
        // Indexed by root component so regions come out in component order.
        let mut regions: Vec<Vec<Vec<VertexKey>>> = vec![Vec::new(); component_count];
        for (i, loops) in component_loops.into_iter().enumerate() {
            let root = find(&mut target, i);
            regions[root].extend(loops);
        }
        let mut out: Vec<Vec<Vec<VertexKey>>> = Vec::new();
        for mut loops in regions {
            loops.retain(|l| l.len() >= 3);
            if loops.is_empty() {
                continue;
            }
            loops.sort_by(|a, b| {
                let box_a = loop_box(self, a, &project);
                let box_b = loop_box(self, b, &project);
                box_b
                    .area()
                    .partial_cmp(&box_a.area())
                    .unwrap_or(std::cmp::Ordering::Equal)
            });
            out.push(loops);
        }
        out
    }

    /// Order an undirected edge set into a single simple closed loop's vertex
    /// cycle, or `None` if the edges do not form exactly one such loop (every
    /// vertex must have degree exactly two within the set, and the set must be
    /// a single connected cycle covering all its edges).
    fn triangle_fill_order_single_loop(&self, edges: &[EdgeKey]) -> Option<Vec<VertexKey>> {
        let mut adjacency: HashMap<VertexKey, smallvec::SmallVec<[VertexKey; 2]>> = HashMap::new();
        for &edge in edges {
            let [v0, v1] = self.edge_vert_keys(edge);
            if v0 == v1 {
                return None;
            }
            adjacency.entry(v0).or_default().push(v1);
            adjacency.entry(v1).or_default().push(v0);
        }
        // A single simple cycle has every vertex at degree exactly two.
        if adjacency.values().any(|neighbors| neighbors.len() != 2) {
            return None;
        }

        // Walk from the first input edge's first vertex toward its second, so
        // the loop order is fixed by the input rather than by hash order.
        let start = self.edge_vert_keys(*edges.first()?)[0];
        let mut ordered: Vec<VertexKey> = Vec::with_capacity(adjacency.len());
        let mut current = start;
        let mut previous: Option<VertexKey> = None;
        loop {
            ordered.push(current);
            let neighbors = &adjacency[&current];
            let next = if Some(neighbors[0]) == previous {
                neighbors[1]
            } else {
                neighbors[0]
            };
            previous = Some(current);
            current = next;
            if current == start {
                break;
            }
            // Unreachable safety net: a degree-2 net traversed from `start`
            // either closes back to `start` within `adjacency.len()` steps or is
            // a disjoint cycle (rejected by the post-loop coverage check). This
            // guards against an unbounded walk should that invariant ever break.
            if ordered.len() > adjacency.len() {
                return None;
            }
        }
        // The walk closed back to `start` — reject if it did not cover every
        // vertex of the net (disjoint cycles).
        if ordered.len() != adjacency.len() {
            return None;
        }
        Some(ordered)
    }

    /// Derive the fill normal `n` of §3 from the input edges: the corner
    /// normals of §3.1, summed as §3.2 lays out and normalised under step 4's
    /// guard. `+n` is the side the fill faces before any §4 vote (§3.3).
    fn triangle_fill_derive_normal(&self, edges: &[EdgeKey]) -> Vec3 {
        normalize_or_plus_z(self.triangle_fill_corner_normal_sum(edges))
    }

    /// The vector §3.2 steps 1 to 3 arrive at, before step 4 normalises it.
    fn triangle_fill_corner_normal_sum(&self, edges: &[EdgeKey]) -> Vec3 {
        // §3.1 visit order: vertices as the buffer first names them, each edge
        // giving its first stored endpoint and then its second.
        let mut visit_order: Vec<VertexKey> = Vec::with_capacity(edges.len());
        let mut input_edges_at: HashMap<VertexKey, InputEdgesAtVertex> =
            HashMap::with_capacity(edges.len());
        for &edge in edges {
            let [first_endpoint, second_endpoint] = self.edge_vert_keys(edge);
            if first_endpoint == second_endpoint {
                continue;
            }
            for (vertex, far_end) in [
                (first_endpoint, second_endpoint),
                (second_endpoint, first_endpoint),
            ] {
                match input_edges_at.entry(vertex) {
                    Entry::Vacant(unseen) => {
                        visit_order.push(vertex);
                        unseen.insert(InputEdgesAtVertex::with_first(edge, far_end));
                    }
                    Entry::Occupied(mut seen) => seen.get_mut().record(edge, far_end),
                }
            }
        }

        // §3.1: a corner is a vertex where exactly two input edges meet,
        // counted before any dangling chain is trimmed.
        let mut corners: Vec<(f32, Vec3)> = Vec::with_capacity(visit_order.len());
        for &vertex in &visit_order {
            let input_edges = &input_edges_at[&vertex];
            if input_edges.edge_count != 2 {
                continue;
            }
            // Order the pair by the vertex's disk cycle, not by the buffer: an
            // exact length tie below takes its sign from that order.
            let [(buffer_first_edge, buffer_first_far), (buffer_second_edge, buffer_second_far)] =
                input_edges.first_two;
            let first_in_disk = self
                .iter_disk_edges(vertex)
                .find(|&edge| edge == buffer_first_edge || edge == buffer_second_edge);
            let (first_far, second_far) = if first_in_disk == Some(buffer_second_edge) {
                (buffer_second_far, buffer_first_far)
            } else {
                (buffer_first_far, buffer_second_far)
            };
            let position = self.vertex_position(vertex);
            let first_direction = self.vertex_position(first_far) - position;
            let second_direction = self.vertex_position(second_far) - position;
            // Shorter × longer. A tie fails the comparison and keeps disk order.
            let corner_normal =
                if first_direction.length_squared() > second_direction.length_squared() {
                    second_direction.cross(first_direction)
                } else {
                    first_direction.cross(second_direction)
                };
            corners.push((corner_normal.length_squared(), corner_normal));
        }

        // §3.2 step 3: stored vertex normals stand in only for a net with no
        // corner at all. Corners that all have zero magnitude keep a zero sum.
        if corners.is_empty() {
            return visit_order
                .iter()
                .map(|&vertex| self.vertex_normal(vertex))
                .sum();
        }

        // §3.2 steps 1 and 2: the seed is the corner of largest magnitude, the
        // first visited among equals (the sort is stable). The sum starts on
        // the seed and the walk then adds every corner, the seed included, so
        // the seed is counted twice.
        corners.sort_by(|(left_magnitude, _), (right_magnitude, _)| {
            right_magnitude.total_cmp(left_magnitude)
        });
        let (_, seed_normal) = corners[0];
        let mut normal_sum = seed_normal;
        for &(_, corner_normal) in &corners {
            normal_sum += if normal_sum.dot(corner_normal) < 0.0 {
                -corner_normal
            } else {
                corner_normal
            };
        }
        normal_sum
    }

    /// §4 winding vote over every triangle of the call, before any fill face
    /// exists: returns true if the whole fill should be flipped to agree with
    /// the existing faces across the input boundary edges.
    ///
    /// A side votes through the edge a lookup by its endpoints finds, and only
    /// if that edge is in the input and has exactly one face. The guide does not
    /// say which of two parallel edges the lookup finds; this takes
    /// [`Self::query_edge_exists`]'s answer.
    fn triangle_fill_winding_vote(
        &self,
        input_edges: &HashSet<EdgeKey>,
        fill_triangles: &[[VertexKey; 3]],
    ) -> bool {
        let only_loop = |edge: EdgeKey| {
            let mut radial_loops = self.iter_radial_loops(edge);
            match (radial_loops.next(), radial_loops.next()) {
                (Some(neighbour_loop), None) => Some(neighbour_loop),
                _ => None,
            }
        };
        if !input_edges.iter().any(|&edge| only_loop(edge).is_some()) {
            return false;
        }

        let mut total: i32 = 0;
        for &[first, second, third] in fill_triangles {
            for (start, end) in [(first, second), (second, third), (third, first)] {
                let voter = self
                    .query_edge_exists(start, end)
                    .filter(|edge| input_edges.contains(edge))
                    .and_then(only_loop);
                if let Some(neighbour_loop) = voter {
                    // Coherent normals need the two faces to run their shared
                    // edge in opposite directions.
                    total += if self.loop_vertex(neighbour_loop) == start {
                        -1
                    } else {
                        1
                    };
                }
            }
        }
        total < 0
    }

    /// True when `face_a` and `face_b` share — besides `joining_edge` — at least
    /// one *protected* edge. Joining the pair across `joining_edge` would then
    /// strand that protected edge as a same-face filament (and the join surgery
    /// would dissolve it), filling a hole the §1.2.4 bridge was keeping open.
    fn faces_share_protected_edge(
        &self,
        face_a: FaceKey,
        face_b: FaceKey,
        joining_edge: EdgeKey,
        protected_edges: &std::collections::HashSet<EdgeKey>,
    ) -> bool {
        let edges_b: std::collections::HashSet<EdgeKey> =
            self.face_edge_keys(face_b).into_iter().collect();
        self.face_edge_keys(face_a).into_iter().any(|edge| {
            edge != joining_edge && protected_edges.contains(&edge) && edges_b.contains(&edge)
        })
    }

    /// §7 dissolve pass: JFKE-join the two fill triangles flanking each new
    /// manifold interior edge, removing the edge; report the surviving joined
    /// faces and any surviving fill edges in `geom.out`.
    fn triangle_fill_dissolve(
        &mut self,
        interior_edges: &[EdgeKey],
        created_faces: Vec<FaceKey>,
        protected_edges: &std::collections::HashSet<EdgeKey>,
        result: &mut TriangleFillResult,
    ) {
        // Seed with every fill face created during materialisation (§5); each
        // join removes the two consumed faces and inserts the survivor, so a
        // face never touched by an interior-edge join (e.g. the single triangle
        // of a 3-edge loop) still survives to geom.out (§1/§7).
        let mut surviving_faces: std::collections::HashSet<FaceKey> =
            created_faces.iter().copied().collect();
        // Every face that ever survived, in creation / join order, so geom.out
        // lists faces in a fixed order rather than hash order.
        let mut face_order: Vec<FaceKey> = created_faces;
        for &edge in interior_edges {
            // The edge may already be gone (killed when an earlier neighbour
            // edge's join removed it) — skip stale keys.
            if self.edges.try_get(edge).is_none() {
                continue;
            }
            // §7/§8 — a §1.2.4 bridge/slit edge separates the band from its
            // hole; JFKE-joining across it would fill the hole. Leave it as a
            // surviving fill edge so a dissolved annulus keeps its hole empty
            // (χ = 0). The no-holes path never protects any edge, so its
            // dissolve is unaffected.
            if protected_edges.contains(&edge) {
                result.edges.push(edge);
                continue;
            }
            let radial = self.edge_loop_keys(edge);
            match radial.len() {
                2 => {
                    let face_a = self.loop_face(radial[0]);
                    let face_b = self.loop_face(radial[1]);
                    if face_a == face_b {
                        // Same-face filament — joining is undefined; leave it.
                        result.edges.push(edge);
                        continue;
                    }
                    // §7/§8 — when the two flanking faces share a *protected*
                    // edge in addition to `edge` (the case where dissolving the
                    // band's last spoke would close the annular ring), the join
                    // would consume the protected §1.2.4 bridge as a same-face
                    // filament and fill the hole. The JFKE precondition (a clean
                    // single-shared-edge merge that introduces no internal
                    // duplicate vertex) is violated, so the join is refused and
                    // `edge` survives — leaving the dissolved annulus open
                    // (χ = 0). Only the with-holes path populates `protected_
                    // edges`, so the no-holes dissolve is unaffected.
                    if !protected_edges.is_empty()
                        && self.faces_share_protected_edge(face_a, face_b, edge, protected_edges)
                    {
                        result.edges.push(edge);
                        continue;
                    }
                    if let Some(joined) = self.faces_join(&[face_a, face_b]) {
                        surviving_faces.remove(&face_a);
                        surviving_faces.remove(&face_b);
                        if surviving_faces.insert(joined) {
                            face_order.push(joined);
                        }
                    } else {
                        result.edges.push(edge);
                    }
                }
                0 => {
                    // Loose interior edge (degenerate net) — kill it (§7).
                    self.edge_kill(edge);
                }
                _ => {
                    // One or three-plus faces — joining undefined; leave it.
                    result.edges.push(edge);
                }
            }
        }
        face_order.retain(|face| surviving_faces.remove(face));
        result.faces = face_order;
    }
}

#[cfg(test)]
mod tests {
    use std::f32::consts::TAU;

    use glam::{Vec2, Vec3};

    use super::TriangleFillParams;
    use crate::loopmesh::*;

    /// Build a free wire ring of `n` verts on a unit circle in the z=0 plane,
    /// returning the ring edges in arbitrary (set) order.
    fn convex_wire_ring(mesh: &mut LoopMesh, n: usize) -> Vec<EdgeKey> {
        let verts: Vec<VertexKey> = (0..n)
            .map(|i| {
                let theta = (i as f32) * TAU / (n as f32);
                mesh.create_vertex(Vec3::new(theta.cos(), theta.sin(), 0.0))
            })
            .collect();
        (0..n)
            .map(|i| {
                mesh.create_edge(
                    [verts[i], verts[(i + 1) % n]],
                    EdgeCreateFlags::NO_DUPLICATE,
                )
            })
            .collect()
    }

    #[test]
    fn convex_hexagon_dissolve_to_single_ngon() {
        let mut mesh = LoopMesh::new();
        let edges = convex_wire_ring(&mut mesh, 6);
        let result = mesh.triangle_fill(
            &edges,
            &TriangleFillParams {
                use_beauty: false,
                use_dissolve: true,
                normal: None,
            },
        );
        assert_eq!(mesh.vertex_count(), 6, "no vertex created");
        assert_eq!(mesh.edge_count(), 6, "only boundary edges survive");
        assert_eq!(mesh.face_count(), 1, "convex loop dissolves to 1 n-gon");
        let face = mesh.face_keys()[0];
        assert_eq!(mesh.face_len(face), 6, "the n-gon spans all six corners");
        assert_eq!(
            result.faces().len(),
            1,
            "geom.out reports the single surviving dissolved n-gon"
        );
        mesh.validate_topology();
    }

    #[test]
    fn triangle_loop_dissolve_reports_single_fill_face() {
        // A 3-edge loop fills to one triangle and has *zero* interior
        // diagonals, so the dissolve pass joins nothing — the lone fill face
        // must still be reported in geom.out.
        let mut mesh = LoopMesh::new();
        let edges = convex_wire_ring(&mut mesh, 3);
        let result = mesh.triangle_fill(
            &edges,
            &TriangleFillParams {
                use_beauty: false,
                use_dissolve: true,
                normal: None,
            },
        );
        assert_eq!(mesh.vertex_count(), 3, "no vertex created");
        assert_eq!(mesh.edge_count(), 3, "only the three boundary edges");
        assert_eq!(mesh.face_count(), 1, "one fill triangle, live in the mesh");
        assert_eq!(
            result.faces().len(),
            1,
            "geom.out must report the lone fill triangle (no interior edges to join)"
        );
        mesh.validate_topology();
    }

    #[test]
    fn use_beauty_does_not_panic_and_fills() {
        // use_beauty is a caller-settable input: it must not abort, and the
        // beautified fill must still be a valid triangulation with the boundary
        // preserved.
        let mut mesh = LoopMesh::new();
        let edges = convex_wire_ring(&mut mesh, 6);
        let result = mesh.triangle_fill(
            &edges,
            &TriangleFillParams {
                use_beauty: true,
                use_dissolve: false,
                normal: None,
            },
        );
        assert_eq!(mesh.vertex_count(), 6, "no vertex created");
        assert_eq!(mesh.face_count(), 4, "hexagon → n-2 = 4 triangles");
        assert_eq!(result.faces().len(), 4);
        for face in mesh.face_keys() {
            assert_eq!(mesh.face_len(face), 3, "every fill face is a triangle");
        }
        // All six boundary edges survive (the beautify pass only re-routes
        // interior diagonals, never boundary edges).
        for &boundary in &edges {
            assert!(
                mesh.edges.try_get(boundary).is_some(),
                "boundary edge {boundary:?} must survive beautify"
            );
        }
        mesh.validate_topology();
    }

    /// A thin convex quad whose raw ear-clip diagonal differs from the
    /// beautified (Delaunay-like) diagonal. The four corners sit on a very flat
    /// rhombus: the horizontal diagonal is far shorter than the vertical one, so
    /// a quality-driven rotation prefers the short diagonal.
    fn thin_quad_ring(mesh: &mut LoopMesh) -> [VertexKey; 4] {
        // Corners 0,1,2,3 run clockwise seen from +Z. 0 and 2 are close
        // together on the x axis (short diagonal 0-2); 1 and 3 are far apart on
        // the y axis (long diagonal 1-3).
        let v0 = mesh.create_vertex(Vec3::new(-0.2, 0.0, 0.0));
        let v1 = mesh.create_vertex(Vec3::new(0.0, 3.0, 0.0));
        let v2 = mesh.create_vertex(Vec3::new(0.2, 0.0, 0.0));
        let v3 = mesh.create_vertex(Vec3::new(0.0, -3.0, 0.0));
        [v0, v1, v2, v3]
    }

    /// Returns the single interior diagonal of a quad fill as the unordered
    /// vertex pair `{a, b}` plus the live mesh: a fill of a 4-vertex loop emits
    /// 2 triangles sharing exactly one interior diagonal. `quad` is the four
    /// corner verts in ring order, so `quad[0]`/`quad[2]` is the short diagonal
    /// and `quad[1]`/`quad[3]` the long one. The ring is created and listed from
    /// `quad[1]`, which makes the raw fill take the long one.
    fn quad_fill_diagonal(use_beauty: bool) -> ([VertexKey; 4], VertexKey, VertexKey, LoopMesh) {
        let mut mesh = LoopMesh::new();
        let quad = thin_quad_ring(&mut mesh);
        let [v0, v1, v2, v3] = quad;
        let ring = [[v1, v2], [v2, v3], [v3, v0], [v0, v1]]
            .map(|endpoints| mesh.create_edge(endpoints, EdgeCreateFlags::NO_DUPLICATE));
        let result = mesh.triangle_fill(
            &ring,
            &TriangleFillParams {
                use_beauty,
                use_dissolve: false,
                normal: None,
            },
        );
        assert_eq!(result.faces().len(), 2, "quad → 2 triangles");
        assert_eq!(
            result.edges().len(),
            1,
            "quad fill has one interior diagonal"
        );
        let diagonal = result.edges()[0];
        let [a, b] = mesh.edge_vert_keys(diagonal);
        (quad, a, b, mesh)
    }

    #[test]
    fn use_beauty_rotates_interior_diagonal() {
        // The thin quad's two diagonals are very different lengths: the short
        // one is quad[0]-quad[2] (|x| ≈ 0.4), the long one quad[1]-quad[3]
        // (|y| = 6). The raw fill takes the long one, so landing on the short,
        // Delaunay-preferred one shows that the beautify pass rotated it.
        let (raw_quad, raw_a, raw_b, _) = quad_fill_diagonal(false);
        assert_eq!(
            super::unordered_pair(raw_a, raw_b),
            super::unordered_pair(raw_quad[1], raw_quad[3]),
            "the raw fill must start from the long diagonal"
        );
        let (quad, beauty_a, beauty_b, beauty_mesh) = quad_fill_diagonal(true);
        let short_pair = (quad[0], quad[2]);
        let on_short = (beauty_a == short_pair.0 && beauty_b == short_pair.1)
            || (beauty_a == short_pair.1 && beauty_b == short_pair.0);
        assert!(
            on_short,
            "beautify must land on the short (Delaunay-preferred) diagonal"
        );
        let beauty_len = beauty_mesh
            .vertex_position(beauty_a)
            .distance(beauty_mesh.vertex_position(beauty_b));
        let long_len = beauty_mesh
            .vertex_position(quad[1])
            .distance(beauty_mesh.vertex_position(quad[3]));
        assert!(
            beauty_len < long_len,
            "beautified diagonal ({beauty_len}) must be the short one, not the long ({long_len})"
        );
        beauty_mesh.validate_topology();
    }

    /// Fill a fresh n-gon ring with the supplied projection normal and return
    /// each fill face's normal projected onto the supplied axis. The ring is
    /// rebuilt each call so vertex/edge ordering is identical across calls —
    /// only the supplied normal differs.
    fn ring_fill_face_dots(n: usize, supplied: Vec3) -> Vec<f32> {
        let mut mesh = LoopMesh::new();
        let edges = convex_wire_ring(&mut mesh, n);
        let result = mesh.triangle_fill(
            &edges,
            &TriangleFillParams {
                use_beauty: false,
                use_dissolve: false,
                normal: Some(supplied),
            },
        );
        assert_eq!(result.faces().len(), n - 2, "n-gon → n-2 triangles");
        mesh.validate_topology();
        result
            .faces()
            .iter()
            .map(|&face| {
                mesh.face_normal_update(face);
                mesh.face_normal(face).dot(supplied.normalize())
            })
            .collect()
    }

    #[test]
    fn explicit_normal_supplied_projects_and_winds_consistently() {
        // A supplied normal is authoritative (§3/§4): this one is long enough to
        // normalise, so it sets the projection plane, the §4 winding vote is
        // skipped, and §3 fixes the default orientation so the fill *faces the
        // supplied normal* (wound CCW seen from +normal). Every fill face's
        // normal must therefore agree with the supplied normal (positive dot),
        // and the fill must be consistently wound.
        let dots = ring_fill_face_dots(5, Vec3::new(0.0, 0.3, 1.0));
        assert!(
            dots.iter().all(|d| *d > 0.0),
            "fill must face the supplied normal (positive dot): {dots:?}"
        );
    }

    #[test]
    fn explicit_normal_sign_flips_fill_orientation() {
        // §3: the supplied normal's sign drives the fill orientation. A +Z
        // normal yields fill faces pointing +Z; a −Z normal yields faces
        // pointing −Z. Flipping the supplied normal flips the fill.
        for &n in &[5usize, 6] {
            let plus = ring_fill_face_dots(n, Vec3::Z);
            assert!(
                plus.iter().all(|d| *d > 0.0),
                "+Z supplied normal must make fill faces point +Z: {plus:?}"
            );

            let minus = ring_fill_face_dots(n, -Vec3::Z);
            assert!(
                minus.iter().all(|d| *d > 0.0),
                "−Z supplied normal must make fill faces point −Z: {minus:?}"
            );

            // Cross-check the raw (un-projected) Z component flips sign with the
            // supplied normal: +Z fill faces have positive Z, −Z negative Z.
            let mut mesh_plus = LoopMesh::new();
            let edges_plus = convex_wire_ring(&mut mesh_plus, n);
            let res_plus = mesh_plus.triangle_fill(
                &edges_plus,
                &TriangleFillParams {
                    use_beauty: false,
                    use_dissolve: false,
                    normal: Some(Vec3::Z),
                },
            );
            let mut mesh_minus = LoopMesh::new();
            let edges_minus = convex_wire_ring(&mut mesh_minus, n);
            let res_minus = mesh_minus.triangle_fill(
                &edges_minus,
                &TriangleFillParams {
                    use_beauty: false,
                    use_dissolve: false,
                    normal: Some(-Vec3::Z),
                },
            );
            for &face in res_plus.faces() {
                mesh_plus.face_normal_update(face);
                assert!(mesh_plus.face_normal(face).z > 0.0, "+Z fill face faces +Z");
            }
            for &face in res_minus.faces() {
                mesh_minus.face_normal_update(face);
                assert!(
                    mesh_minus.face_normal(face).z < 0.0,
                    "−Z fill face faces −Z"
                );
            }
        }
    }

    #[test]
    fn convex_pentagon_dissolve_to_single_ngon() {
        let mut mesh = LoopMesh::new();
        let edges = convex_wire_ring(&mut mesh, 5);
        mesh.triangle_fill(
            &edges,
            &TriangleFillParams {
                use_beauty: false,
                use_dissolve: true,
                normal: None,
            },
        );
        assert_eq!(mesh.vertex_count(), 5, "no vertex created");
        assert_eq!(mesh.edge_count(), 5, "only boundary edges survive");
        assert_eq!(mesh.face_count(), 1, "odd-arity loop dissolves to 1 n-gon");
        assert_eq!(mesh.face_len(mesh.face_keys()[0]), 5);
        mesh.validate_topology();
    }

    #[test]
    fn raw_fill_emits_n_minus_two_triangles() {
        let mut mesh = LoopMesh::new();
        let n = 7;
        let edges = convex_wire_ring(&mut mesh, n);
        let result = mesh.triangle_fill(
            &edges,
            &TriangleFillParams {
                use_beauty: false,
                use_dissolve: false,
                normal: None,
            },
        );
        assert_eq!(mesh.vertex_count(), n, "no vertex created");
        assert_eq!(mesh.face_count(), n - 2, "simple n-gon → n-2 triangles");
        for face in mesh.face_keys() {
            assert_eq!(mesh.face_len(face), 3, "every fill face is a triangle");
        }
        // n boundary edges survive; the raw fill adds n-3 interior diagonals.
        assert_eq!(mesh.edge_count(), n + (n - 3));
        assert_eq!(
            result.edges().len(),
            n - 3,
            "geom.out reports only the new interior diagonals"
        );
        assert_eq!(result.faces().len(), n - 2);
        mesh.validate_topology();
    }

    #[test]
    fn fewer_than_three_edges_fills_nothing() {
        let mut mesh = LoopMesh::new();
        let v0 = mesh.create_vertex(Vec3::ZERO);
        let v1 = mesh.create_vertex(Vec3::X);
        let v2 = mesh.create_vertex(Vec3::Y);
        let e0 = mesh.create_edge([v0, v1], EdgeCreateFlags::NO_DUPLICATE);
        let e1 = mesh.create_edge([v1, v2], EdgeCreateFlags::NO_DUPLICATE);
        let result = mesh.triangle_fill(&[e0, e1], &TriangleFillParams::default());
        assert!(result.is_empty());
        assert_eq!(mesh.face_count(), 0);
    }

    /// Build a free wire ring of `n` verts on a circle of the given `radius`,
    /// centred at `center` in the z=0 plane, returning the ring edges.
    fn wire_ring_at(mesh: &mut LoopMesh, n: usize, center: Vec3, radius: f32) -> Vec<EdgeKey> {
        let verts: Vec<VertexKey> = (0..n)
            .map(|i| {
                let theta = (i as f32) * TAU / (n as f32);
                mesh.create_vertex(
                    center + Vec3::new(radius * theta.cos(), radius * theta.sin(), 0.0),
                )
            })
            .collect();
        (0..n)
            .map(|i| {
                mesh.create_edge(
                    [verts[i], verts[(i + 1) % n]],
                    EdgeCreateFlags::NO_DUPLICATE,
                )
            })
            .collect()
    }

    fn face_normal_z_signs(mesh: &mut LoopMesh) -> Vec<bool> {
        mesh.face_keys()
            .into_iter()
            .map(|face| {
                mesh.face_normal_update(face);
                mesh.face_normal(face).z > 0.0
            })
            .collect()
    }

    #[test]
    fn derived_winding_is_deterministic_and_shared_across_regions() {
        // §3: the derived normal is a function of the mesh and the input
        // buffer, never of hash order, so refilling the same input on fresh
        // meshes must wind identically every time, and every region of one
        // call shares it. An axis-aligned square has exactly equal edge
        // lengths at every corner, where the sign rests on §3.1's tie rule.
        let square = |mesh: &mut LoopMesh, offset: f32| -> Vec<EdgeKey> {
            let corners = [(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)];
            let verts: Vec<VertexKey> = corners
                .iter()
                .map(|&(x, y)| mesh.create_vertex(Vec3::new(x + offset, y, 0.0)))
                .collect();
            (0..4)
                .map(|i| {
                    mesh.create_edge(
                        [verts[i], verts[(i + 1) % 4]],
                        EdgeCreateFlags::NO_DUPLICATE,
                    )
                })
                .collect()
        };
        let params = TriangleFillParams::default();

        let mut first_signs: Option<Vec<bool>> = None;
        for _ in 0..16 {
            let mut mesh = LoopMesh::new();
            let mut edges = square(&mut mesh, 0.0);
            edges.extend(wire_ring_at(&mut mesh, 5, Vec3::new(5.0, 0.0, 0.0), 1.0));
            mesh.triangle_fill(&edges, &params);
            assert_eq!(mesh.face_count(), 2 + 3);
            let signs = face_normal_z_signs(&mut mesh);
            assert!(
                signs.iter().all(|&up| up == signs[0]),
                "both regions share one derived normal: {signs:?}"
            );
            match &first_signs {
                None => first_signs = Some(signs),
                Some(expected) => assert_eq!(&signs, expected, "winding varies run to run"),
            }
        }
    }

    #[test]
    fn two_disjoint_loops_both_fill_independently() {
        // §1.2.1 / §8: two disjoint closed loops in one edge set — each is a
        // connected component (boxes do not overlap) and fills independently.
        let mut mesh = LoopMesh::new();
        let mut edges = wire_ring_at(&mut mesh, 4, Vec3::new(-5.0, 0.0, 0.0), 1.0);
        edges.extend(wire_ring_at(&mut mesh, 5, Vec3::new(5.0, 0.0, 0.0), 1.0));

        let result = mesh.triangle_fill(&edges, &TriangleFillParams::default());

        // quad → 2 tris, pentagon → 3 tris.
        assert_eq!(mesh.face_count(), 2 + 3, "both regions filled");
        assert_eq!(mesh.vertex_count(), 9, "no vertex created");
        assert_eq!(result.faces().len(), 5);
        for face in mesh.face_keys() {
            assert_eq!(mesh.face_len(face), 3, "every fill face is a triangle");
        }
        mesh.validate_topology();
    }

    #[test]
    fn annulus_fills_band_and_leaves_hole_empty() {
        // §1.2.3 / §1.2.4 / §8: an outer loop enclosing an inner loop. The two
        // loops coalesce (inner box ⊂ outer box) into one region; the band is
        // tiled and the inner loop is left empty (no face covers the hole).
        let mut mesh = LoopMesh::new();
        let outer = wire_ring_at(&mut mesh, 4, Vec3::ZERO, 4.0);
        let inner = wire_ring_at(&mut mesh, 4, Vec3::ZERO, 1.0);
        let mut edges = outer.clone();
        edges.extend(inner.iter().copied());

        let result = mesh.triangle_fill(&edges, &TriangleFillParams::default());

        assert_eq!(mesh.vertex_count(), 8, "no vertex created");
        assert!(!result.faces().is_empty(), "band must be filled");
        for face in mesh.face_keys() {
            assert_eq!(mesh.face_len(face), 3, "every band face is a triangle");
        }
        // The four inner edges still bound the empty hole: each carries exactly
        // one fill face (the band side), never two (which would mean the hole
        // got covered).
        for &inner_edge in &inner {
            let face_count = mesh.edge_loop_keys(inner_edge).len();
            assert_eq!(
                face_count, 1,
                "inner edge {inner_edge:?} must have the band on one side only (hole empty)"
            );
        }
        // No fill triangle may have all three corners on the inner loop — that
        // would be a triangle inside the hole.
        let inner_verts: std::collections::HashSet<VertexKey> =
            inner.iter().flat_map(|&e| mesh.edge_vert_keys(e)).collect();
        for face in mesh.face_keys() {
            let all_inner = mesh
                .face_vert_keys(face)
                .iter()
                .all(|v| inner_verts.contains(v));
            assert!(!all_inner, "no triangle may fill the hole interior");
        }
        mesh.validate_topology();
    }

    #[test]
    fn annulus_dissolve_keeps_hole_empty() {
        // §7/§8 + §1.2.4: a dissolved annulus must keep its hole empty. The
        // dissolve pass JFKE-joins the band's interior diagonals into n-gons,
        // but it must NOT join across the §1.2.4 bridge/slit edge that splices
        // the hole rim into the outer boundary — joining there would merge the
        // hole rim into the outer disk and fill the hole (χ would collapse from
        // 0 to 1). The surviving annulus has χ = 0.
        let mut mesh = LoopMesh::new();
        let outer = wire_ring_at(&mut mesh, 4, Vec3::ZERO, 4.0);
        let inner = wire_ring_at(&mut mesh, 4, Vec3::ZERO, 1.0);
        let mut edges = outer.clone();
        edges.extend(inner.iter().copied());

        let result = mesh.triangle_fill(
            &edges,
            &TriangleFillParams {
                use_beauty: false,
                use_dissolve: true,
                normal: None,
            },
        );

        assert_eq!(mesh.vertex_count(), 8, "no vertex created");
        assert!(!result.faces().is_empty(), "dissolved band must survive");

        // The four inner edges still bound the empty hole: each carries exactly
        // one face (the band side), never two — the hole stays empty after the
        // dissolve.
        for &inner_edge in &inner {
            let face_count = mesh.edge_loop_keys(inner_edge).len();
            assert_eq!(
                face_count, 1,
                "inner edge {inner_edge:?} keeps the band on one side only (hole empty)"
            );
        }
        // The four outer edges likewise survive verbatim (input edges are never
        // dissolved, §7).
        for &outer_edge in &outer {
            assert!(
                mesh.edges.try_get(outer_edge).is_some(),
                "outer boundary edge {outer_edge:?} must survive the dissolve"
            );
        }

        // No surviving face may have all corners on the inner loop — that would
        // mean the hole got covered.
        let inner_verts: std::collections::HashSet<VertexKey> =
            inner.iter().flat_map(|&e| mesh.edge_vert_keys(e)).collect();
        for face in mesh.face_keys() {
            let all_inner = mesh
                .face_vert_keys(face)
                .iter()
                .all(|v| inner_verts.contains(v));
            assert!(!all_inner, "no surviving face may fill the hole interior");
        }

        // χ = V − E + F = 0 for a topological annulus (one face per side of the
        // band's loop, two boundary loops, hole empty). A filled hole would push
        // χ to 1.
        let chi = mesh.vertex_count() as i64 - mesh.edge_count() as i64 + mesh.face_count() as i64;
        assert_eq!(
            chi, 0,
            "dissolved annulus has Euler characteristic 0 (hole empty)"
        );

        // The band dissolves as far as the manifold-join rule allows (§7/§8):
        // the §1.2.4 bridge survives, and so does the one ring-closing spoke
        // whose join would have consumed the bridge as a filament (closing the
        // annular ring would fill the hole). The band ends up as two large
        // faces separated by bridge + spoke. 8 verts, 8 boundary + 2 surviving
        // interior = 10 edges, 2 faces (χ = 8 − 10 + 2 = 0).
        assert_eq!(
            mesh.edge_count(),
            10,
            "8 boundary edges + the bridge + the ring-closing spoke"
        );
        assert_eq!(
            mesh.face_count(),
            2,
            "the band dissolves to two large n-gons, not one ring"
        );

        mesh.validate_topology();
    }

    /// Build an axis-aligned rectangular annulus: an outer rectangle ring and a
    /// concentric inner rectangle ring (the hole), returning `(outer, inner)`
    /// edge sets. The four corners of each ring are placed explicitly so the
    /// band quads can be made elongated (driving the beautify contrast).
    fn rect_annulus(
        mesh: &mut LoopMesh,
        outer_half: Vec2,
        inner_half: Vec2,
    ) -> (Vec<EdgeKey>, Vec<EdgeKey>) {
        let ring = |mesh: &mut LoopMesh, h: Vec2| {
            let corners = [
                Vec3::new(-h.x, -h.y, 0.0),
                Vec3::new(h.x, -h.y, 0.0),
                Vec3::new(h.x, h.y, 0.0),
                Vec3::new(-h.x, h.y, 0.0),
            ];
            let verts: Vec<VertexKey> = corners.iter().map(|&c| mesh.create_vertex(c)).collect();
            (0..4)
                .map(|i| {
                    mesh.create_edge(
                        [verts[i], verts[(i + 1) % 4]],
                        EdgeCreateFlags::NO_DUPLICATE,
                    )
                })
                .collect::<Vec<_>>()
        };
        let outer = ring(mesh, outer_half);
        let inner = ring(mesh, inner_half);
        (outer, inner)
    }

    /// Like [`rect_annulus`] but the two rectangles are given by explicit
    /// lo/hi corners, so the hole can be placed off-centre — which skews the
    /// band quads and makes the raw bridged ear-clip pick a non-Delaunay
    /// diagonal that beautify then rotates.
    fn rect_annulus_box(
        mesh: &mut LoopMesh,
        outer_lo: Vec2,
        outer_hi: Vec2,
        inner_lo: Vec2,
        inner_hi: Vec2,
    ) -> (Vec<EdgeKey>, Vec<EdgeKey>) {
        let ring = |mesh: &mut LoopMesh, lo: Vec2, hi: Vec2| {
            let corners = [
                Vec3::new(lo.x, lo.y, 0.0),
                Vec3::new(hi.x, lo.y, 0.0),
                Vec3::new(hi.x, hi.y, 0.0),
                Vec3::new(lo.x, hi.y, 0.0),
            ];
            let verts: Vec<VertexKey> = corners.iter().map(|&c| mesh.create_vertex(c)).collect();
            (0..4)
                .map(|i| {
                    mesh.create_edge(
                        [verts[i], verts[(i + 1) % 4]],
                        EdgeCreateFlags::NO_DUPLICATE,
                    )
                })
                .collect::<Vec<_>>()
        };
        let outer = ring(mesh, outer_lo, outer_hi);
        let inner = ring(mesh, inner_lo, inner_hi);
        (outer, inner)
    }

    /// The set of interior-diagonal endpoint pairs of a fill, keyed by rounded
    /// position so it is comparable across separate meshes. A diagonal is an
    /// edge of the live mesh that is *not* one of the supplied boundary edges.
    fn interior_diagonal_positions(
        mesh: &LoopMesh,
        boundary: &[EdgeKey],
    ) -> std::collections::HashSet<((i32, i32), (i32, i32))> {
        let boundary_set: std::collections::HashSet<EdgeKey> = boundary.iter().copied().collect();
        let key = |p: Vec3| ((p.x * 1000.0) as i32, (p.y * 1000.0) as i32);
        let mut out = std::collections::HashSet::new();
        for edge in mesh.edge_keys() {
            if boundary_set.contains(&edge) {
                continue;
            }
            let [a, b] = mesh.edge_vert_keys(edge);
            let ka = key(mesh.vertex_position(a));
            let kb = key(mesh.vertex_position(b));
            out.insert(if ka <= kb { (ka, kb) } else { (kb, ka) });
        }
        out
    }

    #[test]
    fn beauty_on_annulus_preserves_hole_and_boundary() {
        // §6 over a with-holes fill (§1.2.4): beautify must rotate only genuine
        // interior diagonals — never a loop edge, hole rim, or the bridge slit —
        // so the hole stays empty, every boundary/hole-rim edge survives, and
        // the band is still a valid all-triangle fill.
        let mut mesh = LoopMesh::new();
        let (outer, inner) = rect_annulus(&mut mesh, Vec2::new(4.0, 4.0), Vec2::new(1.0, 1.0));
        let mut edges = outer.clone();
        edges.extend(inner.iter().copied());

        let result = mesh.triangle_fill(
            &edges,
            &TriangleFillParams {
                use_beauty: true,
                use_dissolve: false,
                normal: None,
            },
        );

        assert_eq!(mesh.vertex_count(), 8, "beautify creates no vertex");
        assert!(!result.faces().is_empty(), "band must be filled");
        for face in mesh.face_keys() {
            assert_eq!(mesh.face_len(face), 3, "every band face is a triangle");
        }
        // Every outer-loop and hole-rim edge survives beautify untouched.
        for &boundary_edge in outer.iter().chain(inner.iter()) {
            assert!(
                mesh.edges.try_get(boundary_edge).is_some(),
                "boundary edge {boundary_edge:?} must survive beautify"
            );
        }
        // The hole stays empty: each inner edge carries exactly the band face on
        // one side, never two.
        for &inner_edge in &inner {
            assert_eq!(
                mesh.edge_loop_keys(inner_edge).len(),
                1,
                "inner edge {inner_edge:?} must keep the hole empty after beautify"
            );
        }
        // No triangle has all three corners on the inner loop (a hole-covering
        // triangle), and no fill edge connects two inner-loop vertices that are
        // not an original hole rim — that would be a diagonal rotated across the
        // hole.
        let inner_verts: std::collections::HashSet<VertexKey> =
            inner.iter().flat_map(|&e| mesh.edge_vert_keys(e)).collect();
        for face in mesh.face_keys() {
            let all_inner = mesh
                .face_vert_keys(face)
                .iter()
                .all(|v| inner_verts.contains(v));
            assert!(!all_inner, "beautify must not fill the hole interior");
        }
        let inner_rim: std::collections::HashSet<EdgeKey> = inner.iter().copied().collect();
        for edge in mesh.edge_keys() {
            let [a, b] = mesh.edge_vert_keys(edge);
            if inner_verts.contains(&a) && inner_verts.contains(&b) && !inner_rim.contains(&edge) {
                panic!("beautify rotated a diagonal across the hole: {edge:?}");
            }
        }
        mesh.validate_topology();
    }

    #[test]
    fn beauty_changes_annulus_raw_fill() {
        // Contrast: an annulus with a strongly *off-centre* hole (hugging the
        // left of a wide outer rectangle). The skewed band quads make the raw
        // bridged ear-clip pick a long across-the-band diagonal; beautify must
        // rotate at least one such diagonal toward the shorter, Delaunay-like
        // choice — so the two interior-diagonal sets must differ.
        let outer_lo = Vec2::new(-10.0, -3.0);
        let outer_hi = Vec2::new(10.0, 3.0);
        let inner_lo = Vec2::new(-9.0, -2.0);
        let inner_hi = Vec2::new(-2.0, 2.0);

        let mut raw_mesh = LoopMesh::new();
        let (raw_outer, raw_inner) =
            rect_annulus_box(&mut raw_mesh, outer_lo, outer_hi, inner_lo, inner_hi);
        let mut raw_edges = raw_outer.clone();
        raw_edges.extend(raw_inner.iter().copied());
        raw_mesh.triangle_fill(
            &raw_edges,
            &TriangleFillParams {
                use_beauty: false,
                use_dissolve: false,
                normal: None,
            },
        );
        let raw_boundary: Vec<EdgeKey> =
            raw_outer.iter().chain(raw_inner.iter()).copied().collect();
        let raw_diagonals = interior_diagonal_positions(&raw_mesh, &raw_boundary);
        raw_mesh.validate_topology();

        let mut beauty_mesh = LoopMesh::new();
        let (beauty_outer, beauty_inner) =
            rect_annulus_box(&mut beauty_mesh, outer_lo, outer_hi, inner_lo, inner_hi);
        let mut beauty_edges = beauty_outer.clone();
        beauty_edges.extend(beauty_inner.iter().copied());
        beauty_mesh.triangle_fill(
            &beauty_edges,
            &TriangleFillParams {
                use_beauty: true,
                use_dissolve: false,
                normal: None,
            },
        );
        let beauty_boundary: Vec<EdgeKey> = beauty_outer
            .iter()
            .chain(beauty_inner.iter())
            .copied()
            .collect();
        let beauty_diagonals = interior_diagonal_positions(&beauty_mesh, &beauty_boundary);
        beauty_mesh.validate_topology();

        assert_ne!(
            raw_diagonals, beauty_diagonals,
            "beautify must change the with-holes interior triangulation"
        );
        // The beautified fill is still a valid all-triangle annulus with an
        // empty hole (sanity, so "changed" can't mean "corrupted").
        for face in beauty_mesh.face_keys() {
            assert_eq!(beauty_mesh.face_len(face), 3);
        }
        for &inner_edge in &beauty_inner {
            assert_eq!(
                beauty_mesh.edge_loop_keys(inner_edge).len(),
                1,
                "hole stays empty in the beautified off-centre annulus"
            );
        }
    }

    #[test]
    fn loose_dangling_edges_create_nothing() {
        // §1.2.2: a closed triangle with a dangling tail. The tail is trimmed
        // by the leaf-trim pass; only the triangle fills. A *purely* dangling
        // chain (no cycle) fills nothing.
        let mut mesh = LoopMesh::new();

        // Pure dangling chain: a 3-edge open path off to one side.
        let p0 = mesh.create_vertex(Vec3::new(10.0, 0.0, 0.0));
        let p1 = mesh.create_vertex(Vec3::new(11.0, 0.0, 0.0));
        let p2 = mesh.create_vertex(Vec3::new(12.0, 0.0, 0.0));
        let p3 = mesh.create_vertex(Vec3::new(13.0, 0.5, 0.0));
        let d0 = mesh.create_edge([p0, p1], EdgeCreateFlags::NO_DUPLICATE);
        let d1 = mesh.create_edge([p1, p2], EdgeCreateFlags::NO_DUPLICATE);
        let d2 = mesh.create_edge([p2, p3], EdgeCreateFlags::NO_DUPLICATE);

        let result = mesh.triangle_fill(&[d0, d1, d2], &TriangleFillParams::default());
        assert!(result.is_empty(), "a pure dangling chain bounds no region");
        assert_eq!(mesh.face_count(), 0);

        // A closed loop plus a dangling spur off one of its vertices: the spur
        // is trimmed, the loop fills.
        let mut mesh2 = LoopMesh::new();
        let ring = wire_ring_at(&mut mesh2, 4, Vec3::ZERO, 1.0);
        let spur_tip = mesh2.create_vertex(Vec3::new(3.0, 0.0, 0.0));
        let ring_v = mesh2.edge_vert_keys(ring[0])[0];
        let spur = mesh2.create_edge([ring_v, spur_tip], EdgeCreateFlags::NO_DUPLICATE);
        let mut edges = ring.clone();
        edges.push(spur);

        let result2 = mesh2.triangle_fill(&edges, &TriangleFillParams::default());
        assert_eq!(mesh2.face_count(), 2, "the quad fills (spur trimmed)");
        assert_eq!(result2.faces().len(), 2);
        // The spur edge survives untouched (the op never deletes input edges).
        assert!(mesh2.edges.try_get(spur).is_some(), "spur edge untouched");
        mesh2.validate_topology();
    }

    #[test]
    fn open_chain_fills_nothing() {
        // Three edges that form an open path, not a closed loop.
        let mut mesh = LoopMesh::new();
        let v0 = mesh.create_vertex(Vec3::new(0.0, 0.0, 0.0));
        let v1 = mesh.create_vertex(Vec3::new(1.0, 0.0, 0.0));
        let v2 = mesh.create_vertex(Vec3::new(2.0, 0.0, 0.0));
        let v3 = mesh.create_vertex(Vec3::new(3.0, 0.0, 0.0));
        let e0 = mesh.create_edge([v0, v1], EdgeCreateFlags::NO_DUPLICATE);
        let e1 = mesh.create_edge([v1, v2], EdgeCreateFlags::NO_DUPLICATE);
        let e2 = mesh.create_edge([v2, v3], EdgeCreateFlags::NO_DUPLICATE);
        let result = mesh.triangle_fill(&[e0, e1, e2], &TriangleFillParams::default());
        assert!(result.is_empty(), "open chain bounds no region");
        assert_eq!(mesh.face_count(), 0);
    }

    /// How the faces of a fill sit against a direction.
    #[derive(Clone, Copy, Debug, PartialEq)]
    enum Facing {
        /// Every face runs counter-clockwise seen from the direction's tip.
        Along,
        /// Every face runs clockwise seen from the direction's tip.
        Against,
        /// No face at all, faces on both sides, or a face edge-on to it.
        Mixed,
    }

    /// Twice the area vector of `face`, which points to the side its corners
    /// run counter-clockwise from.
    fn face_area_vector(mesh: &LoopMesh, face: FaceKey) -> Vec3 {
        let corners = mesh.face_vert_keys(face);
        let origin = mesh.vertex_position(corners[0]);
        corners[1..]
            .windows(2)
            .map(|pair| {
                (mesh.vertex_position(pair[0]) - origin)
                    .cross(mesh.vertex_position(pair[1]) - origin)
            })
            .sum()
    }

    fn fill_facing(mesh: &LoopMesh, faces: &[FaceKey], direction: Vec3) -> Facing {
        let dots: Vec<f32> = faces
            .iter()
            .map(|&face| face_area_vector(mesh, face).dot(direction))
            .collect();
        if !dots.is_empty() && dots.iter().all(|&dot| dot > 0.0) {
            Facing::Along
        } else if !dots.is_empty() && dots.iter().all(|&dot| dot < 0.0) {
            Facing::Against
        } else {
            Facing::Mixed
        }
    }

    /// A wire mesh with one vertex per position and one edge per endpoint
    /// pair, created in the order listed and stored with its endpoints as
    /// listed.
    fn wire_mesh(
        positions: &[Vec3],
        edge_endpoints: &[[usize; 2]],
    ) -> (LoopMesh, Vec<VertexKey>, Vec<EdgeKey>) {
        let mut mesh = LoopMesh::new();
        let verts: Vec<VertexKey> = positions
            .iter()
            .map(|&position| mesh.create_vertex(position))
            .collect();
        let edges = edge_endpoints
            .iter()
            .map(|&[first, second]| {
                mesh.create_edge([verts[first], verts[second]], EdgeCreateFlags::NO_DUPLICATE)
            })
            .collect();
        (mesh, verts, edges)
    }

    /// Fill `buffer` with a derived normal and no post-pass, returning the
    /// fill's triangles.
    fn derived_raw_fill(mesh: &mut LoopMesh, buffer: &[EdgeKey]) -> Vec<FaceKey> {
        let result = mesh.triangle_fill(buffer, &TriangleFillParams::default());
        mesh.validate_topology();
        result.faces().to_vec()
    }

    /// Corners of the axis-aligned `width` × 1 rectangle in the plane z = 0,
    /// from the origin and counter-clockwise seen from +Z.
    fn rectangle_corners(width: f32) -> [Vec3; 4] {
        [
            Vec3::new(0.0, 0.0, 0.0),
            Vec3::new(width, 0.0, 0.0),
            Vec3::new(width, 1.0, 0.0),
            Vec3::new(0.0, 1.0, 0.0),
        ]
    }

    /// The four edges of a quad ring, each stored from a corner to the next.
    const QUAD_RING: [[usize; 2]; 4] = [[0, 1], [1, 2], [2, 3], [3, 0]];

    /// A square ring in the plane z = `height` whose four vertices each carry
    /// a straight chain of `chain_length` more input edges, running outward
    /// in that plane. Vertices 0..4 are the ring, and the buffer lists the
    /// ring's edges and then the chains, nearest link first. The leaf trim
    /// (§1.2.2) strips the chains, so the fill is the ring's two triangles.
    ///
    /// Every vertex stores a normal whose z has the sign of `height`:
    /// (0, 0, ±1) on the ring and (1.5, 0, ±1) along the chains.
    fn ring_with_dangling_chains(
        height: f32,
        chain_length: usize,
    ) -> (LoopMesh, Vec<VertexKey>, Vec<EdgeKey>) {
        let ring = [(-1.0, -1.0), (1.0, -1.0), (1.0, 1.0), (-1.0, 1.0)];
        let mut positions = Vec::new();
        let mut edge_endpoints = Vec::new();
        for link in 0..=chain_length {
            for (corner, &(x, y)) in ring.iter().enumerate() {
                let reach = (link + 1) as f32;
                positions.push(Vec3::new(x * reach, y * reach, height));
                edge_endpoints.push(if link == 0 {
                    [corner, (corner + 1) % 4]
                } else {
                    [4 * (link - 1) + corner, 4 * link + corner]
                });
            }
        }
        let (mut mesh, verts, edges) = wire_mesh(&positions, &edge_endpoints);
        for (index, &vertex) in verts.iter().enumerate() {
            let tilt = if index < 4 { 0.0 } else { 1.5 };
            mesh.set_vertex_normal(vertex, Vec3::new(tilt, 0.0, height.signum()));
        }
        (mesh, verts, edges)
    }

    #[test]
    fn tied_corner_edges_are_crossed_in_disk_order() {
        // §3.1: the unit square's corners tie on magnitude, so the seed is
        // vertex 0, the first the buffer names, and its two edges tie on
        // length. Its corner normal is then (first − v) × (second − v) in the
        // order vertex 0's disk cycle reaches the two edges, which is the
        // order they were attached in, whatever the buffer leads with.
        let square = rectangle_corners(1.0);
        // Each presentation: the edges in creation order, then the buffer as
        // indices into that list.
        let presentations: [([[usize; 2]; 4], [usize; 4]); 3] = [
            // (0,1) attached first and leading the buffer: (1 − 0) × (3 − 0) = +Z.
            ([[0, 1], [1, 2], [2, 3], [0, 3]], [0, 1, 2, 3]),
            // The same mesh, (0,3) leading the buffer: still vertex 0, still +Z.
            ([[0, 1], [1, 2], [2, 3], [0, 3]], [3, 0, 1, 2]),
            // (0,3) attached first, the first buffer again: (3 − 0) × (1 − 0) = −Z.
            ([[0, 3], [0, 1], [1, 2], [2, 3]], [1, 2, 3, 0]),
        ];
        let facings = presentations.map(|(created, buffer_order)| {
            let (mut mesh, _, edges) = wire_mesh(&square, &created);
            let faces = derived_raw_fill(&mut mesh, &buffer_order.map(|index| edges[index]));
            assert_eq!(faces.len(), 2, "a quad fills with two triangles");
            fill_facing(&mesh, &faces, Vec3::Z)
        });
        assert_eq!(
            facings,
            [Facing::Along, Facing::Along, Facing::Against],
            "each presentation's facing relative to +Z"
        );
    }

    #[test]
    fn seed_corner_is_counted_twice() {
        // §3.2 step 2 on a ring in no plane whose corner magnitudes and edge
        // lengths are all distinct, so only the seed's weight is in play. The
        // running sum that starts on the seed's corner normal (vertex 1) and
        // then adds it again ends on one side of the ring's area vector; the
        // same walk started from zero ends on the other, because the third
        // corner then aligns the opposite way. Every coordinate is dyadic, so
        // both sums are exact.
        let ring = [
            Vec3::new(0.25, 2.0, -1.25),
            Vec3::new(-1.0, 0.5, -0.75),
            Vec3::new(-0.5, -0.5, 1.5),
            Vec3::new(0.5, -1.0, 0.75),
            Vec3::new(1.0, 0.0, -1.0),
        ];
        let seed_counted_twice = Vec3::new(4.875, -9.375, -7.875);
        let seed_counted_once = Vec3::new(10.25, 3.0625, 5.375);
        let area_vector: Vec3 = (0..5).map(|i| ring[i].cross(ring[(i + 1) % 5])).sum();
        assert!(
            area_vector.dot(seed_counted_twice) < 0.0 && area_vector.dot(seed_counted_once) > 0.0,
            "the two weights must fill the ring opposite ways"
        );

        let (mut mesh, _, edges) = wire_mesh(&ring, &[[0, 1], [1, 2], [2, 3], [3, 4], [4, 0]]);
        let derived = mesh.triangle_fill_derive_normal(&edges);
        let faces = derived_raw_fill(&mut mesh, &edges);
        assert_eq!(faces.len(), 3, "a pentagon fills with three triangles");
        assert_eq!(
            fill_facing(&mesh, &faces, seed_counted_twice),
            Facing::Along,
            "the fill faces the sum that counts the seed twice"
        );
        let expected = seed_counted_twice / seed_counted_twice.length();
        assert!(
            derived.abs_diff_eq(expected, 1e-6),
            "derived {derived}, expected {expected}"
        );
    }

    #[test]
    fn small_corners_decide_the_normal_whatever_the_stored_normals() {
        // §3.2: the 2 × 1 rectangle scaled by 2⁻¹² has corner magnitudes of
        // 2⁻⁴⁶ (about 1.4e-14) and a summed normal of squared length about
        // 3.6e-13, both far above step 4's 1e-35. Its corners therefore decide
        // the normal exactly as at full size: −Z from the buffer that leads
        // with (0,1) (seed vertex 0) and +Z from the one that leads with (1,2)
        // (seed vertex 1). Stored vertex normals belong to a net with no
        // corner at all (step 3), so neither sign of them may steer a fill.
        let scale = 1.0 / 4096.0;
        let rectangle = rectangle_corners(2.0).map(|corner| corner * scale + Vec3::Z);
        let mut facings = Vec::new();
        for buffer_order in [[0, 1, 2, 3], [1, 2, 3, 0]] {
            for stored_normal in [Vec3::Z, Vec3::NEG_Z] {
                let (mut mesh, verts, edges) = wire_mesh(&rectangle, &QUAD_RING);
                for &vertex in &verts {
                    mesh.set_vertex_normal(vertex, stored_normal);
                }
                let faces = derived_raw_fill(&mut mesh, &buffer_order.map(|index| edges[index]));
                assert_eq!(faces.len(), 2, "a quad fills with two triangles");
                facings.push(fill_facing(&mesh, &faces, Vec3::Z));
            }
        }
        assert_eq!(
            facings,
            [
                Facing::Against,
                Facing::Against,
                Facing::Along,
                Facing::Along
            ],
            "facing relative to +Z: each buffer under stored normals of +Z, then −Z"
        );
    }

    #[test]
    fn without_corners_the_fill_faces_the_stored_normal_sum() {
        // §3.2 step 3: three input edges meet at every ring vertex and one at
        // every tip, so no vertex is a corner and the normal is the sum of the
        // stored normals of every visited vertex, tips included. That sum is
        // oblique to the ring: (6, 0, 8) at z = 2 and (6, 0, −8) at z = −2.
        // §3.3: the fill faces it, so it turns over between the two heights.
        let mut facings = Vec::new();
        let mut derived_normals = Vec::new();
        let mut expected_normals = Vec::new();
        for height in [2.0f32, -2.0] {
            let (mut mesh, _, edges) = ring_with_dangling_chains(height, 1);
            let expected = Vec3::new(0.6, 0.0, 0.8 * height.signum());
            derived_normals.push(mesh.triangle_fill_derive_normal(&edges));
            let faces = derived_raw_fill(&mut mesh, &edges);
            assert_eq!(faces.len(), 2, "the trimmed ring fills with two triangles");
            facings.push(fill_facing(&mesh, &faces, expected));
            expected_normals.push(expected);
        }
        assert_eq!(
            facings,
            [Facing::Along, Facing::Along],
            "facing relative to the stored-normal sum, at z = 2 then z = −2"
        );
        for (derived, expected) in derived_normals.iter().zip(&expected_normals) {
            assert!(
                derived.abs_diff_eq(*expected, 1e-6),
                "derived {derived}, expected {expected}"
            );
        }
    }

    #[test]
    fn zero_magnitude_corners_give_plus_z_and_leave_stored_normals_unread() {
        // §3.1 counts input edges before the trim, so the middle vertex of
        // each two-edge chain is a corner, and a straight one: its magnitude
        // is exactly zero. The corner list is then not empty, so the stored
        // normals of §3.2 step 3 stay unread although they sum to
        // (12, 0, ±12); the sum stays zero and step 4 gives +Z at both heights.
        let mut facings = Vec::new();
        let mut derived_normals = Vec::new();
        for height in [2.0f32, -2.0] {
            let (mut mesh, _, edges) = ring_with_dangling_chains(height, 2);
            derived_normals.push(mesh.triangle_fill_derive_normal(&edges));
            let faces = derived_raw_fill(&mut mesh, &edges);
            assert_eq!(faces.len(), 2, "the trimmed ring fills with two triangles");
            facings.push(fill_facing(&mesh, &faces, Vec3::Z));
        }
        assert_eq!(
            facings,
            [Facing::Along, Facing::Along],
            "facing relative to +Z, at z = 2 then z = −2"
        );
        assert_eq!(derived_normals, [Vec3::Z, Vec3::Z]);
    }

    #[test]
    fn nan_in_the_summed_normal_falls_to_plus_z() {
        // §3.2 step 4: a NaN squared length fails the guard's comparison, so a
        // net whose corner normals carry a NaN derives +Z, as a zero sum does.
        let mut square = rectangle_corners(1.0);
        square[2].y = f32::NAN;
        let (mesh, _, edges) = wire_mesh(&square, &QUAD_RING);
        assert_eq!(mesh.triangle_fill_derive_normal(&edges), Vec3::Z);
    }

    #[test]
    fn derived_normal_is_the_side_the_fill_faces() {
        // §3.3: the derived normal is the side the fill faces, so the n-gon
        // `use_dissolve` leaves runs counter-clockwise seen from its tip. The
        // first two rows are that section's worked examples, which share a
        // vertex order and an edge order and still fill opposite ways. The
        // last two move the rectangle's seed from vertex 0 to vertex 1, by
        // rotating the buffer and by storing the first edge as (1,0) (§3.1's
        // visit order), and the shorter × longer corner normal turns with it.
        let in_order = [0, 1, 2, 3];
        let rotated = [1, 2, 3, 0];
        let first_edge_reversed = [[1, 0], [1, 2], [2, 3], [3, 0]];
        // Each row: width, edges as stored, buffer order, then the expected
        // normal and outline.
        let rows = [
            (1.0, QUAD_RING, in_order, Vec3::Z, [0, 1, 2, 3]),
            (2.0, QUAD_RING, in_order, Vec3::NEG_Z, [0, 3, 2, 1]),
            (2.0, QUAD_RING, rotated, Vec3::Z, [0, 1, 2, 3]),
            (2.0, first_edge_reversed, in_order, Vec3::Z, [0, 1, 2, 3]),
        ];
        let mut observed = Vec::new();
        let mut expected = Vec::new();
        for (width, stored_edges, buffer_order, expected_normal, expected_outline) in rows {
            let (mut mesh, verts, edges) = wire_mesh(&rectangle_corners(width), &stored_edges);
            let buffer = buffer_order.map(|index| edges[index]);
            let derived = mesh.triangle_fill_derive_normal(&buffer);
            let result = mesh.triangle_fill(
                &buffer,
                &TriangleFillParams {
                    use_beauty: false,
                    use_dissolve: true,
                    normal: None,
                },
            );
            assert_eq!(
                result.faces().len(),
                1,
                "a convex loop dissolves to one n-gon"
            );
            let mut outline: Vec<usize> = mesh
                .face_vert_keys(result.faces()[0])
                .iter()
                .map(|corner| verts.iter().position(|vertex| vertex == corner).unwrap())
                .collect();
            let start = outline.iter().position(|&index| index == 0).unwrap();
            outline.rotate_left(start);
            observed.push((derived, outline));
            expected.push((expected_normal, expected_outline.to_vec()));
        }
        assert_eq!(observed, expected);
    }

    #[test]
    fn repeated_buffer_edge_counts_once_at_its_endpoints() {
        // §3.1 counts the edges of the input *set* that meet at a vertex, so a
        // buffer naming edge (3,0) twice leaves vertices 3 and 0 the corners
        // they were. Counted per buffer entry they would each reach three and
        // drop out, moving the seed from vertex 0 to vertex 1, whose corner
        // normal has the opposite sign.
        let (mesh, _, edges) = wire_mesh(&rectangle_corners(2.0), &QUAD_RING);
        let repeated = [edges[0], edges[1], edges[2], edges[3], edges[3]];
        assert_eq!(
            [
                mesh.triangle_fill_derive_normal(&edges),
                mesh.triangle_fill_derive_normal(&repeated)
            ],
            [Vec3::NEG_Z, Vec3::NEG_Z]
        );
    }

    /// Fill `buffer` with `normal` as the parameter, returning the fill's
    /// triangles.
    fn supplied_normal_fill(
        mesh: &mut LoopMesh,
        buffer: &[EdgeKey],
        normal: Vec3,
        use_beauty: bool,
    ) -> Vec<FaceKey> {
        let result = mesh.triangle_fill(
            buffer,
            &TriangleFillParams {
                use_beauty,
                use_dissolve: false,
                normal: Some(normal),
            },
        );
        mesh.validate_topology();
        result.faces().to_vec()
    }

    /// The edges of a 3-vertex loop, each stored from a corner to the next.
    const TRIANGLE_RING: [[usize; 2]; 3] = [[0, 1], [1, 2], [2, 0]];

    /// An 8 × 4 rectangle (vertices 0..4) around a triangular hole (vertices
    /// 4..7) in the plane z = 0, both stored counter-clockwise seen from +Z,
    /// the rectangle's four edges first. No three vertices are collinear, and
    /// the band between the loops takes seven triangles.
    fn rectangle_with_triangular_hole() -> (LoopMesh, Vec<VertexKey>, Vec<EdgeKey>) {
        wire_mesh(
            &[
                Vec3::new(0.0, 0.0, 0.0),
                Vec3::new(8.0, 0.0, 0.0),
                Vec3::new(8.0, 4.0, 0.0),
                Vec3::new(0.0, 4.0, 0.0),
                Vec3::new(3.0, 1.0, 0.0),
                Vec3::new(5.0, 1.0, 0.0),
                Vec3::new(4.0, 3.0, 0.0),
            ],
            &[[0, 1], [1, 2], [2, 3], [3, 0], [4, 5], [5, 6], [6, 4]],
        )
    }

    #[test]
    fn three_vertex_loop_faces_a_supplied_normal() {
        // §3.3 and §4.1: a lone triangle faces the fill normal like any other
        // fill, whichever way its loop is walked.
        let triangle = [
            Vec3::new(0.0, 0.0, 0.0),
            Vec3::new(4.0, 0.0, 0.0),
            Vec3::new(1.0, 2.0, 0.0),
        ];
        let facings = [Vec3::Z, Vec3::NEG_Z].map(|normal| {
            let (mut mesh, _, edges) = wire_mesh(&triangle, &TRIANGLE_RING);
            let faces = supplied_normal_fill(&mut mesh, &edges, normal, false);
            assert_eq!(faces.len(), 1, "a 3-vertex loop fills with one triangle");
            fill_facing(&mesh, &faces, normal)
        });
        assert_eq!(
            facings,
            [Facing::Along, Facing::Along],
            "facing relative to the supplied normal, +Z then −Z"
        );
    }

    #[test]
    fn collinear_three_vertex_loop_keeps_its_walk_order() {
        // A loop with no area has no side to turn towards the normal, so both
        // signs of the normal leave the triangle as the loop was walked. The
        // guide does not say which way a zero-area triangle runs; this pins
        // loopmesh's choice.
        let collinear = [Vec3::ZERO, Vec3::X, Vec3::X * 3.0];
        let outlines = [Vec3::Z, Vec3::NEG_Z].map(|normal| {
            let (mut mesh, verts, edges) = wire_mesh(&collinear, &TRIANGLE_RING);
            let faces = supplied_normal_fill(&mut mesh, &edges, normal, false);
            assert_eq!(faces.len(), 1, "a 3-vertex loop fills with one triangle");
            let mut outline = mesh.face_vert_keys(faces[0]).to_vec();
            let start = outline.iter().position(|&v| v == verts[0]).unwrap();
            outline.rotate_left(start);
            outline == verts
        });
        assert_eq!(outlines, [true, true], "runs 0 → 1 → 2 under +Z, then −Z");
    }

    #[test]
    fn collinear_four_vertex_loop_keeps_its_walk_order() {
        // As above for a loop long enough to be ear-clipped: every triangle
        // names its corners in the loop's own cyclic order.
        let collinear = [Vec3::ZERO, Vec3::X, Vec3::X * 3.0, Vec3::X * 7.0];
        for normal in [Vec3::Z, Vec3::NEG_Z] {
            let (mut mesh, verts, edges) = wire_mesh(&collinear, &QUAD_RING);
            let faces = supplied_normal_fill(&mut mesh, &edges, normal, false);
            assert_eq!(faces.len(), 2, "a quad fills with two triangles");
            for face in faces {
                let mut outline: Vec<usize> = mesh
                    .face_vert_keys(face)
                    .iter()
                    .map(|corner| verts.iter().position(|vertex| vertex == corner).unwrap())
                    .collect();
                let first = (0..3).min_by_key(|&corner| outline[corner]).unwrap();
                outline.rotate_left(first);
                assert!(outline.is_sorted(), "{outline:?} under {normal}");
            }
        }
    }

    #[test]
    fn raw_concave_loop_tiles_its_outline_facing_a_supplied_normal() {
        // §1.1 and §3.3: an L of area 3 with one reflex corner. Each outline edge
        // borders one triangle and each diagonal two, so four triangles that all
        // face the normal tile the L, with no overlap and none outside it.
        let l_shape = [
            Vec3::new(0.0, 0.0, 0.0),
            Vec3::new(2.0, 0.0, 0.0),
            Vec3::new(2.0, 1.0, 0.0),
            Vec3::new(1.0, 1.0, 0.0),
            Vec3::new(1.0, 2.0, 0.0),
            Vec3::new(0.0, 2.0, 0.0),
        ];
        let ring = [[0, 1], [1, 2], [2, 3], [3, 4], [4, 5], [5, 0]];
        let observed = [Vec3::Z, Vec3::NEG_Z].map(|normal| {
            let (mut mesh, _, edges) = wire_mesh(&l_shape, &ring);
            let faces = supplied_normal_fill(&mut mesh, &edges, normal, false);
            let area: f32 = faces
                .iter()
                .map(|&face| face_area_vector(&mesh, face).length() / 2.0)
                .sum();
            for edge in mesh.edge_keys() {
                let expected = if edges.contains(&edge) { 1 } else { 2 };
                assert_eq!(
                    mesh.edge_loop_keys(edge).len(),
                    expected,
                    "triangles on edge {:?} under {normal}",
                    mesh.edge_vert_keys(edge)
                );
            }
            (faces.len(), area, fill_facing(&mesh, &faces, normal))
        });
        assert_eq!(
            observed,
            [(4, 3.0, Facing::Along); 2],
            "triangles, total area and facing, under +Z then −Z"
        );
    }

    #[test]
    fn holed_region_faces_a_supplied_normal() {
        // §3.3: a region with a hole faces the fill normal, with and without
        // the beautify pass, and a supplied normal reaches it through region
        // discovery and coalescing.
        let mut facings = Vec::new();
        for normal in [Vec3::Z, Vec3::NEG_Z] {
            for use_beauty in [false, true] {
                let (mut mesh, _, edges) = rectangle_with_triangular_hole();
                let faces = supplied_normal_fill(&mut mesh, &edges, normal, use_beauty);
                assert_eq!(faces.len(), 7, "the band takes seven triangles");
                facings.push(fill_facing(&mesh, &faces, normal));
            }
        }
        assert_eq!(
            facings,
            [Facing::Along; 4],
            "facing relative to the supplied normal: +Z raw, +Z beautified, then −Z"
        );
    }

    #[test]
    fn hole_far_from_the_origin_stays_empty_whichever_way_it_is_listed() {
        // §1.2.4: the hole stays empty. `triangle_fill_bridge_holes` gets there by
        // turning over a hole that runs the same way as the outer loop. This one's
        // area of 0.5 is lost in products of whole coordinates near 10^8, so only
        // the vertices' offsets from each other show which way it runs.
        let hole_listings = [[[4, 5], [5, 6], [6, 4]], [[4, 6], [6, 5], [5, 4]]];
        let observed = hole_listings.map(|hole_ring| {
            let positions = [
                (0.0, 0.0),
                (4.0, 0.0),
                (4.0, 4.0),
                (0.0, 4.0),
                (1.0, 1.0),
                (2.0, 1.0),
                (1.0, 2.0),
            ]
            .map(|(x, y)| Vec3::new(10000.0 + x, 10000.0 + y, 0.0));
            let (mut mesh, verts, edges) =
                wire_mesh(&positions, &[&QUAD_RING[..], &hole_ring[..]].concat());
            let faces = supplied_normal_fill(&mut mesh, &edges, Vec3::Z, false);
            let area: f32 = faces
                .iter()
                .map(|&face| face_area_vector(&mesh, face).length() / 2.0)
                .sum();
            let hole_filled = faces.iter().any(|&face| {
                mesh.face_vert_keys(face)
                    .iter()
                    .all(|corner| verts[4..].contains(corner))
            });
            let facing = fill_facing(&mesh, &faces, Vec3::Z);
            (faces.len(), mesh.edge_count(), area, hole_filled, facing)
        });
        assert_eq!(
            observed,
            [(7, 14, 15.5, false, Facing::Along); 2],
            "triangles, edges, area, hole filled and facing, with the hole listed \
             along the outer loop and then against it"
        );
    }

    /// A triangle that runs `start` → `end` and then to a new apex above the
    /// side's midpoint, on the edge that already joins the two.
    fn raise_side_face(mesh: &mut LoopMesh, start: VertexKey, end: VertexKey) {
        let midpoint = (mesh.vertex_position(start) + mesh.vertex_position(end)) * 0.5;
        let apex = mesh.create_vertex(midpoint + Vec3::Z);
        mesh.face_create_verts(&[start, end, apex], FaceCreateFlags::NO_DUPLICATE);
    }

    #[test]
    fn neighbouring_faces_turn_a_holed_region_over() {
        // §4 over a region with a hole. Vertex 1 leads the buffer, so it is
        // the seed and the derived normal is +Z. A face on each rectangle side
        // runs it 0 → 1 → 2 → 3 → 0, the way a fill facing +Z runs it, so all
        // four sides vote −1 and the whole fill turns to −Z.
        let (mut mesh, verts, edges) = rectangle_with_triangular_hole();
        for [start, end] in QUAD_RING {
            raise_side_face(&mut mesh, verts[start], verts[end]);
        }
        let buffer = [1, 2, 3, 0, 4, 5, 6].map(|index| edges[index]);
        assert_eq!(mesh.triangle_fill_derive_normal(&buffer), Vec3::Z);
        let faces = derived_raw_fill(&mut mesh, &buffer);
        assert_eq!(faces.len(), 7, "the band takes seven triangles");
        assert_eq!(fill_facing(&mesh, &faces, Vec3::Z), Facing::Against);
    }

    #[test]
    fn corners_decide_the_normal_down_to_the_length_floor() {
        // §3.2 step 4 at its 1e-35 floor. The 2 × 1 rectangle's corners give
        // −Z from this buffer. Scaled by 2⁻³⁰ the sum's squared length is
        // about 7.5e-35 and the corners still decide; by 2⁻³¹ it is about
        // 4.7e-36 and the normal falls to +Z.
        let mut above_floor = Vec::new();
        let mut derived_normals = Vec::new();
        let mut facings = Vec::new();
        for halvings in [30, 31] {
            let scale = 0.5f32.powi(halvings);
            let rectangle = rectangle_corners(2.0).map(|corner| corner * scale);
            let (mut mesh, _, edges) = wire_mesh(&rectangle, &QUAD_RING);
            let length_squared = mesh
                .triangle_fill_corner_normal_sum(&edges)
                .length_squared();
            above_floor.push(length_squared > 1e-35);
            derived_normals.push(mesh.triangle_fill_derive_normal(&edges));
            let faces = derived_raw_fill(&mut mesh, &edges);
            assert_eq!(faces.len(), 2, "a quad fills with two triangles");
            facings.push(fill_facing(&mesh, &faces, Vec3::Z));
        }
        assert_eq!(above_floor, [true, false], "the two scales bracket 1e-35");
        assert_eq!(derived_normals, [Vec3::NEG_Z, Vec3::Z]);
        assert_eq!(facings, [Facing::Against, Facing::Along]);
    }

    #[test]
    fn opposed_rims_share_one_vote() {
        // §4: one tally and one decision per call. Two disjoint 3-vertex rims
        // vote opposite ways, the first with two faces and the second with
        // three, so the second decides for both whichever is listed first.
        let positions = [
            Vec3::new(0.0, 0.0, 0.0),
            Vec3::new(4.0, 0.0, 0.0),
            Vec3::new(1.0, 2.0, 0.0),
            Vec3::new(8.0, 0.0, 0.0),
            Vec3::new(12.0, 0.0, 0.0),
            Vec3::new(9.0, 2.0, 0.0),
        ];
        let stored = [[2, 1], [2, 0], [1, 0], [3, 4], [4, 5], [5, 3]];
        // Each row: the buffer, the derived normal, and the facing relative to
        // +Z that both triangles take.
        let rows = [
            // Seed vertex 2. Votes +2 and −3: both turn over.
            ([0, 1, 2, 3, 4, 5], Vec3::Z, Facing::Against),
            // Seed vertex 3. Votes −2 and +3: both keep the derived normal.
            ([3, 4, 5, 0, 1, 2], Vec3::NEG_Z, Facing::Against),
        ];
        let mut observed = Vec::new();
        for (buffer_order, expected_normal, _) in rows {
            let (mut mesh, verts, edges) = wire_mesh(&positions, &stored);
            for [start, end] in [[2, 1], [1, 0], [3, 4], [4, 5], [5, 3]] {
                raise_side_face(&mut mesh, verts[start], verts[end]);
            }
            let buffer = buffer_order.map(|index| edges[index]);
            assert_eq!(mesh.triangle_fill_derive_normal(&buffer), expected_normal);
            let faces = derived_raw_fill(&mut mesh, &buffer);
            assert_eq!(faces.len(), 2, "each rim fills with one triangle");
            observed.push(fill_facing(&mesh, &faces, Vec3::Z));
        }
        assert_eq!(observed, rows.map(|(_, _, facing)| facing));
    }

    #[test]
    fn a_side_votes_only_through_the_edge_a_lookup_finds() {
        // §4: a side looks up the edge between its ends and votes only if that
        // edge is in the input set and has exactly one face. Two parallel edges
        // join vertices 0 and 1, the lookup finds the older, and one of them
        // carries a face running 0 → 1, a vote of −1 against the derived +Z.
        // The fill turns over only when the older edge has the face and the
        // buffer names it. A face on the newer edge casts no vote even when
        // the buffer names that edge.
        let triangle = [
            Vec3::new(0.0, 0.0, 0.0),
            Vec3::new(4.0, 0.0, 0.0),
            Vec3::new(1.0, 2.0, 0.0),
        ];
        let mut facings = Vec::new();
        for face_on_older in [true, false] {
            for older_in_buffer in [true, false] {
                let (mut mesh, verts, edges) = wire_mesh(&triangle, &TRIANGLE_RING);
                let older = edges[0];
                let newer = mesh.create_edge([verts[0], verts[1]], EdgeCreateFlags::NONE);
                assert_eq!(mesh.query_edge_exists(verts[0], verts[1]), Some(older));

                let apex = mesh.create_vertex(Vec3::new(2.0, 0.0, 1.0));
                let sides = [
                    if face_on_older { older } else { newer },
                    mesh.create_edge([verts[1], apex], EdgeCreateFlags::NONE),
                    mesh.create_edge([apex, verts[0]], EdgeCreateFlags::NONE),
                ];
                mesh.face_create(&[verts[0], verts[1], apex], &sides, FaceCreateFlags::NONE);

                let input = if older_in_buffer { older } else { newer };
                let buffer = [edges[1], edges[2], input];
                assert_eq!(mesh.triangle_fill_derive_normal(&buffer), Vec3::Z);
                let faces = derived_raw_fill(&mut mesh, &buffer);
                assert_eq!(faces.len(), 1, "a 3-vertex loop fills with one triangle");
                facings.push(fill_facing(&mesh, &faces, Vec3::Z));
            }
        }
        assert_eq!(
            facings,
            [Facing::Against, Facing::Along, Facing::Along, Facing::Along],
            "face on the older edge, then the newer; buffer naming the older, then the newer"
        );
    }

    #[test]
    fn supplied_normal_outranks_the_neighbouring_faces() {
        // §4: a supplied normal is final. The rim's three faces run it the way
        // a fill facing +Z does, a vote of −3 that would turn a derived fill
        // over.
        let triangle = [
            Vec3::new(0.0, 0.0, 0.0),
            Vec3::new(4.0, 0.0, 0.0),
            Vec3::new(1.0, 2.0, 0.0),
        ];
        let (mut mesh, verts, edges) = wire_mesh(&triangle, &TRIANGLE_RING);
        for [start, end] in TRIANGLE_RING {
            raise_side_face(&mut mesh, verts[start], verts[end]);
        }
        let faces = supplied_normal_fill(&mut mesh, &edges, Vec3::Z, false);
        assert_eq!(faces.len(), 1, "a 3-vertex loop fills with one triangle");
        assert_eq!(fill_facing(&mesh, &faces, Vec3::Z), Facing::Along);
    }

    #[test]
    fn only_an_exactly_zero_normal_is_derived() {
        // §3.2 step 4: any non-zero component, NaN included, makes a normal
        // supplied, so the §4 vote is skipped and the 1e-35 floor alone picks
        // between the vector's direction and +Z. The side quads of an open
        // unit tube run 0 → 1 along the bottom rim and 5 → 4 along the top
        // one, so the vote always turns a bottom cap to −Z and a top cap to
        // +Z. Each of the first four rows expects the opposite facing.
        let (bottom_rim, top_rim) = (0, 4);
        let rows = [
            // The squared length underflows to zero, though the vector is not
            // zero.
            (bottom_rim, Vec3::new(0.0, 0.0, -1e-23), Facing::Along),
            // Squared length 1e-34, just above the floor.
            (top_rim, Vec3::new(0.0, 0.0, -1e-17), Facing::Against),
            // Squared length 1e-36, below the floor.
            (bottom_rim, Vec3::new(0.0, 0.0, -1e-18), Facing::Along),
            (bottom_rim, Vec3::new(f32::NAN, 0.0, 0.0), Facing::Along),
            // Exactly zero whatever the sign: derived, and the vote runs.
            (bottom_rim, Vec3::new(-0.0, 0.0, 0.0), Facing::Against),
        ];
        let observed = rows.map(|(rim_start, normal, _)| {
            let bottom = rectangle_corners(1.0);
            let mut mesh = LoopMesh::new();
            let verts: Vec<VertexKey> = bottom
                .iter()
                .copied()
                .chain(bottom.map(|corner| corner + Vec3::Z))
                .map(|position| mesh.create_vertex(position))
                .collect();
            for [start, end] in QUAD_RING {
                mesh.face_create_verts(
                    &[verts[start], verts[end], verts[end + 4], verts[start + 4]],
                    FaceCreateFlags::NO_DUPLICATE,
                );
            }
            let rim = QUAD_RING.map(|[start, end]| {
                mesh.query_edge_exists(verts[rim_start + start], verts[rim_start + end])
                    .expect("a side quad runs along every rim edge")
            });
            let faces = supplied_normal_fill(&mut mesh, &rim, normal, false);
            assert_eq!(faces.len(), 2, "a quad fills with two triangles");
            fill_facing(&mesh, &faces, Vec3::Z)
        });
        assert_eq!(
            observed,
            rows.map(|(_, _, facing)| facing),
            "facing relative to +Z: underflowing, above the floor, below it, NaN, negative zero"
        );
    }
}
