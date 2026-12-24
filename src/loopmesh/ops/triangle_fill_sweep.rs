//! The 2D triangulator of `triangle_fill`: a scanline sweep over an undirected
//! net of edges, which may hold several loops, holes and dangling chains.
//!
//! It knows nothing of the mesh. Vertices are indices into the caller's
//! positions and edges are index pairs, and the order of both decides the
//! output. The rules are those of
//! [`TRIANGLE_FILL.md`](../../../../bmesh-guides/operators/TRIANGLE_FILL.md)
//! §1.2.
//!
//! Which triangles come out can hang on the last bit of an `f32`, so each
//! expression rounds as the guide's does.

use std::ops::Range;

use glam::Vec2;

/// A net with this many edges at one vertex is not filled (§1.2.2).
const EDGE_COUNT_LIMIT: u32 = 252;

/// A vector whose squared length is not above this has no direction (§1.2.4).
const MIN_LENGTH_SQUARED: f32 = 1.0e-35;

/// Stands in for the slope of a level edge in a fan's sort key (§1.2.4).
const LEVEL_SLOPE: f32 = 1.0e10;

/// Ends a fan's linked list.
const NO_EDGE: u32 = u32::MAX;

/// The triangles of a filled net, in the order the sweep emitted them. One that
/// names a vertex twice is left out, as no valid face has its corners.
#[derive(Default)]
pub(super) struct NetFill {
    /// Indices of the caller's vertices, as left end, apex and right end:
    /// clockwise with `x` to the right and `y` up.
    pub(super) triangles: Vec<[u32; 3]>,
    /// Each region's span of `triangles`, in sweep order.
    pub(super) regions: Vec<Range<usize>>,
}

/// Fill the regions bounded by `edges`, whose pairs must each name two different
/// vertices.
///
/// `positions` lists the vertices in visit order (§3.1). Components are numbered
/// and vertices at one position are taken in that order.
pub(super) fn fill_net(positions: &[Vec2], edges: &[[u32; 2]]) -> NetFill {
    debug_assert!(edges.iter().all(|[first, second]| first != second));

    let mut edge_counts = vec![0u32; positions.len()];
    for &end in edges.iter().flatten() {
        edge_counts[end as usize] += 1;
    }
    if edge_counts.iter().any(|&count| count >= EDGE_COUNT_LIMIT) {
        return NetFill::default();
    }

    let mut groups = VertexGroups::new(positions.len());
    for &[first, second] in edges {
        groups.join(first, second);
    }
    let edge_survives = trim_dangling_chains(edges, &mut edge_counts);
    join_overlapping_components(positions, &edge_counts, &mut groups);

    let surviving_edges = edges
        .iter()
        .zip(&edge_survives)
        .filter_map(|(&edge, &survives)| survives.then_some(edge));
    Sweep::new(positions, &edge_counts, &mut groups, surviving_edges).run()
}

/// Disjoint sets of vertices, each named by its lowest member.
///
/// Vertices are in visit order, so the names of the connected components sort as
/// their numbers do (§1.2.1), and so do the names of the regions they are joined
/// into (§1.2.3).
struct VertexGroups {
    parents: Vec<u32>,
}

impl VertexGroups {
    fn new(vertex_count: usize) -> Self {
        Self {
            parents: (0..vertex_count as u32).collect(),
        }
    }

    fn name_of(&mut self, mut vertex: u32) -> u32 {
        while self.parents[vertex as usize] != vertex {
            let grandparent = self.parents[self.parents[vertex as usize] as usize];
            self.parents[vertex as usize] = grandparent;
            vertex = grandparent;
        }
        vertex
    }

    fn join(&mut self, first: u32, second: u32) {
        let first_name = self.name_of(first);
        let second_name = self.name_of(second);
        self.parents[first_name.max(second_name) as usize] = first_name.min(second_name);
    }
}

/// Remove every edge that no cycle needs, end by end (§1.2.2). Returns which
/// edges survive and leaves `edge_counts` counting only those.
fn trim_dangling_chains(edges: &[[u32; 2]], edge_counts: &mut [u32]) -> Vec<bool> {
    // The XOR of a vertex's edges is the edge itself once only one is left, which
    // saves an adjacency list.
    let mut edges_at = vec![0u32; edge_counts.len()];
    for (edge, ends) in edges.iter().enumerate() {
        for &end in ends {
            edges_at[end as usize] ^= edge as u32;
        }
    }

    let mut survives = vec![true; edges.len()];
    for start in 0..edge_counts.len() {
        let mut leaf = start;
        while edge_counts[leaf] == 1 {
            let edge = edges_at[leaf];
            let [first, second] = edges[edge as usize];
            let next = if first as usize == leaf {
                second
            } else {
                first
            } as usize;
            survives[edge as usize] = false;
            edge_counts[leaf] = 0;
            edge_counts[next] -= 1;
            edges_at[next] ^= edge;
            leaf = next;
        }
    }
    survives
}

/// The bounding box of one connected component.
struct ComponentBox {
    component: u32,
    min: Vec2,
    max: Vec2,
}

/// Join the components whose boxes share a point, borders included (§1.2.3). A
/// box is never grown by the ones it joins.
fn join_overlapping_components(
    positions: &[Vec2],
    edge_counts: &[u32],
    components: &mut VertexGroups,
) {
    let mut box_of_component = vec![u32::MAX; positions.len()];
    let mut boxes: Vec<ComponentBox> = Vec::new();
    for (vertex, &position) in positions.iter().enumerate() {
        if edge_counts[vertex] == 0 {
            continue;
        }
        let component = components.name_of(vertex as u32);
        let slot = &mut box_of_component[component as usize];
        if let Some(bounds) = boxes.get_mut(*slot as usize) {
            bounds.min = bounds.min.min(position);
            bounds.max = bounds.max.max(position);
        } else {
            *slot = boxes.len() as u32;
            boxes.push(ComponentBox {
                component,
                min: position,
                max: position,
            });
        }
    }

    boxes.sort_unstable_by(|left, right| left.min.x.total_cmp(&right.min.x));
    for (index, bounds) in boxes.iter().enumerate() {
        for other in &boxes[index + 1..] {
            if other.min.x > bounds.max.x {
                break;
            }
            if bounds.min.y <= other.max.y && other.min.y <= bounds.max.y {
                components.join(bounds.component, other.component);
            }
        }
    }
}

/// An edge in the fan of its upper end.
struct FanEdge {
    upper: u32,
    lower: u32,
    /// Ascends from left to right within a fan.
    key: f32,
    /// The edge to its right, or [`NO_EDGE`].
    next: u32,
    is_input: bool,
}

/// One region's vertices, as a range of ranks.
struct Region {
    ranks: Range<usize>,
    /// Whether no vertex has more than two edges (§1.2.4).
    is_plain: bool,
}

/// The state of §1.2.4's sweep.
///
/// Vertices are renumbered by rank, their place in the vertex order of the whole
/// net: region by region, top to bottom, then left to right. "Later in vertex
/// order" is then a comparison of ranks, and a region is a range of them.
struct Sweep {
    /// The caller's index of each vertex.
    vertices: Vec<u32>,
    positions: Vec<Vec2>,
    edge_counts: Vec<u32>,
    /// Hides a vertex from the interior test.
    held: Vec<bool>,
    /// The fan of each vertex's edges, named by the lowest rank at its position.
    fan_of: Vec<u32>,
    /// The leftmost edge of each fan, by the fan's name.
    fan_heads: Vec<u32>,
    edges: Vec<FanEdge>,
    regions: Vec<Region>,
    triangles: Vec<[u32; 3]>,
}

impl Sweep {
    fn new(
        positions: &[Vec2],
        edge_counts: &[u32],
        region_of: &mut VertexGroups,
        input_edges: impl Iterator<Item = [u32; 2]>,
    ) -> Self {
        struct RankedVertex {
            region: u32,
            position: Vec2,
            vertex: u32,
        }
        let mut ranking: Vec<RankedVertex> = (0..positions.len())
            .filter(|&vertex| edge_counts[vertex] > 0)
            .map(|vertex| RankedVertex {
                region: region_of.name_of(vertex as u32),
                // Adding zero turns -0.0 into 0.0, which `total_cmp` would
                // otherwise tell apart.
                position: positions[vertex] + Vec2::ZERO,
                vertex: vertex as u32,
            })
            .collect();
        // A stable sort: vertices at one position stay in visit order.
        ranking.sort_by(|left, right| {
            left.region
                .cmp(&right.region)
                .then_with(|| right.position.y.total_cmp(&left.position.y))
                .then_with(|| left.position.x.total_cmp(&right.position.x))
        });

        let vertex_count = ranking.len();
        let mut rank_of = vec![u32::MAX; positions.len()];
        let mut fan_of: Vec<u32> = Vec::with_capacity(vertex_count);
        let mut regions: Vec<Region> = Vec::new();
        for (rank, ranked) in ranking.iter().enumerate() {
            rank_of[ranked.vertex as usize] = rank as u32;
            let previous = rank.checked_sub(1).map(|before| &ranking[before]);
            let same_region = previous.is_some_and(|before| before.region == ranked.region);
            if !same_region {
                regions.push(Region {
                    ranks: rank..rank,
                    is_plain: true,
                });
            }
            let region = regions.last_mut().expect("the first vertex opens a region");
            region.ranks.end = rank + 1;
            region.is_plain &= edge_counts[ranked.vertex as usize] <= 2;

            let shares_fan =
                same_region && previous.is_some_and(|before| before.position == ranked.position);
            fan_of.push(if shares_fan {
                fan_of[rank - 1]
            } else {
                rank as u32
            });
        }

        let mut sweep = Self {
            vertices: ranking.iter().map(|ranked| ranked.vertex).collect(),
            positions: ranking.iter().map(|ranked| ranked.position).collect(),
            edge_counts: ranking
                .iter()
                .map(|ranked| edge_counts[ranked.vertex as usize])
                .collect(),
            held: vec![false; vertex_count],
            fan_of,
            fan_heads: vec![NO_EDGE; vertex_count],
            // In a plain region, one input edge per vertex and up to one closing
            // edge per triangle. Splices add a few more.
            edges: Vec::with_capacity(3 * vertex_count),
            regions,
            triangles: Vec::with_capacity(vertex_count),
        };
        for [first, second] in input_edges {
            sweep.add_edge(rank_of[first as usize], rank_of[second as usize], true);
        }
        sweep
    }

    fn run(mut self) -> NetFill {
        let regions = std::mem::take(&mut self.regions);
        let mut triangle_spans = Vec::with_capacity(regions.len());
        for region in &regions {
            let start = self.triangles.len();
            self.sweep_region(region);
            triangle_spans.push(start..self.triangles.len());
        }
        for corner in self.triangles.iter_mut().flatten() {
            *corner = self.vertices[*corner as usize];
        }
        NetFill {
            triangles: self.triangles,
            regions: triangle_spans,
        }
    }

    fn sweep_region(&mut self, region: &Region) {
        // Some crossing nets would never finish without this stop. It counts the
        // triangles left out too.
        let mut triangles_to_limit = 2 * region.ranks.len();

        for rank in region.ranks.clone() {
            let fan = rank as u32;
            if self.fan_of[rank] != fan {
                continue;
            }
            self.drop_leaves(fan);
            let mut edge = self.fan_heads[rank];
            while edge != NO_EDGE {
                let FanEdge { lower, next, .. } = self.edges[edge as usize];
                self.held[lower as usize] = true;
                edge = next;
            }

            while let Some((left, right)) = self.leftmost_pair(fan) {
                if triangles_to_limit == 0 {
                    return;
                }
                let FanEdge {
                    upper: apex,
                    lower: left_end,
                    ..
                } = self.edges[left as usize];
                let FanEdge {
                    lower: right_end,
                    is_input: right_is_input,
                    ..
                } = self.edges[right as usize];
                // Possible only where vertices share a position.
                if left_end == apex || right_end == apex {
                    break;
                }

                let corners = [left_end, apex, right_end];
                if let Some(inside) = self.splice_vertex(corners, region.ranks.end) {
                    self.splice_after(left, apex, inside);
                } else {
                    triangles_to_limit -= 1;
                    // With one vertex at both ends, the sweep goes on as if the
                    // triangle had been emitted, or later ones would differ.
                    if left_end != right_end {
                        self.triangles.push(corners);
                    }
                    self.retire(fan, NO_EDGE, left);
                    self.held[left_end as usize] = false;
                    if region.is_plain && right_is_input {
                        self.retire(fan, NO_EDGE, right);
                        self.held[right_end as usize] = false;
                    }
                    self.close(left_end, right_end, region.is_plain);
                }
                self.drop_leaves(fan);
            }

            let last = self.fan_heads[rank];
            if last != NO_EDGE && self.edges[last as usize].next == NO_EDGE {
                self.retire(fan, NO_EDGE, last);
                self.held[self.edges[last as usize].lower as usize] = false;
            }
        }
    }

    /// The two leftmost edges of a fan that has at least two.
    fn leftmost_pair(&self, fan: u32) -> Option<(u32, u32)> {
        let left = self.fan_heads[fan as usize];
        if left == NO_EDGE {
            return None;
        }
        let right = self.edges[left as usize].next;
        (right != NO_EDGE).then_some((left, right))
    }

    /// The two ends as upper and lower. At one position the first is the upper.
    fn upper_and_lower(&self, first: u32, second: u32) -> (u32, u32) {
        if self.fan_of[second as usize] < self.fan_of[first as usize] {
            (second, first)
        } else {
            (first, second)
        }
    }

    /// Put an edge in the fan of its upper end, before the first edge with a
    /// greater key. If the walk meets an edge to the same lower end first, returns
    /// false and adds nothing.
    fn add_edge(&mut self, first: u32, second: u32, is_input: bool) -> bool {
        let (upper, lower) = self.upper_and_lower(first, second);
        let key = fan_key(
            self.positions[upper as usize],
            self.positions[lower as usize],
        );
        let fan = self.fan_of[upper as usize];
        let mut previous = NO_EDGE;
        let mut current = self.fan_heads[fan as usize];
        while current != NO_EDGE {
            let edge = &self.edges[current as usize];
            if edge.lower == lower {
                return false;
            }
            if edge.key > key {
                break;
            }
            previous = current;
            current = edge.next;
        }

        let added = self.edges.len() as u32;
        self.edges.push(FanEdge {
            upper,
            lower,
            key,
            next: current,
            is_input,
        });
        self.link_after(fan, previous, added);
        true
    }

    /// Make `edge` follow `previous`, or lead the fan if that is [`NO_EDGE`].
    fn link_after(&mut self, fan: u32, previous: u32, edge: u32) {
        if previous == NO_EDGE {
            self.fan_heads[fan as usize] = edge;
        } else {
            self.edges[previous as usize].next = edge;
        }
    }

    /// Join the apex to a vertex inside the triangle it was about to emit, right
    /// after the fan's leftmost edge.
    fn splice_after(&mut self, left: u32, apex: u32, inside: u32) {
        let key = fan_key(
            self.positions[apex as usize],
            self.positions[inside as usize],
        );
        let added = self.edges.len() as u32;
        self.edges.push(FanEdge {
            upper: apex,
            lower: inside,
            key,
            next: self.edges[left as usize].next,
            is_input: false,
        });
        self.edges[left as usize].next = added;
        self.held[inside as usize] = true;
        self.edge_counts[apex as usize] += 1;
        self.edge_counts[inside as usize] += 1;
    }

    /// Take `edge`, which follows `previous`, out of its fan and off the counts
    /// of its ends.
    fn retire(&mut self, fan: u32, previous: u32, edge: u32) {
        let FanEdge {
            upper, lower, next, ..
        } = self.edges[edge as usize];
        self.link_after(fan, previous, next);
        self.edge_counts[upper as usize] -= 1;
        self.edge_counts[lower as usize] -= 1;
    }

    /// Give a new triangle its closing side. In a plain region an edge that is
    /// already there has now served both its sides, so it goes. Where both ends are
    /// one vertex, its count changes by two.
    fn close(&mut self, left_end: u32, right_end: u32, region_is_plain: bool) {
        if self.add_edge(left_end, right_end, false) {
            self.edge_counts[left_end as usize] += 1;
            self.edge_counts[right_end as usize] += 1;
            return;
        }
        if !region_is_plain {
            return;
        }
        // The edge that kept the new one out may start at another vertex in the
        // same position, so both ends are compared.
        let (upper, _) = self.upper_and_lower(left_end, right_end);
        let fan = self.fan_of[upper as usize];
        let mut previous = NO_EDGE;
        let mut current = self.fan_heads[fan as usize];
        while current != NO_EDGE {
            let edge = &self.edges[current as usize];
            let ends = (edge.upper, edge.lower);
            if ends == (left_end, right_end) || ends == (right_end, left_end) {
                self.retire(fan, previous, current);
                return;
            }
            previous = current;
            current = edge.next;
        }
    }

    /// Go through a fan once, from the left, and drop each edge that has an end with
    /// a count of 1. A drop can leave a later edge with such an end, which then goes
    /// too, or an earlier one, which waits for the next call. An edge from a vertex to
    /// itself counts twice there, so it is never dropped.
    fn drop_leaves(&mut self, fan: u32) {
        let mut previous = NO_EDGE;
        let mut current = self.fan_heads[fan as usize];
        while current != NO_EDGE {
            let FanEdge {
                upper, lower, next, ..
            } = self.edges[current as usize];
            let ends = [upper as usize, lower as usize];
            if ends.iter().any(|&end| self.edge_counts[end] == 1) {
                self.link_after(fan, previous, next);
                for end in ends {
                    if self.edge_counts[end] > 1 {
                        self.edge_counts[end] -= 1;
                    }
                }
            } else {
                previous = current;
            }
            current = next;
        }
    }

    /// The vertex the apex must be joined to before the triangle can be emitted:
    /// of those inside it, the one at the smallest angle at the left end.
    fn splice_vertex(&self, corners: [u32; 3], region_end: usize) -> Option<u32> {
        let [left, apex, right] = corners.map(|corner| self.positions[corner as usize]);
        let lowest = left.y.min(right.y);
        let from_apex = unit_or_zero(left - apex);
        let mut best: Option<(f32, u32)> = None;
        for rank in corners[1] as usize + 1..region_end {
            let position = self.positions[rank];
            // The vertices descend, so no later one is higher.
            if position.y <= lowest {
                break;
            }
            if self.held[rank]
                || !passes_side(left, apex, position)
                || !passes_side(apex, right, position)
                || !passes_side(right, left, position)
            {
                continue;
            }
            let cosine = from_apex.dot(unit_or_zero(left - position));
            if best.is_none_or(|(best_cosine, _)| cosine > best_cosine) {
                best = Some((cosine, rank as u32));
            }
        }
        best.map(|(_, rank)| rank)
    }
}

/// Orders the edges below one position from left to right.
fn fan_key(upper: Vec2, lower: Vec2) -> f32 {
    let offset = lower - upper;
    if offset.y == 0.0 {
        LEVEL_SLOPE * offset.x
    } else {
        -offset.x / offset.y
    }
}

/// Whether `point` is on the inner side of the directed line `from` → `to`. The
/// line itself counts, except at the two ends.
fn passes_side(from: Vec2, to: Vec2, point: Vec2) -> bool {
    let side = (to - from).perp_dot(from - point);
    side > 0.0 || (side == 0.0 && point != from && point != to)
}

fn unit_or_zero(vector: Vec2) -> Vec2 {
    let length_squared = vector.length_squared();
    if length_squared > MIN_LENGTH_SQUARED {
        vector * (1.0 / length_squared.sqrt())
    } else {
        Vec2::ZERO
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    // Both nets give the sweep a candidate with one vertex at both ends (§1.2.4).
    // Every net known to do so has three vertices at one position.

    #[test]
    fn a_fan_goes_on_past_a_candidate_with_one_vertex_at_both_ends() {
        let positions = [
            (1.0, 0.0),
            (0.0, 1.0),
            (0.0, 2.0),
            (0.0, 2.0),
            (0.0, 2.0),
            (0.0, 0.0),
        ]
        .map(Vec2::from);
        let edges = [[0, 1], [1, 2], [2, 3], [3, 4], [4, 5], [5, 0], [0, 3]];
        let fill = fill_net(&positions, &edges);
        assert_eq!(fill.triangles, [[1, 2, 3], [4, 3, 1], [1, 3, 0]]);
        assert_eq!(fill.regions, [0..3]);
    }

    #[test]
    fn a_triangle_left_out_counts_towards_the_limit() {
        let positions = [
            (0.0, 4.0),
            (0.0, 2.0),
            (0.0, 5.0),
            (0.0, 5.0),
            (0.0, 5.0),
            (0.0, 0.0),
            (0.0, 1.0),
        ]
        .map(Vec2::from);
        let edges = [
            [0, 1],
            [1, 2],
            [2, 3],
            [3, 4],
            [4, 5],
            [5, 6],
            [0, 6],
            [0, 5],
        ];
        let fill = fill_net(&positions, &edges);
        assert!(fill.triangles.iter().all(|[left, _, right]| left != right));
        assert_eq!(
            fill.triangles.len(),
            2 * positions.len() - 1,
            "the sweep stops at twice the vertex count, one triangle left out"
        );
        assert_eq!(fill.regions, [0..fill.triangles.len()]);
    }
}
