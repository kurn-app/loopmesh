//! The priority queue shared by the operators whose results depend on the order
//! in which equal costs are taken.

/// An indexed array binary min-heap of candidates, each named by its index in a
/// list the operator keeps and held at most once.
///
/// The order of equal costs is part of its contract
/// (`bmesh-guides/operators/DISSOLVE_LIMIT.md` §5.5). It follows from the layout
/// of the array, and no comparator over a total order can express it: four equal
/// costs inserted as `0, 1, 2, 3` pop as `3, 0, 1, 2`. Two conventions fix it:
///
/// 1. **Insertion promotes ties.** Only a *strictly* cheaper parent stops the
///    climb, so a new node that ties everything reaches the root.
/// 2. **Extraction does not sink ties.** The tail node moved to the root descends
///    only into a *strictly* cheaper child, the left one if both cost the same.
///
/// So a removal followed by an insertion at the same cost can change the order,
/// where [`Self::update_cost`] does not. Which of them re-scores a candidate is
/// the operator's rule.
pub(super) struct PriorityHeap {
    /// The heap array. Each element is a candidate's index; the ordering key is
    /// `cost[index]`.
    tree: Vec<u32>,
    /// The last cost each candidate was given, kept after its removal.
    cost: Vec<f32>,
    /// Each candidate's position in `tree`, or `None` if it is not in the heap.
    position: Vec<Option<u32>>,
}

impl PriorityHeap {
    /// An empty heap for candidates `0..len`.
    pub(super) fn with_capacity(len: usize) -> Self {
        Self {
            tree: Vec::with_capacity(len),
            cost: vec![f32::INFINITY; len],
            position: vec![None; len],
        }
    }

    fn cost_at(&self, node: usize) -> f32 {
        self.cost[self.tree[node] as usize]
    }

    fn swap_nodes(&mut self, a: usize, b: usize) {
        self.tree.swap(a, b);
        self.position[self.tree[a] as usize] = Some(a as u32);
        self.position[self.tree[b] as usize] = Some(b as u32);
    }

    /// Convention 1 — climb while the parent is not *strictly* cheaper, so an
    /// exact tie swaps.
    fn sift_up(&mut self, mut node: usize) {
        while node > 0 {
            let parent = (node - 1) / 2;
            if self.cost_at(parent) < self.cost_at(node) {
                break;
            }
            self.swap_nodes(parent, node);
            node = parent;
        }
    }

    /// Convention 2 — descend only into a *strictly* cheaper child, so an exact
    /// tie stays put.
    fn sift_down(&mut self, mut node: usize) {
        loop {
            let left = node * 2 + 1;
            let right = left + 1;
            let mut cheapest = node;
            if left < self.tree.len() && self.cost_at(left) < self.cost_at(cheapest) {
                cheapest = left;
            }
            if right < self.tree.len() && self.cost_at(right) < self.cost_at(cheapest) {
                cheapest = right;
            }
            if cheapest == node {
                return;
            }
            self.swap_nodes(node, cheapest);
            node = cheapest;
        }
    }

    /// Add a candidate that is not in the heap, as a new node at the tail that is
    /// then sifted up.
    pub(super) fn insert(&mut self, candidate: usize, cost: f32) {
        debug_assert!(self.position[candidate].is_none());
        self.cost[candidate] = cost;
        let node = self.tree.len();
        self.tree.push(candidate as u32);
        self.position[candidate] = Some(node as u32);
        self.sift_up(node);
    }

    /// Re-score a candidate in place. One whose cost has not changed keeps its
    /// node, and one that is not in the heap is ignored.
    pub(super) fn update_cost(&mut self, candidate: usize, cost: f32) {
        let Some(node) = self.position[candidate] else {
            return;
        };
        let previous = self.cost[candidate];
        if cost == previous {
            return;
        }
        self.cost[candidate] = cost;
        if cost < previous {
            self.sift_up(node as usize);
        } else {
            self.sift_down(node as usize);
        }
    }

    /// Take a candidate out of the heap, if it is there. Its node is hoisted
    /// unconditionally to the root along its parent chain, then the array's tail
    /// moves into the root slot and sifts down (convention 2).
    pub(super) fn remove(&mut self, candidate: usize) {
        let Some(node) = self.position[candidate] else {
            return;
        };
        let mut node = node as usize;
        while node > 0 {
            let parent = (node - 1) / 2;
            self.swap_nodes(parent, node);
            node = parent;
        }
        let tail = self.tree.pop().expect("the removed node is in the array");
        self.position[candidate] = None;
        if tail != candidate as u32 {
            self.tree[0] = tail;
            self.position[tail as usize] = Some(0);
            self.sift_down(0);
        }
    }

    /// Remove the root candidate and return it.
    pub(super) fn pop_min(&mut self) -> Option<usize> {
        let root = *self.tree.first()? as usize;
        self.remove(root);
        Some(root)
    }

    /// The root candidate, left in the heap, if its cost is strictly below
    /// `threshold`.
    pub(super) fn peek_below(&self, threshold: f32) -> Option<usize> {
        let slot = *self.tree.first()? as usize;
        if self.cost[slot] < threshold {
            Some(slot)
        } else {
            None
        }
    }

    /// The last cost a candidate was given, whether or not it is still in the heap.
    pub(super) fn current_cost(&self, candidate: usize) -> f32 {
        self.cost[candidate]
    }
}
