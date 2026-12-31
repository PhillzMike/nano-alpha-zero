//! Persistent single-game MCTS engine for real-time UCI play.
//!
//! Designed for high-throughput single-game GPU search on RTX 4090:
//! - Virtual-loss mini-batching (16–64 leaves per GPU call inside ONE tree)
//! - Dynamic PUCT + First-Play Urgency (default) and Anytime Gumbel completed-Q selection
//! - Overlapped 2-slot double-buffered virtual-loss mini-batching (CPU selects B while GPU evals A)
//! - PolicyTemperature logit softening (Lc0-style) to prevent sharp WSD policy blind spots
//! - True MCTS tree reuse across moves via O(subtree) BFS arena compaction
//! - Exact 2-way set-associative EvalCache + in-batch transposition deduplication
//! - Subtle mate-distance tie-breaker (prefers mate-in-1 over mate-in-2)

use crate::chess_board::{
    BITBOARD_WORDS, BOARD_SIZE, MAX_MOVES, NUM_INPUT_PLANES, Player,
    is_insufficient_material_simple, to_bitboards_from_parts, to_feature_planes_f16_from_parts,
};
use crate::mcts::{
    DedupMap, EvalCache, EvalKey, EvaluatorProtocol, MAX_LEGAL_MOVES, NodeState, PreHashedKey,
    eval_key_hash, softmax_in_place,
};
use crate::move_encoding::{POLICY_SIZE, move_to_index};
use chess::{ALL_SQUARES, Board, ChessMove, Color, MoveGen, Piece};
use numpy::{PyReadonlyArrayDyn, PyReadwriteArrayDyn};
use pyo3::prelude::*;
use pyo3::types::PyTuple;
use std::collections::VecDeque;
use std::ops::Range;
use std::str::FromStr;

const TERM_UNKNOWN: u8 = 0;
const TERM_DRAW: u8 = 1;
const TERM_CHECKMATE: u8 = 2;
const MIN_PRIOR: f32 = 1e-8;
const NO_IDX: u32 = u32::MAX;

#[inline]
fn pack_move(mv: ChessMove) -> u16 {
    let src = mv.get_source().to_index() as u16;
    let dst = mv.get_dest().to_index() as u16;
    let promo = match mv.get_promotion() {
        None => 0u16,
        Some(Piece::Knight) => 1,
        Some(Piece::Bishop) => 2,
        Some(Piece::Rook) => 3,
        Some(Piece::Queen) => 4,
        Some(_) => 0,
    };
    src | (dst << 6) | (promo << 12)
}

#[inline]
fn unpack_move(bits: u16) -> ChessMove {
    let src = ALL_SQUARES[(bits & 63) as usize];
    let dst = ALL_SQUARES[((bits >> 6) & 63) as usize];
    let promo = match (bits >> 12) & 7 {
        1 => Some(Piece::Knight),
        2 => Some(Piece::Bishop),
        3 => Some(Piece::Rook),
        4 => Some(Piece::Queen),
        _ => None,
    };
    ChessMove::new(src, dst, promo)
}

#[derive(Copy, Clone)]
struct UciEdge {
    child: u32,       // NO_IDX until materialized on first selection
    prior: half::f16, // 2 bytes
    mv: u16,          // 2 bytes packed ChessMove
}

impl UciEdge {
    #[inline]
    fn new(mv: ChessMove, prior: f32) -> Self {
        Self {
            child: NO_IDX,
            prior: half::f16::from_f32(prior),
            mv: pack_move(mv),
        }
    }

    #[inline]
    fn prior_f32(&self) -> f32 {
        self.prior.to_f32()
    }

    #[inline]
    fn action(&self) -> ChessMove {
        unpack_move(self.mv)
    }
}

#[derive(Clone)]
struct UciNode {
    value_sum: f64,
    raw_value: f32,
    visits: u32,
    in_flight: u32,
    state_idx: u32,
    parent: u32,
    first_edge: u32,
    num_edges: u16,
    player: Player,
    terminal_kind: u8,
}

impl UciNode {
    fn new_root(player: Player) -> Self {
        Self {
            value_sum: 0.0,
            raw_value: 0.0,
            visits: 0,
            in_flight: 0,
            state_idx: 0,
            parent: NO_IDX,
            first_edge: NO_IDX,
            num_edges: 0,
            player,
            terminal_kind: TERM_UNKNOWN,
        }
    }

    fn new_child(player: Player, parent: usize, state_idx: u32) -> Self {
        Self {
            value_sum: 0.0,
            raw_value: 0.0,
            visits: 0,
            in_flight: 0,
            state_idx,
            parent: parent as u32,
            first_edge: NO_IDX,
            num_edges: 0,
            player,
            terminal_kind: TERM_UNKNOWN,
        }
    }

    #[inline]
    fn is_expanded(&self) -> bool {
        self.first_edge != NO_IDX
    }

    #[inline]
    fn edges_range(&self) -> Option<Range<usize>> {
        if self.first_edge == NO_IDX {
            None
        } else {
            let start = self.first_edge as usize;
            Some(start..start + self.num_edges as usize)
        }
    }

    #[inline]
    fn parent_idx(&self) -> Option<usize> {
        if self.parent == NO_IDX {
            None
        } else {
            Some(self.parent as usize)
        }
    }
}

struct UciTree {
    nodes: Vec<UciNode>,
    /// Compact 8-byte outgoing edges for expanded nodes.
    edges: Vec<UciEdge>,
    /// Out-of-line board states, materialized lazily only for visited nodes.
    states: Vec<NodeState>,
    /// Position hashes from game start up to and including the current root.
    root_history: Vec<u64>,
    start_fen: String,
    root_moves: Vec<String>,
}

impl UciTree {
    fn new_default() -> Self {
        let board = Board::default();
        let st = NodeState {
            board,
            hash: board.get_hash(),
            move_count: 0,
            halfmove_clock: 0,
        };
        Self {
            nodes: vec![UciNode::new_root(Player::White)],
            edges: Vec::new(),
            states: vec![st],
            root_history: vec![st.hash],
            start_fen: "startpos".to_string(),
            root_moves: Vec::new(),
        }
    }

    #[inline]
    fn node_state(&self, idx: usize) -> NodeState {
        let s_idx = self.nodes[idx].state_idx;
        debug_assert!(s_idx != NO_IDX, "node {} state not materialized", idx);
        self.states[s_idx as usize]
    }

    #[inline]
    fn ensure_child_state(&mut self, parent_idx: usize, child_idx: usize, mv: ChessMove) {
        if self.nodes[child_idx].state_idx == NO_IDX {
            let pst = self.node_state(parent_idx);
            let s_idx = self.states.len() as u32;
            self.states.push(pst.make_child(mv));
            self.nodes[child_idx].state_idx = s_idx;
        }
    }
}

#[inline]
fn side_to_player(board: &Board) -> Player {
    match board.side_to_move() {
        Color::White => Player::White,
        Color::Black => Player::Black,
    }
}

fn parse_start_fen(fen: Option<&str>) -> Result<(String, NodeState), String> {
    match fen {
        None | Some("") | Some("startpos") => {
            let board = Board::default();
            Ok((
                "startpos".to_string(),
                NodeState {
                    board,
                    hash: board.get_hash(),
                    move_count: 0,
                    halfmove_clock: 0,
                },
            ))
        }
        Some(f) => {
            let trimmed = f.trim();
            let board = Board::from_str(trimmed)
                .map_err(|e| format!("Invalid FEN '{}': {}", trimmed, e))?;
            let parts: Vec<&str> = trimmed.split_whitespace().collect();
            let halfmove_clock = parts.get(4).and_then(|s| s.parse::<u16>().ok()).unwrap_or(0);
            let fullmove = parts.get(5).and_then(|s| s.parse::<u16>().ok()).unwrap_or(1).max(1);
            let side_offset = if board.side_to_move() == Color::Black { 1 } else { 0 };
            let move_count = (fullmove - 1).saturating_mul(2).saturating_add(side_offset);
            Ok((
                trimmed.to_string(),
                NodeState {
                    board,
                    hash: board.get_hash(),
                    move_count,
                    halfmove_clock,
                },
            ))
        }
    }
}

fn find_legal_uci_move(board: &Board, uci: &str) -> Option<ChessMove> {
    let target = uci.trim().to_ascii_lowercase();
    for mv in MoveGen::new_legal(board) {
        if mv.to_string() == target {
            return Some(mv);
        }
    }
    None
}

#[inline]
fn is_threefold_uci(tree: &UciTree, leaf_idx: usize) -> bool {
    let target_hash = tree.node_state(leaf_idx).hash;
    let mut count = 0u32;
    let mut curr = leaf_idx;
    loop {
        let node = &tree.nodes[curr];
        let st = tree.node_state(curr);
        if st.hash == target_hash {
            count += 1;
            if count >= 3 {
                return true;
            }
        }
        if curr == 0 {
            let hist = &tree.root_history;
            if hist.len() > 1 {
                for &h in &hist[..hist.len() - 1] {
                    if h == target_hash {
                        count += 1;
                        if count >= 3 {
                            return true;
                        }
                    }
                }
            }
            return false;
        }
        if st.halfmove_clock == 0 {
            return false;
        }
        curr = node.parent_idx().unwrap();
    }
}

#[inline]
fn mate_value_at_depth(depth: usize) -> f32 {
    // Side to move at `leaf_idx` is checkmated -> value ~ -1.0 for leaf, ~ +1.0 for parent.
    // Shallower depth gives strictly more negative leaf value -> strictly higher parent Q.
    -1.0 + 1e-4 * (depth.min(200) as f32)
}

#[inline]
fn add_virtual_loss(nodes: &mut [UciNode], leaf_idx: usize) {
    let mut cur = Some(leaf_idx);
    while let Some(idx) = cur {
        nodes[idx].in_flight += 1;
        cur = nodes[idx].parent_idx();
    }
}

#[inline]
fn remove_virtual_loss(nodes: &mut [UciNode], leaf_idx: usize) {
    let mut cur = Some(leaf_idx);
    while let Some(idx) = cur {
        nodes[idx].in_flight = nodes[idx].in_flight.saturating_sub(1);
        cur = nodes[idx].parent_idx();
    }
}

#[inline]
fn backpropagate(nodes: &mut [UciNode], leaf_idx: usize, value: f32) {
    let mut cur = Some(leaf_idx);
    let mut v = value as f64;
    while let Some(idx) = cur {
        let node = &mut nodes[idx];
        node.visits += 1;
        node.value_sum += v;
        v = -v;
        cur = node.parent_idx();
    }
}

/// Compact only the reachable subtree rooted at `new_root_old_idx` into a contiguous BFS arena.
/// When `prune_le_visits == 0` (move-advance tree reuse), keeps all visited nodes (`visits > 0`).
/// When `prune_le_visits > 0` (mid-search GC), protects root + depth-1 children and prunes
/// depth >= 2 nodes with `visits <= prune_le_visits` by unlinking their edges.
/// Descendant board states are dropped and re-materialized lazily on visit.
fn compact_subtree(
    old_nodes: &[UciNode],
    old_edges: &[UciEdge],
    new_root_old_idx: usize,
    root_state: NodeState,
    prune_le_visits: u32,
) -> (Vec<UciNode>, Vec<UciEdge>, Vec<NodeState>) {
    let cap_hint = (old_nodes[new_root_old_idx].visits as usize).min(old_nodes.len()).min(262_144) + 1;
    let mut new_nodes = Vec::with_capacity(cap_hint);
    let mut new_edges = Vec::with_capacity(old_edges.len().min(cap_hint.saturating_mul(32)));
    let mut root_copy = old_nodes[new_root_old_idx].clone();
    root_copy.state_idx = 0;
    root_copy.parent = NO_IDX;
    root_copy.in_flight = 0;
    root_copy.first_edge = NO_IDX;
    root_copy.num_edges = 0;
    new_nodes.push(root_copy);

    let mut queue: VecDeque<(usize, usize, u16)> = VecDeque::new();
    queue.push_back((new_root_old_idx, 0, 0));

    while let Some((old_idx, new_idx, depth)) = queue.pop_front() {
        if let Some(old_erange) = old_nodes[old_idx].edges_range() {
            if old_erange.is_empty() {
                new_nodes[new_idx].first_edge = 0;
                new_nodes[new_idx].num_edges = 0;
                continue;
            }
            let first_new_edge = new_edges.len();
            let count = old_erange.len();
            new_edges.reserve(count);
            for oe in old_erange {
                let mut edge = old_edges[oe];
                if edge.child != NO_IDX {
                    let oc = edge.child as usize;
                    let keep = if prune_le_visits == 0 {
                        old_nodes[oc].visits > 0
                    } else {
                        depth == 0 || old_nodes[oc].visits > prune_le_visits
                    };
                    if keep {
                        let mut child = old_nodes[oc].clone();
                        child.state_idx = NO_IDX;
                        child.parent = new_idx as u32;
                        child.in_flight = 0;
                        child.first_edge = NO_IDX;
                        child.num_edges = 0;
                        let nc = new_nodes.len();
                        new_nodes.push(child);
                        edge.child = nc as u32;
                        queue.push_back((oc, nc, depth.saturating_add(1)));
                    } else {
                        edge.child = NO_IDX;
                    }
                }
                new_edges.push(edge);
            }
            new_nodes[new_idx].first_edge = first_new_edge as u32;
            new_nodes[new_idx].num_edges = count as u16;
        }
    }

    (new_nodes, new_edges, vec![root_state])
}

#[pyclass(name = "UciSearch")]
pub struct UciSearch {
    #[pyo3(get, set)]
    pub c_puct: f32,
    #[pyo3(get, set)]
    pub c_puct_base: f32,
    #[pyo3(get, set)]
    pub c_puct_factor: f32,
    #[pyo3(get, set)]
    pub fpu_reduction: f32,
    #[pyo3(get, set)]
    pub fpu_reduction_root: f32,
    #[pyo3(get, set)]
    pub virtual_loss: f32,
    #[pyo3(get, set)]
    pub use_gumbel: bool,
    #[pyo3(get, set)]
    pub c_visit: f32,
    #[pyo3(get, set)]
    pub c_scale: f32,
    #[pyo3(get, set)]
    pub policy_temperature: f32,
    #[pyo3(get, set)]
    pub double_buffer: bool,
    max_nodes: usize,
    arena_full: bool,
    tree: UciTree,
    eval_cache: EvalCache,
    max_depth_seen: usize,
    depth_sum: u64,
    depth_samples: u64,
    gc_count: u64,
    gc_nodes_freed: u64,
}

struct AsyncSlotProtocol {
    bitboard_views: [PyObject; 2],
    legal_index_views: [PyObject; 2],
    max_legal_views: Option<[PyObject; 2]>,
    submit_fn: PyObject,
    finish_fn: PyObject,
    returns_logits: bool,
}

impl AsyncSlotProtocol {
    fn try_from_evaluator(py: Python, nn_evaluator: &PyObject) -> Option<Self> {
        let submit_fn = nn_evaluator.getattr(py, "submit_async").ok()?;
        let finish_fn = nn_evaluator.getattr(py, "finish_async").ok()?;
        let bb_list: Vec<PyObject> = nn_evaluator.getattr(py, "bitboard_views").ok()?.extract(py).ok()?;
        let idx_list: Vec<PyObject> = nn_evaluator.getattr(py, "legal_index_views").ok()?.extract(py).ok()?;
        if bb_list.len() < 2 || idx_list.len() < 2 {
            return None;
        }
        let max_legal_views = nn_evaluator
            .getattr(py, "max_legal_views")
            .ok()
            .and_then(|o| o.extract::<Vec<PyObject>>(py).ok())
            .and_then(|mut v| {
                if v.len() >= 2 {
                    let b = v.remove(1);
                    let a = v.remove(0);
                    Some([a, b])
                } else {
                    None
                }
            });
        let returns_logits = nn_evaluator
            .getattr(py, "returns_logits")
            .ok()
            .and_then(|v| v.extract::<bool>(py).ok())
            .unwrap_or(false);
        let mut bb_it = bb_list.into_iter();
        let mut idx_it = idx_list.into_iter();
        Some(Self {
            bitboard_views: [bb_it.next()?, bb_it.next()?],
            legal_index_views: [idx_it.next()?, idx_it.next()?],
            max_legal_views,
            submit_fn,
            finish_fn,
            returns_logits,
        })
    }
}

struct CollectedBatch {
    pending: Vec<(usize, Vec<ChessMove>, usize)>,
    unique_misses: Vec<(usize, EvalKey, u64, usize)>,
    collisions: Vec<usize>,
    sims_immediate: u64,
    cache_hits: u64,
    max_n_legal: usize,
    reserved_edges: usize,
    arena_full: bool,
}

#[pymethods]
impl UciSearch {
    #[new]
    #[pyo3(signature = (
        c_puct = 1.75,
        c_puct_base = 19652.0,
        c_puct_factor = 2.0,
        fpu_reduction = 0.33,
        fpu_reduction_root = 0.10,
        virtual_loss = 1.0,
        use_gumbel = false,
        c_visit = 50.0,
        c_scale = 0.1,
        policy_temperature = 1.35,
        double_buffer = true,
        eval_cache_size = 262144,
        max_nodes = 2000000
    ))]
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        c_puct: f32,
        c_puct_base: f32,
        c_puct_factor: f32,
        fpu_reduction: f32,
        fpu_reduction_root: f32,
        virtual_loss: f32,
        use_gumbel: bool,
        c_visit: f32,
        c_scale: f32,
        policy_temperature: f32,
        double_buffer: bool,
        eval_cache_size: usize,
        max_nodes: usize,
    ) -> Self {
        Self {
            c_puct,
            c_puct_base,
            c_puct_factor,
            fpu_reduction,
            fpu_reduction_root,
            virtual_loss,
            use_gumbel,
            c_visit,
            c_scale,
            policy_temperature: policy_temperature.max(0.05),
            double_buffer,
            max_nodes,
            arena_full: false,
            tree: UciTree::new_default(),
            eval_cache: EvalCache::new(eval_cache_size),
            max_depth_seen: 0,
            depth_sum: 0,
            depth_samples: 0,
            gc_count: 0,
            gc_nodes_freed: 0,
        }
    }

    /// Update the root position from a UCI `position` command, reusing the existing subtree
    /// whenever `(start_fen, moves)` extends the current root position.
    /// Returns `(reused: bool, existing_root_visits: u32)`.
    #[pyo3(signature = (start_fen = None, moves = None))]
    pub fn set_position(
        &mut self,
        start_fen: Option<&str>,
        moves: Option<Vec<String>>,
    ) -> PyResult<(bool, u32)> {
        self.set_position_internal(start_fen, moves)
            .map_err(PyErr::new::<pyo3::exceptions::PyValueError, _>)
    }

    #[getter]
    pub fn max_nodes(&self) -> usize {
        self.max_nodes
    }

    #[setter]
    pub fn set_max_nodes(&mut self, value: usize) {
        if value > self.max_nodes {
            self.arena_full = false;
        }
        self.max_nodes = value;
    }

    pub fn is_arena_full(&self) -> bool {
        self.arena_full
    }

    pub fn clear_tree(&mut self) {
        let st = self.tree.node_state(0);
        let player = self.tree.nodes[0].player;
        self.tree.nodes.clear();
        self.tree.nodes.push(UciNode::new_root(player));
        self.tree.edges.clear();
        self.tree.states.clear();
        self.tree.states.push(st);
        self.arena_full = false;
        self.max_depth_seen = 0;
        self.depth_sum = 0;
        self.depth_samples = 0;
        self.gc_count = 0;
        self.gc_nodes_freed = 0;
    }

    pub fn clear_cache(&mut self) {
        self.eval_cache.clear();
    }

    pub fn tree_size(&self) -> usize {
        self.tree.nodes.len()
    }

    pub fn edge_count(&self) -> usize {
        self.tree.edges.len()
    }

    pub fn state_count(&self) -> usize {
        self.tree.states.len()
    }

    pub fn gc_stats(&self) -> (u64, u64) {
        (self.gc_count, self.gc_nodes_freed)
    }

    pub fn cache_stats(&self) -> (u64, u64, u64, u64) {
        (
            self.eval_cache.hits,
            self.eval_cache.dedup_hits,
            self.eval_cache.nn_evals,
            self.eval_cache.clears,
        )
    }

    pub fn root_legal_moves(&self) -> Vec<String> {
        let st = self.tree.node_state(0);
        MoveGen::new_legal(&st.board).map(|m| m.to_string()).collect()
    }

    /// Run `num_batches` virtual-loss mini-batches of up to `batch_size` GPU leaf evaluations each.
    /// When `double_buffer` is enabled and `nn_evaluator` exposes `submit_async`/`finish_async`,
    /// overlaps Rust CPU leaf selection for batch N+1 with asynchronous GPU evaluation of batch N.
    /// Returns `(sims_done, gpu_evals, cache_hits, root_visits)`.
    #[pyo3(signature = (num_batches, batch_size, nn_evaluator))]
    pub fn run_batches(
        &mut self,
        py: Python,
        num_batches: usize,
        batch_size: usize,
        nn_evaluator: PyObject,
    ) -> PyResult<(u64, u64, u64, u32)> {
        if num_batches == 0 {
            return Ok((0, 0, 0, self.tree.nodes[0].visits));
        }
        let bs = batch_size.max(1);

        if self.double_buffer && num_batches >= 2 {
            if let Some(async_proto) = AsyncSlotProtocol::try_from_evaluator(py, &nn_evaluator) {
                return self.run_batches_double_buffered(py, num_batches, bs, &nn_evaluator, &async_proto);
            }
        }

        let proto = EvaluatorProtocol::from_evaluator(py, &nn_evaluator)?;
        let mut total_sims = 0u64;
        let mut total_evals = 0u64;
        let mut total_hits = 0u64;

        for _ in 0..num_batches {
            if self.arena_full {
                if self.try_gc_arena() {
                    self.arena_full = false;
                } else {
                    break;
                }
            }
            let (s, e, h) = self.step_one_batch(py, bs, &nn_evaluator, &proto)?;
            total_sims += s;
            total_evals += e;
            total_hits += h;
            if self.arena_full {
                if self.try_gc_arena() {
                    self.arena_full = false;
                } else {
                    break;
                }
            } else if s == 0 && e == 0 {
                break;
            }
        }
        Ok((total_sims, total_evals, total_hits, self.tree.nodes[0].visits))
    }

    /// Return `(root_visits, root_q, best_move_uci, best_visits, second_visits, pv_moves, avg_depth, max_depth)`.
    /// `root_q` is from the root player's perspective in `[-1, 1]`.
    pub fn root_info(&self) -> (u32, f32, Option<String>, u32, u32, Vec<String>, f32, usize) {
        let root = &self.tree.nodes[0];
        let root_visits = root.visits;
        let root_q = if root_visits > 0 {
            (root.value_sum / root_visits as f64) as f32
        } else {
            root.raw_value
        };

        let mut best_edge: Option<usize> = None;
        let mut best_visits = 0u32;
        let mut best_q = f32::NEG_INFINITY;
        let mut second_visits = 0u32;

        if let Some(erange) = root.edges_range() {
            for e in erange {
                let edge = self.tree.edges[e];
                let (visits, q) = if edge.child != NO_IDX {
                    let ch = &self.tree.nodes[edge.child as usize];
                    let q = if ch.visits > 0 {
                        (-ch.value_sum / ch.visits as f64) as f32
                    } else {
                        f32::NEG_INFINITY
                    };
                    (ch.visits, q)
                } else {
                    (0, f32::NEG_INFINITY)
                };
                if visits > best_visits || (visits == best_visits && q > best_q) {
                    if best_edge.is_some() {
                        second_visits = second_visits.max(best_visits);
                    }
                    best_edge = Some(e);
                    best_visits = visits;
                    best_q = q;
                } else if visits > second_visits {
                    second_visits = visits;
                }
            }
        }

        let best_move = best_edge.map(|e| self.tree.edges[e].action().to_string());

        // Extract principal variation by following most-visited children.
        let mut pv = Vec::new();
        let mut curr = 0usize;
        for _ in 0..64 {
            let Some(erange) = self.tree.nodes[curr].edges_range() else {
                break;
            };
            let mut pick_edge: Option<usize> = None;
            let mut pick_child: usize = 0;
            let mut max_v = 0u32;
            let mut max_q = f32::NEG_INFINITY;
            for e in erange {
                let edge = self.tree.edges[e];
                if edge.child == NO_IDX {
                    continue;
                }
                let c = edge.child as usize;
                let ch = &self.tree.nodes[c];
                if ch.visits == 0 {
                    continue;
                }
                let q = (-ch.value_sum / ch.visits as f64) as f32;
                if ch.visits > max_v || (ch.visits == max_v && q > max_q) {
                    max_v = ch.visits;
                    max_q = q;
                    pick_edge = Some(e);
                    pick_child = c;
                }
            }
            let Some(pe) = pick_edge else {
                break;
            };
            pv.push(self.tree.edges[pe].action().to_string());
            curr = pick_child;
        }

        let avg_depth = if self.depth_samples > 0 {
            self.depth_sum as f32 / self.depth_samples as f32
        } else {
            pv.len() as f32
        };

        // Report best move's Q (from root player's perspective) when visited, else root_q.
        let report_q = if best_visits > 0 && best_q.is_finite() {
            best_q
        } else {
            root_q
        };

        let max_depth = self.max_depth_seen.max(pv.len());
        (
            root_visits,
            report_q,
            best_move,
            best_visits,
            second_visits,
            pv,
            avg_depth,
            max_depth,
        )
    }

    /// Return top `limit` root moves sorted by `(visits desc, q desc)`:
    /// `Vec<(uci, visits, q_from_root, prior)>`.
    #[pyo3(signature = (limit = 5))]
    pub fn top_moves(&self, limit: usize) -> Vec<(String, u32, f32, f32)> {
        let Some(erange) = self.tree.nodes[0].edges_range() else {
            return Vec::new();
        };
        let mut items: Vec<(String, u32, f32, f32)> = erange
            .map(|e| {
                let edge = self.tree.edges[e];
                let (visits, q) = if edge.child != NO_IDX {
                    let ch = &self.tree.nodes[edge.child as usize];
                    let q = if ch.visits > 0 {
                        (-ch.value_sum / ch.visits as f64) as f32
                    } else {
                        0.0
                    };
                    (ch.visits, q)
                } else {
                    (0, 0.0)
                };
                (edge.action().to_string(), visits, q, edge.prior_f32())
            })
            .collect();
        items.sort_by(|a, b| {
            b.1.cmp(&a.1)
                .then_with(|| b.2.partial_cmp(&a.2).unwrap_or(std::cmp::Ordering::Equal))
                .then_with(|| b.3.partial_cmp(&a.3).unwrap_or(std::cmp::Ordering::Equal))
        });
        items.truncate(limit);
        items
    }
}

impl UciSearch {
    fn set_position_internal(
        &mut self,
        start_fen: Option<&str>,
        moves: Option<Vec<String>>,
    ) -> Result<(bool, u32), String> {
        let (norm_fen, start_state) = parse_start_fen(start_fen)?;
        let move_list: Vec<String> = moves
            .unwrap_or_default()
            .into_iter()
            .map(|m| m.trim().to_ascii_lowercase())
            .filter(|m| !m.is_empty())
            .collect();

        if norm_fen == self.tree.start_fen
            && move_list.len() >= self.tree.root_moves.len()
            && move_list[..self.tree.root_moves.len()] == self.tree.root_moves[..]
        {
            let delta = &move_list[self.tree.root_moves.len()..];
            if delta.is_empty() {
                return Ok((true, self.tree.nodes[0].visits));
            }
            let mut cur_idx = 0usize;
            let mut cur_state = self.tree.node_state(0);
            let mut added_hashes = Vec::with_capacity(delta.len());
            let mut matched_all = true;

            for uci in delta {
                let Some(mv) = find_legal_uci_move(&cur_state.board, uci) else {
                    return Err(format!("Illegal move '{}' in position move list", uci));
                };
                let next_state = cur_state.make_child(mv);
                added_hashes.push(next_state.hash);

                let found = self.tree.nodes[cur_idx]
                    .edges_range()
                    .and_then(|erange| {
                        erange.into_iter().find_map(|e| {
                            let edge = self.tree.edges[e];
                            if edge.action() == mv && edge.child != NO_IDX {
                                Some(edge.child as usize)
                            } else {
                                None
                            }
                        })
                    });

                if let Some(child_idx) = found {
                    cur_idx = child_idx;
                    cur_state = next_state;
                } else {
                    matched_all = false;
                    break;
                }
            }

            if matched_all && self.tree.nodes[cur_idx].visits > 0 {
                let (new_nodes, new_edges, new_states) =
                    compact_subtree(&self.tree.nodes, &self.tree.edges, cur_idx, cur_state, 0);
                self.tree.nodes = new_nodes;
                self.tree.edges = new_edges;
                self.tree.states = new_states;
                self.tree.root_history.extend(added_hashes);
                self.tree.root_moves = move_list;
                self.arena_full = false;
                self.max_depth_seen = 0;
                self.depth_sum = 0;
                self.depth_samples = 0;
                self.gc_count = 0;
                self.gc_nodes_freed = 0;
                return Ok((true, self.tree.nodes[0].visits));
            }
        }

        let mut st = start_state;
        let mut history = Vec::with_capacity(move_list.len() + 1);
        history.push(st.hash);
        for uci in &move_list {
            let Some(mv) = find_legal_uci_move(&st.board, uci) else {
                return Err(format!("Illegal move '{}' in position move list", uci));
            };
            st = st.make_child(mv);
            history.push(st.hash);
        }

        let player = side_to_player(&st.board);
        self.tree = UciTree {
            nodes: vec![UciNode::new_root(player)],
            edges: Vec::new(),
            states: vec![st],
            root_history: history,
            start_fen: norm_fen,
            root_moves: move_list,
        };
        self.arena_full = false;
        self.max_depth_seen = 0;
        self.depth_sum = 0;
        self.depth_samples = 0;
        self.gc_count = 0;
        self.gc_nodes_freed = 0;
        Ok((false, 0))
    }

    #[inline]
    fn select_best_edge_gumbel(&self, parent_idx: usize) -> usize {
        let parent = &self.tree.nodes[parent_idx];
        let erange = parent.edges_range().unwrap();
        let len = erange.len();

        let mut sum_visits = 0u32;
        let mut max_visits = 0u32;
        let mut sum_prior = 0.0f32;
        let mut weighted_q = 0.0f32;
        for e in erange.clone() {
            let edge = self.tree.edges[e];
            if edge.child != NO_IDX {
                let ch = &self.tree.nodes[edge.child as usize];
                let n_eff = ch.visits + ch.in_flight;
                if n_eff > 0 {
                    let q = ((-ch.value_sum as f32) - self.virtual_loss * (ch.in_flight as f32))
                        / (n_eff as f32);
                    sum_visits += n_eff;
                    max_visits = max_visits.max(n_eff);
                    let p = edge.prior_f32().max(MIN_PRIOR);
                    sum_prior += p;
                    weighted_q += p * q;
                }
            }
        }
        let mixed_value = if sum_visits > 0 && sum_prior > 0.0 {
            (parent.raw_value + sum_visits as f32 * weighted_q / sum_prior)
                / (sum_visits as f32 + 1.0)
        } else {
            parent.raw_value
        };

        let mut q_vals = [0.0f32; MAX_LEGAL_MOVES];
        let mut min_q = f32::INFINITY;
        let mut max_q = f32::NEG_INFINITY;
        for (i, e) in erange.clone().enumerate() {
            let edge = self.tree.edges[e];
            let q = if edge.child != NO_IDX {
                let ch = &self.tree.nodes[edge.child as usize];
                let n_eff = ch.visits + ch.in_flight;
                if n_eff > 0 {
                    ((-ch.value_sum as f32) - self.virtual_loss * (ch.in_flight as f32))
                        / (n_eff as f32)
                } else {
                    mixed_value
                }
            } else {
                mixed_value
            };
            q_vals[i] = q;
            if q < min_q {
                min_q = q;
            }
            if q > max_q {
                max_q = q;
            }
        }

        let range_q = (max_q - min_q).max(1e-8);
        let scale = (self.c_visit + max_visits as f32) * self.c_scale;
        let mut improved = [0.0f32; MAX_LEGAL_MOVES];
        for (i, e) in erange.clone().enumerate() {
            let sigma_q = scale * (q_vals[i] - min_q) / range_q;
            let log_prior = self.tree.edges[e].prior_f32().max(MIN_PRIOR).ln();
            improved[i] = log_prior + sigma_q;
        }
        softmax_in_place(&mut improved[..len]);

        let denom = 1.0 + sum_visits as f32;
        let mut best_e = erange.start;
        let mut best_score = f32::NEG_INFINITY;
        for (i, e) in erange.enumerate() {
            let edge = self.tree.edges[e];
            let (n_eff, unexpanded_inflight) = if edge.child != NO_IDX {
                let ch = &self.tree.nodes[edge.child as usize];
                (
                    (ch.visits + ch.in_flight) as f32,
                    ch.in_flight > 0 && !ch.is_expanded() && ch.terminal_kind == TERM_UNKNOWN,
                )
            } else {
                (0.0, false)
            };
            let mut score = improved[i] - n_eff / denom;
            // Avoid guaranteed virtual-loss collisions on an unexpanded leaf already queued for GPU eval.
            if unexpanded_inflight {
                score -= 2.0;
            }
            if score > best_score {
                best_score = score;
                best_e = e;
            }
        }
        best_e
    }

    #[inline]
    fn select_best_edge(&self, parent_idx: usize) -> usize {
        if self.use_gumbel {
            return self.select_best_edge_gumbel(parent_idx);
        }
        let parent = &self.tree.nodes[parent_idx];
        let erange = parent.edges_range().unwrap();
        let parent_n = parent.visits + parent.in_flight;
        let parent_q = if parent.visits > 0 {
            (parent.value_sum / parent.visits as f64) as f32
        } else {
            parent.raw_value
        };

        let mut visited_policy = 0.0f32;
        for e in erange.clone() {
            let edge = self.tree.edges[e];
            if edge.child != NO_IDX {
                let ch = &self.tree.nodes[edge.child as usize];
                if ch.visits + ch.in_flight > 0 {
                    visited_policy += edge.prior_f32();
                }
            }
        }
        let fpu_red = if parent_idx == 0 {
            self.fpu_reduction_root
        } else {
            self.fpu_reduction
        };
        let fpu = (parent_q - fpu_red * visited_policy.sqrt()).clamp(-1.0, 1.0);
        let c_puct_eff = self.c_puct
            + self.c_puct_factor
                * (((parent_n as f32 + self.c_puct_base) / self.c_puct_base).ln());
        let parent_sqrt = (parent_n.max(1) as f32).sqrt();

        let mut best_e = erange.start;
        let mut best_score = f32::NEG_INFINITY;
        for e in erange {
            let edge = self.tree.edges[e];
            let (n_eff, q) = if edge.child != NO_IDX {
                let ch = &self.tree.nodes[edge.child as usize];
                let n = ch.visits + ch.in_flight;
                let q = if n > 0 {
                    ((-ch.value_sum as f32) - self.virtual_loss * (ch.in_flight as f32))
                        / (n as f32)
                } else {
                    fpu
                };
                (n, q)
            } else {
                (0, fpu)
            };
            let u = c_puct_eff * edge.prior_f32() * parent_sqrt / ((n_eff + 1) as f32);
            let score = q + u;
            if score > best_score {
                best_score = score;
                best_e = e;
            }
        }
        best_e
    }

    fn select_leaf_with_vl(&mut self) -> Option<(usize, usize)> {
        let mut curr = 0usize;
        let mut depth = 0usize;
        loop {
            let has_edges = matches!(self.tree.nodes[curr].edges_range(), Some(r) if !r.is_empty());
            if !has_edges {
                break;
            }
            let edge_idx = self.select_best_edge(curr);
            let mv = self.tree.edges[edge_idx].action();
            let existing_child = self.tree.edges[edge_idx].child;
            if existing_child != NO_IDX {
                let c = existing_child as usize;
                self.tree.ensure_child_state(curr, c, mv);
                curr = c;
            } else {
                if self.tree.nodes.len() >= self.max_nodes {
                    return None;
                }
                let pst = self.tree.node_state(curr);
                let s_idx = self.tree.states.len() as u32;
                self.tree.states.push(pst.make_child(mv));
                let child_player = self.tree.nodes[curr].player.opponent();
                let new_idx = self.tree.nodes.len();
                self.tree
                    .nodes
                    .push(UciNode::new_child(child_player, curr, s_idx));
                self.tree.edges[edge_idx].child = new_idx as u32;
                curr = new_idx;
            }
            depth += 1;
        }
        add_virtual_loss(&mut self.tree.nodes, curr);
        Some((curr, depth))
    }

    fn expand_node(&mut self, leaf_idx: usize, legal_moves: Vec<ChessMove>, priors: &[f32]) -> bool {
        if self.tree.nodes[leaf_idx].is_expanded() {
            return false;
        }
        let n = legal_moves.len();
        if self.tree.edges.len().saturating_add(n) >= NO_IDX as usize {
            return false;
        }
        let first_edge = self.tree.edges.len();
        self.tree.edges.reserve(n);
        for (j, mv) in legal_moves.into_iter().enumerate() {
            self.tree.edges.push(UciEdge::new(mv, priors[j]));
        }
        self.tree.nodes[leaf_idx].first_edge = first_edge as u32;
        self.tree.nodes[leaf_idx].num_edges = n as u16;
        true
    }

    /// Reclaim cold depth >= 2 nodes from the arena so search can continue indefinitely in bounded RAM.
    /// Must ONLY be called when zero GPU batches are in-flight (`in_flight == 0` for every node).
    fn try_gc_arena(&mut self) -> bool {
        let total = self.tree.nodes.len();
        if total <= 1 {
            return false;
        }
        let target_nodes = (self.max_nodes * 55) / 100;
        let min_freed = (self.max_nodes / 10).max(1);
        let max_allowed_after = total.saturating_sub(min_freed);

        let mut is_protected = vec![false; total];
        is_protected[0] = true;
        let mut protected_count = 1usize;
        if let Some(erange) = self.tree.nodes[0].edges_range() {
            for e in erange {
                let c = self.tree.edges[e].child;
                if c != NO_IDX {
                    let ci = c as usize;
                    if !is_protected[ci] {
                        is_protected[ci] = true;
                        protected_count += 1;
                    }
                }
            }
        }
        if protected_count > max_allowed_after {
            return false;
        }

        let mut hist = [0u64; 256];
        let mut above_hist = 0usize;
        for (idx, node) in self.tree.nodes.iter().enumerate() {
            if is_protected[idx] {
                continue;
            }
            let v = node.visits as usize;
            if v < 256 {
                hist[v] += 1;
            } else {
                above_hist += 1;
            }
        }

        let mut kept = total;
        let mut prune_le = 1u32;
        for v in 0..256 {
            kept = kept.saturating_sub(hist[v] as usize);
            prune_le = (v as u32).max(1);
            if kept <= target_nodes {
                break;
            }
        }

        if kept > target_nodes && above_hist > 0 {
            let mut high_visits = Vec::with_capacity(above_hist);
            for (idx, node) in self.tree.nodes.iter().enumerate() {
                if !is_protected[idx] && node.visits >= 256 {
                    high_visits.push(node.visits);
                }
            }
            high_visits.sort_unstable();
            let need_drop = kept - target_nodes;
            prune_le = high_visits[(need_drop - 1).min(high_visits.len() - 1)];
        }

        let (new_nodes, new_edges, new_states) = compact_subtree(
            &self.tree.nodes,
            &self.tree.edges,
            0,
            self.tree.node_state(0),
            prune_le,
        );
        if new_nodes.len() > max_allowed_after {
            return false;
        }
        let freed = total.saturating_sub(new_nodes.len()) as u64;
        self.tree.nodes = new_nodes;
        self.tree.edges = new_edges;
        self.tree.states = new_states;
        self.gc_count += 1;
        self.gc_nodes_freed += freed;
        true
    }

    /// Evaluate a leaf's terminal status; returns `Ok(value)` if terminal, or `Err(legal_moves)`.
    fn classify_leaf(&mut self, leaf_idx: usize, depth: usize) -> Result<f32, Vec<ChessMove>> {
        match self.tree.nodes[leaf_idx].terminal_kind {
            TERM_DRAW => return Ok(0.0),
            TERM_CHECKMATE => return Ok(mate_value_at_depth(depth)),
            _ => {}
        }
        let st = self.tree.node_state(leaf_idx);
        let legal: Vec<ChessMove> = MoveGen::new_legal(&st.board).collect();
        if legal.is_empty() {
            if st.board.checkers().0 != 0 {
                self.tree.nodes[leaf_idx].terminal_kind = TERM_CHECKMATE;
                return Ok(mate_value_at_depth(depth));
            } else {
                self.tree.nodes[leaf_idx].terminal_kind = TERM_DRAW;
                return Ok(0.0);
            }
        }
        if st.move_count >= MAX_MOVES
            || st.halfmove_clock >= 100
            || is_insufficient_material_simple(&st.board)
            || is_threefold_uci(&self.tree, leaf_idx)
        {
            self.tree.nodes[leaf_idx].terminal_kind = TERM_DRAW;
            return Ok(0.0);
        }
        Err(legal)
    }

    fn revert_batch_vl(&mut self, batch: &CollectedBatch) {
        for &c_idx in &batch.collisions {
            remove_virtual_loss(&mut self.tree.nodes, c_idx);
        }
        for &(leaf_idx, _, _) in &batch.pending {
            remove_virtual_loss(&mut self.tree.nodes, leaf_idx);
        }
    }

    fn collect_batch(
        &mut self,
        batch_size: usize,
        other_pending: Option<&[(usize, Vec<ChessMove>, usize)]>,
        other_reserved_edges: usize,
    ) -> CollectedBatch {
        let mut pending: Vec<(usize, Vec<ChessMove>, usize)> = Vec::with_capacity(batch_size);
        let mut unique_misses: Vec<(usize, EvalKey, u64, usize)> = Vec::with_capacity(batch_size);
        let mut dedup_map: DedupMap = DedupMap::with_capacity_and_hasher(batch_size, Default::default());
        let mut collisions: Vec<usize> = Vec::new();

        let target_batch = if self.tree.nodes[0].visits == 0 && !self.tree.nodes[0].is_expanded() {
            1
        } else {
            batch_size
        };
        let max_collisions = target_batch.max(8);
        let max_immediate = target_batch * 2;
        let mut sims_immediate = 0u64;
        let mut cache_hits = 0u64;
        let mut reserved_edges = 0usize;
        let mut arena_full = false;

        while unique_misses.len() < target_batch {
            let Some((leaf_idx, depth)) = self.select_leaf_with_vl() else {
                arena_full = true;
                break;
            };
            if depth > self.max_depth_seen {
                self.max_depth_seen = depth;
            }
            self.depth_sum += depth as u64;
            self.depth_samples += 1;

            // Already scheduled in this mini-batch or in the concurrent in-flight GPU batch -> collision
            let already_pending = pending.iter().any(|p| p.0 == leaf_idx)
                || other_pending
                    .map(|op| op.iter().any(|p| p.0 == leaf_idx))
                    .unwrap_or(false);
            if already_pending {
                collisions.push(leaf_idx);
                if collisions.len() >= max_collisions {
                    break;
                }
                continue;
            }

            // Terminal check
            let legal = match self.classify_leaf(leaf_idx, depth) {
                Ok(term_val) => {
                    remove_virtual_loss(&mut self.tree.nodes, leaf_idx);
                    self.tree.nodes[leaf_idx].raw_value = term_val;
                    backpropagate(&mut self.tree.nodes, leaf_idx, term_val);
                    sims_immediate += 1;
                    if sims_immediate >= max_immediate as u64 {
                        break;
                    }
                    continue;
                }
                Err(l) => l,
            };

            // Defensive u32 edge index overflow guard.
            if self
                .tree
                .edges
                .len()
                .saturating_add(other_reserved_edges)
                .saturating_add(reserved_edges)
                .saturating_add(legal.len())
                >= NO_IDX as usize
            {
                remove_virtual_loss(&mut self.tree.nodes, leaf_idx);
                self.depth_sum = self.depth_sum.saturating_sub(depth as u64);
                self.depth_samples = self.depth_samples.saturating_sub(1);
                arena_full = true;
                break;
            }

            let st = self.tree.node_state(leaf_idx);
            let key = EvalKey {
                board: st.board,
                move_count: st.move_count,
                halfmove_clock: st.halfmove_clock,
            };
            let hash = eval_key_hash(&st);

            // EvalCache lookup (instant, no GPU slot consumed)
            if self.eval_cache.enabled {
                if let Some(slot_idx) = self.eval_cache.lookup(hash, &key) {
                    if self.eval_cache.entries[slot_idx].priors.len() == legal.len() {
                        let cached_val = self.eval_cache.entries[slot_idx].value;
                        let n_legal = legal.len();
                        let mut probs = [0.0f32; MAX_LEGAL_MOVES];
                        probs[..n_legal]
                            .copy_from_slice(&self.eval_cache.entries[slot_idx].priors[..n_legal]);
                        self.eval_cache.hits += 1;
                        cache_hits += 1;

                        remove_virtual_loss(&mut self.tree.nodes, leaf_idx);
                        if self.expand_node(leaf_idx, legal, &probs[..n_legal]) {
                            self.tree.nodes[leaf_idx].raw_value = cached_val;
                            backpropagate(&mut self.tree.nodes, leaf_idx, cached_val);
                            sims_immediate += 1;
                            if sims_immediate >= max_immediate as u64 {
                                break;
                            }
                        } else {
                            arena_full = true;
                            break;
                        }
                        continue;
                    }
                }
            }

            // GPU miss (deduplicate transpositions inside the mini-batch)
            reserved_edges = reserved_edges.saturating_add(legal.len());
            let pk = PreHashedKey { hash, key };
            if let Some(&u) = dedup_map.get(&pk) {
                pending.push((leaf_idx, legal, u));
                self.eval_cache.dedup_hits += 1;
            } else {
                let u = unique_misses.len();
                let rep_idx = pending.len();
                dedup_map.insert(pk, u);
                pending.push((leaf_idx, legal, u));
                unique_misses.push((leaf_idx, key, hash, rep_idx));
            }
        }

        let max_n_legal = unique_misses
            .iter()
            .map(|u| pending[u.3].1.len())
            .max()
            .unwrap_or(1)
            .max(1);

        CollectedBatch {
            pending,
            unique_misses,
            collisions,
            sims_immediate,
            cache_hits,
            max_n_legal,
            reserved_edges,
            arena_full,
        }
    }

    fn apply_policy_temp_and_normalize(
        &self,
        dst: &mut [f32],
        returns_logits: bool,
    ) {
        let n_legal = dst.len();
        if n_legal == 0 {
            return;
        }
        let inv_t = 1.0 / self.policy_temperature.max(0.05);
        if returns_logits {
            if (inv_t - 1.0).abs() > 1e-6 {
                for x in dst.iter_mut() {
                    *x *= inv_t;
                }
            }
            softmax_in_place(dst);
        } else {
            if (inv_t - 1.0).abs() > 1e-6 {
                for p in dst.iter_mut() {
                    *p = p.max(0.0).powf(inv_t);
                }
            }
            let sum: f32 = dst.iter().sum();
            if sum > 0.0 {
                for p in dst.iter_mut() {
                    *p /= sum;
                }
            } else {
                let uni = 1.0 / n_legal as f32;
                dst.fill(uni);
            }
        }
    }

    fn decode_eval_outputs(
        &self,
        py: Python,
        result_obj: PyObject,
        batch: &CollectedBatch,
        compact: bool,
        returns_logits: bool,
    ) -> PyResult<(Vec<f32>, Vec<f32>)> {
        let result_tuple: &PyTuple = result_obj.as_ref(py).downcast()?;
        let policies_arr: PyReadonlyArrayDyn<half::f16> = result_tuple.get_item(0)?.extract()?;
        let values_arr: PyReadonlyArrayDyn<f32> = result_tuple.get_item(1)?.extract()?;
        let policies_slice = policies_arr.as_slice()?;
        let values_slice = values_arr.as_slice()?;

        let n_unique = batch.unique_misses.len();
        let max_n_legal = batch.max_n_legal;
        let stride = if compact { MAX_LEGAL_MOVES } else { POLICY_SIZE };

        let mut norm_probs = vec![0.0f32; n_unique * max_n_legal];
        let norm_vals = values_slice[..n_unique].to_vec();

        for (u, &(leaf_idx, _, _, rep_idx)) in batch.unique_misses.iter().enumerate() {
            let legal = &batch.pending[rep_idx].1;
            let n_legal = legal.len();
            let dst = &mut norm_probs[u * max_n_legal..u * max_n_legal + n_legal];
            let pol = &policies_slice[u * stride..(u + 1) * stride];
            if compact {
                for j in 0..n_legal {
                    dst[j] = pol[j].to_f32();
                }
            } else {
                let player = self.tree.nodes[leaf_idx].player;
                for j in 0..n_legal {
                    dst[j] = pol[move_to_index(&legal[j], player)].to_f32();
                }
            }
            self.apply_policy_temp_and_normalize(dst, returns_logits);
        }
        Ok((norm_probs, norm_vals))
    }

    fn commit_batch(
        &mut self,
        batch: CollectedBatch,
        norm_probs: &[f32],
        norm_vals: &[f32],
    ) -> (u64, u64, u64) {
        let n_unique = batch.unique_misses.len();
        let max_n_legal = batch.max_n_legal;
        let mut sims_done = batch.sims_immediate;

        self.eval_cache.nn_evals += n_unique as u64;
        if self.eval_cache.enabled {
            for (u, &(_, key, hash, rep_idx)) in batch.unique_misses.iter().enumerate() {
                let n_legal = batch.pending[rep_idx].1.len();
                let priors = &norm_probs[u * max_n_legal..u * max_n_legal + n_legal];
                self.eval_cache.insert(hash, key, norm_vals[u], priors);
            }
        }

        for (leaf_idx, legal, u) in batch.pending {
            let n_legal = legal.len();
            let priors = &norm_probs[u * max_n_legal..u * max_n_legal + n_legal];
            let val = norm_vals[u];
            if self.expand_node(leaf_idx, legal, priors) {
                self.tree.nodes[leaf_idx].raw_value = val;
                backpropagate(&mut self.tree.nodes, leaf_idx, val);
                sims_done += 1;
            }
        }

        (sims_done, n_unique as u64, batch.cache_hits)
    }

    fn pack_async_slot(
        &self,
        py: Python,
        slot: usize,
        batch: &CollectedBatch,
        proto: &AsyncSlotProtocol,
    ) -> PyResult<()> {
        let mut bb_arr: PyReadwriteArrayDyn<i64> = proto.bitboard_views[slot].extract(py)?;
        let bb_slice = bb_arr.as_slice_mut()?;
        for (u, &(leaf_idx, _, _, _)) in batch.unique_misses.iter().enumerate() {
            let st = self.tree.node_state(leaf_idx);
            let off = u * BITBOARD_WORDS;
            bb_slice[off..off + BITBOARD_WORDS].copy_from_slice(&to_bitboards_from_parts(
                &st.board,
                st.move_count,
                st.halfmove_clock,
            ));
        }

        let batch_max_legal = if let Some(ml_views) = &proto.max_legal_views {
            let mut ml_arr: PyReadwriteArrayDyn<i32> = ml_views[slot].extract(py)?;
            ml_arr.as_slice_mut()?[0] = batch.max_n_legal as i32;
            batch.max_n_legal
        } else {
            MAX_LEGAL_MOVES
        };

        let mut idx_arr: PyReadwriteArrayDyn<i16> = proto.legal_index_views[slot].extract(py)?;
        let idx_slice = idx_arr.as_slice_mut()?;
        for (u, &(leaf_idx, _, _, rep_idx)) in batch.unique_misses.iter().enumerate() {
            let player = self.tree.nodes[leaf_idx].player;
            let legal = &batch.pending[rep_idx].1;
            let off = u * MAX_LEGAL_MOVES;
            for (j, mv) in legal.iter().enumerate() {
                idx_slice[off + j] = move_to_index(mv, player) as i16;
            }
            if legal.len() < batch_max_legal {
                idx_slice[off + legal.len()..off + batch_max_legal].fill(0);
            }
        }
        Ok(())
    }

    fn run_batches_double_buffered(
        &mut self,
        py: Python,
        num_batches: usize,
        batch_size: usize,
        nn_evaluator: &PyObject,
        proto: &AsyncSlotProtocol,
    ) -> PyResult<(u64, u64, u64, u32)> {
        let mut total_sims = 0u64;
        let mut total_evals = 0u64;
        let mut total_hits = 0u64;
        let mut remaining = num_batches;

        // Bootstrap an unexpanded root synchronously so children exist before 2-slot pipelining.
        if self.tree.nodes[0].visits == 0 && !self.tree.nodes[0].is_expanded() {
            let sync_proto = EvaluatorProtocol::from_evaluator(py, nn_evaluator)?;
            let (s, e, h) = self.step_one_batch(py, 1, nn_evaluator, &sync_proto)?;
            total_sims += s;
            total_evals += e;
            total_hits += h;
            remaining -= 1;
            if self.arena_full {
                if self.try_gc_arena() {
                    self.arena_full = false;
                } else {
                    return Ok((total_sims, total_evals, total_hits, self.tree.nodes[0].visits));
                }
            }
            if remaining == 0 {
                return Ok((total_sims, total_evals, total_hits, self.tree.nodes[0].visits));
            }
        }

        let mut in_flight: Option<(usize, CollectedBatch)> = None;
        let mut next_slot = 0usize;

        for _ in 0..remaining {
            // Collect next batch while previous GPU slot (if any) is running asynchronously!
            let cur = {
                let (other_pending, other_reserved_edges) = match in_flight.as_ref() {
                    Some((_, b)) => (Some(b.pending.as_slice()), b.reserved_edges),
                    None => (None, 0),
                };
                self.collect_batch(batch_size, other_pending, other_reserved_edges)
            };
            let hit_arena_full = cur.arena_full;

            if cur.unique_misses.is_empty() {
                self.revert_batch_vl(&cur);
                total_sims += cur.sims_immediate;
                total_hits += cur.cache_hits;

                // Drain any in-flight GPU slot so all `in_flight == 0` before continuing or running GC.
                if let Some((prev_slot, prev_batch)) = in_flight.take() {
                    let finish_res = proto.finish_fn.call1(py, (prev_slot,));
                    let decoded = finish_res.and_then(|obj| {
                        self.decode_eval_outputs(py, obj, &prev_batch, true, proto.returns_logits)
                    });
                    self.revert_batch_vl(&prev_batch);
                    let (probs, vals) = decoded?;
                    let (s, e, h) = self.commit_batch(prev_batch, &probs, &vals);
                    total_sims += s;
                    total_evals += e;
                    total_hits += h;
                } else if cur.sims_immediate == 0 && !hit_arena_full {
                    break;
                }
                if hit_arena_full {
                    if self.try_gc_arena() {
                        self.arena_full = false;
                        continue;
                    } else {
                        self.arena_full = true;
                        break;
                    }
                }
                continue;
            }

            let cur_slot = next_slot;
            next_slot = 1 - next_slot;
            let n_unique = cur.unique_misses.len();

            // Pack and asynchronously submit `cur` on `cur_slot` (queues behind `prev_slot` on GPU stream!)
            let submit_res = self
                .pack_async_slot(py, cur_slot, &cur, proto)
                .and_then(|_| proto.submit_fn.call1(py, (cur_slot, n_unique)).map(|_| ()));
            if let Err(err) = submit_res {
                self.revert_batch_vl(&cur);
                if let Some((prev_slot, prev_batch)) = in_flight.take() {
                    let _ = proto.finish_fn.call1(py, (prev_slot,));
                    self.revert_batch_vl(&prev_batch);
                }
                return Err(err);
            }

            // Now synchronize & commit the previous slot while `cur_slot` runs on the GPU!
            if let Some((prev_slot, prev_batch)) = in_flight.take() {
                let finish_res = proto.finish_fn.call1(py, (prev_slot,));
                let decoded = finish_res.and_then(|obj| {
                    self.decode_eval_outputs(py, obj, &prev_batch, true, proto.returns_logits)
                });
                self.revert_batch_vl(&prev_batch);
                match decoded {
                    Ok((probs, vals)) => {
                        let (s, e, h) = self.commit_batch(prev_batch, &probs, &vals);
                        total_sims += s;
                        total_evals += e;
                        total_hits += h;
                    }
                    Err(err) => {
                        let _ = proto.finish_fn.call1(py, (cur_slot,));
                        self.revert_batch_vl(&cur);
                        return Err(err);
                    }
                }
            }

            in_flight = Some((cur_slot, cur));
            if hit_arena_full {
                // Drain the just-submitted batch so zero GPU slots remain in-flight before GC.
                if let Some((last_slot, last_batch)) = in_flight.take() {
                    let finish_res = proto.finish_fn.call1(py, (last_slot,));
                    let decoded = finish_res.and_then(|obj| {
                        self.decode_eval_outputs(py, obj, &last_batch, true, proto.returns_logits)
                    });
                    self.revert_batch_vl(&last_batch);
                    let (probs, vals) = decoded?;
                    let (s, e, h) = self.commit_batch(last_batch, &probs, &vals);
                    total_sims += s;
                    total_evals += e;
                    total_hits += h;
                }
                if self.try_gc_arena() {
                    self.arena_full = false;
                    continue;
                } else {
                    self.arena_full = true;
                    break;
                }
            }
        }

        // Drain the final in-flight GPU batch.
        if let Some((last_slot, last_batch)) = in_flight.take() {
            let finish_res = proto.finish_fn.call1(py, (last_slot,));
            let decoded = finish_res.and_then(|obj| {
                self.decode_eval_outputs(py, obj, &last_batch, true, proto.returns_logits)
            });
            self.revert_batch_vl(&last_batch);
            let (probs, vals) = decoded?;
            let (s, e, h) = self.commit_batch(last_batch, &probs, &vals);
            total_sims += s;
            total_evals += e;
            total_hits += h;
        }

        Ok((total_sims, total_evals, total_hits, self.tree.nodes[0].visits))
    }

    fn step_one_batch(
        &mut self,
        py: Python,
        batch_size: usize,
        nn_evaluator: &PyObject,
        proto: &EvaluatorProtocol,
    ) -> PyResult<(u64, u64, u64)> {
        let batch = self.collect_batch(batch_size, None, 0);
        if batch.arena_full {
            self.arena_full = true;
        }
        if batch.unique_misses.is_empty() {
            self.revert_batch_vl(&batch);
            return Ok((batch.sims_immediate, 0, batch.cache_hits));
        }

        let n_unique = batch.unique_misses.len();
        let batch_max_legal = if proto.max_legal_view.is_some() {
            batch.max_n_legal
        } else {
            MAX_LEGAL_MOVES
        };
        let compact = proto.legal_index_view.is_some();
        let returns_logits = proto.returns_logits && compact;

        // Run evaluator; guarantee virtual losses are reverted even on Python error!
        let eval_res = (|| -> PyResult<(Vec<f32>, Vec<f32>)> {
            if let Some(view) = &proto.bitboard_view {
                let mut bb_arr: PyReadwriteArrayDyn<i64> = view.extract(py)?;
                let bb_slice = bb_arr.as_slice_mut()?;
                for (u, &(leaf_idx, _, _, _)) in batch.unique_misses.iter().enumerate() {
                    let st = self.tree.node_state(leaf_idx);
                    let off = u * BITBOARD_WORDS;
                    bb_slice[off..off + BITBOARD_WORDS].copy_from_slice(&to_bitboards_from_parts(
                        &st.board,
                        st.move_count,
                        st.halfmove_clock,
                    ));
                }
            } else if let Some(view) = &proto.features_view {
                let mut f_arr: PyReadwriteArrayDyn<half::f16> = view.extract(py)?;
                let f_slice = f_arr.as_slice_mut()?;
                for (u, &(leaf_idx, _, _, _)) in batch.unique_misses.iter().enumerate() {
                    let st = self.tree.node_state(leaf_idx);
                    let planes = to_feature_planes_f16_from_parts(
                        &st.board,
                        st.move_count,
                        st.halfmove_clock,
                    );
                    let base = u * NUM_INPUT_PLANES * BOARD_SIZE;
                    for p in 0..NUM_INPUT_PLANES {
                        for r in 0..8 {
                            let off = base + p * BOARD_SIZE + r * 8;
                            f_slice[off..off + 8].copy_from_slice(&planes[p][r]);
                        }
                    }
                }
            }

            if let Some(view) = &proto.max_legal_view {
                let mut ml_arr: PyReadwriteArrayDyn<i32> = view.extract(py)?;
                ml_arr.as_slice_mut()?[0] = batch_max_legal as i32;
            }

            if let Some(view) = &proto.legal_index_view {
                let mut idx_arr: PyReadwriteArrayDyn<i16> = view.extract(py)?;
                let idx_slice = idx_arr.as_slice_mut()?;
                for (u, &(leaf_idx, _, _, rep_idx)) in batch.unique_misses.iter().enumerate() {
                    let player = self.tree.nodes[leaf_idx].player;
                    let legal = &batch.pending[rep_idx].1;
                    let off = u * MAX_LEGAL_MOVES;
                    for (j, mv) in legal.iter().enumerate() {
                        idx_slice[off + j] = move_to_index(mv, player) as i16;
                    }
                    if legal.len() < batch_max_legal {
                        idx_slice[off + legal.len()..off + batch_max_legal].fill(0);
                    }
                }
            }

            let result_obj = nn_evaluator.call1(py, (n_unique,))?;
            self.decode_eval_outputs(py, result_obj, &batch, compact, returns_logits)
        })();

        // Always revert ALL virtual losses before propagating any error.
        self.revert_batch_vl(&batch);

        let (norm_probs, norm_vals) = eval_res?;
        Ok(self.commit_batch(batch, &norm_probs, &norm_vals))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Pure-Rust step helper with uniform priors & material value (no Python needed).
    fn run_rust_oracle_batch(eng: &mut UciSearch, batch_size: usize) -> (u64, usize) {
        let mut pending: Vec<(usize, Vec<ChessMove>)> = Vec::new();
        let mut collisions: Vec<usize> = Vec::new();
        let target = if eng.tree.nodes[0].visits == 0 && !eng.tree.nodes[0].is_expanded() {
            1
        } else {
            batch_size
        };
        let mut sims = 0u64;

        while pending.len() < target {
            let Some((leaf_idx, depth)) = eng.select_leaf_with_vl() else {
                eng.arena_full = true;
                break;
            };
            if pending.iter().any(|p| p.0 == leaf_idx) {
                collisions.push(leaf_idx);
                if collisions.len() >= target.max(8) {
                    break;
                }
                continue;
            }
            match eng.classify_leaf(leaf_idx, depth) {
                Ok(v) => {
                    remove_virtual_loss(&mut eng.tree.nodes, leaf_idx);
                    eng.tree.nodes[leaf_idx].raw_value = v;
                    backpropagate(&mut eng.tree.nodes, leaf_idx, v);
                    sims += 1;
                    if sims >= (target * 2) as u64 {
                        break;
                    }
                }
                Err(legal) => {
                    pending.push((leaf_idx, legal));
                }
            }
        }

        for c in collisions {
            remove_virtual_loss(&mut eng.tree.nodes, c);
        }
        let n_unique = pending.len();
        for (leaf_idx, legal) in pending {
            remove_virtual_loss(&mut eng.tree.nodes, leaf_idx);
            let n = legal.len();
            let priors = vec![1.0 / n as f32; n];
            eng.expand_node(leaf_idx, legal, &priors);
            eng.tree.nodes[leaf_idx].raw_value = 0.0;
            backpropagate(&mut eng.tree.nodes, leaf_idx, 0.0);
            sims += 1;
        }
        (sims, n_unique)
    }

    #[test]
    fn virtual_loss_diversifies_batch_and_restores_zero_inflight() {
        for use_gumbel in [false, true] {
            let mut eng = UciSearch::new(
                1.75, 19652.0, 2.0, 0.33, 0.10, 1.0, use_gumbel, 50.0, 0.1, 1.35, true, 1024, 100_000,
            );
            // Expand root first (batch 1)
            let (s0, u0) = run_rust_oracle_batch(&mut eng, 8);
            assert_eq!(s0, 1);
            assert_eq!(u0, 1);

            // Next batch of 8 should pick 8 distinct root children thanks to virtual loss!
            let (s1, u1) = run_rust_oracle_batch(&mut eng, 8);
            assert_eq!(s1, 8);
            assert_eq!(u1, 8);
            assert_eq!(eng.tree.nodes[0].visits, 9);

            let visited_children = eng.tree.nodes[0]
                .edges_range()
                .unwrap()
                .filter(|&e| {
                    let c = eng.tree.edges[e].child;
                    c != NO_IDX && eng.tree.nodes[c as usize].visits > 0
                })
                .count();
            assert_eq!(
                visited_children, 8,
                "virtual loss must spread a batch of 8 across 8 distinct leaves (use_gumbel={})",
                use_gumbel
            );

            for n in &eng.tree.nodes {
                assert_eq!(n.in_flight, 0, "all virtual losses must be reverted after batch");
            }
        }
    }

    #[test]
    fn tree_reuse_compacts_subtree_and_preserves_visits() {
        let mut eng = UciSearch::new(
            1.75, 19652.0, 2.0, 0.33, 0.10, 1.0, false, 50.0, 0.1, 1.35, true, 1024, 100_000,
        );
        for _ in 0..10 {
            run_rust_oracle_batch(&mut eng, 8);
        }
        let top = eng.top_moves(1);
        let chosen_mv = top[0].0.clone();
        let chosen_visits = top[0].1;
        assert!(chosen_visits > 0);

        let (reused, root_v) = eng.set_position_internal(None, Some(vec![chosen_mv.clone()])).unwrap();
        assert!(reused, "advancing by an explored move should reuse subtree");
        assert_eq!(root_v, chosen_visits);
        assert_eq!(eng.tree.nodes[0].parent_idx(), None);
        assert_eq!(eng.tree.root_history.len(), 2);

        // Verify all parent pointers and contiguous edge ranges are valid after compaction
        for (idx, node) in eng.tree.nodes.iter().enumerate() {
            assert_eq!(node.in_flight, 0);
            if let Some(r) = node.edges_range() {
                for e in r {
                    assert!(e < eng.tree.edges.len());
                    let c = eng.tree.edges[e].child;
                    if c != NO_IDX {
                        assert!((c as usize) < eng.tree.nodes.len());
                        assert_eq!(eng.tree.nodes[c as usize].parent_idx(), Some(idx));
                    }
                }
            }
        }
    }

    #[test]
    fn mate_in_one_beats_mate_in_two_tiebreaker() {
        for use_gumbel in [false, true] {
            let mut eng = UciSearch::new(
                1.75, 19652.0, 2.0, 0.33, 0.10, 1.0, use_gumbel, 50.0, 0.1, 1.35, true, 1024, 100_000,
            );
            // k7/8/1K6/8/8/8/8/6Q1 w - - 0 1 -> Qg8# is mate in 1, Qc5 is mate in 2
            eng.set_position_internal(Some("k7/8/1K6/8/8/8/8/6Q1 w - - 0 1"), None).unwrap();
            for _ in 0..50 {
                run_rust_oracle_batch(&mut eng, 8);
            }
            let info = eng.root_info();
            assert_eq!(
                info.2.as_deref(),
                Some("g1g8"),
                "Qg8# mate-in-1 must beat slower mates (use_gumbel={})",
                use_gumbel
            );
        }
    }

    #[test]
    fn collision_on_single_legal_move_terminates_cleanly() {
        let mut eng = UciSearch::new(
            1.75, 19652.0, 2.0, 0.33, 0.10, 1.0, false, 50.0, 0.1, 1.35, true, 1024, 100_000,
        );
        // Forced king response: only 1 legal move (Ka8 -> Kb8)
        eng.set_position_internal(Some("k7/8/1K6/2Q5/8/8/8/8 b - - 0 1"), None).unwrap();
        let (s, _) = run_rust_oracle_batch(&mut eng, 16);
        assert!(s >= 1);
        let (s2, _) = run_rust_oracle_batch(&mut eng, 16);
        assert!(s2 >= 1);
        for n in &eng.tree.nodes {
            assert_eq!(n.in_flight, 0);
        }
    }

    #[test]
    fn policy_temperature_softens_sharp_logits() {
        let eng_raw = UciSearch::new(
            1.75, 19652.0, 2.0, 0.33, 0.10, 1.0, false, 50.0, 0.1, 1.0, true, 1024, 100_000,
        );
        let eng_soft = UciSearch::new(
            1.75, 19652.0, 2.0, 0.33, 0.10, 1.0, false, 50.0, 0.1, 1.35, true, 1024, 100_000,
        );
        let mut p_raw = [0.0f32, -7.0f32];
        let mut p_soft = [0.0f32, -7.0f32];
        eng_raw.apply_policy_temp_and_normalize(&mut p_raw, true);
        eng_soft.apply_policy_temp_and_normalize(&mut p_soft, true);
        assert!(p_soft[0] > p_soft[1], "ordering must be preserved");
        assert!(p_soft[1] > p_raw[1] * 5.0, "T=1.35 should lift low-prior logit ~6x");
        assert!((p_soft[0] + p_soft[1] - 1.0).abs() < 1e-5);
    }

    #[test]
    fn uci_node_is_compact() {
        assert_eq!(
            std::mem::size_of::<UciEdge>(),
            8,
            "UciEdge must be exactly 8 bytes, got {}",
            std::mem::size_of::<UciEdge>()
        );
        assert!(
            std::mem::size_of::<UciNode>() <= 40,
            "UciNode grew to {} bytes",
            std::mem::size_of::<UciNode>()
        );
        // Verify pack_move / unpack_move round-trip across normal moves and all 4 promotions.
        for fen in [
            "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
            "7k/4P3/8/8/8/8/8/4K3 w - - 0 1",
        ] {
            let board = Board::from_str(fen).unwrap();
            let mut promo_count = 0usize;
            for mv in MoveGen::new_legal(&board) {
                let rt = unpack_move(pack_move(mv));
                assert_eq!(rt, mv);
                if mv.get_promotion().is_some() {
                    promo_count += 1;
                }
            }
            if fen.starts_with("7k/4P3") {
                assert_eq!(promo_count, 4, "expected all 4 promotion pieces");
            }
        }
    }

    #[test]
    fn arena_gc_reclaims_nodes_and_continues_search() {
        let max_nodes = 200usize;
        let mut eng = UciSearch::new(
            1.75, 19652.0, 2.0, 0.33, 0.10, 1.0, false, 50.0, 0.1, 1.35, true, 1024, max_nodes,
        );
        for _ in 0..100 {
            let _ = run_rust_oracle_batch(&mut eng, 8);
            if eng.arena_full {
                assert!(eng.try_gc_arena(), "GC must reclaim nodes when max_nodes=200");
                eng.arena_full = false;
            }
        }
        assert!(eng.gc_stats().0 >= 2, "expected multiple GC passes, got {}", eng.gc_stats().0);
        assert!(eng.tree_size() <= max_nodes);
        assert!(
            eng.tree.nodes[0].visits >= 500,
            "expected >= 500 root visits, got {}",
            eng.tree.nodes[0].visits
        );
        // Root children must stay materialized with valid pointers.
        let root_children = eng.tree.nodes[0]
            .edges_range()
            .unwrap()
            .filter(|&e| eng.tree.edges[e].child != NO_IDX)
            .count();
        assert_eq!(root_children, 20);
        for (idx, node) in eng.tree.nodes.iter().enumerate() {
            assert_eq!(node.in_flight, 0);
            if let Some(r) = node.edges_range() {
                for e in r {
                    assert!(e < eng.tree.edges.len());
                    let c = eng.tree.edges[e].child;
                    if c != NO_IDX {
                        assert!((c as usize) < eng.tree.nodes.len());
                        assert_eq!(eng.tree.nodes[c as usize].parent_idx(), Some(idx));
                    }
                }
            }
        }
    }

    #[test]
    fn tiny_arena_below_root_branching_stops_cleanly() {
        let max_nodes = 15usize;
        let mut eng = UciSearch::new(
            1.75, 19652.0, 2.0, 0.33, 0.10, 1.0, false, 50.0, 0.1, 1.35, true, 1024, max_nodes,
        );
        for _ in 0..20 {
            let _ = run_rust_oracle_batch(&mut eng, 8);
            if eng.arena_full {
                let reclaimed = eng.try_gc_arena();
                assert!(!reclaimed, "GC must fail cleanly when root children fill arena");
                break;
            }
        }
        assert!(eng.tree_size() <= max_nodes);
        assert!(eng.is_arena_full());
        for node in &eng.tree.nodes {
            assert_eq!(node.in_flight, 0);
        }
    }

    #[test]
    fn arena_cap_stops_cleanly_without_cache_spin() {
        let max_nodes = 120usize;
        let mut eng = UciSearch::new(
            1.75, 19652.0, 2.0, 0.33, 0.10, 1.0, false, 50.0, 0.1, 1.35, true, 1024, max_nodes,
        );
        for _ in 0..50 {
            let batch = eng.collect_batch(8, None, 0);
            if batch.arena_full {
                eng.arena_full = true;
            }
            if !batch.unique_misses.is_empty() {
                let n_unique = batch.unique_misses.len();
                let max_n_legal = batch.max_n_legal;
                let mut norm_probs = vec![0.0f32; n_unique * max_n_legal];
                let norm_vals = vec![0.25f32; n_unique];
                for (u, &(_, _, _, rep_idx)) in batch.unique_misses.iter().enumerate() {
                    let n_legal = batch.pending[rep_idx].1.len();
                    let uni = 1.0 / n_legal as f32;
                    for j in 0..n_legal {
                        norm_probs[u * max_n_legal + j] = uni;
                    }
                }
                eng.revert_batch_vl(&batch);
                eng.commit_batch(batch, &norm_probs, &norm_vals);
            } else {
                eng.revert_batch_vl(&batch);
            }
            if eng.is_arena_full() {
                break;
            }
        }

        assert!(eng.tree_size() <= max_nodes);
        assert!(eng.is_arena_full(), "search should trip arena_full before spinning");
        for node in &eng.tree.nodes {
            if node.terminal_kind == TERM_UNKNOWN && !node.is_expanded() {
                assert_eq!(
                    node.visits, 0,
                    "unexpanded non-terminal node must not receive backpropagated visits"
                );
            }
            assert_eq!(node.in_flight, 0);
        }

        let visits_before = eng.tree.nodes[0].visits;
        let follow = eng.collect_batch(8, None, 0);
        eng.revert_batch_vl(&follow);
        assert!(follow.arena_full);
        assert_eq!(follow.sims_immediate, 0);
        assert!(follow.unique_misses.is_empty());
        assert_eq!(eng.tree.nodes[0].visits, visits_before);
    }
}
