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
use chess::{Board, ChessMove, Color, MoveGen};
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

#[derive(Clone)]
struct UciNode {
    state: Option<NodeState>,
    player: Player,
    prior: f32,
    log_prior: f32,
    raw_value: f32,
    value_sum: f64,
    visits: u32,
    in_flight: u32,
    action: Option<ChessMove>,
    children: Option<Range<usize>>,
    parent: Option<usize>,
    terminal_kind: u8,
}

impl UciNode {
    fn new_root(state: NodeState, player: Player) -> Self {
        Self {
            state: Some(state),
            player,
            prior: 1.0,
            log_prior: 0.0,
            raw_value: 0.0,
            value_sum: 0.0,
            visits: 0,
            in_flight: 0,
            action: None,
            children: None,
            parent: None,
            terminal_kind: TERM_UNKNOWN,
        }
    }

    fn new_child(player: Player, prior: f32, action: ChessMove, parent: usize) -> Self {
        Self {
            state: None,
            player,
            prior,
            log_prior: prior.max(MIN_PRIOR).ln(),
            raw_value: 0.0,
            value_sum: 0.0,
            visits: 0,
            in_flight: 0,
            action: Some(action),
            children: None,
            parent: Some(parent),
            terminal_kind: TERM_UNKNOWN,
        }
    }
}

struct UciTree {
    nodes: Vec<UciNode>,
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
            nodes: vec![UciNode::new_root(st, Player::White)],
            root_history: vec![st.hash],
            start_fen: "startpos".to_string(),
            root_moves: Vec::new(),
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
    let target_hash = tree.nodes[leaf_idx].state.unwrap().hash;
    let mut count = 0u32;
    let mut curr = leaf_idx;
    loop {
        let node = &tree.nodes[curr];
        let st = node.state.unwrap();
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
        curr = node.parent.unwrap();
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
        cur = nodes[idx].parent;
    }
}

#[inline]
fn remove_virtual_loss(nodes: &mut [UciNode], leaf_idx: usize) {
    let mut cur = Some(leaf_idx);
    while let Some(idx) = cur {
        nodes[idx].in_flight = nodes[idx].in_flight.saturating_sub(1);
        cur = nodes[idx].parent;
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
        cur = node.parent;
    }
}

/// Compact only the reachable subtree rooted at `new_root_old_idx` into a contiguous BFS arena.
fn compact_subtree(old_nodes: &[UciNode], new_root_old_idx: usize, root_state: NodeState) -> Vec<UciNode> {
    let mut new_nodes = Vec::with_capacity((old_nodes[new_root_old_idx].visits as usize).min(65536) + 1);
    let mut root_copy = old_nodes[new_root_old_idx].clone();
    root_copy.state = Some(root_state);
    root_copy.parent = None;
    root_copy.action = None;
    root_copy.prior = 1.0;
    root_copy.in_flight = 0;
    root_copy.children = None;
    new_nodes.push(root_copy);

    let mut queue: VecDeque<(usize, usize)> = VecDeque::new();
    queue.push_back((new_root_old_idx, 0));

    while let Some((old_idx, new_idx)) = queue.pop_front() {
        if let Some(old_range) = old_nodes[old_idx].children.clone() {
            if old_range.is_empty() {
                new_nodes[new_idx].children = Some(0..0);
                continue;
            }
            let first_new = new_nodes.len();
            new_nodes.reserve(old_range.len());
            for oc in old_range {
                let mut child = old_nodes[oc].clone();
                child.parent = Some(new_idx);
                child.in_flight = 0;
                child.children = None;
                let nc = new_nodes.len();
                new_nodes.push(child);
                queue.push_back((oc, nc));
            }
            let end_new = new_nodes.len();
            new_nodes[new_idx].children = Some(first_new..end_new);
        }
    }

    new_nodes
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
    #[pyo3(get, set)]
    pub max_nodes: usize,
    tree: UciTree,
    eval_cache: EvalCache,
    max_depth_seen: usize,
    depth_sum: u64,
    depth_samples: u64,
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
        max_nodes = 4000000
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
            tree: UciTree::new_default(),
            eval_cache: EvalCache::new(eval_cache_size),
            max_depth_seen: 0,
            depth_sum: 0,
            depth_samples: 0,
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

    pub fn clear_tree(&mut self) {
        let st = self.tree.nodes[0].state.unwrap();
        let player = self.tree.nodes[0].player;
        self.tree.nodes.clear();
        self.tree.nodes.push(UciNode::new_root(st, player));
        self.max_depth_seen = 0;
        self.depth_sum = 0;
        self.depth_samples = 0;
    }

    pub fn clear_cache(&mut self) {
        self.eval_cache.clear();
    }

    pub fn tree_size(&self) -> usize {
        self.tree.nodes.len()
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
        let st = self.tree.nodes[0].state.unwrap();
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
            let (s, e, h) = self.step_one_batch(py, bs, &nn_evaluator, &proto)?;
            total_sims += s;
            total_evals += e;
            total_hits += h;
            if s == 0 && e == 0 {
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

        let mut best_child: Option<usize> = None;
        let mut best_visits = 0u32;
        let mut best_q = f32::NEG_INFINITY;
        let mut second_visits = 0u32;

        if let Some(range) = root.children.clone() {
            for c in range {
                let ch = &self.tree.nodes[c];
                let q = if ch.visits > 0 {
                    (-ch.value_sum / ch.visits as f64) as f32
                } else {
                    f32::NEG_INFINITY
                };
                if ch.visits > best_visits || (ch.visits == best_visits && q > best_q) {
                    if best_child.is_some() {
                        second_visits = second_visits.max(best_visits);
                    }
                    best_child = Some(c);
                    best_visits = ch.visits;
                    best_q = q;
                } else if ch.visits > second_visits {
                    second_visits = ch.visits;
                }
            }
        }

        let best_move = best_child
            .and_then(|c| self.tree.nodes[c].action)
            .map(|m| m.to_string());

        // Extract principal variation by following most-visited children.
        let mut pv = Vec::new();
        let mut curr = 0usize;
        for _ in 0..64 {
            let Some(range) = self.tree.nodes[curr].children.clone() else {
                break;
            };
            let mut pick: Option<usize> = None;
            let mut max_v = 0u32;
            let mut max_q = f32::NEG_INFINITY;
            for c in range {
                let ch = &self.tree.nodes[c];
                if ch.visits == 0 {
                    continue;
                }
                let q = (-ch.value_sum / ch.visits as f64) as f32;
                if ch.visits > max_v || (ch.visits == max_v && q > max_q) {
                    max_v = ch.visits;
                    max_q = q;
                    pick = Some(c);
                }
            }
            let Some(next_idx) = pick else {
                break;
            };
            if let Some(mv) = self.tree.nodes[next_idx].action {
                pv.push(mv.to_string());
            }
            curr = next_idx;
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
        let Some(range) = self.tree.nodes[0].children.clone() else {
            return Vec::new();
        };
        let mut items: Vec<(String, u32, f32, f32)> = range
            .map(|c| {
                let ch = &self.tree.nodes[c];
                let q = if ch.visits > 0 {
                    (-ch.value_sum / ch.visits as f64) as f32
                } else {
                    0.0
                };
                (
                    ch.action.map(|m| m.to_string()).unwrap_or_default(),
                    ch.visits,
                    q,
                    ch.prior,
                )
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
            let mut cur_state = self.tree.nodes[0].state.unwrap();
            let mut added_hashes = Vec::with_capacity(delta.len());
            let mut matched_all = true;

            for uci in delta {
                let Some(mv) = find_legal_uci_move(&cur_state.board, uci) else {
                    return Err(format!("Illegal move '{}' in position move list", uci));
                };
                let next_state = cur_state.make_child(mv);
                added_hashes.push(next_state.hash);

                let found = self.tree.nodes[cur_idx]
                    .children
                    .clone()
                    .and_then(|range| range.into_iter().find(|&c| self.tree.nodes[c].action == Some(mv)));

                if let Some(child_idx) = found {
                    cur_idx = child_idx;
                    cur_state = next_state;
                } else {
                    matched_all = false;
                    break;
                }
            }

            if matched_all && self.tree.nodes[cur_idx].visits > 0 {
                let compacted = compact_subtree(&self.tree.nodes, cur_idx, cur_state);
                self.tree.nodes = compacted;
                self.tree.root_history.extend(added_hashes);
                self.tree.root_moves = move_list;
                self.max_depth_seen = 0;
                self.depth_sum = 0;
                self.depth_samples = 0;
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
            nodes: vec![UciNode::new_root(st, player)],
            root_history: history,
            start_fen: norm_fen,
            root_moves: move_list,
        };
        self.max_depth_seen = 0;
        self.depth_sum = 0;
        self.depth_samples = 0;
        Ok((false, 0))
    }

    #[inline]
    fn select_best_child_gumbel(&self, parent_idx: usize) -> usize {
        let parent = &self.tree.nodes[parent_idx];
        let range = parent.children.clone().unwrap();
        let len = range.len();

        let mut sum_visits = 0u32;
        let mut max_visits = 0u32;
        let mut sum_prior = 0.0f32;
        let mut weighted_q = 0.0f32;
        for c in range.clone() {
            let ch = &self.tree.nodes[c];
            let n_eff = ch.visits + ch.in_flight;
            if n_eff > 0 {
                let q = ((-ch.value_sum as f32) - self.virtual_loss * (ch.in_flight as f32))
                    / (n_eff as f32);
                sum_visits += n_eff;
                max_visits = max_visits.max(n_eff);
                let p = ch.prior.max(MIN_PRIOR);
                sum_prior += p;
                weighted_q += p * q;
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
        for (i, c) in range.clone().enumerate() {
            let ch = &self.tree.nodes[c];
            let n_eff = ch.visits + ch.in_flight;
            let q = if n_eff > 0 {
                ((-ch.value_sum as f32) - self.virtual_loss * (ch.in_flight as f32))
                    / (n_eff as f32)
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
        for (i, c) in range.clone().enumerate() {
            let sigma_q = scale * (q_vals[i] - min_q) / range_q;
            improved[i] = self.tree.nodes[c].log_prior + sigma_q;
        }
        softmax_in_place(&mut improved[..len]);

        let denom = 1.0 + sum_visits as f32;
        let mut best_c = range.start;
        let mut best_score = f32::NEG_INFINITY;
        for (i, c) in range.enumerate() {
            let ch = &self.tree.nodes[c];
            let n_eff = (ch.visits + ch.in_flight) as f32;
            let mut score = improved[i] - n_eff / denom;
            // Avoid guaranteed virtual-loss collisions on an unexpanded leaf already queued for GPU eval.
            if ch.in_flight > 0 && ch.children.is_none() && ch.terminal_kind == TERM_UNKNOWN {
                score -= 2.0;
            }
            if score > best_score {
                best_score = score;
                best_c = c;
            }
        }
        best_c
    }

    #[inline]
    fn select_best_child(&self, parent_idx: usize) -> usize {
        if self.use_gumbel {
            return self.select_best_child_gumbel(parent_idx);
        }
        let parent = &self.tree.nodes[parent_idx];
        let range = parent.children.clone().unwrap();
        let parent_n = parent.visits + parent.in_flight;
        let parent_q = if parent.visits > 0 {
            (parent.value_sum / parent.visits as f64) as f32
        } else {
            parent.raw_value
        };

        let mut visited_policy = 0.0f32;
        for c in range.clone() {
            let ch = &self.tree.nodes[c];
            if ch.visits + ch.in_flight > 0 {
                visited_policy += ch.prior;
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

        let mut best_c = range.start;
        let mut best_score = f32::NEG_INFINITY;
        for c in range {
            let ch = &self.tree.nodes[c];
            let n_eff = ch.visits + ch.in_flight;
            let q = if n_eff > 0 {
                ((-ch.value_sum as f32) - self.virtual_loss * (ch.in_flight as f32))
                    / (n_eff as f32)
            } else {
                fpu
            };
            let u = c_puct_eff * ch.prior * parent_sqrt / ((n_eff + 1) as f32);
            let score = q + u;
            if score > best_score {
                best_score = score;
                best_c = c;
            }
        }
        best_c
    }

    fn select_leaf_with_vl(&mut self) -> (usize, usize) {
        let mut curr = 0usize;
        let mut depth = 0usize;
        loop {
            let has_children = matches!(&self.tree.nodes[curr].children, Some(r) if !r.is_empty());
            if !has_children {
                break;
            }
            let next = self.select_best_child(curr);
            if self.tree.nodes[next].state.is_none() {
                let mv = self.tree.nodes[next].action.unwrap();
                let pst = self.tree.nodes[curr].state.unwrap();
                self.tree.nodes[next].state = Some(pst.make_child(mv));
            }
            curr = next;
            depth += 1;
        }
        add_virtual_loss(&mut self.tree.nodes, curr);
        (curr, depth)
    }

    fn expand_node(&mut self, leaf_idx: usize, legal_moves: Vec<ChessMove>, priors: &[f32]) {
        if self.tree.nodes[leaf_idx].children.is_some() {
            return;
        }
        if self.tree.nodes.len() >= self.max_nodes {
            return;
        }
        let first_child = self.tree.nodes.len();
        let child_player = self.tree.nodes[leaf_idx].player.opponent();
        self.tree.nodes.reserve(legal_moves.len());
        for (j, mv) in legal_moves.into_iter().enumerate() {
            self.tree
                .nodes
                .push(UciNode::new_child(child_player, priors[j], mv, leaf_idx));
        }
        self.tree.nodes[leaf_idx].children = Some(first_child..self.tree.nodes.len());
    }

    /// Evaluate a leaf's terminal status; returns `Some(value)` if terminal, or `None` with legal moves.
    fn classify_leaf(&mut self, leaf_idx: usize, depth: usize) -> Result<f32, Vec<ChessMove>> {
        match self.tree.nodes[leaf_idx].terminal_kind {
            TERM_DRAW => return Ok(0.0),
            TERM_CHECKMATE => return Ok(mate_value_at_depth(depth)),
            _ => {}
        }
        let st = self.tree.nodes[leaf_idx].state.unwrap();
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
    ) -> CollectedBatch {
        let mut pending: Vec<(usize, Vec<ChessMove>, usize)> = Vec::with_capacity(batch_size);
        let mut unique_misses: Vec<(usize, EvalKey, u64, usize)> = Vec::with_capacity(batch_size);
        let mut dedup_map: DedupMap = DedupMap::with_capacity_and_hasher(batch_size, Default::default());
        let mut collisions: Vec<usize> = Vec::new();

        let target_batch = if self.tree.nodes[0].visits == 0 && self.tree.nodes[0].children.is_none() {
            1
        } else {
            batch_size
        };
        let max_collisions = target_batch.max(8);
        let max_immediate = target_batch * 2;
        let mut sims_immediate = 0u64;
        let mut cache_hits = 0u64;

        while unique_misses.len() < target_batch {
            let (leaf_idx, depth) = self.select_leaf_with_vl();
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

            let st = self.tree.nodes[leaf_idx].state.unwrap();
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
                        self.expand_node(leaf_idx, legal, &probs[..n_legal]);
                        self.tree.nodes[leaf_idx].raw_value = cached_val;
                        backpropagate(&mut self.tree.nodes, leaf_idx, cached_val);
                        sims_immediate += 1;
                        if sims_immediate >= max_immediate as u64 {
                            break;
                        }
                        continue;
                    }
                }
            }

            // GPU miss (deduplicate transpositions inside the mini-batch)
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
            self.expand_node(leaf_idx, legal, priors);
            self.tree.nodes[leaf_idx].raw_value = val;
            backpropagate(&mut self.tree.nodes, leaf_idx, val);
            sims_done += 1;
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
            let st = self.tree.nodes[leaf_idx].state.unwrap();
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
        if self.tree.nodes[0].visits == 0 && self.tree.nodes[0].children.is_none() {
            let sync_proto = EvaluatorProtocol::from_evaluator(py, nn_evaluator)?;
            let (s, e, h) = self.step_one_batch(py, 1, nn_evaluator, &sync_proto)?;
            total_sims += s;
            total_evals += e;
            total_hits += h;
            remaining -= 1;
            if remaining == 0 {
                return Ok((total_sims, total_evals, total_hits, self.tree.nodes[0].visits));
            }
        }

        let mut in_flight: Option<(usize, CollectedBatch)> = None;
        let mut next_slot = 0usize;

        for _ in 0..remaining {
            // Collect next batch while previous GPU slot (if any) is running asynchronously!
            let cur = {
                let other_pending = in_flight.as_ref().map(|(_, b)| b.pending.as_slice());
                self.collect_batch(batch_size, other_pending)
            };

            if cur.unique_misses.is_empty() {
                self.revert_batch_vl(&cur);
                total_sims += cur.sims_immediate;
                total_hits += cur.cache_hits;

                // Drain any in-flight GPU slot so tree gets fresh children before next iteration.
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
                } else if cur.sims_immediate == 0 {
                    break;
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
        let batch = self.collect_batch(batch_size, None);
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
                    let st = self.tree.nodes[leaf_idx].state.unwrap();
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
                    let st = self.tree.nodes[leaf_idx].state.unwrap();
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
        let target = if eng.tree.nodes[0].visits == 0 && eng.tree.nodes[0].children.is_none() {
            1
        } else {
            batch_size
        };
        let mut sims = 0u64;

        while pending.len() < target {
            let (leaf_idx, depth) = eng.select_leaf_with_vl();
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
                .children
                .clone()
                .unwrap()
                .filter(|&c| eng.tree.nodes[c].visits > 0)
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
        assert_eq!(eng.tree.nodes[0].parent, None);
        assert_eq!(eng.tree.root_history.len(), 2);

        // Verify all parent pointers and contiguous child ranges are valid after compaction
        for (idx, node) in eng.tree.nodes.iter().enumerate() {
            assert_eq!(node.in_flight, 0);
            if let Some(r) = node.children.clone() {
                for c in r {
                    assert!(c < eng.tree.nodes.len());
                    assert_eq!(eng.tree.nodes[c].parent, Some(idx));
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
}
