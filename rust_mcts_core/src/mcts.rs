use crate::chess_board::{
    BITBOARD_WORDS, BOARD_SIZE, MAX_MOVES, NUM_INPUT_PLANES, Player, PyChessBoard,
    is_insufficient_material_simple, to_bitboards_from_parts, to_feature_planes_f16_from_parts,
};
use crate::move_encoding::{POLICY_SIZE, move_to_index};
use chess::{Board, ChessMove, MoveGen, Piece};
use numpy::{PyReadonlyArrayDyn, PyReadwriteArrayDyn, ToPyArray};
use pyo3::prelude::*;
use pyo3::types::{PyList, PyTuple};
use rand::thread_rng;
use rand_distr::{Dirichlet, Distribution, Gumbel};
use rayon::prelude::*;
use std::collections::HashMap;
use std::hash::{BuildHasherDefault, Hasher};
use std::ops::Range;
use std::sync::Mutex;

// Floor applied to priors before taking logs (f16 policies can underflow to 0).
const MIN_PRIOR: f32 = 1e-8;
// Most legal moves in any chess position is 218.
pub const MAX_LEGAL_MOVES: usize = 256;

#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) struct EvalKey {
    pub(crate) board: Board,
    pub(crate) move_count: u16,
    pub(crate) halfmove_clock: u16,
}

#[inline]
pub(crate) fn eval_key_hash(st: &NodeState) -> u64 {
    let mut h = st.hash ^ ((st.move_count as u64) << 16) ^ ((st.halfmove_clock as u64) << 32);
    h ^= h >> 30;
    h = h.wrapping_mul(0xbf58476d1ce4e5b9);
    h ^= h >> 27;
    h = h.wrapping_mul(0x94d049bb133111eb);
    h ^ (h >> 31)
}

/// Fast pre-hashed key wrapper for per-batch deduplication without SipHash overhead.
#[derive(Clone, Copy, Eq)]
pub(crate) struct PreHashedKey {
    pub(crate) hash: u64,
    pub(crate) key: EvalKey,
}

impl PartialEq for PreHashedKey {
    #[inline]
    fn eq(&self, other: &Self) -> bool {
        self.hash == other.hash && self.key == other.key
    }
}

impl std::hash::Hash for PreHashedKey {
    #[inline]
    fn hash<H: Hasher>(&self, state: &mut H) {
        state.write_u64(self.hash);
    }
}

#[derive(Default)]
pub(crate) struct IdentityHasher(u64);

impl Hasher for IdentityHasher {
    #[inline]
    fn finish(&self) -> u64 {
        self.0
    }
    #[inline]
    fn write(&mut self, _bytes: &[u8]) {}
    #[inline]
    fn write_u64(&mut self, i: u64) {
        self.0 = i;
    }
}

pub(crate) type DedupMap = HashMap<PreHashedKey, usize, BuildHasherDefault<IdentityHasher>>;

pub(crate) struct EvalCacheSlot {
    pub(crate) generation: u32,
    pub(crate) hash: u64,
    pub(crate) key: EvalKey,
    pub(crate) value: f32,
    pub(crate) priors: Vec<f32>,
}

/// 2-way set-associative neural network evaluation cache keyed by exact (Board, move_count,
/// halfmove_clock). Supports O(1) generation-tag invalidation when model weights refit,
/// and reuses slot Vec<f32> buffers to avoid allocations after warmup.
pub(crate) struct EvalCache {
    pub(crate) enabled: bool,
    set_mask: usize,
    pub(crate) entries: Vec<EvalCacheSlot>,
    victim: Vec<u8>,
    generation: u32,
    model_version: i32,
    pub(crate) hits: u64,
    pub(crate) dedup_hits: u64,
    pub(crate) nn_evals: u64,
    pub(crate) clears: u64,
}

impl EvalCache {
    pub(crate) fn new(size: usize) -> Self {
        if size == 0 {
            return Self {
                enabled: false,
                set_mask: 0,
                entries: Vec::new(),
                victim: Vec::new(),
                generation: 1,
                model_version: i32::MIN,
                hits: 0,
                dedup_hits: 0,
                nn_evals: 0,
                clears: 0,
            };
        }
        let num_sets = (size / 2).max(1).next_power_of_two();
        let total_slots = num_sets * 2;
        let default_key = EvalKey {
            board: Board::default(),
            move_count: 0,
            halfmove_clock: 0,
        };
        let mut entries = Vec::with_capacity(total_slots);
        for _ in 0..total_slots {
            entries.push(EvalCacheSlot {
                generation: 0,
                hash: 0,
                key: default_key,
                value: 0.0,
                priors: Vec::new(),
            });
        }
        Self {
            enabled: true,
            set_mask: num_sets - 1,
            entries,
            victim: vec![0u8; num_sets],
            generation: 1,
            model_version: i32::MIN,
            hits: 0,
            dedup_hits: 0,
            nn_evals: 0,
            clears: 0,
        }
    }

    #[inline]
    pub(crate) fn clear(&mut self) {
        if !self.enabled {
            return;
        }
        self.clears += 1;
        self.generation = self.generation.wrapping_add(1);
        if self.generation == 0 {
            for slot in &mut self.entries {
                slot.generation = 0;
            }
            self.generation = 1;
        }
    }

    #[inline]
    fn sync_version(&mut self, version: i32) {
        if !self.enabled {
            return;
        }
        if self.model_version == i32::MIN {
            self.model_version = version;
        } else if self.model_version != version {
            self.model_version = version;
            self.clear();
        }
    }

    #[inline]
    pub(crate) fn lookup(&self, hash: u64, key: &EvalKey) -> Option<usize> {
        if !self.enabled {
            return None;
        }
        let base = ((hash as usize) & self.set_mask) << 1;
        let g = self.generation;
        let s0 = &self.entries[base];
        if s0.generation == g && s0.hash == hash && s0.key == *key {
            return Some(base);
        }
        let s1 = &self.entries[base + 1];
        if s1.generation == g && s1.hash == hash && s1.key == *key {
            return Some(base + 1);
        }
        None
    }

    #[inline]
    pub(crate) fn insert(&mut self, hash: u64, key: EvalKey, value: f32, priors: &[f32]) {
        if !self.enabled {
            return;
        }
        let set_idx = (hash as usize) & self.set_mask;
        let base = set_idx << 1;
        let g = self.generation;
        let target = if self.entries[base].generation == g
            && self.entries[base].hash == hash
            && self.entries[base].key == key
        {
            base
        } else if self.entries[base + 1].generation == g
            && self.entries[base + 1].hash == hash
            && self.entries[base + 1].key == key
        {
            base + 1
        } else if self.entries[base].generation != g {
            base
        } else if self.entries[base + 1].generation != g {
            base + 1
        } else {
            let way = (self.victim[set_idx] & 1) as usize;
            self.victim[set_idx] ^= 1;
            base + way
        };
        let slot = &mut self.entries[target];
        slot.generation = g;
        slot.hash = hash;
        slot.key = key;
        slot.value = value;
        slot.priors.clear();
        slot.priors.extend_from_slice(priors);
    }
}

#[derive(Clone, Copy)]
pub(crate) struct NodeState {
    pub(crate) board: Board,
    pub(crate) hash: u64,
    pub(crate) move_count: u16,
    pub(crate) halfmove_clock: u16,
}

impl NodeState {
    #[inline]
    pub(crate) fn from_py_board(b: &PyChessBoard) -> Self {
        Self {
            hash: b.board.get_hash(),
            board: b.board,
            move_count: b.move_count,
            halfmove_clock: b.halfmove_clock,
        }
    }

    #[inline]
    pub(crate) fn make_child(&self, mv: ChessMove) -> Self {
        let is_pawn_move = self.board.piece_on(mv.get_source()) == Some(Piece::Pawn);
        let is_capture = self.board.color_on(mv.get_dest()).is_some();
        let new_board = self.board.make_move_new(mv);
        let new_halfmove_clock = if is_pawn_move || is_capture {
            0
        } else {
            self.halfmove_clock + 1
        };
        Self {
            hash: new_board.get_hash(),
            board: new_board,
            move_count: self.move_count + 1,
            halfmove_clock: new_halfmove_clock,
        }
    }
}

pub struct Node {
    // Board state is lazily initialised: None for all nodes except the root
    // until they are first visited by selection. Copy-only (no Vec<u64> clone per node).
    state: Option<NodeState>,
    player: Player,
    prior: f32,
    log_prior: f32,
    gumbel_noise: f32,
    // NN (or terminal) value of this node, from the perspective of the player to move here.
    raw_value: f32,
    // Sum of backed-up values, from the perspective of the player to move here.
    value: f32,
    visits: u32,
    action: Option<ChessMove>,
    // Children are pushed contiguously on expansion, so a range of tree indices.
    children: Option<Range<usize>>,
    parent: Option<usize>,
    // Cached terminal reward so revisited terminal leaves skip move generation & status checks.
    terminal_value: Option<f32>,
}

struct SearchTree {
    nodes: Vec<Node>,
    root_history: Vec<u64>,
    sim_budget: u32,
    gumbel_scale: f32,
    max_considered: usize,
    table_idx: usize,
}

pub(crate) struct EvaluatorProtocol {
    pub(crate) bitboard_view: Option<PyObject>,
    pub(crate) features_view: Option<PyObject>,
    pub(crate) legal_index_view: Option<PyObject>,
    pub(crate) max_legal_view: Option<PyObject>,
    pub(crate) model_version_view: Option<PyObject>,
    pub(crate) returns_logits: bool,
}

impl EvaluatorProtocol {
    pub(crate) fn from_evaluator(py: Python, nn_evaluator: &PyObject) -> PyResult<Self> {
        let bitboard_view = nn_evaluator.getattr(py, "bitboard_view").ok();
        let features_view = if bitboard_view.is_none() {
            Some(nn_evaluator.getattr(py, "features_view")?)
        } else {
            None
        };
        let legal_index_view = nn_evaluator.getattr(py, "legal_index_view").ok();
        let max_legal_view = nn_evaluator.getattr(py, "max_legal_view").ok();
        let model_version_view = nn_evaluator.getattr(py, "model_version_view").ok();
        let returns_logits = nn_evaluator
            .getattr(py, "returns_logits")
            .and_then(|v| v.extract::<bool>(py))
            .unwrap_or(false);
        Ok(Self {
            bitboard_view,
            features_view,
            legal_index_view,
            max_legal_view,
            model_version_view,
            returns_logits,
        })
    }

    fn read_model_version(&self, py: Python) -> PyResult<Option<i32>> {
        if let Some(view) = &self.model_version_view {
            let arr: PyReadonlyArrayDyn<i32> = view.extract(py)?;
            let slice = arr.as_slice()?;
            if !slice.is_empty() {
                return Ok(Some(slice[0]));
            }
        }
        Ok(None)
    }
}

#[pyclass(name = "MCTS")]
pub struct MCTS {
    c_puct: f32,
    dirichlet_epsilon: f32,
    dirichlet_alpha: f32,
    // Gumbel MCTS params (Danihelka et al. 2022; defaults match mctx)
    pub use_gumbel: bool,
    pub c_visit: f32,
    pub c_scale: f32,
    pub max_num_considered_actions: usize,
    // Multiplier on the root Gumbel noise; 0.0 gives deterministic play.
    pub gumbel_scale: f32,
    pub dedup_batch: bool,
    // Node arenas reused across searches (one per board) to avoid reallocating them.
    tree_pool: Mutex<Vec<SearchTree>>,
    // Optional per-actor NN evaluation cache (auto-invalidated on model_version increment).
    eval_cache: Mutex<EvalCache>,
}

#[pymethods]
impl MCTS {
    #[new]
    #[pyo3(signature = (
        c_puct = 1.41,
        dirichlet_epsilon = 0.3,
        dirichlet_alpha = 0.25,
        use_gumbel = false,
        c_visit = 50.0,
        c_scale = 0.1,
        max_num_considered_actions = 16,
        gumbel_scale = 1.0,
        eval_cache_size = 0,
        dedup_batch = false,
    ))]
    pub fn new(
        c_puct: f32,
        dirichlet_epsilon: f32,
        dirichlet_alpha: f32,
        use_gumbel: bool,
        c_visit: f32,
        c_scale: f32,
        max_num_considered_actions: usize,
        gumbel_scale: f32,
        eval_cache_size: usize,
        dedup_batch: bool,
    ) -> Self {
        Self {
            c_puct,
            dirichlet_epsilon,
            dirichlet_alpha,
            use_gumbel,
            c_visit,
            c_scale,
            max_num_considered_actions: max_num_considered_actions.max(1),
            gumbel_scale,
            dedup_batch,
            tree_pool: Mutex::new(Vec::new()),
            eval_cache: Mutex::new(EvalCache::new(eval_cache_size)),
        }
    }

    /// Returns (cache_hits, dedup_hits, nn_evals, cache_clears).
    pub fn cache_stats(&self) -> (u64, u64, u64, u64) {
        let c = self.eval_cache.lock().unwrap();
        (c.hits, c.dedup_hits, c.nn_evals, c.clears)
    }

    pub fn reset_cache_stats(&self) {
        let mut c = self.eval_cache.lock().unwrap();
        c.hits = 0;
        c.dedup_hits = 0;
        c.nn_evals = 0;
        c.clears = 0;
    }

    pub fn clear_cache(&self) {
        self.eval_cache.lock().unwrap().clear();
    }

    /// Returns the improved policy targets, shape (batch, POLICY_SIZE).
    pub fn search(
        &self,
        py: Python,
        boards: &PyList,
        num_sims: u32,
        nn_evaluator: PyObject,
    ) -> PyResult<PyObject> {
        let trees = self.run(py, boards, num_sims, &nn_evaluator, None, None, None)?;
        let policies = self.policies_to_numpy(py, &trees);
        self.release_trees(trees);
        policies
    }

    /// Like `search_with_actions`, but returns the targets sparsely as flat arrays:
    /// (indices int16, probabilities f32, offsets int64 of length batch+1, actions).
    /// Board i's nonzero entries are indices[offsets[i]:offsets[i+1]].
    /// Optional per-board `sim_budgets`, `gumbel_scales`, and `max_considered_per_board`
    /// enable KataGo-style playout cap randomization in a single batched search.
    #[pyo3(signature = (boards, num_sims, nn_evaluator, sim_budgets = None, gumbel_scales = None, max_considered_per_board = None))]
    pub fn search_sparse(
        &self,
        py: Python,
        boards: &PyList,
        num_sims: u32,
        nn_evaluator: PyObject,
        sim_budgets: Option<Vec<u32>>,
        gumbel_scales: Option<Vec<f32>>,
        max_considered_per_board: Option<Vec<usize>>,
    ) -> PyResult<(PyObject, PyObject, PyObject, Vec<usize>)> {
        let trees = self.run(
            py,
            boards,
            num_sims,
            &nn_evaluator,
            sim_budgets.as_deref(),
            gumbel_scales.as_deref(),
            max_considered_per_board.as_deref(),
        )?;
        let per_tree: Vec<(Vec<(usize, f32)>, usize)> = trees
            .par_iter()
            .map(|tree| (self.root_policy(&tree.nodes), self.select_action(&tree.nodes)))
            .collect();
        self.release_trees(trees);

        let total_entries: usize = per_tree.iter().map(|(e, _)| e.len()).sum();
        let mut indices: Vec<i16> = Vec::with_capacity(total_entries);
        let mut probs: Vec<f32> = Vec::with_capacity(total_entries);
        let mut offsets: Vec<i64> = Vec::with_capacity(per_tree.len() + 1);
        let mut actions = Vec::with_capacity(per_tree.len());
        offsets.push(0);
        for (entries, action) in per_tree {
            for (idx, p) in entries {
                if p != 0.0 {
                    indices.push(idx as i16);
                    probs.push(p);
                }
            }
            offsets.push(indices.len() as i64);
            actions.push(action);
        }
        Ok((
            indices.to_pyarray(py).to_object(py),
            probs.to_pyarray(py).to_object(py),
            offsets.to_pyarray(py).to_object(py),
            actions,
        ))
    }

    /// Returns (policy targets, chosen policy indices). With Gumbel this is the
    /// sequential-halving winner; with PUCT it is the most visited root child.
    #[pyo3(signature = (boards, num_sims, nn_evaluator, sim_budgets = None, gumbel_scales = None, max_considered_per_board = None))]
    pub fn search_with_actions(
        &self,
        py: Python,
        boards: &PyList,
        num_sims: u32,
        nn_evaluator: PyObject,
        sim_budgets: Option<Vec<u32>>,
        gumbel_scales: Option<Vec<f32>>,
        max_considered_per_board: Option<Vec<usize>>,
    ) -> PyResult<(PyObject, Vec<usize>)> {
        let trees = self.run(
            py,
            boards,
            num_sims,
            &nn_evaluator,
            sim_budgets.as_deref(),
            gumbel_scales.as_deref(),
            max_considered_per_board.as_deref(),
        )?;
        let actions: Vec<usize> = trees
            .par_iter()
            .map(|tree| self.select_action(&tree.nodes))
            .collect();
        let policies = self.policies_to_numpy(py, &trees);
        self.release_trees(trees);
        Ok((policies?, actions))
    }
}

enum LeafOutcome {
    Skipped,
    Ongoing(usize, usize, Vec<ChessMove>),
    Terminal(usize, usize, f32, bool), // (tree_idx, leaf_idx, reward, newly_discovered)
}

impl MCTS {
    fn run(
        &self,
        py: Python,
        boards: &PyList,
        num_sims: u32,
        nn_evaluator: &PyObject,
        sim_budgets: Option<&[u32]>,
        gumbel_scales: Option<&[f32]>,
        max_considered_per_board: Option<&[usize]>,
    ) -> PyResult<Vec<SearchTree>> {
        let batch_size = boards.len();
        if let Some(b) = sim_budgets {
            if b.len() != batch_size {
                return Err(PyErr::new::<pyo3::exceptions::PyValueError, _>(format!(
                    "sim_budgets length {} != boards length {}",
                    b.len(),
                    batch_size
                )));
            }
        }
        if let Some(g) = gumbel_scales {
            if g.len() != batch_size {
                return Err(PyErr::new::<pyo3::exceptions::PyValueError, _>(format!(
                    "gumbel_scales length {} != boards length {}",
                    g.len(),
                    batch_size
                )));
            }
        }
        if let Some(m) = max_considered_per_board {
            if m.len() != batch_size {
                return Err(PyErr::new::<pyo3::exceptions::PyValueError, _>(format!(
                    "max_considered_per_board length {} != boards length {}",
                    m.len(),
                    batch_size
                )));
            }
        }

        let proto = EvaluatorProtocol::from_evaluator(py, nn_evaluator)?;
        let mut pool = std::mem::take(&mut *self.tree_pool.lock().unwrap());
        let mut table_keys: Vec<(usize, u32)> = Vec::new();
        let mut tables: Vec<Vec<Vec<u32>>> = Vec::new();
        let mut max_sims: u32 = 0;

        let mut trees: Vec<SearchTree> = (0..batch_size)
            .map(|i| {
                let board: PyRef<PyChessBoard> = boards.get_item(i)?.extract()?;
                let budget = sim_budgets.map_or(num_sims, |b| b[i]);
                let g_scale = gumbel_scales.map_or(self.gumbel_scale, |g| g[i]);
                let max_c = max_considered_per_board
                    .map_or(self.max_num_considered_actions, |m| m[i].max(1));
                max_sims = max_sims.max(budget);

                let key = (max_c, budget);
                let table_idx = if let Some(pos) = table_keys.iter().position(|&k| k == key) {
                    pos
                } else {
                    table_keys.push(key);
                    tables.push(considered_visits_table(max_c, budget as usize));
                    tables.len() - 1
                };

                let root = Node {
                    state: Some(NodeState::from_py_board(&board)),
                    player: board.turn(),
                    prior: 0.0,
                    log_prior: MIN_PRIOR.ln(),
                    gumbel_noise: 0.0,
                    raw_value: 0.0,
                    value: 0.0,
                    visits: 0,
                    action: None,
                    children: None,
                    parent: None,
                    terminal_value: None,
                };
                let mut st = pool.pop().unwrap_or_else(|| SearchTree {
                    nodes: Vec::with_capacity(budget as usize * 50 + 1),
                    root_history: Vec::with_capacity(16),
                    sim_budget: budget,
                    gumbel_scale: g_scale,
                    max_considered: max_c,
                    table_idx,
                });
                st.nodes.clear();
                st.nodes.push(root);
                st.root_history.clear();
                st.root_history.extend_from_slice(&board.position_history);
                st.sim_budget = budget;
                st.gumbel_scale = g_scale;
                st.max_considered = max_c;
                st.table_idx = table_idx;
                Ok(st)
            })
            .collect::<PyResult<Vec<_>>>()?;

        // Root evaluation + expansion, then up to max_sims simulations.
        self.batch_process(py, &mut trees, nn_evaluator, &proto, None, &tables)?;
        for sim in 0..max_sims as usize {
            self.batch_process(py, &mut trees, nn_evaluator, &proto, Some(sim), &tables)?;
        }
        Ok(trees)
    }

    fn release_trees(&self, trees: Vec<SearchTree>) {
        self.tree_pool.lock().unwrap().extend(trees);
    }

    /// (policy index, probability) of each root move in the training target.
    fn root_policy(&self, tree: &[Node]) -> Vec<(usize, f32)> {
        let root_node = &tree[0];
        let children = match &root_node.children {
            Some(c) if !c.is_empty() => c.clone(),
            _ => return Vec::new(),
        };
        let index_of = |c: usize| move_to_index(&tree[c].action.unwrap(), root_node.player);
        if self.use_gumbel {
            // Improved policy target: softmax(logits + sigma(completed_q)). No Gumbel noise.
            let mut completed_q = [0.0f32; MAX_LEGAL_MOVES];
            let len = self.completed_qvalues(tree, 0, &mut completed_q);
            let mut scores = [0.0f32; MAX_LEGAL_MOVES];
            for (i, c) in children.clone().enumerate() {
                scores[i] = tree[c].log_prior + completed_q[i];
            }
            softmax_in_place(&mut scores[..len]);
            children
                .enumerate()
                .map(|(i, c)| (index_of(c), scores[i]))
                .collect()
        } else {
            let total_visits: u32 = children.clone().map(|c| tree[c].visits).sum();
            if total_visits == 0 {
                return Vec::new();
            }
            let inv = 1.0 / total_visits as f32;
            children
                .map(|c| (index_of(c), tree[c].visits as f32 * inv))
                .collect()
        }
    }

    fn policies_to_numpy(&self, py: Python, trees: &[SearchTree]) -> PyResult<PyObject> {
        let final_policies: Vec<Vec<f32>> = trees
            .par_iter()
            .map(|tree| {
                let mut policy = vec![0.0f32; POLICY_SIZE];
                for (move_idx, p) in self.root_policy(&tree.nodes) {
                    policy[move_idx] = p;
                }
                policy
            })
            .collect();

        let batch_size = trees.len();
        let final_policies_flat: Vec<f32> = final_policies.into_iter().flatten().collect();
        let py_array = final_policies_flat
            .to_pyarray(py)
            .reshape([batch_size, POLICY_SIZE])?;
        Ok(py_array.to_object(py))
    }

    /// Policy index of the move to play from the root.
    fn select_action(&self, tree: &[Node]) -> usize {
        let root = &tree[0];
        let children = match &root.children {
            Some(c) if !c.is_empty() => c.clone(),
            _ => return 0,
        };
        let best = if self.use_gumbel {
            // Same score as root selection, restricted to the most visited actions
            // (the survivors of sequential halving).
            let max_visits = children.clone().map(|c| tree[c].visits).max().unwrap();
            let mut completed_q = [0.0f32; MAX_LEGAL_MOVES];
            self.completed_qvalues(tree, 0, &mut completed_q);
            argmax_by(children, |i, c| {
                if tree[c].visits == max_visits {
                    tree[c].gumbel_noise + tree[c].log_prior + completed_q[i]
                } else {
                    f32::NEG_INFINITY
                }
            })
        } else {
            argmax_by(children, |_, c| tree[c].visits as f32)
        };
        move_to_index(&tree[best].action.unwrap(), root.player)
    }

    fn batch_process(
        &self,
        py: Python,
        trees: &mut Vec<SearchTree>,
        nn_evaluator: &PyObject,
        proto: &EvaluatorProtocol,
        sim: Option<usize>,
        considered_tables: &[Vec<Vec<u32>>],
    ) -> PyResult<()> {
        let is_root_expansion = sim.is_none();
        let sim_idx = sim.unwrap_or(0);

        // Fuse selection + leaf status/movegen in a single parallel pass over active trees.
        let leaves: Vec<LeafOutcome> = trees
            .par_iter_mut()
            .enumerate()
            .map(|(tree_idx, tree)| {
                if let Some(s) = sim {
                    if s >= tree.sim_budget as usize {
                        return LeafOutcome::Skipped;
                    }
                }
                let table = &considered_tables[tree.table_idx];
                let max_c = tree.max_considered;
                let leaf_idx = self.selection(&mut tree.nodes, sim_idx, table, max_c);
                if let Some(reward) = tree.nodes[leaf_idx].terminal_value {
                    return LeafOutcome::Terminal(tree_idx, leaf_idx, reward, false);
                }
                let st = tree.nodes[leaf_idx].state.unwrap();
                // Check fast draw rules before generating legal moves.
                if st.move_count >= MAX_MOVES
                    || st.halfmove_clock >= 100
                    || is_threefold_in_tree(tree, leaf_idx)
                {
                    return LeafOutcome::Terminal(tree_idx, leaf_idx, 0.0, true);
                }
                let legal: Vec<ChessMove> = MoveGen::new_legal(&st.board).collect();
                if legal.is_empty() {
                    let reward = if st.board.checkers().popcnt() > 0 {
                        -1.0
                    } else {
                        0.0
                    };
                    return LeafOutcome::Terminal(tree_idx, leaf_idx, reward, true);
                }
                if is_insufficient_material_simple(&st.board) {
                    return LeafOutcome::Terminal(tree_idx, leaf_idx, 0.0, true);
                }
                LeafOutcome::Ongoing(tree_idx, leaf_idx, legal)
            })
            .collect();

        // Dispatch terminal leaves immediately, look up EvalCache hits, and deduplicate misses.
        let mut cache_guard = self.eval_cache.lock().unwrap();
        let cache_enabled = cache_guard.enabled;
        if cache_enabled {
            if let Some(ver) = proto.read_model_version(py)? {
                cache_guard.sync_version(ver);
            }
        }

        let mut cache_hit_data: Vec<Option<(usize, usize, Vec<ChessMove>)>> = if cache_enabled {
            (0..trees.len()).map(|_| None).collect()
        } else {
            Vec::new()
        };
        let mut any_cache_hit = false;

        // miss_leaves: (tree_idx, leaf_idx, legal, unique_idx)
        let mut miss_leaves: Vec<(usize, usize, Vec<ChessMove>, usize)> =
            Vec::with_capacity(trees.len());
        // unique_misses: (rep_tree_idx, rep_leaf_idx, key, hash, rep_miss_idx)
        let mut unique_misses: Vec<(usize, usize, EvalKey, u64, usize)> =
            Vec::with_capacity(trees.len());
        let mut dedup_map: DedupMap = if self.dedup_batch {
            HashMap::with_capacity_and_hasher(trees.len(), BuildHasherDefault::default())
        } else {
            HashMap::with_hasher(BuildHasherDefault::default())
        };

        for outcome in leaves {
            match outcome {
                LeafOutcome::Skipped => {}
                LeafOutcome::Terminal(tree_idx, leaf_idx, reward, newly_discovered) => {
                    let nodes = &mut trees[tree_idx].nodes;
                    if newly_discovered {
                        nodes[leaf_idx].terminal_value = Some(reward);
                        nodes[leaf_idx].raw_value = reward;
                    }
                    self.backpropagation(nodes, leaf_idx, reward);
                }
                LeafOutcome::Ongoing(tree_idx, leaf_idx, legal) => {
                    let st = trees[tree_idx].nodes[leaf_idx].state.unwrap();
                    let key = EvalKey {
                        board: st.board,
                        move_count: st.move_count,
                        halfmove_clock: st.halfmove_clock,
                    };
                    let hash = if cache_enabled || self.dedup_batch {
                        eval_key_hash(&st)
                    } else {
                        0
                    };

                    if cache_enabled {
                        if let Some(slot_idx) = cache_guard.lookup(hash, &key) {
                            if cache_guard.entries[slot_idx].priors.len() == legal.len() {
                                cache_guard.hits += 1;
                                cache_hit_data[tree_idx] = Some((leaf_idx, slot_idx, legal));
                                any_cache_hit = true;
                                continue;
                            }
                        }
                    }

                    if self.dedup_batch {
                        let pk = PreHashedKey { hash, key };
                        if let Some(&u) = dedup_map.get(&pk) {
                            miss_leaves.push((tree_idx, leaf_idx, legal, u));
                        } else {
                            let u = unique_misses.len();
                            let rep_miss_idx = miss_leaves.len();
                            dedup_map.insert(pk, u);
                            miss_leaves.push((tree_idx, leaf_idx, legal, u));
                            unique_misses.push((tree_idx, leaf_idx, key, hash, rep_miss_idx));
                        }
                    } else {
                        let u = unique_misses.len();
                        let rep_miss_idx = miss_leaves.len();
                        miss_leaves.push((tree_idx, leaf_idx, legal, u));
                        unique_misses.push((tree_idx, leaf_idx, key, hash, rep_miss_idx));
                    }
                }
            }
        }

        // Expand cache hits in parallel while borrowing cache.entries read-only (zero Vec clones).
        if any_cache_hit {
            let entries = &cache_guard.entries;
            trees.par_iter_mut().zip(cache_hit_data).try_for_each(
                |(tree, hit_opt)| -> PyResult<()> {
                    if let Some((leaf_idx, slot_idx, legal)) = hit_opt {
                        let slot = &entries[slot_idx];
                        let n_legal = legal.len();
                        let mut probs = [0.0f32; MAX_LEGAL_MOVES];
                        probs[..n_legal].copy_from_slice(&slot.priors[..n_legal]);
                        let g_scale = tree.gumbel_scale;
                        let nodes = &mut tree.nodes;
                        self.expansion(
                            nodes,
                            leaf_idx,
                            legal,
                            &mut probs[..n_legal],
                            is_root_expansion,
                            true,
                            g_scale,
                        )?;
                        nodes[leaf_idx].raw_value = slot.value;
                        self.backpropagation(nodes, leaf_idx, slot.value);
                    }
                    Ok(())
                },
            )?;
        }
        // Release cache lock before calling into Python nn_evaluator.
        drop(cache_guard);

        if !unique_misses.is_empty() {
            let max_n_legal = unique_misses
                .iter()
                .map(|u| miss_leaves[u.4].2.len())
                .max()
                .unwrap_or(1)
                .max(1);
            let batch_max_legal = if proto.max_legal_view.is_some() {
                max_n_legal
            } else {
                MAX_LEGAL_MOVES
            };

            // Fill the SHM buffers directly in parallel for unique misses only.
            {
                if let Some(view) = &proto.bitboard_view {
                    let mut bb_array: PyReadwriteArrayDyn<i64> = view.extract(py)?;
                    let bb_slice = bb_array.as_slice_mut()?;
                    bb_slice
                        .par_chunks_mut(BITBOARD_WORDS)
                        .zip(&unique_misses)
                        .for_each(|(target, (tree_idx, leaf_idx, _, _, _))| {
                            let st = trees[*tree_idx].nodes[*leaf_idx].state.unwrap();
                            target.copy_from_slice(&to_bitboards_from_parts(
                                &st.board,
                                st.move_count,
                                st.halfmove_clock,
                            ));
                        });
                } else if let Some(view) = &proto.features_view {
                    let mut shm_array: PyReadwriteArrayDyn<half::f16> = view.extract(py)?;
                    let shm_slice = shm_array.as_slice_mut()?;

                    shm_slice
                        .par_chunks_mut(NUM_INPUT_PLANES * BOARD_SIZE)
                        .zip(&unique_misses)
                        .for_each(|(target, (tree_idx, leaf_idx, _, _, _))| {
                            let st = trees[*tree_idx].nodes[*leaf_idx].state.unwrap();
                            let planes = to_feature_planes_f16_from_parts(
                                &st.board,
                                st.move_count,
                                st.halfmove_clock,
                            );
                            for p in 0..NUM_INPUT_PLANES {
                                for r in 0..8 {
                                    let r_offset = p * BOARD_SIZE + r * 8;
                                    target[r_offset..r_offset + 8].copy_from_slice(&planes[p][r]);
                                }
                            }
                        });
                }

                if let Some(view) = &proto.max_legal_view {
                    let mut ml_array: PyReadwriteArrayDyn<i32> = view.extract(py)?;
                    ml_array.as_slice_mut()?[0] = batch_max_legal as i32;
                }

                if let Some(view) = &proto.legal_index_view {
                    let mut idx_array: PyReadwriteArrayDyn<i16> = view.extract(py)?;
                    let idx_slice = idx_array.as_slice_mut()?;
                    idx_slice
                        .par_chunks_mut(MAX_LEGAL_MOVES)
                        .zip(&unique_misses)
                        .for_each(|(target, (tree_idx, leaf_idx, _, _, rep_miss_idx))| {
                            let player = trees[*tree_idx].nodes[*leaf_idx].player;
                            let legal = &miss_leaves[*rep_miss_idx].2;
                            for (j, mv) in legal.iter().enumerate() {
                                target[j] = move_to_index(mv, player) as i16;
                            }
                            if legal.len() < batch_max_legal {
                                target[legal.len()..batch_max_legal].fill(0);
                            }
                        });
                }
            }

            // Call the evaluator with only the unique miss count.
            let n_unique = unique_misses.len();
            let result_obj = nn_evaluator.call1(py, (n_unique,))?;

            let result_tuple: &PyTuple = result_obj.as_ref(py).downcast()?;
            let policies_array: PyReadonlyArrayDyn<half::f16> =
                result_tuple.get_item(0)?.extract()?;
            let values_array: PyReadonlyArrayDyn<f32> = result_tuple.get_item(1)?.extract()?;

            let policies_slice = policies_array.as_slice()?;
            let values_slice = values_array.as_slice()?;
            let compact = proto.legal_index_view.is_some();
            let returns_logits = proto.returns_logits && compact;
            let stride = if compact { MAX_LEGAL_MOVES } else { POLICY_SIZE };

            // Normalize unique policies once in parallel (exact f32 softmax/renormalization).
            let mut norm_probs = vec![0.0f32; n_unique * max_n_legal];
            let norm_vals: Vec<f32> = values_slice[..n_unique].to_vec();
            norm_probs
                .par_chunks_mut(max_n_legal)
                .enumerate()
                .for_each(|(u, dst)| {
                    let (tree_idx, leaf_idx, _, _, rep_miss_idx) = unique_misses[u];
                    let legal = &miss_leaves[rep_miss_idx].2;
                    let n_legal = legal.len();
                    let policy = &policies_slice[u * stride..(u + 1) * stride];
                    if compact {
                        for j in 0..n_legal {
                            dst[j] = policy[j].to_f32();
                        }
                        if returns_logits && n_legal > 0 {
                            softmax_in_place(&mut dst[..n_legal]);
                        }
                    } else {
                        let player = trees[tree_idx].nodes[leaf_idx].player;
                        for (j, mv) in legal.iter().enumerate() {
                            dst[j] = policy[move_to_index(mv, player)].to_f32();
                        }
                    }
                    if !returns_logits && n_legal > 0 {
                        let sum: f32 = dst[..n_legal].iter().sum();
                        if sum > 0.0 {
                            for p in &mut dst[..n_legal] {
                                *p /= sum;
                            }
                        } else {
                            let uniform = 1.0 / n_legal as f32;
                            dst[..n_legal].fill(uniform);
                        }
                    }
                });

            // Record stats and insert unique results into EvalCache (re-checking model_version).
            {
                let mut cache_guard = self.eval_cache.lock().unwrap();
                cache_guard.nn_evals += n_unique as u64;
                cache_guard.dedup_hits += (miss_leaves.len() - n_unique) as u64;
                if cache_guard.enabled {
                    if let Some(ver) = proto.read_model_version(py)? {
                        cache_guard.sync_version(ver);
                    }
                    for (u, &(_, _, key, hash, rep_miss_idx)) in unique_misses.iter().enumerate() {
                        let n_legal = miss_leaves[rep_miss_idx].2.len();
                        let priors = &norm_probs[u * max_n_legal..u * max_n_legal + n_legal];
                        cache_guard.insert(hash, key, norm_vals[u], priors);
                    }
                }
            }

            let mut expansion_data: Vec<Option<(usize, Vec<ChessMove>, usize)>> =
                (0..trees.len()).map(|_| None).collect();
            for (tree_idx, leaf_idx, legal, u) in miss_leaves {
                expansion_data[tree_idx] = Some((leaf_idx, legal, u));
            }

            trees.par_iter_mut().zip(expansion_data).try_for_each(
                |(tree, data_opt)| -> PyResult<()> {
                    if let Some((leaf_idx, legal, u)) = data_opt {
                        let n_legal = legal.len();
                        let mut probs = [0.0f32; MAX_LEGAL_MOVES];
                        probs[..n_legal]
                            .copy_from_slice(&norm_probs[u * max_n_legal..u * max_n_legal + n_legal]);
                        let value = norm_vals[u];
                        let g_scale = tree.gumbel_scale;
                        let nodes = &mut tree.nodes;
                        self.expansion(
                            nodes,
                            leaf_idx,
                            legal,
                            &mut probs[..n_legal],
                            is_root_expansion,
                            true,
                            g_scale,
                        )?;
                        nodes[leaf_idx].raw_value = value;
                        self.backpropagation(nodes, leaf_idx, value);
                    }
                    Ok(())
                },
            )?;
        }

        Ok(())
    }

    fn selection(
        &self,
        tree: &mut Vec<Node>,
        sim_idx: usize,
        considered_table: &[Vec<u32>],
        max_considered: usize,
    ) -> usize {
        let mut current_idx = 0;
        loop {
            {
                let node = &tree[current_idx];
                match &node.children {
                    None => break,
                    Some(c) if c.is_empty() => break,
                    Some(_) => {}
                }
            }

            current_idx = if self.use_gumbel && current_idx == 0 {
                self.gumbel_root_child(tree, sim_idx, considered_table, max_considered)
            } else {
                self.get_best_child(tree, current_idx)
            };

            if tree[current_idx].state.is_none() {
                let parent_idx = tree[current_idx].parent.unwrap();
                let mv = tree[current_idx].action.unwrap();
                let parent_state = tree[parent_idx].state.unwrap();
                tree[current_idx].state = Some(parent_state.make_child(mv));
            }
        }
        current_idx
    }

    fn expansion(
        &self,
        tree: &mut Vec<Node>,
        leaf_idx: usize,
        legal_moves: Vec<ChessMove>,
        legal_move_probs: &mut [f32],
        add_dirichlet_noise: bool,
        already_normalized: bool,
        tree_gumbel_scale: f32,
    ) -> PyResult<()> {
        if !already_normalized {
            let sum_legal_probs: f32 = legal_move_probs.iter().sum();
            if sum_legal_probs > 0.0 {
                for p in legal_move_probs.iter_mut() {
                    *p /= sum_legal_probs;
                }
            } else if !legal_moves.is_empty() {
                let uniform = 1.0 / legal_moves.len() as f32;
                legal_move_probs.iter_mut().for_each(|p| *p = uniform);
            }
        }

        if add_dirichlet_noise
            && !self.use_gumbel
            && self.dirichlet_epsilon > 0.0
            && tree_gumbel_scale > 0.0
            && legal_moves.len() > 1
        {
            let dirichlet =
                Dirichlet::new_with_size(self.dirichlet_alpha, legal_moves.len()).unwrap();
            let samples = dirichlet.sample(&mut thread_rng());
            for (j, p) in legal_move_probs.iter_mut().enumerate() {
                *p = (1.0 - self.dirichlet_epsilon) * (*p) + self.dirichlet_epsilon * samples[j];
            }
        }

        let first_child = tree.len();
        let parent_player = tree[leaf_idx].player;
        let child_player = parent_player.opponent();
        let sample_gumbel = self.use_gumbel && leaf_idx == 0 && tree_gumbel_scale > 0.0;
        let gumbel_dist = if sample_gumbel {
            Some(Gumbel::new(0.0, 1.0).unwrap())
        } else {
            None
        };
        let mut rng = if sample_gumbel {
            Some(thread_rng())
        } else {
            None
        };

        tree.reserve(legal_moves.len());
        for (j, mv) in legal_moves.into_iter().enumerate() {
            let prior = legal_move_probs[j];
            let gumbel_noise = if let (Some(g), Some(r)) = (gumbel_dist, rng.as_mut()) {
                tree_gumbel_scale * (g.sample(r) as f32).clamp(-20.0, 20.0)
            } else {
                0.0
            };
            tree.push(Node {
                state: None,
                player: child_player,
                prior,
                log_prior: prior.max(MIN_PRIOR).ln(),
                gumbel_noise,
                raw_value: 0.0,
                value: 0.0,
                visits: 0,
                action: Some(mv),
                children: None,
                parent: Some(leaf_idx),
                terminal_value: None,
            });
        }
        tree[leaf_idx].children = Some(first_child..tree.len());

        Ok(())
    }

    fn backpropagation(&self, tree: &mut Vec<Node>, start_node_idx: usize, value: f32) {
        let mut current_opt_idx = Some(start_node_idx);
        let mut current_value = value;
        while let Some(current_idx) = current_opt_idx {
            let node = &mut tree[current_idx];
            node.visits += 1;
            node.value += current_value;
            current_value = -current_value;
            current_opt_idx = node.parent;
        }
    }

    #[inline]
    fn ucts_score(&self, child: &Node, parent_sqrt: f32) -> f32 {
        let q_value = if child.visits > 0 {
            -child.value / child.visits as f32
        } else {
            0.0
        };
        let exploration_bonus =
            self.c_puct * child.prior * parent_sqrt / (child.visits + 1) as f32;
        q_value + exploration_bonus
    }

    fn get_best_child(&self, tree: &[Node], parent_idx: usize) -> usize {
        let parent_node = &tree[parent_idx];
        let children = parent_node.children.clone().unwrap();

        if self.use_gumbel {
            let mut completed_q = [0.0f32; MAX_LEGAL_MOVES];
            let len = self.completed_qvalues(tree, parent_idx, &mut completed_q);
            let mut improved = [0.0f32; MAX_LEGAL_MOVES];
            let mut sum_visits = 0u32;
            for (i, c) in children.clone().enumerate() {
                improved[i] = tree[c].log_prior + completed_q[i];
                sum_visits += tree[c].visits;
            }
            softmax_in_place(&mut improved[..len]);
            let denom = 1.0 + sum_visits as f32;
            argmax_by(children, |i, c| improved[i] - tree[c].visits as f32 / denom)
        } else {
            let parent_sqrt = (parent_node.visits as f32).sqrt();
            argmax_by(children, |_, c| self.ucts_score(&tree[c], parent_sqrt))
        }
    }

    fn gumbel_root_child(
        &self,
        tree: &[Node],
        sim_idx: usize,
        considered_table: &[Vec<u32>],
        max_considered: usize,
    ) -> usize {
        let children = tree[0].children.clone().unwrap();
        let num_considered = max_considered.min(children.len());
        let schedule = &considered_table[num_considered];
        let considered_visit = schedule[sim_idx.min(schedule.len() - 1)];
        let mut completed_q = [0.0f32; MAX_LEGAL_MOVES];
        self.completed_qvalues(tree, 0, &mut completed_q);

        let score = |i: usize, c: usize| tree[c].gumbel_noise + tree[c].log_prior + completed_q[i];
        if children.clone().any(|c| tree[c].visits == considered_visit) {
            argmax_by(children, |i, c| {
                if tree[c].visits == considered_visit {
                    score(i, c)
                } else {
                    f32::NEG_INFINITY
                }
            })
        } else {
            argmax_by(children, score)
        }
    }

    /// sigma(completed Q) for each child of `node_idx`, written into `out[..len]`.
    fn completed_qvalues(
        &self,
        tree: &[Node],
        node_idx: usize,
        out: &mut [f32; MAX_LEGAL_MOVES],
    ) -> usize {
        let node = &tree[node_idx];
        let children = node.children.clone().unwrap();
        let len = children.len();

        let mut sum_visits = 0u32;
        let mut max_visits = 0u32;
        let mut sum_prior = 0.0f32;
        let mut weighted_q = 0.0f32;
        for c in children.clone() {
            let child = &tree[c];
            if child.visits > 0 {
                let q = -child.value / child.visits as f32;
                sum_visits += child.visits;
                max_visits = max_visits.max(child.visits);
                let p = child.prior.max(MIN_PRIOR);
                sum_prior += p;
                weighted_q += p * q;
            }
        }
        let mixed_value = if sum_visits > 0 {
            (node.raw_value + sum_visits as f32 * weighted_q / sum_prior)
                / (sum_visits as f32 + 1.0)
        } else {
            node.raw_value
        };

        let mut min_q = f32::INFINITY;
        let mut max_q = f32::NEG_INFINITY;
        for (i, c) in children.enumerate() {
            let child = &tree[c];
            let q = if child.visits > 0 {
                -child.value / child.visits as f32
            } else {
                mixed_value
            };
            out[i] = q;
            if q < min_q {
                min_q = q;
            }
            if q > max_q {
                max_q = q;
            }
        }

        let range = (max_q - min_q).max(1e-8);
        let scale = (self.c_visit + max_visits as f32) * self.c_scale;
        for q in &mut out[..len] {
            *q = scale * (*q - min_q) / range;
        }
        len
    }
}

/// Checks threefold repetition for `leaf_idx` by walking tree parents back to the
/// last irreversible move (halfmove_clock == 0) or root's pre-search history.
/// Identical to `PyChessBoard::is_threefold_repetition`.
#[inline]
fn is_threefold_in_tree(tree: &SearchTree, leaf_idx: usize) -> bool {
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

/// Index (into the tree) of the child with the highest score. `score` receives
/// the child's position in `children` and its tree index.
#[inline]
fn argmax_by(children: Range<usize>, score: impl Fn(usize, usize) -> f32) -> usize {
    let mut best = children.start;
    let mut best_score = f32::NEG_INFINITY;
    for (i, c) in children.enumerate() {
        let s = score(i, c);
        if s > best_score {
            best_score = s;
            best = c;
        }
    }
    best
}

#[inline]
pub(crate) fn softmax_in_place(scores: &mut [f32]) {
    let mut max = f32::NEG_INFINITY;
    for &s in scores.iter() {
        if s > max {
            max = s;
        }
    }
    let mut sum = 0.0f32;
    for s in scores.iter_mut() {
        let e = (*s - max).exp();
        *s = e;
        sum += e;
    }
    for s in scores.iter_mut() {
        *s /= sum;
    }
}

/// Sequential-halving visit schedule (mctx `get_sequence_of_considered_visits`):
/// entry k is the visit count an action must have to be eligible at simulation k.
fn considered_visits_sequence(max_num_considered: usize, num_sims: usize) -> Vec<u32> {
    if max_num_considered <= 1 {
        return (0..num_sims as u32).collect();
    }
    let log2max = (max_num_considered as f64).log2().ceil() as usize;
    let mut sequence = Vec::with_capacity(num_sims);
    let mut visits = vec![0u32; max_num_considered];
    let mut num_considered = max_num_considered;
    while sequence.len() < num_sims {
        let num_extra_visits = (num_sims / (log2max * num_considered)).max(1);
        for _ in 0..num_extra_visits {
            sequence.extend_from_slice(&visits[..num_considered]);
            for v in &mut visits[..num_considered] {
                *v += 1;
            }
        }
        num_considered = (num_considered / 2).max(2);
    }
    sequence.truncate(num_sims);
    sequence
}

/// Row m holds the schedule when m actions are considered (m = 0..=max).
fn considered_visits_table(max_num_considered: usize, num_sims: usize) -> Vec<Vec<u32>> {
    (0..=max_num_considered)
        .map(|m| considered_visits_sequence(m, num_sims.max(1)))
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::move_encoding::index_to_move;

    #[test]
    fn sequential_halving_schedule_matches_mctx() {
        // log2max = 2: one round over 4 actions, then 2 actions get 2 extra visits each.
        assert_eq!(considered_visits_sequence(4, 8), vec![0, 0, 0, 0, 1, 1, 2, 2]);
        assert_eq!(considered_visits_sequence(1, 3), vec![0, 1, 2]);
        assert_eq!(considered_visits_sequence(16, 16), vec![0; 16]);
    }

    #[test]
    fn threefold_in_tree_matches_py_chess_board() {
        // Play Nf3 Nf6 Ng1 Ng8 Nf3 Nf6 Ng1 Ng8 -> 3rd occurrence of start position
        let board = Board::default();
        let mut py_board = PyChessBoard {
            board,
            move_count: 0,
            halfmove_clock: 0,
            position_history: vec![board.get_hash()],
        };
        let root_state = NodeState::from_py_board(&py_board);
        let mut tree = SearchTree {
            nodes: vec![Node {
                state: Some(root_state),
                player: py_board.turn(),
                prior: 0.0,
                log_prior: MIN_PRIOR.ln(),
                gumbel_noise: 0.0,
                raw_value: 0.0,
                value: 0.0,
                visits: 0,
                action: None,
                children: None,
                parent: None,
                terminal_value: None,
            }],
            root_history: py_board.position_history.clone(),
            sim_budget: 32,
            gumbel_scale: 0.0,
            max_considered: 16,
            table_idx: 0,
        };
        let moves = ["g1f3", "g8f6", "f3g1", "f6g8", "g1f3", "g8f6", "f3g1", "f6g8"];
        let mut curr = 0usize;
        for (i, uci) in moves.iter().enumerate() {
            let mv: ChessMove = uci.parse().unwrap();
            py_board = py_board.make_chess_move(mv);
            let next_st = tree.nodes[curr].state.unwrap().make_child(mv);
            let next_idx = tree.nodes.len();
            tree.nodes.push(Node {
                state: Some(next_st),
                player: py_board.turn(),
                prior: 0.0,
                log_prior: MIN_PRIOR.ln(),
                gumbel_noise: 0.0,
                raw_value: 0.0,
                value: 0.0,
                visits: 0,
                action: Some(mv),
                children: None,
                parent: Some(curr),
                terminal_value: None,
            });
            curr = next_idx;
            assert_eq!(
                is_threefold_in_tree(&tree, curr),
                py_board.is_threefold_repetition(),
                "mismatch at ply {}",
                i + 1
            );
        }
        assert!(is_threefold_in_tree(&tree, curr));
    }

    #[test]
    fn move_encoding_roundtrip_castling_and_promotions() {
        use std::str::FromStr;
        let fens = [
            "r3k2r/pppppppp/8/8/8/8/PPPPPPPP/R3K2R w KQkq - 0 1",
            "r3k2r/pppppppp/8/8/8/8/PPPPPPPP/R3K2R b KQkq - 0 1",
            "4k3/P7/8/8/8/8/p7/4K3 w - - 0 1",
            "4k3/P7/8/8/8/8/p7/4K3 b - - 0 1",
        ];
        for fen in fens {
            let board = Board::from_str(fen).unwrap();
            let turn = match board.side_to_move() {
                chess::Color::White => Player::White,
                chess::Color::Black => Player::Black,
            };
            for mv in MoveGen::new_legal(&board) {
                let idx = move_to_index(&mv, turn);
                assert!(idx < POLICY_SIZE);
                let decoded = index_to_move(idx, &board).expect("decode failed");
                assert_eq!(decoded, mv, "roundtrip mismatch for {} in {}", mv, fen);
            }
        }
    }

    #[test]
    fn eval_cache_lookup_insert_and_version_invalidation() {
        let mut cache = EvalCache::new(64);
        let b0 = Board::default();
        let st0 = NodeState {
            board: b0,
            hash: b0.get_hash(),
            move_count: 0,
            halfmove_clock: 0,
        };
        let st1 = NodeState {
            board: b0,
            hash: b0.get_hash(),
            move_count: 2,
            halfmove_clock: 2,
        };
        let k0 = EvalKey {
            board: st0.board,
            move_count: st0.move_count,
            halfmove_clock: st0.halfmove_clock,
        };
        let k1 = EvalKey {
            board: st1.board,
            move_count: st1.move_count,
            halfmove_clock: st1.halfmove_clock,
        };
        let h0 = eval_key_hash(&st0);
        let h1 = eval_key_hash(&st1);

        cache.sync_version(1);
        assert!(cache.lookup(h0, &k0).is_none());
        cache.insert(h0, k0, 0.25, &[0.6, 0.4]);
        let idx0 = cache.lookup(h0, &k0).expect("must hit k0");
        assert_eq!(cache.entries[idx0].value, 0.25);
        assert_eq!(cache.entries[idx0].priors, vec![0.6, 0.4]);
        // Same board with different move_count/halfmove_clock must NOT collide!
        assert!(cache.lookup(h1, &k1).is_none());
        cache.insert(h1, k1, -0.5, &[0.2, 0.8]);
        let idx1 = cache.lookup(h1, &k1).expect("must hit k1");
        assert_eq!(cache.entries[idx1].value, -0.5);

        // Same version must keep entries; new version invalidates in O(1).
        cache.sync_version(1);
        assert!(cache.lookup(h0, &k0).is_some());
        cache.sync_version(2);
        assert_eq!(cache.clears, 1);
        assert!(cache.lookup(h0, &k0).is_none());
        assert!(cache.lookup(h1, &k1).is_none());
    }

    #[test]
    fn eval_cache_two_way_associativity_and_replacement() {
        // 1 set with 2 ways -> holds 2 entries with same set index, 3rd evicts one.
        let mut cache = EvalCache::new(2);
        let b = Board::default();
        let make = |mc: u16| {
            let st = NodeState {
                board: b,
                hash: b.get_hash(),
                move_count: mc,
                halfmove_clock: 0,
            };
            let key = EvalKey {
                board: st.board,
                move_count: mc,
                halfmove_clock: 0,
            };
            (eval_key_hash(&st), key)
        };
        let (h0, k0) = make(0);
        let (h1, k1) = make(1);
        let (h2, k2) = make(2);
        cache.insert(h0, k0, 0.1, &[0.5, 0.5]);
        cache.insert(h1, k1, 0.2, &[0.3, 0.7]);
        assert!(cache.lookup(h0, &k0).is_some());
        assert!(cache.lookup(h1, &k1).is_some());
        cache.insert(h2, k2, 0.3, &[0.9, 0.1]);
        assert!(cache.lookup(h2, &k2).is_some());
        // Exactly one of k0/k1 survived alongside k2.
        let survived =
            (cache.lookup(h0, &k0).is_some() as usize) + (cache.lookup(h1, &k1).is_some() as usize);
        assert_eq!(survived, 1);
    }
}
