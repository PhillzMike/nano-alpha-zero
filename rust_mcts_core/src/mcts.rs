use crate::chess_board::{BITBOARD_WORDS, BOARD_SIZE, GameStatus, NUM_INPUT_PLANES, Player, PyChessBoard};
use crate::move_encoding::{POLICY_SIZE, move_to_index};
use chess::ChessMove;
use numpy::{PyReadonlyArrayDyn, ToPyArray};
use pyo3::prelude::*;
use pyo3::types::{PyList, PyTuple};
use rand::thread_rng;
use rand_distr::{Dirichlet, Distribution};
use rayon::prelude::*;
use std::ops::{Deref, Range};
use std::sync::Mutex;

// Floor applied to priors before taking logs (f16 policies can underflow to 0).
const MIN_PRIOR: f32 = 1e-8;
// Most legal moves in any chess position is 218.
pub const MAX_LEGAL_MOVES: usize = 256;

pub struct Node {
    // Board state is lazily initialised: None for all nodes except the root
    // until they are first visited by selection. This avoids calling
    // make_chess_move for children that are never explored.
    state: Option<PyChessBoard>,
    player: Player,
    prior: f32,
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
    // Node arenas reused across searches (one per board) to avoid reallocating them.
    tree_pool: Mutex<Vec<Vec<Node>>>,
}

#[pymethods]
impl MCTS {
    #[new]
    #[pyo3(signature = (c_puct = 1.41, dirichlet_epsilon = 0.3, dirichlet_alpha = 0.25, use_gumbel = false, c_visit = 50.0, c_scale = 0.1, max_num_considered_actions = 16, gumbel_scale = 1.0))]
    pub fn new(
        c_puct: f32,
        dirichlet_epsilon: f32,
        dirichlet_alpha: f32,
        use_gumbel: bool,
        c_visit: f32,
        c_scale: f32,
        max_num_considered_actions: usize,
        gumbel_scale: f32,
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
            tree_pool: Mutex::new(Vec::new()),
        }
    }

    /// Returns the improved policy targets, shape (batch, POLICY_SIZE).
    pub fn search(
        &self,
        py: Python,
        boards: &PyList,
        num_sims: u32,
        nn_evaluator: PyObject,
    ) -> PyResult<PyObject> {
        let trees = self.run(py, boards, num_sims, &nn_evaluator)?;
        let policies = self.policies_to_numpy(py, &trees);
        self.release_trees(trees);
        policies
    }

    /// Like `search_with_actions`, but returns the targets sparsely as flat arrays:
    /// (indices int16, probabilities f32, offsets int64 of length batch+1, actions).
    /// Board i's nonzero entries are indices[offsets[i]:offsets[i+1]].
    pub fn search_sparse(
        &self,
        py: Python,
        boards: &PyList,
        num_sims: u32,
        nn_evaluator: PyObject,
    ) -> PyResult<(PyObject, PyObject, PyObject, Vec<usize>)> {
        let trees = self.run(py, boards, num_sims, &nn_evaluator)?;
        let per_tree: Vec<(Vec<(usize, f32)>, usize)> = trees
            .par_iter()
            .map(|tree| (self.root_policy(tree), self.select_action(tree)))
            .collect();
        self.release_trees(trees);

        let mut indices: Vec<i16> = Vec::new();
        let mut probs: Vec<f32> = Vec::new();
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
    pub fn search_with_actions(
        &self,
        py: Python,
        boards: &PyList,
        num_sims: u32,
        nn_evaluator: PyObject,
    ) -> PyResult<(PyObject, Vec<usize>)> {
        let trees = self.run(py, boards, num_sims, &nn_evaluator)?;
        let actions: Vec<usize> = trees.par_iter().map(|tree| self.select_action(tree)).collect();
        let policies = self.policies_to_numpy(py, &trees);
        self.release_trees(trees);
        Ok((policies?, actions))
    }
}

impl MCTS {
    fn run(
        &self,
        py: Python,
        boards: &PyList,
        num_sims: u32,
        nn_evaluator: &PyObject,
    ) -> PyResult<Vec<Vec<Node>>> {
        let batch_size = boards.len();
        let mut pool = std::mem::take(&mut *self.tree_pool.lock().unwrap());
        let mut trees: Vec<Vec<Node>> = (0..batch_size)
            .map(|i| {
                let board: PyRef<PyChessBoard> = boards.get_item(i)?.extract()?;
                let root = Node {
                    state: Some(board.deref().clone()),
                    player: board.turn(),
                    prior: 0.0,
                    gumbel_noise: 0.0,
                    raw_value: 0.0,
                    value: 0.0,
                    visits: 0,
                    action: None,
                    children: None,
                    parent: None,
                };
                let mut tree_for_board = pool
                    .pop()
                    .unwrap_or_else(|| Vec::with_capacity(num_sims as usize * 50 + 1));
                tree_for_board.clear();
                tree_for_board.push(root);
                Ok(tree_for_board)
            })
            .collect::<PyResult<Vec<_>>>()?;

        let considered_table =
            considered_visits_table(self.max_num_considered_actions, num_sims as usize);

        // Root evaluation + expansion, then num_sims simulations.
        self.batch_process(py, &mut trees, nn_evaluator, None, &considered_table)?;
        for sim in 0..num_sims as usize {
            self.batch_process(py, &mut trees, nn_evaluator, Some(sim), &considered_table)?;
        }
        Ok(trees)
    }

    fn release_trees(&self, trees: Vec<Vec<Node>>) {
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
            let completed_q = self.completed_qvalues(tree, 0);
            let scores: Vec<f32> = children
                .clone()
                .zip(&completed_q)
                .map(|(c, &q)| tree[c].prior.max(MIN_PRIOR).ln() + q)
                .collect();
            children.map(index_of).zip(softmax(&scores)).collect()
        } else {
            let total_visits: u32 = children.clone().map(|c| tree[c].visits).sum();
            if total_visits == 0 {
                return Vec::new();
            }
            children
                .map(|c| (index_of(c), tree[c].visits as f32 / total_visits as f32))
                .collect()
        }
    }

    fn policies_to_numpy(&self, py: Python, trees: &[Vec<Node>]) -> PyResult<PyObject> {
        let final_policies: Vec<Vec<f32>> = trees
            .par_iter()
            .map(|tree| {
                let mut policy = vec![0.0f32; POLICY_SIZE];
                for (move_idx, p) in self.root_policy(tree) {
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
            let completed_q = self.completed_qvalues(tree, 0);
            argmax_by(children, |i, c| {
                if tree[c].visits == max_visits {
                    tree[c].gumbel_noise + tree[c].prior.max(MIN_PRIOR).ln() + completed_q[i]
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
        trees: &mut Vec<Vec<Node>>,
        nn_evaluator: &PyObject,
        sim: Option<usize>,
        considered_table: &[Vec<u32>],
    ) -> PyResult<()> {
        let is_root_expansion = sim.is_none();
        let sim_idx = sim.unwrap_or(0);

        let selections: Vec<(usize, usize)> = trees
            .par_iter_mut()
            .enumerate()
            .map(|(tree_idx, tree)| {
                let leaf_idx = self.selection(tree, sim_idx, considered_table);
                (tree_idx, leaf_idx)
            })
            .collect();

        // Generate each leaf's legal moves once; they decide the game status, give the
        // policy indices to evaluate, and become the children on expansion.
        let leaves: Vec<(usize, usize, Vec<ChessMove>, GameStatus)> = {
            let trees_ref = &*trees;
            selections
                .par_iter()
                .map(|&(tree_idx, leaf_idx)| {
                    let state = trees_ref[tree_idx][leaf_idx].state.as_ref().unwrap();
                    let legal = state.get_legal_moves_chess_move();
                    let status = state.game_status_with_legal_moves(!legal.is_empty());
                    (tree_idx, leaf_idx, legal, status)
                })
                .collect()
        };

        let mut nn_batch: Vec<(usize, usize, Vec<ChessMove>)> = Vec::new();
        for (tree_idx, leaf_idx, legal, status) in leaves {
            if status == GameStatus::Ongoing {
                nn_batch.push((tree_idx, leaf_idx, legal));
            } else {
                let reward = self.to_reward(status);
                trees[tree_idx][leaf_idx].raw_value = reward;
                self.backpropagation(&mut trees[tree_idx], leaf_idx, reward);
            }
        }

        if !nn_batch.is_empty() {
            // Inputs go either as full feature planes (features_view) or, when the evaluator
            // offers bitboard_view, as 14 words per position that the GPU expands into planes.
            let bitboard_view: Option<PyObject> = nn_evaluator.getattr(py, "bitboard_view").ok();
            // Compact mode: the evaluator returns probabilities only at the policy indices
            // we write here, in legal-move order, instead of the full POLICY_SIZE vector.
            let legal_index_view: Option<PyObject> = nn_evaluator.getattr(py, "legal_index_view").ok();

            // Fill the SHM buffers directly in parallel
            {
                use numpy::PyReadwriteArrayDyn;
                if let Some(view) = &bitboard_view {
                    let mut bb_array: PyReadwriteArrayDyn<i64> = view.extract(py)?;
                    let bb_slice = bb_array.as_slice_mut()?;
                    bb_slice.par_chunks_mut(BITBOARD_WORDS)
                        .zip(&nn_batch)
                        .for_each(|(target, (tree_idx, leaf_idx, _))| {
                            let node = &trees[*tree_idx][*leaf_idx];
                            target.copy_from_slice(&node.state.as_ref().unwrap().to_bitboards());
                        });
                } else {
                    let shm_features_view: PyObject = nn_evaluator.getattr(py, "features_view")?;
                    let mut shm_array: PyReadwriteArrayDyn<half::f16> = shm_features_view.extract(py)?;
                    let shm_slice = shm_array.as_slice_mut()?;

                    // Use rayon to parallelize the feature extraction across the batch
                    shm_slice.par_chunks_mut(NUM_INPUT_PLANES * BOARD_SIZE)
                        .zip(&nn_batch)
                        .for_each(|(target, (tree_idx, leaf_idx, _))| {
                            let node = &trees[*tree_idx][*leaf_idx];
                            let planes = node.state.as_ref().unwrap().to_feature_planes_f16();

                            // Flatten planes into the target slice
                            for p in 0..NUM_INPUT_PLANES {
                                for r in 0..8 {
                                    let r_offset = p * BOARD_SIZE + r * 8;
                                    target[r_offset..r_offset + 8].copy_from_slice(&planes[p][r]);
                                }
                            }
                        });
                }

                if let Some(view) = &legal_index_view {
                    let mut idx_array: PyReadwriteArrayDyn<i16> = view.extract(py)?;
                    let idx_slice = idx_array.as_slice_mut()?;
                    idx_slice.par_chunks_mut(MAX_LEGAL_MOVES)
                        .zip(&nn_batch)
                        .for_each(|(target, (tree_idx, leaf_idx, legal))| {
                            let player = trees[*tree_idx][*leaf_idx].player;
                            for (j, mv) in legal.iter().enumerate() {
                                target[j] = move_to_index(mv, player) as i16;
                            }
                            target[legal.len()..].fill(0);
                        });
                }
            }

            // Call the SharedMemoryChannel with the batch size
            let result_obj = nn_evaluator.call1(py, (nn_batch.len(),))?;

            // The result is (policy_view, value_view) from SHM
            let result_tuple: &PyTuple = result_obj.as_ref(py).downcast()?;
            let policies_array: PyReadonlyArrayDyn<half::f16> = result_tuple.get_item(0)?.extract()?;
            let values_array: PyReadonlyArrayDyn<f32> = result_tuple.get_item(1)?.extract()?;

            let policies_slice = policies_array.as_slice()?;
            let values_slice = values_array.as_slice()?;
            let compact = legal_index_view.is_some();
            let stride = if compact { MAX_LEGAL_MOVES } else { POLICY_SIZE };

            let mut expansion_data: Vec<Option<(&[half::f16], f32, usize, Vec<ChessMove>)>> =
                (0..trees.len()).map(|_| None).collect();
            for (i, (tree_idx, leaf_idx, legal)) in nn_batch.into_iter().enumerate() {
                let policy_chunk = &policies_slice[i * stride..(i + 1) * stride];
                expansion_data[tree_idx] = Some((policy_chunk, values_slice[i], leaf_idx, legal));
            }

            trees.par_iter_mut().zip(expansion_data).try_for_each(
                |(tree, data_opt)| -> PyResult<()> {
                    if let Some((policy, value, leaf_idx, legal)) = data_opt {
                        let player = tree[leaf_idx].player;
                        let probs: Vec<f32> = if compact {
                            policy[..legal.len()].iter().map(|p| p.to_f32()).collect()
                        } else {
                            legal.iter().map(|mv| policy[move_to_index(mv, player)].to_f32()).collect()
                        };
                        self.expansion(tree, leaf_idx, legal, probs, is_root_expansion)?;
                        tree[leaf_idx].raw_value = value;
                        self.backpropagation(tree, leaf_idx, value);
                    }
                    Ok(())
                },
            )?;
        }

        Ok(())
    }

    fn selection(&self, tree: &mut Vec<Node>, sim_idx: usize, considered_table: &[Vec<u32>]) -> usize {
        let mut current_idx = 0;
        loop {
            // Check for children without holding a borrow across the lazy-init below.
            {
                let node = &tree[current_idx];
                match &node.children {
                    None => break,
                    Some(c) if c.is_empty() => break,
                    Some(_) => {}
                }
            }

            current_idx = if self.use_gumbel && current_idx == 0 {
                self.gumbel_root_child(tree, sim_idx, considered_table)
            } else {
                self.get_best_child(tree, current_idx)
            };

            // Lazy board state: compute from parent + action on first visit.
            // Invariant: every ancestor of current_idx already has state = Some,
            // so parent_idx's state is always initialised here.
            if tree[current_idx].state.is_none() {
                let parent_idx = tree[current_idx].parent.unwrap();
                let mv = tree[current_idx].action.unwrap();
                let parent_state = tree[parent_idx].state.as_ref().unwrap();
                let new_state = parent_state.make_chess_move(mv);
                tree[current_idx].state = Some(new_state);
            }
        }
        current_idx
    }

    fn expansion(
        &self,
        tree: &mut Vec<Node>,
        leaf_idx: usize,
        legal_moves: Vec<ChessMove>,
        mut legal_move_probs: Vec<f32>,
        add_dirichlet_noise: bool,
    ) -> PyResult<()> {
        let sum_legal_probs: f32 = legal_move_probs.iter().sum();
        if sum_legal_probs > 0.0 {
            for p in &mut legal_move_probs {
                *p /= sum_legal_probs;
            }
        } else if !legal_moves.is_empty() {
            let uniform = 1.0 / legal_moves.len() as f32;
            legal_move_probs.iter_mut().for_each(|p| *p = uniform);
        }

        if add_dirichlet_noise && !self.use_gumbel && legal_moves.len() > 1 {
            let dirichlet =
                Dirichlet::new_with_size(self.dirichlet_alpha, legal_moves.len()).unwrap();
            let samples = dirichlet.sample(&mut thread_rng());
            for (j, p) in legal_move_probs.iter_mut().enumerate() {
                *p = (1.0 - self.dirichlet_epsilon) * (*p) + self.dirichlet_epsilon * samples[j];
            }
        }

        let first_child = tree.len();
        let parent_player = tree[leaf_idx].player;

        let gumbel_noises: Vec<f32> = if self.use_gumbel && leaf_idx == 0 && self.gumbel_scale > 0.0 {
            use rand_distr::Gumbel;
            let gumbel = Gumbel::new(0.0, 1.0).unwrap();
            let mut rng = thread_rng();
            (0..legal_moves.len())
                .map(|_| self.gumbel_scale * (gumbel.sample(&mut rng) as f32).clamp(-20.0, 20.0))
                .collect()
        } else {
            vec![0.0; legal_moves.len()]
        };

        for (j, mv) in legal_moves.into_iter().enumerate() {
            // Board state is NOT computed here — it is lazily initialised in
            // selection the first time this child is actually visited.
            let child_node = Node {
                state: None,
                player: parent_player.opponent(),
                prior: legal_move_probs[j],
                gumbel_noise: gumbel_noises[j],
                raw_value: 0.0,
                value: 0.0,
                visits: 0,
                action: Some(mv),
                children: None,
                parent: Some(leaf_idx),
            };
            tree.push(child_node);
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
            current_value *= -1.0;
            current_opt_idx = node.parent;
        }
    }

    fn ucts_score(&self, child: &Node, parent: &Node) -> f32 {
        let parent_visit_count = parent.visits;
        let q_value = if child.visits > 0 {
            -child.value / child.visits as f32
        } else {
            0.0
        };
        let exploration_bonus = self.c_puct * child.prior * (parent_visit_count as f32).sqrt()
            / (child.visits + 1) as f32;
        q_value + exploration_bonus
    }

    fn get_best_child(&self, tree: &[Node], parent_idx: usize) -> usize {
        let parent_node = &tree[parent_idx];
        let children = parent_node.children.clone().unwrap();

        if self.use_gumbel {
            // Interior: deterministic, argmax(pi_improved(a) - N(a) / (1 + sum N)).
            // Sends visits towards the improved policy instead of following the prior.
            let completed_q = self.completed_qvalues(tree, parent_idx);
            let scores: Vec<f32> = children
                .clone()
                .zip(&completed_q)
                .map(|(c, &q)| tree[c].prior.max(MIN_PRIOR).ln() + q)
                .collect();
            let improved = softmax(&scores);
            let sum_visits: u32 = children.clone().map(|c| tree[c].visits).sum();
            argmax_by(children, |i, c| {
                improved[i] - tree[c].visits as f32 / (1.0 + sum_visits as f32)
            })
        } else {
            argmax_by(children, |_, c| self.ucts_score(&tree[c], parent_node))
        }
    }

    /// Root selection with sequential halving: only actions whose visit count equals
    /// the scheduled count for this simulation are eligible; among those, pick
    /// argmax(g + logits + sigma(completed_q)). The first simulations visit the
    /// top-m actions by g + logits (Gumbel-top-k without replacement).
    fn gumbel_root_child(&self, tree: &[Node], sim_idx: usize, considered_table: &[Vec<u32>]) -> usize {
        let children = tree[0].children.clone().unwrap();
        let num_considered = self.max_num_considered_actions.min(children.len());
        let schedule = &considered_table[num_considered];
        let considered_visit = schedule[sim_idx.min(schedule.len() - 1)];
        let completed_q = self.completed_qvalues(tree, 0);

        let score = |i: usize, c: usize| {
            tree[c].gumbel_noise + tree[c].prior.max(MIN_PRIOR).ln() + completed_q[i]
        };
        if children.clone().any(|c| tree[c].visits == considered_visit) {
            argmax_by(children, |i, c| {
                if tree[c].visits == considered_visit { score(i, c) } else { f32::NEG_INFINITY }
            })
        } else {
            argmax_by(children, score)
        }
    }

    /// sigma(completed Q) for each child of `node_idx`, from node_idx's player's
    /// perspective (mctx `qtransform_completed_by_mix_value`). Unvisited children
    /// get the mixed value; values are min-max rescaled to [0, 1] then scaled by
    /// (c_visit + max_b N(b)) * c_scale.
    fn completed_qvalues(&self, tree: &[Node], node_idx: usize) -> Vec<f32> {
        let node = &tree[node_idx];
        let children = node.children.clone().unwrap();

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
            (node.raw_value + sum_visits as f32 * weighted_q / sum_prior) / (sum_visits as f32 + 1.0)
        } else {
            node.raw_value
        };

        let completed: Vec<f32> = children
            .map(|c| {
                let child = &tree[c];
                if child.visits > 0 { -child.value / child.visits as f32 } else { mixed_value }
            })
            .collect();

        let min_q = completed.iter().cloned().fold(f32::INFINITY, f32::min);
        let max_q = completed.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
        let range = (max_q - min_q).max(1e-8);
        let scale = (self.c_visit + max_visits as f32) * self.c_scale;
        completed.iter().map(|&q| scale * (q - min_q) / range).collect()
    }

    fn to_reward(&self, status: GameStatus) -> f32 {
        match status {
            GameStatus::Stalemate | GameStatus::DrawMaxMoves | GameStatus::DrawFiftyMoveRule | GameStatus::DrawThreefoldRepetition | GameStatus::DrawInsufficientMaterial => 0.0,
            GameStatus::Checkmate => -1.0,
            GameStatus::Ongoing => {
                panic!("Game is ongoing, to_reward should only be called with a terminal state")
            }
        }
    }
}

/// Index (into the tree) of the child with the highest score. `score` receives
/// the child's position in `children` and its tree index.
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

fn softmax(scores: &[f32]) -> Vec<f32> {
    let max = scores.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
    let exps: Vec<f32> = scores.iter().map(|&s| (s - max).exp()).collect();
    let sum: f32 = exps.iter().sum();
    exps.iter().map(|&e| e / sum).collect()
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

    #[test]
    fn sequential_halving_schedule_matches_mctx() {
        // log2max = 2: one round over 4 actions, then 2 actions get 2 extra visits each.
        assert_eq!(considered_visits_sequence(4, 8), vec![0, 0, 0, 0, 1, 1, 2, 2]);
        assert_eq!(considered_visits_sequence(1, 3), vec![0, 1, 2]);
        assert_eq!(considered_visits_sequence(16, 16), vec![0; 16]);
    }
}
