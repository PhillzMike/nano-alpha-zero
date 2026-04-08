use crate::chess_board::{BOARD_SIZE, GameStatus, NUM_INPUT_PLANES, Player, PyChessBoard};
use crate::move_encoding::{POLICY_SIZE, move_to_index};
use chess::ChessMove;
use numpy::{PyReadonlyArrayDyn, ToPyArray};
use pyo3::prelude::*;
use pyo3::types::{PyList, PyTuple};
use rand::thread_rng;
use rand_distr::{Dirichlet, Distribution};
use rayon::prelude::*;
use std::ops::Deref;

pub struct Node {
    // Board state is lazily initialised: None for all nodes except the root
    // until they are first visited by selection. This avoids calling
    // make_chess_move for children that are never explored.
    state: Option<PyChessBoard>,
    player: Player,
    prior: f32,
    gumbel_noise: f32,
    value: f32,
    visits: u32,
    action: Option<ChessMove>,
    children: Option<Vec<usize>>,
    parent: Option<usize>,
}

#[pyclass(name = "MCTS")]
pub struct MCTS {
    c_puct: f32,
    dirichlet_epsilon: f32,
    dirichlet_alpha: f32,
    // Gumbel MCTS params
    pub use_gumbel: bool,
    pub c_visit: f32,
    pub c_scale: f32,
}

#[pymethods]
impl MCTS {
    #[new]
    #[pyo3(signature = (c_puct = 1.41, dirichlet_epsilon = 0.3, dirichlet_alpha = 0.25, use_gumbel = false, c_visit = 50.0, c_scale = 1.0))]
    pub fn new(
        c_puct: f32,
        dirichlet_epsilon: f32,
        dirichlet_alpha: f32,
        use_gumbel: bool,
        c_visit: f32,
        c_scale: f32,
    ) -> Self {
        Self {
            c_puct,
            dirichlet_epsilon,
            dirichlet_alpha,
            use_gumbel,
            c_visit,
            c_scale,
        }
    }

    pub fn search(
        &self,
        py: Python,
        boards: &PyList,
        num_sims: u32,
        nn_evaluator: PyObject,
    ) -> PyResult<PyObject> {
        use std::sync::atomic::{AtomicUsize, Ordering};
        static SEARCH_COUNT: AtomicUsize = AtomicUsize::new(0);
        let search_idx = SEARCH_COUNT.fetch_add(1, Ordering::Relaxed);
        let do_profile = search_idx % 100 == 0;

        let batch_size = boards.len();

        let t_init_start = std::time::Instant::now();
        let mut trees: Vec<Vec<Node>> = (0..batch_size)
            .map(|i| {
                let board: PyRef<PyChessBoard> = boards.get_item(i)?.extract()?;
                let root = Node {
                    state: Some(board.deref().clone()),
                    player: board.turn(),
                    prior: 0.0,
                    gumbel_noise: 0.0,
                    value: 0.0,
                    visits: 0,
                    action: None,
                    children: None,
                    parent: None,
                };
                let mut tree_for_board = Vec::with_capacity(num_sims as usize * 50 + 1);
                tree_for_board.push(root);
                Ok(tree_for_board)
            })
            .collect::<PyResult<Vec<_>>>()?;
        let t_init = t_init_start.elapsed();

        let t_sims_start = std::time::Instant::now();
        self.batch_process(py, &mut trees, &nn_evaluator, true)?;

        for _ in 1..num_sims {
            self.batch_process(py, &mut trees, &nn_evaluator, false)?;
        }
        let t_sims = t_sims_start.elapsed();

        let t_policy_start = std::time::Instant::now();
        let final_policies: Vec<Vec<f32>> = trees
            .par_iter()
            .map(|tree| {
                let mut policy = vec![0.0f32; POLICY_SIZE];
                let root_node = &tree[0];
                if let Some(children_indices) = &root_node.children {
                    if self.use_gumbel {
                        // Gumbel improved policy target: softmax(log_pi + g + q_completed)
                        let mut scores = Vec::new();
                        let mut move_indices = Vec::new();
                        let sigma = self.gumbel_sigma(root_node.visits);

                        for &child_idx in children_indices {
                            let child = &tree[child_idx];
                            let q = self.get_q_completed(child, root_node.value / root_node.visits.max(1) as f32);
                            let log_pi = child.prior.max(1e-8).ln();
                            scores.push(log_pi + child.gumbel_noise + sigma * q);
                            move_indices.push(move_to_index(&child.action.unwrap(), root_node.player));
                        }

                        let max_score = scores.iter().fold(f32::NEG_INFINITY, |a, &b| a.max(b));
                        let mut sum_exp = 0.0;
                        for &s in &scores {
                            sum_exp += (s - max_score).exp();
                        }

                        for (i, &move_idx) in move_indices.iter().enumerate() {
                            policy[move_idx] = ((scores[i] - max_score).exp() / sum_exp);
                        }
                    } else {
                        let total_visits: u32 =
                            children_indices.iter().map(|&idx| tree[idx].visits).sum();

                        if total_visits > 0 {
                            for &child_idx in children_indices {
                                let child_node = &tree[child_idx];
                                let move_idx =
                                    move_to_index(&child_node.action.unwrap(), root_node.player);
                                policy[move_idx] = child_node.visits as f32 / total_visits as f32;
                            }
                        }
                    }
                }
                policy
            })
            .collect();
        let t_policy = t_policy_start.elapsed();

        let t_numpy_start = std::time::Instant::now();
        let final_policies_flat: Vec<f32> = final_policies.into_iter().flatten().collect();
        let py_array = final_policies_flat
            .to_pyarray(py)
            .reshape([batch_size, POLICY_SIZE])?;
        let result = py_array.to_object(py);
        let t_numpy = t_numpy_start.elapsed();

        // if do_profile {
        //     let t_total = t_init_start.elapsed();
        //     println!(
        //         "[Rust MCTS search #{}] total: {:.2}ms  init: {:.2}ms  sims({}): {:.2}ms  final_policy: {:.2}ms  numpy: {:.2}ms  batch={}",
        //         search_idx,
        //         t_total.as_secs_f64() * 1000.0,
        //         t_init.as_secs_f64() * 1000.0,
        //         num_sims,
        //         t_sims.as_secs_f64() * 1000.0,
        //         t_policy.as_secs_f64() * 1000.0,
        //         t_numpy.as_secs_f64() * 1000.0,
        //         batch_size,
        //     );
        // }

        Ok(result)
    }
}

impl MCTS {
    fn batch_process(
        &self,
        py: Python,
        trees: &mut Vec<Vec<Node>>,
        nn_evaluator: &PyObject,
        add_dirichlet_noise: bool,
    ) -> PyResult<()> {
        let t_start = std::time::Instant::now();

        let selections: Vec<(usize, usize)> = trees
            .par_iter_mut()
            .enumerate()
            .map(|(tree_idx, tree)| {
                let leaf_idx = self.selection(tree);
                (tree_idx, leaf_idx)
            })
            .collect();

        let t_selection = t_start.elapsed();
        let mut nn_batch: Vec<(usize, usize)> = Vec::new();
        let mut terminal_nodes: Vec<(usize, usize)> = Vec::new();

        for &(tree_idx, leaf_idx) in &selections {
            let state = trees[tree_idx][leaf_idx].state.as_ref().unwrap();
            let status = state.get_game_status();
            // (terminal detection confirmed working — verbose prints removed)
            if status == GameStatus::Ongoing {
                nn_batch.push((tree_idx, leaf_idx));
            } else {
                terminal_nodes.push((tree_idx, leaf_idx));
            }
        }

        for (tree_idx, leaf_idx) in terminal_nodes {
            let reward = self.to_reward(trees[tree_idx][leaf_idx].state.as_ref().unwrap().get_game_status());
            self.backpropagation(&mut trees[tree_idx], leaf_idx, reward);
        }

        let mut t_prepare = std::time::Duration::new(0, 0);
        let mut t_nn = std::time::Duration::new(0, 0);
        let mut t_expansion = std::time::Duration::new(0, 0);

        if !nn_batch.is_empty() {
            let t_prepare_start = std::time::Instant::now();
            let flat_states = self.prepare_nn_batch(&nn_batch, trees);
            t_prepare = t_prepare_start.elapsed();

            let t_nn_start = std::time::Instant::now();
            let (result_obj, values) =
                self.nnet_predict(py, nn_evaluator, nn_batch.len(), &flat_states)?;
            t_nn = t_nn_start.elapsed();

            let t_expansion_start = std::time::Instant::now();
            // Zero-copy: borrow the policy slice directly from the Python array.
            // result_obj keeps the tuple alive for the duration of this block.
            {
                let result_ref = result_obj.as_ref(py);
                let result_tuple: &PyTuple = result_ref.downcast()?;
                let policies_array: PyReadonlyArrayDyn<half::f16> =
                    result_tuple.get_item(0)?.extract()?;
                let policies_slice: &[half::f16] = policies_array.as_slice()?;

                let mut expansion_data: Vec<Option<(&[half::f16], f32, usize)>> =
                    vec![None; trees.len()];
                for (i, (tree_idx, leaf_idx)) in nn_batch.into_iter().enumerate() {
                    let policy_chunk = &policies_slice[i * POLICY_SIZE..(i + 1) * POLICY_SIZE];
                    expansion_data[tree_idx] = Some((policy_chunk, values[i], leaf_idx));
                }

                trees.par_iter_mut().zip(expansion_data).try_for_each(
                    |(tree, data_opt)| -> PyResult<()> {
                        if let Some((policy, value, leaf_idx)) = data_opt {
                            self.expansion(tree, leaf_idx, policy, add_dirichlet_noise)?;
                            self.backpropagation(tree, leaf_idx, value);
                        }
                        Ok(())
                    },
                )?;
            } // policies_array, result_tuple, result_ref drop here (after par_iter_mut finishes)
            t_expansion = t_expansion_start.elapsed();
        }

        use std::sync::atomic::{AtomicUsize, Ordering};
        static CALL_COUNT: AtomicUsize = AtomicUsize::new(0);
        // let count = CALL_COUNT.fetch_add(1, Ordering::Relaxed);
        // if count % 1000 == 0 {
        //     println!("[Rust MCTS Profiling] batch_process total: {:.2}ms (selection: {:.2}ms, prepare_nn: {:.2}ms, nnet_predict (python+IPC wait): {:.2}ms, expansion/backprop: {:.2}ms)",
        //         t_start.elapsed().as_secs_f64() * 1000.0,
        //         t_selection.as_secs_f64() * 1000.0,
        //         t_prepare.as_secs_f64() * 1000.0,
        //         t_nn.as_secs_f64() * 1000.0,
        //         t_expansion.as_secs_f64() * 1000.0
        //     );
        // }

        Ok(())
    }

    /// Flattens feature planes as f16 to avoid conversion cost on the Python side.
    fn prepare_nn_batch(&self, nn_batch: &[(usize, usize)], trees: &[Vec<Node>]) -> Vec<half::f16> {
        let total_floats = nn_batch.len() * NUM_INPUT_PLANES * BOARD_SIZE;
        let mut flat_states = Vec::with_capacity(total_floats);
        for &(tree_idx, leaf_idx) in nn_batch {
            let planes = trees[tree_idx][leaf_idx].state.as_ref().unwrap().to_feature_planes_f16();
            for p in 0..NUM_INPUT_PLANES {
                for r in 0..8 {
                    flat_states.extend_from_slice(&planes[p][r]);
                }
            }
        }
        flat_states
    }

    fn selection(&self, tree: &mut Vec<Node>) -> usize {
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

            current_idx = self.get_best_child(tree, current_idx);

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
        policy: &[half::f16],
        add_dirichlet_noise: bool,
    ) -> PyResult<()> {
        use std::sync::atomic::{AtomicU64, Ordering};
        static EXP_COUNT:  AtomicU64 = AtomicU64::new(0);
        static NS_LEGAL:   AtomicU64 = AtomicU64::new(0);
        static NS_POLICY:  AtomicU64 = AtomicU64::new(0);
        static NS_NOISE:   AtomicU64 = AtomicU64::new(0);
        static NS_PUSH:    AtomicU64 = AtomicU64::new(0);

        let t0 = std::time::Instant::now();

        let legal_moves = tree[leaf_idx].state.as_ref().unwrap().get_legal_moves_chess_move();
        let t_legal = t0.elapsed().as_nanos() as u64;

        let mut legal_move_probs = Vec::with_capacity(legal_moves.len());
        let mut sum_legal_probs = 0.0;
        for mv in &legal_moves {
            let move_idx = move_to_index(mv, tree[leaf_idx].player);
            let prob = policy[move_idx].to_f32();
            legal_move_probs.push(prob);
            sum_legal_probs += prob;
        }
        if sum_legal_probs > 0.0 {
            for p in &mut legal_move_probs {
                *p /= sum_legal_probs;
            }
        }
        let t_policy = t0.elapsed().as_nanos() as u64;

        if add_dirichlet_noise && !self.use_gumbel && legal_moves.len() > 1 {
            let dirichlet =
                Dirichlet::new_with_size(self.dirichlet_alpha, legal_moves.len()).unwrap();
            let samples = dirichlet.sample(&mut thread_rng());
            for (j, p) in legal_move_probs.iter_mut().enumerate() {
                *p = (1.0 - self.dirichlet_epsilon) * (*p) + self.dirichlet_epsilon * samples[j];
            }
        }

        let mut children_indices = Vec::with_capacity(legal_moves.len());
        let parent_player = tree[leaf_idx].player;

        let mut gumbel_noises = Vec::new();
        if self.use_gumbel && leaf_idx == 0 {
            use rand_distr::Gumbel;
            let gumbel = Gumbel::new(0.0, 1.0).unwrap();
            let mut rng = thread_rng();
            for _ in 0..legal_moves.len() {
                gumbel_noises.push((gumbel.sample(&mut rng) as f32).clamp(-20.0, 20.0));
            }
        } else {
            gumbel_noises = vec![0.0; legal_moves.len()];
        }
        let t_noise = t0.elapsed().as_nanos() as u64;

        let mut ns_push = 0u64;

        for (j, mv) in legal_moves.into_iter().enumerate() {
            let tp = std::time::Instant::now();
            // Board state is NOT computed here — it is lazily initialised in
            // selection the first time this child is actually visited.
            let child_node = Node {
                state: None,
                player: parent_player.opponent(),
                prior: legal_move_probs[j],
                gumbel_noise: gumbel_noises[j],
                value: 0.0,
                visits: 0,
                action: Some(mv),
                children: None,
                parent: Some(leaf_idx),
            };
            let new_node_idx = tree.len();
            tree.push(child_node);
            children_indices.push(new_node_idx);
            ns_push += tp.elapsed().as_nanos() as u64;
        }
        tree[leaf_idx].children = Some(children_indices);

        NS_LEGAL.fetch_add(t_legal, Ordering::Relaxed);
        NS_POLICY.fetch_add(t_policy - t_legal, Ordering::Relaxed);
        NS_NOISE.fetch_add(t_noise - t_policy, Ordering::Relaxed);
        NS_PUSH.fetch_add(ns_push, Ordering::Relaxed);

        // let count = EXP_COUNT.fetch_add(1, Ordering::Relaxed) + 1;
        // if count % 500_000 == 0 {
        //     let n = count as f64;
        //     println!(
        //         "[expansion #{}] avg per call: legal_moves={:.1}μs  policy_lookup={:.1}μs  noise={:.1}μs  push={:.1}μs",
        //         count,
        //         NS_LEGAL.load(Ordering::Relaxed) as f64 / n / 1_000.0,
        //         NS_POLICY.load(Ordering::Relaxed) as f64 / n / 1_000.0,
        //         NS_NOISE.load(Ordering::Relaxed) as f64 / n / 1_000.0,
        //         NS_PUSH.load(Ordering::Relaxed) as f64 / n / 1_000.0,
        //     );
        // }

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
        let children = parent_node.children.as_ref().unwrap();

        if self.use_gumbel {
            // Gumbel root & interior selection
            if parent_idx == 0 {
                // Root: g + log_pi + q_completed
                children.iter().max_by(|&&a, &&b| {
                    let node_a = &tree[a];
                    let node_b = &tree[b];
                    let q_a = self.get_q_completed(node_a, parent_node.value / parent_node.visits.max(1) as f32);
                    let q_b = self.get_q_completed(node_b, parent_node.value / parent_node.visits.max(1) as f32);
                    let score_a = node_a.gumbel_noise + node_a.prior.max(1e-8).ln() + self.gumbel_sigma(parent_node.visits) * q_a;
                    let score_b = node_b.gumbel_noise + node_b.prior.max(1e-8).ln() + self.gumbel_sigma(parent_node.visits) * q_b;
                    score_a.total_cmp(&score_b)
                }).unwrap().clone()
            } else {
                // Interior: q_completed + c * pi
                let c = self.c_visit * ((parent_node.visits as f32 + self.c_scale + 1.0) / self.c_scale).ln();
                children.iter().max_by(|&&a, &&b| {
                    let node_a = &tree[a];
                    let node_b = &tree[b];
                    let q_a = self.get_q_completed(node_a, parent_node.value / parent_node.visits.max(1) as f32);
                    let q_b = self.get_q_completed(node_b, parent_node.value / parent_node.visits.max(1) as f32);
                    let score_a = q_a + c * node_a.prior;
                    let score_b = q_b + c * node_b.prior;
                    score_a.total_cmp(&score_b)
                }).unwrap().clone()
            }
        } else {
            *children.iter().max_by(|&&a, &&b| {
                let a_score = self.ucts_score(&tree[a], parent_node);
                let b_score = self.ucts_score(&tree[b], parent_node);
                a_score.total_cmp(&b_score)
            }).unwrap()
        }
    }

    fn gumbel_sigma(&self, n: u32) -> f32 {
        self.c_visit * ((n as f32 + self.c_scale + 1.0) / self.c_scale).ln()
    }

    fn get_q_completed(&self, node: &Node, fallback_v: f32) -> f32 {
        if node.visits > 0 {
            -node.value / node.visits as f32
        } else {
            fallback_v
        }
    }

    /// Calls the Python nn_evaluator and returns (raw_result, values).
    /// The raw_result keeps the numpy arrays alive; the caller extracts the policy
    /// slice directly from it to avoid any allocation or conversion.
    fn nnet_predict(
        &self,
        py: Python,
        nn_evaluator: &PyObject,
        batch_size: usize,
        flat_planes: &[half::f16],
    ) -> PyResult<(PyObject, Vec<f32>)> {
        use std::sync::atomic::{AtomicUsize, Ordering};
        static NN_CALL_COUNT: AtomicUsize = AtomicUsize::new(0);
        let nn_idx = NN_CALL_COUNT.fetch_add(1, Ordering::Relaxed);
        let do_profile = nn_idx % 1000 == 0;

        let t0 = std::time::Instant::now();

        let py_array = flat_planes.to_pyarray(py);
        let t_to_pyarray = t0.elapsed();

        let reshaped_array = py_array.reshape([batch_size, NUM_INPUT_PLANES, 8, 8])?;
        let t_reshape = t0.elapsed();

        let result = nn_evaluator.call1(py, (reshaped_array,))?;
        let t_call = t0.elapsed();

        // Extract only values (batch_size floats — negligible copy).
        // Policies are left in the Python array; the caller reads them zero-copy.
        let values = {
            let result_ref = result.as_ref(py);
            let result_tuple: &PyTuple = result_ref.downcast()?;
            let values_array: PyReadonlyArrayDyn<f32> = result_tuple.get_item(1)?.extract()?;
            values_array.as_slice()?.to_vec()
            // All borrows of result dropped here so we can move result below.
        };
        let t_extract = t0.elapsed();

        if do_profile {
            // println!(
            //     "[nnet_predict #{}] total: {:.2}ms  to_pyarray: {:.2}ms  reshape: {:.2}ms  call1(IPC+GPU): {:.2}ms  extract_values: {:.2}ms  batch={}",
            //     nn_idx,
            //     t_extract.as_secs_f64() * 1000.0,
            //     t_to_pyarray.as_secs_f64() * 1000.0,
            //     (t_reshape - t_to_pyarray).as_secs_f64() * 1000.0,
            //     (t_call - t_reshape).as_secs_f64() * 1000.0,
            //     (t_extract - t_call).as_secs_f64() * 1000.0,
            //     batch_size,
            // );
        }

        Ok((result, values))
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
