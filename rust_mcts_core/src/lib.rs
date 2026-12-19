use crate::chess_board::{GameStatus, PyChessBoard, Player};
use crate::mcts::MCTS;
use crate::move_encoding::{index_to_move, move_to_index, POLICY_SIZE};
use crate::uci_search::UciSearch;
use pyo3::prelude::*;

pub mod chess_board;
pub mod mcts;
pub mod move_encoding;
pub mod uci_search;

#[pyfunction]
fn get_move_uci_from_index(board: &PyChessBoard, index: usize) -> Option<String> {
    // We need the internal `chess::Board` to validate the move.
    index_to_move(index, &board.board).map(|mv| mv.to_string())
}

#[pyfunction]
#[pyo3(signature = (policies, boards, temperature, temperature_drop_move))]
pub fn batched_select_move(
    _py: Python,
    policies: PyObject,
    boards: &pyo3::types::PyList,
    temperature: f32,
    temperature_drop_move: u16,
) -> PyResult<Vec<Option<String>>> {
    use numpy::PyReadonlyArray2;
    let policies_array: PyReadonlyArray2<f32> = policies.extract(_py)?;
    let policies_slice = policies_array.as_slice()?;
    let batch_size = boards.len();
    let mut results = Vec::with_capacity(batch_size);
    let mut rng = rand::thread_rng();

    for i in 0..batch_size {
        let board: PyRef<PyChessBoard> = boards.get_item(i)?.extract()?;
        let policy_offset = i * 4672; // POLICY_SIZE
        let policy = &policies_slice[policy_offset..policy_offset + 4672];

        let move_count = board.move_count;
        let use_sampling = move_count < temperature_drop_move;

        let legal_moves = board.get_legal_moves_chess_move();
        if legal_moves.is_empty() {
            results.push(None);
            continue;
        }

        if use_sampling {
            let mut legal_probs = Vec::with_capacity(legal_moves.len());
            let mut sum_probs = 0.0;
            for mv in &legal_moves {
                let idx = move_to_index(mv, board.turn());
                let p = policy[idx].powf(1.0 / temperature);
                legal_probs.push(p);
                sum_probs += p;
            }

            if sum_probs > 0.0 {
                use rand::distributions::WeightedIndex;
                use rand::prelude::Distribution;
                let dist = WeightedIndex::new(&legal_probs).unwrap();
                let chosen_idx = dist.sample(&mut rng);
                results.push(Some(legal_moves[chosen_idx].to_string()));
            } else {
                // Fallback to max if all legal moves have zero policy (unlikely but safe)
                results.push(Some(get_best_move_string(&legal_moves, policy, &board)));
            }
        } else {
            results.push(Some(get_best_move_string(&legal_moves, policy, &board)));
        }
    }

    Ok(results)
}

fn get_best_move_string(legal_moves: &[chess::ChessMove], policy: &[f32], board: &PyChessBoard) -> String {
    let mut best_move = legal_moves[0];
    let mut best_score = f32::NEG_INFINITY;
    for &mv in legal_moves {
        let idx = move_to_index(&mv, board.turn());
        if policy[idx] > best_score {
            best_score = policy[idx];
            best_move = mv;
        }
    }
    best_move.to_string()
}

#[pymodule]
fn rust_mcts_core_py(_py: Python, m: &PyModule) -> PyResult<()> {
    m.add_class::<PyChessBoard>()?;
    m.add_class::<GameStatus>()?;
    m.add_class::<Player>()?;
    m.add_class::<MCTS>()?;
    m.add_class::<UciSearch>()?;
    m.add_function(wrap_pyfunction!(get_move_uci_from_index, m)?)?;
    m.add_function(wrap_pyfunction!(batched_select_move, m)?)?;

    m.add("POLICY_SIZE", POLICY_SIZE)?;
    m.add("MAX_LEGAL_MOVES", crate::mcts::MAX_LEGAL_MOVES)?;
    m.add("BITBOARD_WORDS", crate::chess_board::BITBOARD_WORDS)?;

    #[cfg(debug_assertions)]
    m.add("IS_DEBUG_BUILD", true)?;
    #[cfg(not(debug_assertions))]
    m.add("IS_DEBUG_BUILD", false)?;

    Ok(())
}
