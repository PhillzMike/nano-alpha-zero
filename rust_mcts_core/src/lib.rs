use pyo3::prelude::*;

pub mod chess_board;
pub mod mcts;
pub mod move_encoding;

use chess_board::{GameStatus, Player, PyChessBoard};
use mcts::MCTS;
use move_encoding::{POLICY_SIZE, index_to_move};

/// A helper function exposed to Python to convert a policy index to a UCI move string.
#[pyfunction]
fn get_move_uci_from_index(board: &PyChessBoard, index: usize) -> Option<String> {
    // We need the internal `chess::Board` to validate the move.
    index_to_move(index, &board.board).map(|mv| mv.to_string())
}

#[pymodule]
fn rust_mcts_core_py(_py: Python, m: &PyModule) -> PyResult<()> {
    m.add_class::<PyChessBoard>()?;
    m.add_class::<GameStatus>()?;
    m.add_class::<Player>()?;
    m.add_class::<MCTS>()?;

    m.add_function(wrap_pyfunction!(get_move_uci_from_index, m)?)?;
    m.add("POLICY_SIZE", POLICY_SIZE)?;

    #[cfg(debug_assertions)]
    m.add("IS_DEBUG_BUILD", true)?;
    #[cfg(not(debug_assertions))]
    m.add("IS_DEBUG_BUILD", false)?;

    Ok(())
}
