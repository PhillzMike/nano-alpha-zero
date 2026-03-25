use chess::{
    BitBoard, Board, BoardBuilder, BoardStatus, CastleRights, ChessMove, Color, Game, MoveGen,
    Piece, Rank, Square,
};
use numpy::{Ix2, Ix4, IxDyn, PyReadonlyArray2, ToPyArray};
use pyo3::prelude::*;
use std::str::FromStr;

// --- Add constants for NN input shape ---
pub const BOARD_SIZE: usize = 64; // 8x8
pub const NUM_INPUT_PLANES: usize = 19;

const MAX_MOVES: u16 = 200;

#[pyclass]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GameStatus {
    Ongoing,
    Checkmate,
    Stalemate,
    DrawByRule,
}

#[pyclass]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Player {
    White,
    Black,
}

#[pyclass(name = "ChessBoard")]
#[derive(Clone)]
pub struct PyChessBoard {
    pub board: Board,
    #[pyo3(get)]
    pub move_count: u16,
}

#[pymethods]
impl PyChessBoard {
    #[new]
    #[pyo3(signature = (fen = None, move_count = None))]
    pub fn new(fen: Option<&str>, move_count: Option<u16>) -> PyResult<Self> {
        let board = match fen {
            Some(fen_str) => Board::from_str(fen_str).map_err(|e| {
                PyErr::new::<pyo3::exceptions::PyValueError, _>(format!("Invalid FEN: {}", e))
            })?,
            None => Board::default(),
        };

        Ok(Self {
            board,
            move_count: move_count.unwrap_or(0),
        })
    }

    pub fn make_move(&self, move_str: &str) -> PyResult<Self> {
        match ChessMove::from_str(move_str) {
            Ok(move_) => {
                if self.board.legal(move_) {
                    let new_board = self.board.make_move_new(move_);
                    Ok(Self {
                        board: new_board,
                        move_count: self.move_count + 1,
                    })
                } else {
                    Err(PyErr::new::<pyo3::exceptions::PyException, _>(format!(
                        "Illegal move: {}",
                        move_str,
                    )))
                }
            }
            Err(e) => Err(PyErr::new::<pyo3::exceptions::PyException, _>(format!(
                "Invalid move: {} and Error {}",
                move_str, e
            ))),
        }
    }

    pub fn mirror(&self) -> PyResult<Self> {
        let mut builder = BoardBuilder::new();

        // 1. Mirror piece placement and color
        for sq in chess::ALL_SQUARES.iter() {
            if let Some(piece) = self.board.piece_on(*sq) {
                if let Some(color) = self.board.color_on(*sq) {
                    // Manually flip the rank to mirror the square vertically
                    let mirrored_rank = Rank::from_index(7 - sq.get_rank().to_index());
                    let mirrored_sq = Square::make_square(mirrored_rank, sq.get_file());

                    // Place the piece on the mirrored square with the opposite color.
                    builder.piece(mirrored_sq, piece, !color);
                }
            }
        }

        // 2. Mirror side to move
        builder.side_to_move(!self.board.side_to_move());

        // 3. Mirror castling rights
        // White's new rights are Black's old rights, and vice-versa.
        let original_white_rights = self.board.castle_rights(Color::White);
        let original_black_rights = self.board.castle_rights(Color::Black);
        builder.castle_rights(Color::White, original_black_rights);
        builder.castle_rights(Color::Black, original_white_rights);

        // 4. Mirror en passant square
        if let Some(ep_square) = self.board.en_passant() {
            // The builder's en_passant method takes the file of the capture.
            // The file remains the same when mirroring vertically.
            builder.en_passant(Some(ep_square.get_file()));
        }

        // 6. Build the board from the builder using try_into
        let mirrored_board: Board = builder.try_into().map_err(|e| {
            PyErr::new::<pyo3::exceptions::PyValueError, _>(format!(
                "Could not create mirrored board with BoardBuilder: {}",
                e
            ))
        })?;

        Ok(Self {
            board: mirrored_board,
            move_count: self.move_count,
        })
    }

    pub fn get_legal_moves(&self) -> Vec<String> {
        MoveGen::new_legal(&self.board)
            .map(|move_| move_.to_string())
            .collect()
    }

    pub fn get_game_status(&self) -> GameStatus {
        if self.move_count >= MAX_MOVES {
            return GameStatus::DrawByRule;
        }

        match self.board.status() {
            BoardStatus::Checkmate => GameStatus::Checkmate,
            BoardStatus::Stalemate => GameStatus::Stalemate,
            BoardStatus::Ongoing => {
                if is_insufficient_material_simple(&self.board) {
                    return GameStatus::DrawByRule;
                }
                GameStatus::Ongoing
            }
        }
    }

    #[staticmethod]
    #[pyo3(signature = (fens, move_counts))]
    pub fn batch_to_feature_planes(
        py: Python,
        fens: Vec<String>,
        move_counts: Vec<u16>,
    ) -> PyResult<PyObject> {
        if fens.len() != move_counts.len() {
            return Err(PyErr::new::<pyo3::exceptions::PyValueError, _>(
                "FENs and move_counts must have the same length.",
            ));
        }

        let batch_size = fens.len();
        if batch_size == 0 {
            let empty_vec: Vec<f32> = Vec::new();
            let py_array = empty_vec.to_pyarray(py);
            let dims = IxDyn(&[0, NUM_INPUT_PLANES, 8, 8]);
            return Ok(py_array.reshape(dims)?.to_object(py));
        }

        // Single-threaded version of the logic
        let all_planes: Vec<f32> = fens
            .iter() // Changed from .par_iter()
            .zip(move_counts.iter())
            .map(|(fen, &mc)| {
                Board::from_str(fen).map(|board| {
                    let py_board = PyChessBoard {
                        board,
                        move_count: mc,
                    };
                    py_board.to_feature_planes()
                })
            })
            .collect::<Result<Vec<_>, _>>()
            .map_err(|e| {
                PyErr::new::<pyo3::exceptions::PyValueError, _>(format!(
                    "Invalid FEN found in batch: {}",
                    e
                ))
            })?
            .into_iter() // Changed from .into_par_iter()
            .flatten() // Flattens the Vec of 3D arrays into an iterator of 2D arrays
            .flatten() // Flattens the 2D arrays into an iterator of 1D arrays
            .flatten() // Flattens the 1D arrays into an iterator of f32s
            .collect();

        let py_array = all_planes.to_pyarray(py);
        let dims = IxDyn(&[batch_size, NUM_INPUT_PLANES, 8, 8]);
        let reshaped_array = py_array.reshape(dims)?;

        Ok(reshaped_array.to_object(py))
    }

    /// OPTIMIZED: Returns a fixed-size 3D array instead of a Vec of Vecs.
    /// This avoids heap allocations for each plane, improving performance.
    pub fn to_feature_planes(&self) -> [[[f32; 8]; 8]; NUM_INPUT_PLANES] {
        let mut planes = [[[0.0f32; 8]; 8]; NUM_INPUT_PLANES];
        let (current_player_color, opponent_color) = match self.turn() {
            Player::White => (Color::White, Color::Black),
            Player::Black => (Color::Black, Color::White),
        };

        let mut plane_idx = 0;

        // --- 12 Planes for Piece Positions ---
        for color in [current_player_color, opponent_color] {
            for piece in [
                Piece::Pawn,
                Piece::Knight,
                Piece::Bishop,
                Piece::Rook,
                Piece::Queen,
                Piece::King,
            ] {
                let bitboard = self.board.color_combined(color) & self.board.pieces(piece);
                bitboard_to_plane(bitboard, &mut planes[plane_idx]);
                plane_idx += 1;
            }
        }

        // --- 4 Planes for Castling Rights ---
        let current_player_rights = self.board.castle_rights(current_player_color);
        if current_player_rights.has_kingside() {
            planes[plane_idx] = [[1.0; 8]; 8];
        }
        plane_idx += 1; // Index 12: Current player's kingside castle
        if current_player_rights.has_queenside() {
            planes[plane_idx] = [[1.0; 8]; 8];
        }
        plane_idx += 1; // Index 13: Current player's queenside castle

        // Planes for the opponent's castling rights
        let opponent_rights = self.board.castle_rights(opponent_color);
        if opponent_rights.has_kingside() {
            planes[plane_idx] = [[1.0; 8]; 8];
        }
        plane_idx += 1; // Index 14: Opponent's kingside castle
        if opponent_rights.has_queenside() {
            planes[plane_idx] = [[1.0; 8]; 8];
        }
        plane_idx += 1;

        // --- 1 Plane for En Passant ---
        if let Some(ep_square) = self.board.en_passant() {
            let rank = ep_square.get_rank().to_index();
            let file = ep_square.get_file().to_index();
            planes[plane_idx][rank][file] = 1.0;
        }
        plane_idx += 1;

        // --- 1 Plane for Player Color ---
        if current_player_color == Color::White {
            planes[plane_idx] = [[1.0; 8]; 8];
        }
        plane_idx += 1;

        // --- 1 Plane for Move Count ---
        let normalized_move_count = self.move_count as f32 / MAX_MOVES as f32;
        planes[plane_idx] = [[normalized_move_count; 8]; 8];

        planes
    }

    #[getter]
    pub fn turn(&self) -> Player {
        match self.board.side_to_move() {
            Color::White => Player::White,
            Color::Black => Player::Black,
        }
    }

    #[getter]
    pub fn fen(&self) -> String {
        self.board.to_string()
    }

    pub fn __str__(&self) -> String {
        let mut ascii = String::new();
        for rank in (0..8).rev() {
            ascii.push_str(&format!("{} ", rank + 1));
            for file in 0..8 {
                let square = Square::make_square(
                    chess::Rank::from_index(rank),
                    chess::File::from_index(file),
                );
                let piece_char = match self.board.piece_on(square) {
                    Some(piece) => match (piece, self.board.color_on(square)) {
                        (Piece::Pawn, Some(Color::White)) => 'P',
                        (Piece::Knight, Some(Color::White)) => 'N',
                        (Piece::Bishop, Some(Color::White)) => 'B',
                        (Piece::Rook, Some(Color::White)) => 'R',
                        (Piece::Queen, Some(Color::White)) => 'Q',
                        (Piece::King, Some(Color::White)) => 'K',
                        (Piece::Pawn, Some(Color::Black)) => 'p',
                        (Piece::Knight, Some(Color::Black)) => 'n',
                        (Piece::Bishop, Some(Color::Black)) => 'b',
                        (Piece::Rook, Some(Color::Black)) => 'r',
                        (Piece::Queen, Some(Color::Black)) => 'q',
                        (Piece::King, Some(Color::Black)) => 'k',
                        _ => '.',
                    },
                    None => '.',
                };
                ascii.push_str(&format!("{} ", piece_char));
            }
            ascii.push('\n');
        }
        ascii.push_str("  a b c d e f g h\n");
        ascii
    }
}

impl PyChessBoard {
    pub fn get_legal_moves_chess_move(&self) -> Vec<ChessMove> {
        MoveGen::new_legal(&self.board).collect()
    }

    pub fn make_chess_move(&self, move_obj: ChessMove) -> Self {
        Self {
            board: self.board.make_move_new(move_obj),
            move_count: self.move_count + 1,
        }
    }
}

impl Player {
    pub fn opponent(&self) -> Self {
        match self {
            Player::White => Player::Black,
            Player::Black => Player::White,
        }
    }
}

fn bitboard_to_plane(bb: BitBoard, plane: &mut [[f32; 8]; 8]) {
    for sq in bb {
        let rank = sq.get_rank().to_index();
        let file = sq.get_file().to_index();
        plane[rank][file] = 1.0;
    }
}

fn is_insufficient_material_simple(board: &Board) -> bool {
    if board.pieces(Piece::Pawn).popcnt() > 0
        || board.pieces(Piece::Rook).popcnt() > 0
        || board.pieces(Piece::Queen).popcnt() > 0
    {
        return false;
    }

    let num_white_knights =
        (board.pieces(Piece::Knight) & board.color_combined(Color::White)).popcnt();
    let num_black_knights =
        (board.pieces(Piece::Knight) & board.color_combined(Color::Black)).popcnt();
    let num_white_bishops =
        (board.pieces(Piece::Bishop) & board.color_combined(Color::White)).popcnt();
    let num_black_bishops =
        (board.pieces(Piece::Bishop) & board.color_combined(Color::Black)).popcnt();

    let total_minor_pieces =
        num_white_knights + num_black_knights + num_white_bishops + num_black_bishops;

    if total_minor_pieces <= 1 {
        return true;
    }

    if total_minor_pieces == 2 && num_white_bishops == 1 && num_black_bishops == 1 {
        let bishops = board.pieces(Piece::Bishop);
        let light_squares = BitBoard(0x55AA55AA55AA55AA);
        if (bishops & light_squares).popcnt() != 1 {
            return true;
        }
    }

    if total_minor_pieces == 2 && num_white_knights == 1 && num_black_knights == 1 {
        return true;
    }

    false
}
