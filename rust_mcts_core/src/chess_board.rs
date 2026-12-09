use chess::{
    BitBoard, Board, BoardBuilder, BoardStatus, ChessMove, Color, MoveGen,
    Piece, Rank, Square,
};
use numpy::{IxDyn, ToPyArray};
use pyo3::prelude::*;
use std::str::FromStr;

// --- Add constants for NN input shape ---
pub const BOARD_SIZE: usize = 64; // 8x8
pub const NUM_INPUT_PLANES: usize = 20;
pub const BITBOARD_WORDS: usize = 14;

pub(crate) const MAX_MOVES: u16 = 500;

#[pyclass]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GameStatus {
    Ongoing,
    Checkmate,
    Stalemate,
    DrawMaxMoves,
    DrawFiftyMoveRule,
    DrawThreefoldRepetition,
    DrawInsufficientMaterial,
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
    #[pyo3(get)]
    pub halfmove_clock: u16,
    pub position_history: Vec<u64>,
}

#[pymethods]
impl PyChessBoard {
    #[new]
    #[pyo3(signature = (fen = None, move_count = None, halfmove_clock = None, position_history = None))]
    pub fn new(
        fen: Option<&str>,
        move_count: Option<u16>,
        halfmove_clock: Option<u16>,
        position_history: Option<Vec<u64>>,
    ) -> PyResult<Self> {
        let board = match fen {
            Some(fen_str) => Board::from_str(fen_str).map_err(|e| {
                PyErr::new::<pyo3::exceptions::PyValueError, _>(format!("Invalid FEN: {}", e))
            })?,
            None => Board::default(),
        };

        let mut history = position_history.unwrap_or_default();
        if history.is_empty() {
            history.push(board.get_hash());
        }

        Ok(Self {
            board,
            move_count: move_count.unwrap_or(0),
            halfmove_clock: halfmove_clock.unwrap_or(0),
            position_history: history,
        })
    }

    pub fn make_move(&self, move_str: &str) -> PyResult<Self> {
        match ChessMove::from_str(move_str) {
            Ok(move_) => {
                if self.board.legal(move_) {
                    Ok(self.make_chess_move(move_))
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

    /// Play the move with this policy index (e.g. an action returned by the search).
    pub fn make_move_index(&self, index: usize) -> PyResult<Self> {
        match crate::move_encoding::index_to_move(index, &self.board) {
            Some(mv) if self.board.legal(mv) => Ok(self.make_chess_move(mv)),
            _ => Err(PyErr::new::<pyo3::exceptions::PyValueError, _>(format!(
                "Policy index {} is not a legal move in {}",
                index, self.board
            ))),
        }
    }

    #[pyo3(name = "to_bitboards")]
    pub fn to_bitboards_py(&self) -> Vec<i64> {
        self.to_bitboards().to_vec()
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

        // Mirror history (hashes will be different for mirrored board, so we clear it
        // or re-generate. Actually, for mirroring during training, we usually only care
        // about the current policy/value, so history might not be critical, but let's
        // keep it consistent if possible. However, Zobrist hashes aren't easily mirrored.
        // For now, we'll just start a new history with the mirrored board hash.
        let mut mirrored_history = Vec::with_capacity(1);
        mirrored_history.push(mirrored_board.get_hash());

        Ok(Self {
            board: mirrored_board,
            move_count: self.move_count,
            halfmove_clock: self.halfmove_clock,
            position_history: mirrored_history,
        })
    }

    pub fn get_material_advantage(&self) -> i32 {
        let piece_values = [
            (Piece::Pawn, 1),
            (Piece::Knight, 3),
            (Piece::Bishop, 3),
            (Piece::Rook, 5),
            (Piece::Queen, 9),
        ];
        let mut score: i32 = 0;
        for (piece, value) in piece_values {
            let white = (self.board.pieces(piece) & self.board.color_combined(Color::White))
                .popcnt() as i32;
            let black = (self.board.pieces(piece) & self.board.color_combined(Color::Black))
                .popcnt() as i32;
            score += (white - black) * value;
        }
        score
    }

    pub fn get_legal_moves(&self) -> Vec<String> {
        MoveGen::new_legal(&self.board)
            .map(|move_| move_.to_string())
            .collect()
    }

    pub fn get_game_status(&self) -> GameStatus {
        if self.move_count >= MAX_MOVES {
            return GameStatus::DrawMaxMoves;
        }
        
        if self.halfmove_clock >= 100 {
            return GameStatus::DrawFiftyMoveRule;
        }

        if self.is_threefold_repetition() {
            return GameStatus::DrawThreefoldRepetition;
        }

        match self.board.status() {
            BoardStatus::Checkmate => GameStatus::Checkmate,
            BoardStatus::Stalemate => GameStatus::Stalemate,
            BoardStatus::Ongoing => {
                if is_insufficient_material_simple(&self.board) {
                    return GameStatus::DrawInsufficientMaterial;
                }
                GameStatus::Ongoing
            }
        }
    }

    pub fn is_threefold_repetition(&self) -> bool {
        if self.position_history.len() < 3 {
            return false;
        }
        let current_hash = self.board.get_hash();
        let mut count = 0;
        for &h in &self.position_history {
            if h == current_hash {
                count += 1;
            }
        }
        count >= 3
    }

    #[staticmethod]
    #[pyo3(signature = (fens, move_counts, halfmove_clocks))]
    pub fn batch_to_feature_planes(
        py: Python,
        fens: Vec<String>,
        move_counts: Vec<u16>,
        halfmove_clocks: Vec<u16>,
    ) -> PyResult<PyObject> {
        if fens.len() != move_counts.len() || fens.len() != halfmove_clocks.len() {
            return Err(PyErr::new::<pyo3::exceptions::PyValueError, _>(
                "fens, move_counts, and halfmove_clocks must all have the same length.",
            ));
        }

        let batch_size = fens.len();
        if batch_size == 0 {
            let empty_vec: Vec<f32> = Vec::new();
            let py_array = empty_vec.to_pyarray(py);
            let dims = IxDyn(&[0, NUM_INPUT_PLANES, 8, 8]);
            return Ok(py_array.reshape(dims)?.to_object(py));
        }

        use rayon::prelude::*;
        let per_board: Result<Vec<[[[f32; 8]; 8]; NUM_INPUT_PLANES]>, _> = fens
            .par_iter()
            .zip(move_counts.par_iter())
            .zip(halfmove_clocks.par_iter())
            .map(|((fen, &mc), &hmc)| {
                Board::from_str(fen).map(|board| {
                    let py_board = PyChessBoard {
                        board,
                        move_count: mc,
                        halfmove_clock: hmc,
                        position_history: Vec::new(),
                    };
                    py_board.to_feature_planes()
                })
            })
            .collect();

        let boards_planes = per_board.map_err(|e| {
            PyErr::new::<pyo3::exceptions::PyValueError, _>(format!(
                "Invalid FEN found in batch: {}",
                e
            ))
        })?;

        let mut all_planes = Vec::with_capacity(batch_size * NUM_INPUT_PLANES * BOARD_SIZE);
        for planes in &boards_planes {
            for plane in planes {
                for row in plane {
                    all_planes.extend_from_slice(row);
                }
            }
        }

        let py_array = all_planes.to_pyarray(py);
        let dims = IxDyn(&[batch_size, NUM_INPUT_PLANES, 8, 8]);
        let reshaped_array = py_array.reshape(dims)?;

        Ok(reshaped_array.to_object(py))
    }

    #[staticmethod]
    pub fn batch_to_bitboards(py: Python, boards: &pyo3::types::PyList) -> PyResult<PyObject> {
        let batch_size = boards.len();
        let mut out = Vec::with_capacity(batch_size * BITBOARD_WORDS);
        for item in boards.iter() {
            let board: PyRef<PyChessBoard> = item.extract()?;
            out.extend_from_slice(&board.to_bitboards());
        }
        let py_array = out.to_pyarray(py);
        let dims = IxDyn(&[batch_size, BITBOARD_WORDS]);
        Ok(py_array.reshape(dims)?.to_object(py))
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
        plane_idx += 1;

        // --- 1 Plane for Halfmove Clock (50-move rule proximity) ---
        // 0.0 = clock just reset, 1.0 = 50-move rule triggers next move
        let normalized_halfmove_clock = self.halfmove_clock as f32 / 100.0;
        planes[plane_idx] = [[normalized_halfmove_clock; 8]; 8];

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
    /// Compact encoding of the same information as `to_feature_planes_f16`, for the GPU to
    /// expand (see `expand_bitboards` in training_manager.py). Words 0-11: piece bitboards
    /// (side to move's P N B R Q K, then the opponent's), bit index = square = rank*8+file,
    /// exactly as the planes lay them out. Word 12: en-passant square bitboard. Word 13:
    /// bits 0-3 castling rights (own K, own Q, opponent K, opponent Q), bit 4 white to move,
    /// bits 16-31 move count, bits 32-47 halfmove clock.
    pub fn to_bitboards(&self) -> [i64; BITBOARD_WORDS] {
        to_bitboards_from_parts(&self.board, self.move_count, self.halfmove_clock)
    }

    pub fn to_feature_planes_f16(&self) -> [[[half::f16; 8]; 8]; NUM_INPUT_PLANES] {
        to_feature_planes_f16_from_parts(&self.board, self.move_count, self.halfmove_clock)
    }

    pub fn get_legal_moves_chess_move(&self) -> Vec<ChessMove> {
        MoveGen::new_legal(&self.board).collect()
    }

    /// Same result as `get_game_status`, given whether the side to move has any
    /// legal moves (lets the search reuse a move list it already generated).
    pub fn game_status_with_legal_moves(&self, has_legal_moves: bool) -> GameStatus {
        if self.move_count >= MAX_MOVES {
            return GameStatus::DrawMaxMoves;
        }
        if self.halfmove_clock >= 100 {
            return GameStatus::DrawFiftyMoveRule;
        }
        if self.is_threefold_repetition() {
            return GameStatus::DrawThreefoldRepetition;
        }
        if !has_legal_moves {
            return if self.board.checkers().popcnt() > 0 {
                GameStatus::Checkmate
            } else {
                GameStatus::Stalemate
            };
        }
        if is_insufficient_material_simple(&self.board) {
            return GameStatus::DrawInsufficientMaterial;
        }
        GameStatus::Ongoing
    }

    pub fn make_chess_move(&self, move_obj: ChessMove) -> Self {
        let piece = self.board.piece_on(move_obj.get_source());
        let is_pawn_move = piece == Some(Piece::Pawn);
        let is_capture = self.board.color_on(move_obj.get_dest()).is_some();

        let new_board = self.board.make_move_new(move_obj);

        let new_halfmove_clock = if is_pawn_move || is_capture {
            0
        } else {
            self.halfmove_clock + 1
        };

        // A pawn move or capture is irreversible: no earlier position can recur, so the
        // repetition history restarts here. This keeps it within the 50-move window
        // (it is cloned into every search node and scanned for threefold repetition).
        let new_history = if new_halfmove_clock == 0 {
            vec![new_board.get_hash()]
        } else {
            let mut h = Vec::with_capacity(self.position_history.len() + 1);
            h.extend_from_slice(&self.position_history);
            h.push(new_board.get_hash());
            h
        };

        Self {
            board: new_board,
            move_count: self.move_count + 1,
            halfmove_clock: new_halfmove_clock,
            position_history: new_history,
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

pub(crate) fn to_bitboards_from_parts(
    board: &Board,
    move_count: u16,
    halfmove_clock: u16,
) -> [i64; BITBOARD_WORDS] {
    let mut words = [0i64; BITBOARD_WORDS];
    let (current_player_color, opponent_color) = match board.side_to_move() {
        Color::White => (Color::White, Color::Black),
        Color::Black => (Color::Black, Color::White),
    };
    let mut w = 0;
    for color in [current_player_color, opponent_color] {
        let color_bb = board.color_combined(color);
        for piece in [
            Piece::Pawn,
            Piece::Knight,
            Piece::Bishop,
            Piece::Rook,
            Piece::Queen,
            Piece::King,
        ] {
            words[w] = (color_bb & board.pieces(piece)).0 as i64;
            w += 1;
        }
    }
    if let Some(ep_square) = board.en_passant() {
        words[12] = (1u64 << ep_square.to_index()) as i64;
    }
    let own = board.castle_rights(current_player_color);
    let opp = board.castle_rights(opponent_color);
    let mut misc: u64 = 0;
    misc |= own.has_kingside() as u64;
    misc |= (own.has_queenside() as u64) << 1;
    misc |= (opp.has_kingside() as u64) << 2;
    misc |= (opp.has_queenside() as u64) << 3;
    misc |= ((current_player_color == Color::White) as u64) << 4;
    misc |= (move_count as u64) << 16;
    misc |= (halfmove_clock as u64) << 32;
    words[13] = misc as i64;
    words
}

pub(crate) fn to_feature_planes_f16_from_parts(
    board: &Board,
    move_count: u16,
    halfmove_clock: u16,
) -> [[[half::f16; 8]; 8]; NUM_INPUT_PLANES] {
    let mut planes = [[[half::f16::ZERO; 8]; 8]; NUM_INPUT_PLANES];
    let (current_player_color, opponent_color) = match board.side_to_move() {
        Color::White => (Color::White, Color::Black),
        Color::Black => (Color::Black, Color::White),
    };

    let mut plane_idx = 0;
    for color in [current_player_color, opponent_color] {
        let color_bb = board.color_combined(color);
        for piece in [
            Piece::Pawn,
            Piece::Knight,
            Piece::Bishop,
            Piece::Rook,
            Piece::Queen,
            Piece::King,
        ] {
            let bitboard = color_bb & board.pieces(piece);
            for sq in bitboard {
                let rank = sq.get_rank().to_index();
                let file = sq.get_file().to_index();
                planes[plane_idx][rank][file] = half::f16::from_f32(1.0);
            }
            plane_idx += 1;
        }
    }

    let current_player_rights = board.castle_rights(current_player_color);
    if current_player_rights.has_kingside() {
        planes[plane_idx] = [[half::f16::from_f32(1.0); 8]; 8];
    }
    plane_idx += 1;
    if current_player_rights.has_queenside() {
        planes[plane_idx] = [[half::f16::from_f32(1.0); 8]; 8];
    }
    plane_idx += 1;

    let opponent_rights = board.castle_rights(opponent_color);
    if opponent_rights.has_kingside() {
        planes[plane_idx] = [[half::f16::from_f32(1.0); 8]; 8];
    }
    plane_idx += 1;
    if opponent_rights.has_queenside() {
        planes[plane_idx] = [[half::f16::from_f32(1.0); 8]; 8];
    }
    plane_idx += 1;

    if let Some(ep_square) = board.en_passant() {
        let rank = ep_square.get_rank().to_index();
        let file = ep_square.get_file().to_index();
        planes[plane_idx][rank][file] = half::f16::from_f32(1.0);
    }
    plane_idx += 1;

    if current_player_color == Color::White {
        planes[plane_idx] = [[half::f16::from_f32(1.0); 8]; 8];
    }
    plane_idx += 1;

    let normalized_move_count = half::f16::from_f32(move_count as f32 / MAX_MOVES as f32);
    planes[plane_idx] = [[normalized_move_count; 8]; 8];
    plane_idx += 1;

    let normalized_halfmove_clock = half::f16::from_f32(halfmove_clock as f32 / 100.0);
    planes[plane_idx] = [[normalized_halfmove_clock; 8]; 8];

    planes
}

pub(crate) fn is_insufficient_material_simple(board: &Board) -> bool {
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
