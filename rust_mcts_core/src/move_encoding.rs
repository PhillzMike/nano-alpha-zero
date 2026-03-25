// alphazero_py/move_encoding.rs
use crate::chess_board::Player;
use chess::{Board, ChessMove, Color, File, Piece, Rank, Square};

pub const NUM_MOVE_PLANES: usize = 73;
pub const POLICY_SIZE: usize = 64 * NUM_MOVE_PLANES; // 8 * 8 * 73 = 4672

fn flip_square(sq: Square) -> Square {
    Square::make_square(
        Rank::from_index(7 - sq.get_rank().to_index()),
        sq.get_file(),
    )
}

// Helper function to get the direction and distance for sliding pieces
fn get_sliding_move_info(from: Square, to: Square) -> Option<(usize, usize)> {
    let from_rank = from.get_rank().to_index() as i8;
    let from_file = from.get_file().to_index() as i8;
    let to_rank = to.get_rank().to_index() as i8;
    let to_file = to.get_file().to_index() as i8;
    let dr = to_rank - from_rank;
    let df = to_file - from_file;
    let dist = dr.abs().max(df.abs()) as usize;

    if dist == 0 || (dr != 0 && df != 0 && dr.abs() != df.abs()) {
        return None;
    }
    let direction_index = match (dr.signum(), df.signum()) {
        (1, 0) => 0,
        (1, 1) => 1,
        (0, 1) => 2,
        (-1, 1) => 3,
        (-1, 0) => 4,
        (-1, -1) => 5,
        (0, -1) => 6,
        (1, -1) => 7,
        _ => return None,
    };
    Some((direction_index, dist - 1))
}

// Helper to get the index for one of the 8 knight moves
fn get_knight_move_index(from: Square, to: Square) -> Option<usize> {
    let dr = to.get_rank().to_index() as i8 - from.get_rank().to_index() as i8;
    let df = to.get_file().to_index() as i8 - from.get_file().to_index() as i8;
    match (dr, df) {
        (2, 1) => Some(0),
        (2, -1) => Some(1),
        (1, 2) => Some(2),
        (1, -2) => Some(3),
        (-1, 2) => Some(4),
        (-1, -2) => Some(5),
        (-2, 1) => Some(6),
        (-2, -1) => Some(7),
        _ => None,
    }
}

pub fn move_to_index(mv: &ChessMove, player: Player) -> usize {
    let (from, to) = match player {
        Player::White => (mv.get_source(), mv.get_dest()),
        Player::Black => (flip_square(mv.get_source()), flip_square(mv.get_dest())),
    };
    // let from = mv.get_source();
    // let to = mv.get_dest();
    let from_idx = from.to_index();

    let move_plane_index = if let Some(promotion) = mv.get_promotion() {
        let delta_file = to.get_file().to_index() as i8 - from.get_file().to_index() as i8;
        if promotion == Piece::Queen {
            let (dir_idx, _) = get_sliding_move_info(from, to).unwrap();
            dir_idx * 7
        } else {
            let direction_idx = match delta_file {
                -1 => 0,
                0 => 1,
                1 => 2,
                _ => panic!("Invalid promotion"),
            };
            let piece_idx = match promotion {
                Piece::Knight => 0,
                Piece::Bishop => 1,
                Piece::Rook => 2,
                _ => unreachable!(),
            };
            64 + direction_idx * 3 + piece_idx
        }
    } else if let Some((dir_idx, dist_idx)) = get_sliding_move_info(from, to) {
        dir_idx * 7 + dist_idx
    } else if let Some(knight_idx) = get_knight_move_index(from, to) {
        56 + knight_idx
    } else {
        panic!("Unknown move type: {}", mv);
    };
    from_idx * NUM_MOVE_PLANES + move_plane_index
}

// move_encoding.rs

pub fn index_to_move(index: usize, board: &Board) -> Option<ChessMove> {
    // Determine the player context FIRST
    let is_black_turn = board.side_to_move() == chess::Color::Black;

    let from_idx = index / NUM_MOVE_PLANES;
    let move_plane_index = index % NUM_MOVE_PLANES;

    // 'relative_from' is always from White's perspective (e.g., e2)
    let relative_from = unsafe { Square::new(from_idx as u8) };

    // Determine the 'absolute_from' based on the player
    let absolute_from = if is_black_turn {
        flip_square(relative_from)
    } else {
        relative_from
    };

    // --- Decode move components based on the plane index ---

    if move_plane_index < 56 {
        // Sliding moves & Queen promotions
        let dir_idx = move_plane_index / 7;
        let dist = (move_plane_index % 7) + 1;
        let (dr, df) = match dir_idx {
            0 => (1, 0),
            1 => (1, 1),
            2 => (0, 1),
            3 => (-1, 1),
            4 => (-1, 0),
            5 => (-1, -1),
            6 => (0, -1),
            7 => (1, -1),
            _ => return None,
        };

        // Calculate the relative destination square
        let to_rank_i8 = relative_from.get_rank().to_index() as i8 + dr * dist as i8;
        let to_file_i8 = relative_from.get_file().to_index() as i8 + df * dist as i8;
        if !(0..=7).contains(&to_rank_i8) || !(0..=7).contains(&to_file_i8) {
            return None;
        }

        let relative_to = Square::make_square(
            Rank::from_index(to_rank_i8 as usize),
            File::from_index(to_file_i8 as usize),
        );

        // Convert relative destination to absolute destination
        let absolute_to = if is_black_turn {
            flip_square(relative_to)
        } else {
            relative_to
        };

        // Check for promotion
        let is_pawn = board.piece_on(absolute_from) == Some(Piece::Pawn);
        let promotion_rank_abs = if is_black_turn {
            Rank::First
        } else {
            Rank::Eighth
        };

        if is_pawn && absolute_to.get_rank() == promotion_rank_abs {
            Some(ChessMove::new(
                absolute_from,
                absolute_to,
                Some(Piece::Queen),
            ))
        } else {
            Some(ChessMove::new(absolute_from, absolute_to, None))
        }
    } else if move_plane_index < 64 {
        // Knight moves
        // ... (similar refactoring for knight moves) ...
        // For brevity, you would apply the same pattern here.
        // Decode relative_to, then convert to absolute_to and create the move.
        // The previous version works fine, this is just an alternative structure.
        // Sticking with the previous version is perfectly fine.
        let knight_idx = move_plane_index - 56;
        let (dr, df) = match knight_idx {
            0 => (2, 1),
            1 => (2, -1),
            2 => (1, 2),
            3 => (1, -2),
            4 => (-1, 2),
            5 => (-1, -2),
            6 => (-2, 1),
            7 => (-2, -1),
            _ => return None,
        };
        let to_rank_i8 = relative_from.get_rank().to_index() as i8 + dr;
        let to_file_i8 = relative_from.get_file().to_index() as i8 + df;
        if !(0..=7).contains(&to_rank_i8) || !(0..=7).contains(&to_file_i8) {
            return None;
        }
        let relative_to = Square::make_square(
            Rank::from_index(to_rank_i8 as usize),
            File::from_index(to_file_i8 as usize),
        );
        let absolute_to = if is_black_turn {
            flip_square(relative_to)
        } else {
            relative_to
        };
        Some(ChessMove::new(absolute_from, absolute_to, None))
    } else {
        // Underpromotions
        // ... (similar refactoring for underpromotions) ...
        // Again, for brevity, showing the principle is key. The previous version is correct.
        let underpromotion_idx = move_plane_index - 64;
        let dir_idx = underpromotion_idx / 3;
        let piece_idx = underpromotion_idx % 3;
        let df = match dir_idx {
            0 => -1,
            1 => 0,
            2 => 1,
            _ => return None,
        };
        let dr = 1; // Always forward one from a relative perspective
        let promotion_piece = match piece_idx {
            0 => Piece::Knight,
            1 => Piece::Bishop,
            2 => Piece::Rook,
            _ => return None,
        };
        let to_rank_i8 = relative_from.get_rank().to_index() as i8 + dr;
        let to_file_i8 = relative_from.get_file().to_index() as i8 + df;
        if !(0..=7).contains(&to_rank_i8) || !(0..=7).contains(&to_file_i8) {
            return None;
        }
        let relative_to = Square::make_square(
            Rank::from_index(to_rank_i8 as usize),
            File::from_index(to_file_i8 as usize),
        );
        let absolute_to = if is_black_turn {
            flip_square(relative_to)
        } else {
            relative_to
        };
        Some(ChessMove::new(
            absolute_from,
            absolute_to,
            Some(promotion_piece),
        ))
    }
}
