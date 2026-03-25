// rust_mcts_core/tests/test_move_encoding.rs

use chess::{Board, ChessMove, MoveGen, Piece, Square};
use rust_mcts_core_py::chess_board::Player;
use rust_mcts_core_py::move_encoding::{index_to_move, move_to_index};
use std::str::FromStr;

/// Helper function to test all legal moves for a given board state (FEN).
fn test_board_position(board_str: &str) {
    dbg!(board_str);
    let board = Board::from_str(board_str).expect("Failed to parse FEN");
    let player = if board.side_to_move() == chess::Color::White {
        Player::White
    } else {
        Player::Black
    };

    let movegen = MoveGen::new_legal(&board);
    let legal_moves: Vec<ChessMove> = movegen.collect();

    assert!(
        !legal_moves.is_empty(),
        "Should be legal moves from position: {}",
        board_str
    );

    for original_move in legal_moves {
        // Encode the move to an index
        let index = move_to_index(&original_move, player);

        // Decode the index back to a move
        let decoded_move = index_to_move(index, &board);

        // Assert that the decoded move exists and is the same as the original
        assert_eq!(
            Some(original_move),
            decoded_move,
            "Failed for move: {} on board {}. Got index {} and decoded to {:?}",
            original_move,
            board_str,
            index,
            decoded_move
        );
    }
}

#[test]
fn test_move_encoding_on_various_fens() {
    let test_fens = vec![
        // Starting position
        "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
        // En Passant opportunities
        "rnbqkbnr/p1p1pppp/8/1p1pP3/8/8/PPPP1PPP/RNBQKBNR w KQkq - 0 3",
        // Castling opportunities
        "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
        // Promotion opportunities for white
        "rnb2bnr/ppPkpppp/8/8/8/8/PPPP1PPP/RNBQKBNR w KQ - 1 5",
        // Promotion opportunities for black
        "4k3/8/8/8/8/8/p7/4K3 b - - 0 1",
        // Complex middlegame
        "r4rk1/1pp1qppp/p1np1n2/2b1p1B1/2B1P1b1/P1NP1N2/1PP2PPP/R2Q1RK1 w - - 0 10",
        // Endgame
        "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1",
    ];

    for fen in test_fens {
        test_board_position(fen);
    }
}

// rust_mcts_core/tests/test_move_encoding.rs

#[test]
fn test_symmetrical_moves_have_same_index() {
    // This test ensures that the move encoding is player-relative.
    // A standard pawn push for White (e2e4) should have the same index
    // as the equivalent pawn push for Black (e7e5).

    // --- Test White's Move ---
    let board_white_turn =
        Board::from_str("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1").unwrap();
    let move_white = ChessMove::from_str("e2e4").unwrap();
    let white_index = move_to_index(&move_white, Player::White);

    // --- Test Black's Move ---
    // We need a board where it's Black's turn to make the equivalent move.
    // This FEN is after White has played 1. d4.
    let board_black_turn =
        Board::from_str("rnbqkbnr/pppppppp/8/8/3P4/8/PPPP1PPP/RNBQKBNR b KQkq - 0 1").unwrap();
    let move_black = ChessMove::from_str("e7e5").unwrap();
    let black_index = move_to_index(&move_black, Player::Black);

    // --- Assertion ---
    // With the bug, these indices will be different. After the fix, they will be identical.
    assert_eq!(
        white_index, black_index,
        "Symmetrical moves e2e4 (white) and e7e5 (black) should have the same policy index.\n\
         White's move got index {} and Black's move got index {}.",
        white_index, black_index
    );
}

#[test]
fn test_symmetrical_castling_moves() {
    // This FEN allows castling for both sides
    let fen = "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1";

    // --- Test Kingside Castling (O-O) ---
    let board_white_turn = Board::from_str(fen).unwrap();
    let white_kingside_move = ChessMove::from_str("e1g1").unwrap();
    let white_kingside_index = move_to_index(&white_kingside_move, Player::White);

    let board_black_turn = Board::from_str(&fen.replace(" w ", " b ")).unwrap();
    let black_kingside_move = ChessMove::from_str("e8g8").unwrap();
    let black_kingside_index = move_to_index(&black_kingside_move, Player::Black);

    assert_eq!(
        white_kingside_index, black_kingside_index,
        "Kingside castling should have the same index for White (e1g1) and Black (e8g8)"
    );

    // --- Test Queenside Castling (O-O-O) ---
    let white_queenside_move = ChessMove::from_str("e1c1").unwrap();
    let white_queenside_index = move_to_index(&white_queenside_move, Player::White);

    let black_queenside_move = ChessMove::from_str("e8c8").unwrap();
    let black_queenside_index = move_to_index(&black_queenside_move, Player::Black);

    assert_eq!(
        white_queenside_index, black_queenside_index,
        "Queenside castling should have the same index for White (e1c1) and Black (e8c8)"
    );
}

#[test]
fn test_symmetrical_promotion_moves() {
    // --- Test Queen Promotion ---
    let board_white_promo = Board::from_str("k7/P7/8/8/8/8/8/K7 w - - 0 1").unwrap();
    let white_promo_q = ChessMove::from_str("a7a8q").unwrap();
    let white_promo_q_idx = move_to_index(&white_promo_q, Player::White);

    let board_black_promo = Board::from_str("k7/8/8/8/8/8/p7/K7 b - - 0 1").unwrap();
    let black_promo_q = ChessMove::from_str("a2a1q").unwrap();
    let black_promo_q_idx = move_to_index(&black_promo_q, Player::Black);

    assert_eq!(
        white_promo_q_idx, black_promo_q_idx,
        "Queen promotion should have the same index for White (a7a8q) and Black (a2a1q)"
    );

    // --- Test Rook Underpromotion ---
    let white_promo_r = ChessMove::from_str("a7a8r").unwrap();
    let white_promo_r_idx = move_to_index(&white_promo_r, Player::White);

    let black_promo_r = ChessMove::from_str("a2a1r").unwrap();
    let black_promo_r_idx = move_to_index(&black_promo_r, Player::Black);

    assert_eq!(
        white_promo_r_idx, black_promo_r_idx,
        "Rook underpromotion should have the same index for White (a7a8r) and Black (a2a1r)"
    );
}

#[test]
fn test_round_trip_queen_promotion() {
    // 1. Set up a board where a queen promotion is possible.
    let board = Board::from_str("rnbqkbnr/pPppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1").unwrap();
    let promotion_move = ChessMove::new(Square::B7, Square::A8, Some(Piece::Queen));
    let player = Player::White;

    // 2. Encode the move.
    let index = move_to_index(&promotion_move, player);

    // 3. Decode the index using the same board context.
    let decoded_move = index_to_move(index, &board).unwrap();

    // 4. Assert the decoded move is the same as the original.
    assert_eq!(
        promotion_move, decoded_move,
        "Failed to round-trip a queen promotion move."
    );
}

#[test]
fn test_round_trip_queen_move() {
    // 1. Set up a board with a queen move that uses the same squares.
    let board = Board::from_str("rQbqkbnr/p1ppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1").unwrap();
    let queen_move = ChessMove::new(Square::B8, Square::A8, None);
    let player = Player::White; // Still White's turn

    // 2. Encode the move.
    let index = move_to_index(&queen_move, player);

    // 3. Decode the index using this board context.
    let decoded_move = index_to_move(index, &board).unwrap();

    // 4. Assert the decoded move is the same as the original.
    assert_eq!(
        queen_move, decoded_move,
        "Failed to round-trip a regular queen move."
    );
}
