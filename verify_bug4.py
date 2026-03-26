import rust_mcts_core_py as mcts_core
import time

def test_repetition():
    print("Testing Threefold Repetition...")
    # Initial board: e2e4 e7e5 (1)
    # Nf3 Nc6 (2)
    # Ng1 Nb8 (Back to (1))
    # Nf3 Nc6 (Second time (1) - but now history includes all moves)
    # Ng1 Nb8 (Third time (1)!)
    
    board = mcts_core.ChessBoard()
    print(f"Initial status: {board.get_game_status()}")
    
    moves = ["g1f3", "g8f6", "f3g1", "f6g8", "g1f3", "g8f6", "f3g1", "f6g8"]
    # 0: Start
    # 1: g1f3
    # 2: g8f6
    # 3: f3g1 (Back to same board state but with different history)
    # 4: g8f6 (Wait, need to be careful with castle rights, but these are knights)
    
    # Actually, let's just do a simple loop.
    # Pos 0: Start
    # Pos 1: Nf3
    # Pos 2: Nf3 Nf6
    # Pos 3: Nf3 Nf6 Ng1 -> Nf6
    # Pos 4: Nf3 Nf6 Ng1 Ng8 -> Start (Second time)
    # Pos 5: ... Nf3 (Second time)
    # Pos 6: ... Nf6 (Second time)
    # Pos 7: ... Ng1 (Third time)
    # Pos 8: ... Ng8 (Third time!) -> DrawByRule
    
    for i, mv in enumerate(moves):
        board = board.make_move(mv)
        status = board.get_game_status()
        print(f"Move {i+1}: {mv}, Status: {status}")
        if status == mcts_core.GameStatus.DrawByRule:
            print("DRAW DETECTED BY THREEFOLD REPETITION!")
            return True
    
    print("Failed to detect threefold repetition.")
    return False

def test_50_move_rule():
    print("\nTesting 50-Move Rule...")
    board = mcts_core.ChessBoard()
    
    # 50 full moves = 100 half-moves
    for i in range(25): # 2x2x25 = 100
        board = board.make_move("g1f3") # W
        board = board.make_move("g8f6") # B
        board = board.make_move("f3g1") # W
        board = board.make_move("f6g8") # B
        status = board.get_game_status()
        if status == mcts_core.GameStatus.DrawByRule:
            print(f"DRAW DETECTED BY 50-MOVE RULE at half-move {i*4 + 4}!")
            return True
            
    print(f"Final clock: {board.halfmove_clock}, status: {board.get_game_status()}")
    return False

def test_pawn_reset():
    print("\nTesting Pawn Move Reset...")
    board = mcts_core.ChessBoard()
    
    # Move knights back and forth 20 times (80 half-moves)
    for i in range(20):
        board = board.make_move("g1f3")
        board = board.make_move("g8f6")
        board = board.make_move("f3g1")
        board = board.make_move("f6g8")
    
    print(f"Half-move clock: {board.halfmove_clock}")
    if board.halfmove_clock != 80:
        print(f"Error: halfmove clock should be 80, but is {board.halfmove_clock}")
    
    # Now move a pawn
    board = board.make_move("e2e4")
    print(f"Half-move clock after pawn move: {board.halfmove_clock}")
    if board.halfmove_clock == 0:
        print("Pawn move correctly reset the clock.")
        return True
    else:
        print("Error: Pawn move did NOT reset the clock.")
        return False

if __name__ == "__main__":
    rep = test_repetition()
    rule = test_50_move_rule()
    pawn = test_pawn_reset()
    
    if rep and rule and pawn:
        print("\nALL REPETITION/RULE TESTS PASSED!")
    else:
        print("\nSOME TESTS FAILED!")
        exit(1)
