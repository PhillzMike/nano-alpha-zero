# alphazero_py/play.py
import torch
import numpy as np
import os
import time
import pygame
import chess
import chess.pgn

# --- Ensure the project root is in the path to find other modules ---
import sys
current_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.dirname(current_dir)
if parent_dir not in sys.path:
    sys.path.append(parent_dir)
# --- End path modification ---

from nano_alpha_zero.neural_network import AlphaZeroNet, NUM_INPUT_PLANES
from rust_mcts_core_py import MCTS, ChessBoard, GameStatus, POLICY_SIZE, get_move_uci_from_index

# --- GUI Constants ---
SCREEN_WIDTH, SCREEN_HEIGHT = 640, 640
SQUARE_SIZE = SCREEN_WIDTH // 8
BOARD_SIZE = 8
LIGHT_SQUARE = (240, 217, 181)
DARK_SQUARE = (181, 136, 99)
HIGHLIGHT_COLOR = (255, 255, 51, 150) # Yellow with transparency
FONT_COLOR = (0, 0, 0)

PIECE_UNICODE = {
    'P': '♙', 'N': '♘', 'B': '♗', 'R': '♖', 'Q': '♕', 'K': '♔',
    'p': '♟', 'n': '♞', 'b': '♝', 'r': '♜', 'q': '♛', 'k': '♚'
}

torch.set_float32_matmul_precision('high')
torch.backends.cudnn.benchmark = True
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# --- Agent Configurations ---
AI_AGENT_CONFIGS = {
     "prod_d6f64_v1": {
        "model_path": "./checkpoints/prod-d6f64-v1/model_2200000.pt",
        "num_simulations": 800,
        "num_filters": 64,
        "num_residual_blocks": 6,
        "mcts_args": {
            "c_puct": 1.41,
            "dirichlet_epsilon": 0.0,
            "dirichlet_alpha": 0.3,
            "use_gumbel": False,
            "c_visit": 50.0,
            "c_scale": 0.1,
        },
        "display_name": "Prod d6f64 v1 (step 2200000, 800 sims)"
    },
     "prod_d6f64_v1_deep": {
        "model_path": "./checkpoints/prod-d6f64-v1/model_1400000.pt",
        "num_simulations": 800,
        "num_filters": 64,
        "num_residual_blocks": 6,
        "mcts_args": {
            "c_puct": 1.41,
            "dirichlet_epsilon": 0.0,
            "dirichlet_alpha": 0.3,
            "use_gumbel": False,
            "c_visit": 50.0,
            "c_scale": 0.1,
        },
        "display_name": "Prod d6f64 v1 (step 1400000, 800 sims)"
    },
    "prod_d6f64_latest": {
        "model_path": "./checkpoints/prod-d6f64/model_936850.pt",
        "num_simulations": 800,
        "num_filters": 64,
        "num_residual_blocks": 6,
        "mcts_args": {
            "c_puct": 1.41,
            "dirichlet_epsilon": 0.0,
            "dirichlet_alpha": 0.3,
            "use_gumbel": True,
            "c_visit": 50.0,
            "c_scale": 0.1,
        },
        "display_name": "Prod d6f64 (step 936850, 800 sims)"
    },
    "prod_d6f64_deep_search": {
        "model_path": "./checkpoints/prod-d6f64/model_936850.pt",
        "num_simulations": 50000,
        "num_filters": 64,
        "num_residual_blocks": 6,
        "mcts_args": {
            "c_puct": 1.41,
            "dirichlet_epsilon": 0.0,
            "dirichlet_alpha": 0.3,
            "use_gumbel": True,
            "c_visit": 50.0,
            "c_scale": 0.1,
        },
        "display_name": "Prod d6f64 (step 936850, 50000 sims)"
    },
    "AlphaZero_test_sims": {
        "model_path": "./checkpoints/random.pth",
        "num_simulations": 10000,
        "mcts_args": {
            "c_puct": 4,
            "dirichlet_epsilon": 0.0,
            "dirichlet_alpha": 0.3
        },
        "display_name": "AlphaZero (test sims)"
    },
    "AlphaZero_supervised_high_sims": {
        "model_path": "./checkpoints/supervised_model_from_h5.pth",
        "num_simulations": 20000,
        "mcts_args": {
            "c_puct": 1.41,
            "dirichlet_epsilon": 0.0,
            "dirichlet_alpha": 0.3
        },
        "display_name": "AlphaZero (supervised high sims)"
    },
    "AlphaZero_supervised_low_sims": {
        "model_path": "./checkpoints/supervised_model_from_h5.pth",
        "num_simulations": 5000,
        "mcts_args": {
            "c_puct": 1.41,
            "dirichlet_epsilon": 0.0,
            "dirichlet_alpha": 0.3
        },
        "display_name": "AlphaZero (supervised low sims)"
    },
    "AlphaZero_800_sims": {
        "model_path": "./checkpoints/second.pth",
        "num_simulations": 800,
        "mcts_args": {
            "c_puct": 1.41,
            "dirichlet_epsilon": 0.0,
            "dirichlet_alpha": 0.3
        },
        "display_name": "AlphaZero (800 sims)"
    },
    "AlphaZero_200_sims_explore": {
        "model_path": "./checkpoints/second.pth",
        "num_simulations": 5000,
        "mcts_args": {
            "c_puct": 1.41,
            "dirichlet_epsilon": 0.25,
            "dirichlet_alpha": 0.3
        },
        "display_name": "AlphaZero (5000 sims)"
    },
    "AlphaZero_1600_sims": {
        "model_path": "./checkpoints/training_state.pth",
        "num_simulations": 10000,
        "mcts_args": {
            "c_puct": 1.41,
            "dirichlet_epsilon": 0.25,
            "dirichlet_alpha": 0.3
        },
        "display_name": "AlphaZero - First (1000 sims)"
    },
}
class HumanPlayer:
    """
    A player class that gets its move from GUI interaction.
    """
    def __init__(self, name="Human"):
        self.name = name

    def get_action(self, board, selected_square=None, target_square=None):
        """ This method is a placeholder to maintain a consistent player interface. """
        return None

class AIPlayer:
    """
    An AI player that uses MCTS and a trained neural network.
    """
    def __init__(self, config, device=None):
        self.device = device if device else torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print(f"Initializing AI Player '{config.get('display_name', 'AI')}' on device: {self.device}")

        num_filters = config.get("num_filters", 256)
        num_residual_blocks = config.get("num_residual_blocks", 10)
        self.net = AlphaZeroNet(num_residual_blocks=num_residual_blocks, num_filters=num_filters)
        self.net.to(self.device)
        self.net = torch.compile(self.net, mode="max-autotune")
        
        model_path = config["model_path"]
        if os.path.exists(model_path):
            try:
                # Handle both checkpoint formats (from self-play and supervised)
                checkpoint = torch.load(model_path, map_location=self.device)
                if 'model_state_dict' in checkpoint:
                    self.net.load_state_dict(checkpoint['model_state_dict'])
                else:
                    self.net.load_state_dict(checkpoint)
                print(f"Model weights loaded from {model_path}")
            except Exception as e:
                print(f"ERROR loading model weights from {model_path}: {e}. Using random weights.")
        else:
            print(f"WARNING: Model file not found at {model_path}. Using random initial weights.")
        self.net.eval()

        self.nn_evaluator = NNEvaluator(self.net, self.device)
        self.mcts = MCTS(**config["mcts_args"])
        self.mcts_simulations = config["num_simulations"]
        self.name = config.get('display_name', f"AlphaZero (sims={self.mcts_simulations})")

    def get_action(self, board, temp=0):
        print(f"\n{self.name} is thinking...")

        # MCTS search to get the final, improved policy
        policies, actions = self.mcts.search_with_actions([board], self.mcts_simulations, self.nn_evaluator)
        policy = policies[0]
        search_move = get_move_uci_from_index(board, int(actions[0]))
        
        # Get the raw NN output for inspection
        arr = np.array([board.to_feature_planes()], dtype=np.float32)
        nn_policy, value = self.nn_evaluator(arr.reshape(1, -1, 8, 8))
        nn_policy = nn_policy[0] # Get the first (and only) policy from the batch

        print(f"Board value from {self.name}'s perspective: {value[0][0]:.4f}")

        # --- Display Top 5 Moves from the MCTS Policy (After Search) ---
        mcts_move_probs = []
        for i, p in enumerate(policy):
            if p > 1e-4:
                move = get_move_uci_from_index(board, i)
                if move:
                    mcts_move_probs.append((move, p))
        mcts_move_probs.sort(key=lambda x: x[1], reverse=True)

        print("Top 5 moves from policy (after MCTS):")
        for i, (move, prob) in enumerate(mcts_move_probs):
            if i >= 5: break
            print(f"  {i+1}. {move}: {prob:.4f}")
        print("-"*20)

        # --- FIXED: Normalize and Display Top 5 Moves from the Raw Neural Network ---
        legal_moves = set(board.get_legal_moves())
        
        # Create a mask for legal moves
        legal_mask = np.zeros_like(nn_policy)
        legal_indices = []
        for move in legal_moves:
            # This is a simplified way to get indices; a direct mapping would be faster
            for i in range(POLICY_SIZE):
                if get_move_uci_from_index(board, i) == move:
                    legal_indices.append(i)
                    break
        
        legal_mask[legal_indices] = 1.0
        
        # Apply the mask and re-normalize the probabilities
        masked_nn_policy = nn_policy * legal_mask
        policy_sum = np.sum(masked_nn_policy)
        if policy_sum > 0:
            normalized_nn_policy = masked_nn_policy / policy_sum
        else:
            normalized_nn_policy = masked_nn_policy # Avoid division by zero

        nn_move_probs = []
        for i, p in enumerate(normalized_nn_policy):
            if p > 1e-4:
                move = get_move_uci_from_index(board, i)
                if move:
                    nn_move_probs.append((move, p))
        nn_move_probs.sort(key=lambda x: x[1], reverse=True)

        print("Top 5 moves from neural network (normalized):")
        for i, (move, prob) in enumerate(nn_move_probs):
            if i >= 5: break
            print(f"  {i+1}. {move}: {prob:.4f}")
        print("-"*20)
        # --- END FIX ---

        # Determine the final move based on the MCTS policy
        move_uci = None
        if temp == 0:
            # The move chosen by the search (sequential-halving winner for Gumbel,
            # most visited for PUCT).
            move_uci = search_move
        else:
            # Sample from the MCTS policy for exploration
            valid_indices = [i for i, _ in mcts_move_probs]
            valid_probs = [p for _, p in mcts_move_probs]
            # Re-normalize just in case of floating point inaccuracies
            valid_probs /= np.sum(valid_probs)
            sampled_move = np.random.choice(valid_indices, p=valid_probs)
            move_uci = sampled_move
            
        if move_uci is None:
             print("CRITICAL: MCTS did not return a valid move. Falling back to first legal move.")
             return board.get_legal_moves()[0] if legal_moves else None

        return move_uci

class NNEvaluator:
    """Evaluator for the Rust MCTS, which writes features into `features_view` and
    calls with the batch size. Can also be called directly with a feature array."""
    def __init__(self, model, device, capacity=1):
        self.model = model
        self.device = device
        self.use_amp_inference = (device.type == 'cuda' and torch.cuda.is_bf16_supported())
        self.features_view = np.zeros((capacity, NUM_INPUT_PLANES, 8, 8), dtype=np.float16)

    def __call__(self, board_features_batch):
        if isinstance(board_features_batch, (int, np.integer)):
            board_features_batch = self.features_view[:board_features_batch].astype(np.float32)
        tensor_batch = torch.from_numpy(board_features_batch).to(self.device)
        with torch.no_grad(), torch.autocast(device_type=self.device.type, dtype=torch.bfloat16, enabled=self.use_amp_inference):
            policy_logits, value = self.model(tensor_batch)
        policy = torch.exp(policy_logits)

        policy = policy.cpu()
        value = value.cpu()

        policy = policy.to(torch.float16)
        value = value.to(torch.float32)

        return policy.numpy(), value.numpy()

def draw_board(screen):
    for row in range(BOARD_SIZE):
        for col in range(BOARD_SIZE):
            color = LIGHT_SQUARE if (row + col) % 2 == 0 else DARK_SQUARE
            pygame.draw.rect(screen, color, (col * SQUARE_SIZE, row * SQUARE_SIZE, SQUARE_SIZE, SQUARE_SIZE))

def draw_pieces(screen, font, board):
    fen_parts = board.fen.split(' ')
    board_fen = fen_parts[0]
    
    for r, row_str in enumerate(board_fen.split('/')):
        c = 0
        for char in row_str:
            if char.isdigit():
                c += int(char)
            else:
                piece_surface = font.render(PIECE_UNICODE[char], True, FONT_COLOR)
                rect = piece_surface.get_rect(center=(c * SQUARE_SIZE + SQUARE_SIZE // 2, r * SQUARE_SIZE + SQUARE_SIZE // 2))
                screen.blit(piece_surface, rect)
                c += 1

def get_square_from_pos(pos):
    x, y = pos
    row = y // SQUARE_SIZE
    col = x // SQUARE_SIZE
    return row, col

def play_game(player1, player2, num_games=1, start_fen=None):
    pygame.init()
    screen = pygame.display.set_mode((SCREEN_WIDTH, SCREEN_HEIGHT))
    pygame.display.set_caption("AlphaZero Chess")
    font = pygame.font.SysFont("dejavusans", 60)
    clock = pygame.time.Clock()
    
    is_human_playing = isinstance(player1, HumanPlayer) or isinstance(player2, HumanPlayer)
    stats = {'White Wins': 0, 'Black Wins': 0, 'Draws': 0}
    
    for game_num in range(1, num_games + 1):
        if num_games > 1:
            print(f"\n--- Starting Game {game_num} of {num_games} ---")

        try:
            board = ChessBoard(fen=start_fen) if start_fen else ChessBoard()
            pgn_board = chess.Board(start_fen) if start_fen else chess.Board()
        except Exception as e:
            print(f"Error loading FEN: {e}. Starting from the default position.")
            board = ChessBoard()
            pgn_board = chess.Board()

        players = { "White": player1, "Black": player2 }
        turn = "White" if pgn_board.turn == chess.WHITE else "Black"
        running = True
        selected_square = None
        half_move_count = 0
        TEMP_HALFMOVES = 0  # Use temperature sampling for first 10 full moves

        while running:
            current_player = players[turn]
            
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    running = False
                    num_games = game_num 
                    
                if isinstance(current_player, HumanPlayer) and event.type == pygame.MOUSEBUTTONDOWN:
                    pos = pygame.mouse.get_pos()
                    row, col = get_square_from_pos(pos)

                    if selected_square is None:
                        selected_square = (row, col)
                    else:
                        target_square = (row, col)
                        source_alg = f"{chr(ord('a') + selected_square[1])}{8 - selected_square[0]}"
                        dest_alg = f"{chr(ord('a') + target_square[1])}{8 - target_square[0]}"
                        
                        piece = pgn_board.piece_at(chess.SQUARE_NAMES.index(source_alg))
                        move_uci = f"{source_alg}{dest_alg}"
                        if piece and piece.piece_type == chess.PAWN and (dest_alg[1] == '8' or dest_alg[1] == '1'):
                            move_uci += "q"
                        
                        if move_uci in board.get_legal_moves():
                            board = board.make_move(move_uci)
                            pgn_board.push_uci(move_uci)
                            turn = "Black" if turn == "White" else "White"
                            half_move_count += 1
                        selected_square = None
            
            if not running: break

            if isinstance(current_player, AIPlayer) and board.get_game_status() == GameStatus.Ongoing:
                draw_board(screen)
                draw_pieces(screen, font, board)
                pygame.display.set_caption(f"AlphaZero Chess - {current_player.name} is thinking...")
                pygame.display.flip()

                start_time = time.time()
                temp = 1.0 if half_move_count < TEMP_HALFMOVES else 0.0
                move_uci = current_player.get_action(board, temp=temp)
                end_time = time.time()
                
                if move_uci:
                    # print(f"{current_player.name} chooses: {move_uci} (took {end_time - start_time:.2f}s)")
                    board = board.make_move(move_uci)
                    pgn_board.push_uci(move_uci)
                    turn = "Black" if turn == "White" else "White"
                    half_move_count += 1
                else:
                    print("AI failed to find a move.")
                    running = False

            draw_board(screen)
            if selected_square:
                s = pygame.Surface((SQUARE_SIZE, SQUARE_SIZE), pygame.SRCALPHA)
                s.fill(HIGHLIGHT_COLOR)
                screen.blit(s, (selected_square[1] * SQUARE_SIZE, selected_square[0] * SQUARE_SIZE))
            draw_pieces(screen, font, board)
            pygame.display.set_caption(f"AlphaZero Chess - {turn}'s Turn ({players[turn].name})")
            pygame.display.flip()
            
            game_status = board.get_game_status()
            if game_status != GameStatus.Ongoing:
                winner_color = None
                result_str = ""
                if game_status == GameStatus.Checkmate:
                    winner_color = "Black" if turn == "White" else "White"
                    result_str = "1-0" if winner_color == "White" else "0-1"
                    stats[f"{winner_color} Wins"] += 1
                else:
                    result_str = "1/2-1/2"
                    stats['Draws'] += 1
                
                print("\n" + "="*20)
                print(f"GAME {game_num} OVER: {game_status}")
                if winner_color: print(f"Winner: {winner_color} ({players[winner_color].name})")
                else: print("Result is a draw.")
                pygame.display.set_caption(f"Game Over - {game_status}")
                
                game = chess.pgn.Game()
                game.headers["Event"] = "AlphaZero Play Game"
                game.headers["Site"] = "Local"
                game.headers["Date"] = time.strftime("%Y.%m.%d")
                game.headers["Round"] = str(game_num)
                game.headers["White"] = player1.name
                game.headers["Black"] = player2.name
                game.headers["Result"] = result_str

                node = game.root()
                for move in pgn_board.move_stack:
                    node = node.add_main_variation(move)
                
                print("\n" + "="*20)
                print("PGN of the game:")
                print(game)
                print("="*20 + "\n")

                if num_games > 1:
                    print("Current Score:")
                    print(f"  {player1.name} (W): {stats['White Wins']} | {player2.name} (B): {stats['Black Wins']} | Draws: {stats['Draws']}")

                time.sleep(3)
                running = False
                
            clock.tick(60)

    print("\n--- Final Results ---")
    print(f"  {player1.name} (White) Wins: {stats['White Wins']}")
    print(f"  {player2.name} (Black) Wins: {stats['Black Wins']}")
    print(f"  Draws: {stats['Draws']}")
    
    if is_human_playing:
        print("\nClose the game window to exit.")
        wait_for_quit = True
        while wait_for_quit:
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    wait_for_quit = False
    
    pygame.quit()

def configure_player(player_color):
    """
    Presents a menu to the user to select the controller for a player.
    """
    print(f"\n--- Configure {player_color} Player ---")
    player_options = { "1": "Human" }
    
    config_keys = list(AI_AGENT_CONFIGS.keys())
    for i, key in enumerate(config_keys):
        player_options[str(i + 2)] = AI_AGENT_CONFIGS[key]['display_name']

    while True:
        print(f"Choose type for {player_color}:")
        for key, value in player_options.items():
            print(f"  ({key}) {value}")
        
        choice = input("Enter choice: ").strip()

        if choice == "1":
            return HumanPlayer(name=f"Human ({player_color})")
        elif choice in player_options:
            try:
                config_idx = int(choice) - 2
                if 0 <= config_idx < len(config_keys):
                    selected_key = config_keys[config_idx]
                    config = AI_AGENT_CONFIGS[selected_key]
                    print(f"Selected: {config['display_name']}")
                    return AIPlayer(config, device=DEVICE)
                else:
                    print("Invalid choice.")
            except (ValueError, IndexError):
                print("Invalid input. Please enter a valid number.")
        else:
            print("Invalid choice. Please try again.")

def main():
    print("--- AlphaZero Chess Play ---")
    
    player_white = configure_player("White")
    player_black = configure_player("Black")

    start_fen = None
    fen_choice = input("\nStart from a custom FEN? (y/n, default: n): ").strip().lower()
    if fen_choice == 'y':
        while True:
            fen_input = input("Enter FEN string: ").strip()
            try:
                # Validate the FEN using the python-chess library
                chess.Board(fen_input)
                start_fen = fen_input
                print("FEN accepted.")
                break
            except ValueError:
                print("Invalid FEN string. Please try again or press Ctrl+C to exit.")

    num_games = 1
    if not (isinstance(player_white, HumanPlayer) or isinstance(player_black, HumanPlayer)):
        try:
            num_games_str = input("\nAI vs AI selected. How many games should they play? (default: 2): ").strip()
            num_games = int(num_games_str) if num_games_str else 2
        except ValueError:
            print("Invalid number, defaulting to 2 games.")
            num_games = 2
    
    play_game(player_white, player_black, num_games, start_fen=start_fen)


if __name__ == "__main__":
    main()
