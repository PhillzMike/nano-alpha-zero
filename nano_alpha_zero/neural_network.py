# alphazero_py/neural_network.py

import torch
import torch.nn as nn
import torch.nn.functional as F

# These constants must match the ones in your Rust code.
BOARD_SIZE = 8 * 8
NUM_INPUT_PLANES = 20
POLICY_SIZE = 4672

BITBOARD_WORDS = 14
MAX_MOVES = 500  # must match chess_board.rs (move-count plane is move_count / MAX_MOVES)


def expand_bitboards(bb):
    """Expand compact positions (N, 14) int64 into the (N, 20, 8, 8) float16 input planes.

    Inverse of PyChessBoard.to_bitboards, producing exactly what to_feature_planes_f16 does,
    so the actors can send ~112 bytes per position instead of 2.5 KB.
    """
    n = bb.shape[0]
    shifts = torch.arange(64, device=bb.device)
    bits = ((bb[:, :13, None] >> shifts) & 1).to(torch.float16)        # (N, 13, 64), square = rank*8+file
    misc = bb[:, 13]
    flag = lambda i: ((misc >> i) & 1).to(torch.float16)[:, None].expand(n, 64)
    scalar = lambda shift, denom: (((misc >> shift) & 0xFFFF).to(torch.float32) / denom).to(torch.float16)[:, None].expand(n, 64)
    planes = torch.cat([
        bits[:, :12],                                     # 0-11 pieces
        torch.stack([flag(0), flag(1), flag(2), flag(3)], 1),  # 12-15 castling
        bits[:, 12:13],                                   # 16 en passant
        flag(4)[:, None],                                 # 17 white to move
        scalar(16, MAX_MOVES)[:, None],                   # 18 move count
        scalar(32, 100.0)[:, None],                       # 19 halfmove clock
    ], dim=1)
    return planes.view(n, NUM_INPUT_PLANES, 8, 8)


class ResidualBlock(nn.Module):
    """
    A standard residual block used in ResNets.
    It contains two convolutional layers with batch normalization and ReLU activation.
    """
    def __init__(self, num_filters):
        super(ResidualBlock, self).__init__()
        self.conv1 = nn.Conv2d(num_filters, num_filters, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(num_filters)
        self.conv2 = nn.Conv2d(num_filters, num_filters, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(num_filters)

    def forward(self, x):
        residual = x
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out += residual # The skip connection
        out = F.relu(out)
        return out

class AlphaZeroNet(nn.Module):
    """
    The main neural network class, structured like the AlphaZero paper.
    It has a convolutional "body" that feeds into two "heads":
    1. A policy head that outputs move probabilities.
    2. A value head that outputs a single value for the board state.
    """
    def __init__(self, num_residual_blocks=10, num_filters=256):
        super(AlphaZeroNet, self).__init__()
        
        # --- The "Body" of the Network ---
        # Initial convolutional block
        self.initial_conv = nn.Conv2d(NUM_INPUT_PLANES, num_filters, kernel_size=3, stride=1, padding=1, bias=False)
        self.initial_bn = nn.BatchNorm2d(num_filters)
        
        # Stack of residual blocks
        self.residual_blocks = nn.ModuleList([ResidualBlock(num_filters) for _ in range(num_residual_blocks)])
        
        # --- The Policy Head ---
        self.policy_conv = nn.Conv2d(num_filters, 2, kernel_size=1, stride=1, bias=False)
        self.policy_bn = nn.BatchNorm2d(2)
        self.policy_fc = nn.Linear(2 * BOARD_SIZE, POLICY_SIZE)
        
        # --- The Value Head ---
        self.value_conv = nn.Conv2d(num_filters, 1, kernel_size=1, stride=1, bias=False)
        self.value_bn = nn.BatchNorm2d(1)
        self.value_fc1 = nn.Linear(1 * BOARD_SIZE, 256)
        self.value_fc2 = nn.Linear(256, 1)

    def forward(self, x, output_policy_in_prob=False):
        # Input x is expected to be of shape (batch_size, NUM_INPUT_PLANES, 8, 8)
        
        # Pass through the initial block
        out = F.relu(self.initial_bn(self.initial_conv(x)))
        
        # Pass through the residual blocks
        for block in self.residual_blocks:
            out = block(out)
            
        # --- Policy Head Forward Pass ---
        policy = F.relu(self.policy_bn(self.policy_conv(out)))
        policy = policy.view(policy.size(0), -1) # Flatten
        policy = F.log_softmax(self.policy_fc(policy), dim=1)

        if output_policy_in_prob:
            policy = torch.exp(policy)
        
        # --- Value Head Forward Pass ---
        value = F.relu(self.value_bn(self.value_conv(out)))
        value = value.view(value.size(0), -1) # Flatten
        value = F.relu(self.value_fc1(value))
        value = torch.tanh(self.value_fc2(value))
        
        return policy, value

if __name__ == '__main__':
    # Simple test to ensure the network can be created and run
    # This will only run if you execute `python alphazero_py/neural_network.py` directly
    
    # Check if a GPU is available
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    # Create the network and move it to the appropriate device
    net = AlphaZeroNet().to(device)
    
    # Create a dummy input tensor with the correct shape
    # (batch_size=2, channels=19, height=8, width=8)
    dummy_input = torch.randn(2, NUM_INPUT_PLANES, 8, 8).to(device)
    
    # Perform a forward pass
    net.eval() # Set the network to evaluation mode
    with torch.no_grad():
        policy_output, value_output = net(dummy_input)
    
    print("\n--- Network Test ---")
    print(f"Input shape: {dummy_input.shape}")
    print(f"Policy output shape: {policy_output.shape}") # Should be (2, 4672)
    print(f"Value output shape: {value_output.shape}")   # Should be (2, 1)
    print("Network test successful!")

