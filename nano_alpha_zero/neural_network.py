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


def canonicalize(x):
    """Mirror the ranks when Black is to move, so the board is always seen from the mover's side.

    The input planes are already mover-relative in piece colour (planes 0-5 are the mover's) but not
    in geometry, while the move encoding mirrors Black's moves. Per-square policy heads (conv,
    transformer) need both in the same frame. Plane 17 is 1 when White is to move.
    """
    white = x[:, 17:18, :1, :1] > 0.5
    return torch.where(white, x, x.flip(2))


class SqueezeExcitation(nn.Module):
    """Leela-style SE: global-average-pool the board, then a per-channel scale and bias.
    Gives every block a summary of the whole board in one step."""
    def __init__(self, num_filters, ratio=4):
        super().__init__()
        self.fc1 = nn.Linear(num_filters, num_filters // ratio)
        self.fc2 = nn.Linear(num_filters // ratio, 2 * num_filters)

    def forward(self, x):
        w, b = self.fc2(F.relu(self.fc1(x.mean((2, 3))))).chunk(2, dim=1)
        return x * torch.sigmoid(w)[..., None, None] + b[..., None, None]


class ResidualBlock(nn.Module):
    """
    A standard residual block used in ResNets.
    It contains two convolutional layers with batch normalization and ReLU activation,
    optionally followed by squeeze-excitation before the skip connection.
    """
    def __init__(self, num_filters, se=False):
        super(ResidualBlock, self).__init__()
        self.conv1 = nn.Conv2d(num_filters, num_filters, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(num_filters)
        self.conv2 = nn.Conv2d(num_filters, num_filters, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(num_filters)
        self.se = SqueezeExcitation(num_filters) if se else None

    def forward(self, x):
        residual = x
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        if self.se is not None:
            out = self.se(out)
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
    def __init__(self, num_residual_blocks=10, num_filters=256, se=False, policy_head="fc",
                 policy_channels=2, value_channels=1):
        super(AlphaZeroNet, self).__init__()
        self.policy_head = policy_head
        # The conv head predicts each from-square's moves at that square, so it needs the board in
        # the move encoding's frame. The fc head (and old checkpoints) keep the raw orientation.
        self.canonical = policy_head == "conv"
        
        # --- The "Body" of the Network ---
        # Initial convolutional block
        self.initial_conv = nn.Conv2d(NUM_INPUT_PLANES, num_filters, kernel_size=3, stride=1, padding=1, bias=False)
        self.initial_bn = nn.BatchNorm2d(num_filters)
        
        # Stack of residual blocks
        self.residual_blocks = nn.ModuleList([ResidualBlock(num_filters, se) for _ in range(num_residual_blocks)])
        
        # --- The Policy Head ---
        if policy_head == "conv":
            # AlphaZero-style: 73 move planes per from-square, matching the move encoding
            # (index = from_square * 73 + plane, from_square = rank * 8 + file).
            self.policy_conv = nn.Conv2d(num_filters, num_filters, kernel_size=3, stride=1, padding=1, bias=False)
            self.policy_bn = nn.BatchNorm2d(num_filters)
            self.policy_out = nn.Conv2d(num_filters, POLICY_SIZE // BOARD_SIZE, kernel_size=1)
        else:
            self.policy_conv = nn.Conv2d(num_filters, policy_channels, kernel_size=1, stride=1, bias=False)
            self.policy_bn = nn.BatchNorm2d(policy_channels)
            self.policy_fc = nn.Linear(policy_channels * BOARD_SIZE, POLICY_SIZE)
        
        # --- The Value Head ---
        self.value_conv = nn.Conv2d(num_filters, value_channels, kernel_size=1, stride=1, bias=False)
        self.value_bn = nn.BatchNorm2d(value_channels)
        self.value_fc1 = nn.Linear(value_channels * BOARD_SIZE, 256)
        self.value_fc2 = nn.Linear(256, 1)

    def forward(self, x, output_policy_in_prob=False):
        # Input x is expected to be of shape (batch_size, NUM_INPUT_PLANES, 8, 8)
        
        if self.canonical:
            x = canonicalize(x)
        # Pass through the initial block
        out = F.relu(self.initial_bn(self.initial_conv(x)))
        
        # Pass through the residual blocks
        for block in self.residual_blocks:
            out = block(out)
            
        # --- Policy Head Forward Pass ---
        policy = F.relu(self.policy_bn(self.policy_conv(out)))
        if self.policy_head == "conv":
            policy = self.policy_out(policy).permute(0, 2, 3, 1).reshape(policy.size(0), -1)
        else:
            policy = self.policy_fc(policy.reshape(policy.size(0), -1))
        policy = F.log_softmax(policy, dim=1)

        if output_policy_in_prob:
            policy = torch.exp(policy)
        
        # --- Value Head Forward Pass ---
        value = F.relu(self.value_bn(self.value_conv(out)))
        value = value.view(value.size(0), -1) # Flatten
        value = F.relu(self.value_fc1(value))
        value = torch.tanh(self.value_fc2(value))
        
        return policy, value

class TransformerNet(nn.Module):
    """Encoder-only transformer over the 64 squares (token = rank * 8 + file).
    Policy: 73 move-plane logits per square token, the same layout as the conv policy head."""
    def __init__(self, layers=8, dim=128, heads=8, ff_mult=4):
        super().__init__()
        self.embed = nn.Linear(NUM_INPUT_PLANES, dim)
        self.pos = nn.Parameter(torch.zeros(1, BOARD_SIZE, dim))
        layer = nn.TransformerEncoderLayer(dim, heads, ff_mult * dim, dropout=0.0, activation="gelu",
                                           batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(dim)
        self.policy_out = nn.Linear(dim, POLICY_SIZE // BOARD_SIZE)
        self.value_proj = nn.Linear(dim, 32)
        self.value_fc1 = nn.Linear(32 * BOARD_SIZE, 256)
        self.value_fc2 = nn.Linear(256, 1)

    def forward(self, x, output_policy_in_prob=False):
        h = self.embed(canonicalize(x).flatten(2).transpose(1, 2)) + self.pos
        h = self.norm(self.encoder(h))
        policy = F.log_softmax(self.policy_out(h).reshape(h.size(0), -1), dim=1)
        if output_policy_in_prob:
            policy = torch.exp(policy)
        value = F.gelu(self.value_proj(h)).reshape(h.size(0), -1)
        value = torch.tanh(self.value_fc2(F.gelu(self.value_fc1(value))))
        return policy, value


ARCH_KEYS = ("arch", "num_residual_blocks", "num_filters", "se", "policy_head", "policy_channels",
             "value_channels", "tf_layers", "tf_dim", "tf_heads")


def build_net(config):
    """Network described by a training config (missing keys mean the original 6x64-style ResNet)."""
    if config.get("arch", "resnet") == "transformer":
        return TransformerNet(config.get("tf_layers", 8), config.get("tf_dim", 128), config.get("tf_heads", 8))
    return AlphaZeroNet(num_residual_blocks=config["num_residual_blocks"], num_filters=config["num_filters"],
                        se=config.get("se", False), policy_head=config.get("policy_head", "fc"),
                        policy_channels=config.get("policy_channels", 2), value_channels=config.get("value_channels", 1))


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

