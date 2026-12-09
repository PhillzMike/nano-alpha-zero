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


def expand_bitboards(bb, dtype=torch.float16, shifts=None):
    """Expand compact positions (N, 14) int64 into the (N, 20, 8, 8) input planes.

    Inverse of PyChessBoard.to_bitboards, producing exactly what to_feature_planes_f16 does,
    so the actors can send ~112 bytes per position instead of 2.5 KB.
    """
    n = bb.shape[0]
    if shifts is None:
        shifts = torch.arange(64, device=bb.device)
    bits = ((bb[:, :13, None] >> shifts) & 1).to(dtype)        # (N, 13, 64), square = rank*8+file
    misc = bb[:, 13]
    f0 = ((misc >> 0) & 1).to(dtype)[:, None].expand(n, 64)
    f1 = ((misc >> 1) & 1).to(dtype)[:, None].expand(n, 64)
    f2 = ((misc >> 2) & 1).to(dtype)[:, None].expand(n, 64)
    f3 = ((misc >> 3) & 1).to(dtype)[:, None].expand(n, 64)
    f4 = ((misc >> 4) & 1).to(dtype)[:, None].expand(n, 64)
    mc = (((misc >> 16) & 0xFFFF).to(torch.float32) * (1.0 / MAX_MOVES)).to(dtype)[:, None].expand(n, 64)
    hm = (((misc >> 32) & 0xFFFF).to(torch.float32) * (1.0 / 100.0)).to(dtype)[:, None].expand(n, 64)
    planes = torch.cat([
        bits[:, :12],                                     # 0-11 pieces
        torch.stack([f0, f1, f2, f3], 1),                 # 12-15 castling
        bits[:, 12:13],                                   # 16 en passant
        f4[:, None],                                      # 17 white to move
        mc[:, None],                                      # 18 move count
        hm[:, None],                                      # 19 halfmove clock
    ], dim=1)
    return planes.view(n, NUM_INPUT_PLANES, 8, 8)


try:
    import triton
    import triton.language as tl

    @triton.jit
    def _expand_bitboards_kernel(
        bb_ptr,
        out_ptr,
        n_pos,
        stride_n,
        stride_c,
        stride_sq,
        INV_MAX_MOVES: tl.constexpr,
        INV_HMC: tl.constexpr,
    ):
        pid = tl.program_id(0)
        if pid >= n_pos:
            return
        sq = tl.arange(0, 64)
        bb_base = bb_ptr + pid * 14
        out_base = out_ptr + pid * stride_n

        for p in tl.static_range(12):
            word = tl.load(bb_base + p)
            tl.store(out_base + p * stride_c + sq * stride_sq, (word >> sq) & 1)

        misc = tl.load(bb_base + 13)
        for k in tl.static_range(4):
            f = (misc >> k) & 1
            tl.store(out_base + (12 + k) * stride_c + sq * stride_sq, tl.full((64,), f, tl.int64))

        ep = tl.load(bb_base + 12)
        tl.store(out_base + 16 * stride_c + sq * stride_sq, (ep >> sq) & 1)

        wtm = (misc >> 4) & 1
        tl.store(out_base + 17 * stride_c + sq * stride_sq, tl.full((64,), wtm, tl.int64))

        mc = ((misc >> 16) & 0xFFFF).to(tl.float32) * INV_MAX_MOVES
        tl.store(out_base + 18 * stride_c + sq * stride_sq, tl.full((64,), mc, tl.float32))

        hm = ((misc >> 32) & 0xFFFF).to(tl.float32) * INV_HMC
        tl.store(out_base + 19 * stride_c + sq * stride_sq, tl.full((64,), hm, tl.float32))

    _HAS_TRITON = True
except ImportError:
    _HAS_TRITON = False


def expand_bitboards_into(bb, out):
    """Zero-allocation bitboard->planes expansion directly into preallocated `out` (N, 20, 8, 8).

    Uses a single fused Triton kernel on CUDA (supports both NCHW and channels_last NHWC,
    and float16/bfloat16/float32, without touching torch.compile/Dynamo so it is thread-safe).
    """
    if _HAS_TRITON and bb.is_cuda and out.is_cuda:
        n = bb.shape[0]
        stride_n, stride_c, stride_h, stride_w = out.stride()
        if stride_h == 8 * stride_w:
            _expand_bitboards_kernel[(n,)](
                bb,
                out,
                n,
                stride_n,
                stride_c,
                stride_w,
                INV_MAX_MOVES=1.0 / MAX_MOVES,
                INV_HMC=1.0 / 100.0,
                num_warps=2,
            )
            return out
    out.copy_(expand_bitboards(bb, dtype=out.dtype))
    return out


def make_bitboard_expander(device, dtype=torch.float16, channels_last=False):
    """Returns a fast GPU bitboard->planes expander (fused Triton kernel on CUDA)."""
    shifts = torch.arange(64, device=device)

    def _expand(bb):
        if _HAS_TRITON and bb.is_cuda:
            out = torch.empty(bb.shape[0], NUM_INPUT_PLANES, 8, 8, dtype=dtype, device=bb.device)
            if channels_last:
                out = out.to(memory_format=torch.channels_last)
            return expand_bitboards_into(bb, out)
        out = expand_bitboards(bb, dtype=dtype, shifts=shifts)
        if channels_last:
            return out.to(memory_format=torch.channels_last)
        return out

    return _expand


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
    Gives every block a summary of the whole board in one step.

    `conv1x1=True` expresses the exact same math (same fc1/fc2 weights, 100% checkpoint
    compatible) via 4D AvgPool2d(8) + 1x1 Conv2d to avoid 4D<->2D layout reformats in TRT.
    """
    def __init__(self, num_filters, ratio=4, conv1x1=False):
        super().__init__()
        self.fc1 = nn.Linear(num_filters, num_filters // ratio)
        self.fc2 = nn.Linear(num_filters // ratio, 2 * num_filters)
        self.conv1x1 = conv1x1

    def forward(self, x):
        if self.conv1x1:
            s = F.avg_pool2d(x, kernel_size=8)
            s = F.relu(F.conv2d(s, self.fc1.weight[:, :, None, None], self.fc1.bias))
            w, b = F.conv2d(s, self.fc2.weight[:, :, None, None], self.fc2.bias).chunk(2, dim=1)
            return x * torch.sigmoid(w) + b
        w, b = self.fc2(F.relu(self.fc1(x.mean((2, 3))))).chunk(2, dim=1)
        return x * torch.sigmoid(w)[..., None, None] + b[..., None, None]


class ResidualBlock(nn.Module):
    """
    A standard residual block used in ResNets.
    It contains two convolutional layers with batch normalization and ReLU activation,
    optionally followed by squeeze-excitation before the skip connection, and optional
    QAT fake-quantization (FP8 E4M3FN or INT8) on the two 3x3 convolutions.
    """
    def __init__(self, num_filters, se=False, se_conv1x1=False, quant_mode="none",
                 weight_per_channel=None):
        super(ResidualBlock, self).__init__()
        self.conv1 = nn.Conv2d(num_filters, num_filters, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(num_filters)
        self.conv2 = nn.Conv2d(num_filters, num_filters, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(num_filters)
        self.se = SqueezeExcitation(num_filters, conv1x1=se_conv1x1) if se else None
        self.quant_mode = quant_mode or "none"
        self.weight_per_channel = (self.quant_mode == "int8") if weight_per_channel is None else bool(weight_per_channel)
        if self.quant_mode != "none":
            from .quantization import ActFakeQuant
            self.act_q1 = ActFakeQuant(self.quant_mode)
            self.act_q2 = ActFakeQuant(self.quant_mode)
        else:
            self.act_q1 = None
            self.act_q2 = None

    def forward(self, x):
        residual = x
        if self.quant_mode != "none":
            from .quantization import fake_quant_weight
            x_q = self.act_q1(x)
            w1_q = fake_quant_weight(self.conv1.weight, self.quant_mode, per_channel=self.weight_per_channel)
            out = F.relu(self.bn1(F.conv2d(x_q, w1_q, self.conv1.bias, padding=1)))
            out_q = self.act_q2(out)
            w2_q = fake_quant_weight(self.conv2.weight, self.quant_mode, per_channel=self.weight_per_channel)
            out = self.bn2(F.conv2d(out_q, w2_q, self.conv2.bias, padding=1))
        else:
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
                 policy_channels=2, value_channels=1, se_every=1, se_blocks=None,
                 se_conv1x1=False, quant_mode="none", quant_weight_per_channel=None):
        super(AlphaZeroNet, self).__init__()
        self.policy_head = policy_head
        # The conv head predicts each from-square's moves at that square, so it needs the board in
        # the move encoding's frame. The fc head (and old checkpoints) keep the raw orientation.
        self.canonical = policy_head == "conv"
        self.quant_mode = quant_mode or "none"
        self.se_every = max(1, int(se_every))
        self.se_conv1x1 = bool(se_conv1x1)

        # --- The "Body" of the Network ---
        # Initial convolutional block
        self.initial_conv = nn.Conv2d(NUM_INPUT_PLANES, num_filters, kernel_size=3, stride=1, padding=1, bias=False)
        self.initial_bn = nn.BatchNorm2d(num_filters)

        # Stack of residual blocks
        if se_blocks is not None:
            se_set = set(se_blocks)
            block_has_se = [i in se_set for i in range(num_residual_blocks)]
        elif se:
            block_has_se = [((i + 1) % self.se_every == 0) for i in range(num_residual_blocks)]
        else:
            block_has_se = [False] * num_residual_blocks

        self.residual_blocks = nn.ModuleList([
            ResidualBlock(
                num_filters,
                se=has_se,
                se_conv1x1=self.se_conv1x1,
                quant_mode=self.quant_mode,
                weight_per_channel=quant_weight_per_channel,
            )
            for has_se in block_has_se
        ])
        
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

    def forward(self, x, output_policy_in_prob=False, return_logits=False):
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
        if not return_logits:
            policy = F.softmax(policy, dim=1) if output_policy_in_prob else F.log_softmax(policy, dim=1)
        
        # --- Value Head Forward Pass ---
        value = F.relu(self.value_bn(self.value_conv(out)))
        value = value.reshape(value.size(0), -1) # Flatten (reshape supports channels_last)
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

    def forward(self, x, output_policy_in_prob=False, return_logits=False):
        h = self.embed(canonicalize(x).flatten(2).transpose(1, 2)) + self.pos
        h = self.norm(self.encoder(h))
        policy = self.policy_out(h).reshape(h.size(0), -1)
        if not return_logits:
            policy = F.softmax(policy, dim=1) if output_policy_in_prob else F.log_softmax(policy, dim=1)
        value = F.gelu(self.value_proj(h)).reshape(h.size(0), -1)
        value = torch.tanh(self.value_fc2(F.gelu(self.value_fc1(value))))
        return policy, value


ARCH_KEYS = ("arch", "num_residual_blocks", "num_filters", "se", "se_every", "se_conv1x1",
             "quant_mode", "quant_weight_per_channel", "policy_head", "policy_channels",
             "value_channels", "tf_layers", "tf_dim", "tf_heads")


def build_net(config):
    """Network described by a training config (missing keys mean the original 6x64-style ResNet)."""
    if config.get("arch", "resnet") == "transformer":
        return TransformerNet(config.get("tf_layers", 8), config.get("tf_dim", 128), config.get("tf_heads", 8))
    return AlphaZeroNet(
        num_residual_blocks=config["num_residual_blocks"],
        num_filters=config["num_filters"],
        se=config.get("se", False),
        se_every=config.get("se_every", 1),
        se_conv1x1=config.get("se_conv1x1", False),
        quant_mode=config.get("quant_mode", "none"),
        quant_weight_per_channel=config.get("quant_weight_per_channel"),
        policy_head=config.get("policy_head", "fc"),
        policy_channels=config.get("policy_channels", 2),
        value_channels=config.get("value_channels", 1),
    )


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

