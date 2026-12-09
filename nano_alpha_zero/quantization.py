"""Quantization-Aware Training (FP8 E4M3FN / INT8) and native ONNX Q/DQ export.

Keeps stem, Squeeze-Excitation, and policy/value heads in FP16/FP32 while quantizing
the 20 residual-body 3x3 convolutions (~94% of FLOPs) with analytic Conv+BN folding.
Zero external dependencies beyond torch and onnx; supports TensorRT OnnxParserRefitter.
"""
import io
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

FP8_MAX = 448.0
INT8_MAX = 127.0


def quant_max(mode: str) -> float:
    if mode == "fp8":
        return FP8_MAX
    if mode == "int8":
        return INT8_MAX
    raise ValueError(f"Unsupported quant mode: {mode!r}")


def _fake_quant_tensor(x: torch.Tensor, scale: torch.Tensor, mode: str) -> torch.Tensor:
    """Straight-through estimator (STE) symmetric fake-quantization for FP8 E4M3FN or INT8."""
    xf = x.float()
    if mode == "fp8":
        q = (xf / scale).clamp(-FP8_MAX, FP8_MAX).to(torch.float8_e4m3fn).to(torch.float32) * scale
    elif mode == "int8":
        q = (xf / scale).round().clamp(-INT8_MAX, INT8_MAX) * scale
    else:
        raise ValueError(f"Unsupported quant mode: {mode!r}")
    return (xf + (q - xf).detach()).to(x.dtype)


class ActFakeQuant(nn.Module):
    """Per-tensor symmetric activation fake-quantizer with torch.compile-safe EMA amax tracking."""

    def __init__(self, mode: str, ema_decay: float = 0.99, warmup_batches: int = 16):
        super().__init__()
        self.mode = mode
        self.qmax = quant_max(mode)
        self.ema_decay = float(ema_decay)
        self.warmup_batches = int(warmup_batches)
        self.calibrating = False
        self.register_buffer("amax", torch.tensor(0.0, dtype=torch.float32))
        self.register_buffer("num_batches", torch.tensor(0, dtype=torch.int64))

    def reset_observer(self):
        self.amax.zero_()
        self.num_batches.zero_()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.training or self.calibrating:
            with torch.no_grad():
                cur = x.detach().abs().amax().float().clamp_min(1e-5)
                is_first = self.num_batches == 0
                in_warmup = self.num_batches < self.warmup_batches
                warm_val = torch.maximum(self.amax, cur)
                ema_val = self.amax * self.ema_decay + cur * (1.0 - self.ema_decay)
                new_amax = torch.where(is_first, cur, torch.where(in_warmup, warm_val, ema_val))
                self.amax.copy_(new_amax)
                self.num_batches.add_(1)
            eff_amax = self.amax
        else:
            eff_amax = torch.where(
                self.amax > 0.0,
                self.amax,
                x.detach().abs().amax().float().clamp_min(1e-5),
            )
        scale = eff_amax.clamp_min(1e-5) / self.qmax
        return _fake_quant_tensor(x, scale, self.mode)

    def scale_float(self) -> float:
        val = float(self.amax.item())
        return max(val, 1e-5) / self.qmax


def fake_quant_weight(w: torch.Tensor, mode: str, per_channel: bool = True) -> torch.Tensor:
    """Symmetric weight fake-quantization (per-output-channel or per-tensor) with STE."""
    qmax = quant_max(mode)
    wf = w.detach().float()
    if per_channel:
        amax = wf.abs().amax(dim=(1, 2, 3), keepdim=True).clamp_min(1e-6)
    else:
        amax = wf.abs().amax().clamp_min(1e-6)
    scale = amax / qmax
    return _fake_quant_tensor(w, scale, mode)


def fold_conv_bn(conv: nn.Conv2d, bn: nn.BatchNorm2d):
    """Analytically fold Conv2d + BatchNorm2d into (weight, bias) in float32."""
    w = conv.weight.detach().float()
    if conv.bias is not None:
        b = conv.bias.detach().float()
    else:
        b = torch.zeros(w.shape[0], dtype=torch.float32, device=w.device)
    inv_std = bn.weight.detach().float() / torch.sqrt(bn.running_var.detach().float() + bn.eps)
    w_fold = w * inv_std.view(-1, 1, 1, 1)
    b_fold = (b - bn.running_mean.detach().float()) * inv_std + bn.bias.detach().float()
    return w_fold, b_fold


def has_uncalibrated_quant(net: nn.Module) -> bool:
    for m in net.modules():
        if isinstance(m, ActFakeQuant) and int(m.num_batches.item()) == 0:
            return True
    return False


def calibrate_quant_scales(net: nn.Module, x_calib: torch.Tensor, batch_size: int = 256):
    """Populate ActFakeQuant amax buffers on `x_calib` without updating BatchNorm stats."""
    was_training = net.training
    net.eval()
    quant_mods = [m for m in net.modules() if isinstance(m, ActFakeQuant)]
    for m in quant_mods:
        m.reset_observer()
        m.calibrating = True
    try:
        with torch.no_grad():
            n = x_calib.shape[0]
            for i in range(0, n, batch_size):
                net(x_calib[i : i + batch_size], return_logits=True)
    finally:
        for m in quant_mods:
            m.calibrating = False
        net.train(was_training)


def load_weights_compat(net: nn.Module, state_dict: dict):
    """Load `state_dict` into `net`, allowing missing/unexpected ActFakeQuant observer buffers."""
    incompatible = net.load_state_dict(state_dict, strict=False)
    bad_missing = [k for k in incompatible.missing_keys if ".act_q" not in k]
    bad_unexpected = [k for k in incompatible.unexpected_keys if ".act_q" not in k]
    if bad_missing or bad_unexpected:
        raise RuntimeError(
            f"Incompatible checkpoint weights: missing={bad_missing[:8]}, unexpected={bad_unexpected[:8]}"
        )
    return incompatible


class _FoldedResidualBlock(nn.Module):
    """Export-only residual block with Conv+BN analytically folded into Conv(bias=True)."""

    def __init__(self, block, se_conv1x1: bool = False):
        super().__init__()
        w1, b1 = fold_conv_bn(block.conv1, block.bn1)
        w2, b2 = fold_conv_bn(block.conv2, block.bn2)
        c = w1.shape[0]
        self.conv1 = nn.Conv2d(c, c, kernel_size=3, stride=1, padding=1, bias=True)
        self.conv2 = nn.Conv2d(c, c, kernel_size=3, stride=1, padding=1, bias=True)
        with torch.no_grad():
            self.conv1.weight.copy_(w1)
            self.conv1.bias.copy_(b1)
            self.conv2.weight.copy_(w2)
            self.conv2.bias.copy_(b2)
        if block.se is not None:
            from .neural_network import SqueezeExcitation
            ratio = block.se.fc1.in_features // block.se.fc1.out_features
            self.se = SqueezeExcitation(c, ratio=ratio, conv1x1=se_conv1x1)
            self.se.load_state_dict(block.se.state_dict())
        else:
            self.se = None

    def forward(self, x):
        residual = x
        out = F.relu(self.conv1(x))
        out = self.conv2(out)
        if self.se is not None:
            out = self.se(out)
        return F.relu(out + residual)


class _ExportFoldedLogitsNet(nn.Module):
    """CPU export wrapper: folds ALL Conv+BN pairs (stem, residual blocks, heads) and optionally
    uses 1x1-conv SE. Eliminating all BatchNorm nodes avoids TRT dead-BN refit failures at step 0
    and cuts TRT refit latency to ~20 ms."""

    @staticmethod
    def _fold_into_conv(conv: nn.Conv2d, bn: nn.BatchNorm2d) -> nn.Conv2d:
        w, b = fold_conv_bn(conv, bn)
        out_c, in_c, kh, kw = w.shape
        folded = nn.Conv2d(
            in_c,
            out_c,
            kernel_size=(kh, kw),
            stride=conv.stride,
            padding=conv.padding,
            bias=True,
        )
        with torch.no_grad():
            folded.weight.copy_(w)
            folded.bias.copy_(b)
        return folded

    def __init__(self, net, se_conv1x1: bool = False):
        super().__init__()
        self.canonical = net.canonical
        self.policy_head = net.policy_head
        self.initial_conv = self._fold_into_conv(net.initial_conv, net.initial_bn)
        self.residual_blocks = nn.ModuleList(
            [_FoldedResidualBlock(b, se_conv1x1=se_conv1x1) for b in net.residual_blocks]
        )
        self.policy_conv = self._fold_into_conv(net.policy_conv, net.policy_bn)
        if self.policy_head == "conv":
            self.policy_out = net.policy_out
        else:
            self.policy_fc = net.policy_fc
        self.value_conv = self._fold_into_conv(net.value_conv, net.value_bn)
        self.value_fc1 = net.value_fc1
        self.value_fc2 = net.value_fc2

    def forward(self, x):
        from .neural_network import canonicalize
        if self.canonical:
            x = canonicalize(x)
        out = F.relu(self.initial_conv(x))
        for block in self.residual_blocks:
            out = block(out)
        policy = F.relu(self.policy_conv(out))
        if self.policy_head == "conv":
            policy = self.policy_out(policy).permute(0, 2, 3, 1).reshape(policy.size(0), -1)
        else:
            policy = self.policy_fc(policy.reshape(policy.size(0), -1))
        value = F.relu(self.value_conv(out))
        value = value.reshape(value.size(0), -1)
        value = torch.tanh(self.value_fc2(F.relu(self.value_fc1(value))))
        return policy, value


def insert_qdq_onnx(
    onnx_bytes: bytes,
    act_scales: dict,
    quant_mode: str,
    weight_per_channel: bool = True,
) -> bytes:
    """Rewrite folded ONNX graph on CPU to wrap target residual Conv nodes in Q/DQ pairs.

    Every weight, bias, and scale stays a stably-named ONNX initializer so TensorRT's
    OnnxParserRefitter can refit quantized weights and updated scales in-place.
    """
    import onnx
    from onnx import TensorProto, helper, numpy_helper

    qmax = quant_max(quant_mode)
    q_dtype = TensorProto.FLOAT8E4M3FN if quant_mode == "fp8" else TensorProto.INT8

    model = onnx.load_from_string(onnx_bytes)
    init_by_name = {init.name: init for init in model.graph.initializer}

    new_nodes = []
    new_inits = []
    quantized_count = 0

    for node in model.graph.node:
        if node.op_type == "Conv" and len(node.input) >= 2 and node.input[1] in act_scales:
            x_name = node.input[0]
            w_name = node.input[1]
            prefix = w_name[:-len(".weight")] if w_name.endswith(".weight") else w_name
            x_scale = float(max(act_scales[w_name], 1e-6))

            W = numpy_helper.to_array(init_by_name[w_name]).astype(np.float32)
            c_out = W.shape[0]

            # Activation Q/DQ (per-tensor symmetric)
            xs_name = f"{prefix}.x_scale"
            xz_name = f"{prefix}.x_zp"
            xq_name = f"{prefix}.x_q"
            xdq_name = f"{prefix}.x_dq"
            new_inits.append(helper.make_tensor(xs_name, TensorProto.FLOAT, [], [x_scale]))
            new_inits.append(helper.make_tensor(xz_name, q_dtype, [], bytes([0]), raw=True))

            # Weight Q/DQ (per-channel axis=0 or per-tensor symmetric)
            ws_name = f"{prefix}.w_scale"
            wz_name = f"{prefix}.w_zp"
            wq_name = f"{prefix}.w_q"
            wdq_name = f"{prefix}.w_dq"
            if weight_per_channel:
                w_amax = np.maximum(np.abs(W).max(axis=(1, 2, 3)), 1e-6).astype(np.float32)
                w_scale = (w_amax / qmax).astype(np.float32)
                new_inits.append(helper.make_tensor(ws_name, TensorProto.FLOAT, [c_out], w_scale))
                new_inits.append(helper.make_tensor(wz_name, q_dtype, [c_out], bytes([0] * c_out), raw=True))
                w_attrs = {"axis": 0}
            else:
                w_amax = max(float(np.abs(W).max()), 1e-6)
                w_scale = float(w_amax / qmax)
                new_inits.append(helper.make_tensor(ws_name, TensorProto.FLOAT, [], [w_scale]))
                new_inits.append(helper.make_tensor(wz_name, q_dtype, [], bytes([0]), raw=True))
                w_attrs = {}

            new_nodes.append(
                helper.make_node("QuantizeLinear", [x_name, xs_name, xz_name], [xq_name], name=f"{prefix}.x_quant")
            )
            new_nodes.append(
                helper.make_node("DequantizeLinear", [xq_name, xs_name, xz_name], [xdq_name], name=f"{prefix}.x_dequant")
            )
            new_nodes.append(
                helper.make_node("QuantizeLinear", [w_name, ws_name, wz_name], [wq_name], name=f"{prefix}.w_quant", **w_attrs)
            )
            new_nodes.append(
                helper.make_node("DequantizeLinear", [wq_name, ws_name, wz_name], [wdq_name], name=f"{prefix}.w_dequant", **w_attrs)
            )

            node.input[0] = xdq_name
            node.input[1] = wdq_name
            new_nodes.append(node)
            quantized_count += 1
        else:
            new_nodes.append(node)

    if quantized_count == 0:
        raise RuntimeError(
            f"insert_qdq_onnx matched 0 Conv nodes; expected keys like {list(act_scales)[:3]}"
        )

    del model.graph.node[:]
    model.graph.node.extend(new_nodes)
    model.graph.initializer.extend(new_inits)
    for opset in model.opset_import:
        if opset.domain in ("", "ai.onnx") and opset.version < 19:
            opset.version = 19
    return model.SerializeToString()


def export_quantized_onnx(
    net_cpu: nn.Module,
    dummy_cpu: torch.Tensor,
    quant_mode: str = "none",
    se_conv1x1: bool = False,
    weight_per_channel: bool = None,
) -> bytes:
    """Export CPU AlphaZeroNet logits graph to ONNX, folding Conv+BN and adding Q/DQ if quantized."""
    if weight_per_channel is None:
        weight_per_channel = quant_mode == "int8"

    net_cpu.eval()
    export_mod = _ExportFoldedLogitsNet(net_cpu, se_conv1x1=se_conv1x1).cpu().float().eval()
    buf = io.BytesIO()
    with torch.no_grad():
        torch.onnx.export(
            export_mod,
            (dummy_cpu,),
            buf,
            input_names=["x"],
            output_names=["policy", "value"],
            dynamic_axes={"x": {0: "n"}, "policy": {0: "n"}, "value": {0: "n"}},
            opset_version=19 if quant_mode != "none" else 17,
            dynamo=False,
            do_constant_folding=False,
        )
    onnx_bytes = buf.getvalue()
    if quant_mode == "none":
        return onnx_bytes

    act_scales = {}
    for i, b in enumerate(net_cpu.residual_blocks):
        if getattr(b, "act_q1", None) is not None and int(b.act_q1.num_batches.item()) > 0:
            s1 = b.act_q1.scale_float()
        else:
            s1 = 10.0 / quant_max(quant_mode)
        if getattr(b, "act_q2", None) is not None and int(b.act_q2.num_batches.item()) > 0:
            s2 = b.act_q2.scale_float()
        else:
            s2 = 10.0 / quant_max(quant_mode)
        act_scales[f"residual_blocks.{i}.conv1.weight"] = s1
        act_scales[f"residual_blocks.{i}.conv2.weight"] = s2

    return insert_qdq_onnx(
        onnx_bytes,
        act_scales=act_scales,
        quant_mode=quant_mode,
        weight_per_channel=weight_per_channel,
    )
