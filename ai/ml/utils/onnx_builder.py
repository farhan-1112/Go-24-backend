"""Pure-Python ONNX ModelProto protobuf encoder (zero dependency on `onnx` or `ml_dtypes`).

Used both for Windows-safe CPU model export and for generating tiny dummy ONNX fixtures
in backend tests without requiring `torch` or `onnx` in CI/production environments.
"""

import struct
from typing import List, Optional, Sequence, Tuple

import numpy as np

# Wire types
_VARINT = 0
_BYTES = 2
_FLOAT = 5


def _varint(val: int) -> bytes:
    if val < 0:
        val &= 0xFFFFFFFFFFFFFFFF
    out = bytearray()
    while True:
        b = val & 0x7F
        val >>= 7
        if val:
            out.append(b | 0x80)
        else:
            out.append(b)
            break
    return bytes(out)


def _field_varint(field_no: int, val: int) -> bytes:
    return _varint((field_no << 3) | _VARINT) + _varint(val)


def _field_bytes(field_no: int, payload: bytes) -> bytes:
    return _varint((field_no << 3) | _BYTES) + _varint(len(payload)) + payload


def _field_str(field_no: int, text: str) -> bytes:
    return _field_bytes(field_no, text.encode("utf-8"))


def _field_float(field_no: int, val: float) -> bytes:
    return _varint((field_no << 3) | _FLOAT) + struct.pack("<f", float(val))


def _tensor_proto(name: str, arr: np.ndarray) -> bytes:
    arr_c = np.ascontiguousarray(arr)
    chunks = []
    for d in arr_c.shape:
        chunks.append(_field_varint(1, int(d)))
    if arr_c.dtype == np.float32:
        data_type = 1  # FLOAT
    elif arr_c.dtype == np.int64:
        data_type = 7  # INT64
    else:
        raise ValueError(f"Unsupported tensor dtype {arr_c.dtype}")
    chunks.append(_field_varint(2, data_type))
    chunks.append(_field_str(8, name))
    chunks.append(_field_bytes(9, arr_c.tobytes()))
    return b"".join(chunks)


def _value_info_proto(name: str, dims: Sequence[Optional[int]], elem_type: int = 1) -> bytes:
    dim_msgs = []
    for d in dims:
        if d is None:
            dim_msgs.append(_field_bytes(1, _field_str(2, "batch")))
        else:
            dim_msgs.append(_field_bytes(1, _field_varint(1, int(d))))
    tensor_shape = b"".join(dim_msgs)
    tensor_type = _field_varint(1, elem_type) + _field_bytes(2, tensor_shape)
    type_proto = _field_bytes(1, tensor_type)
    return _field_str(1, name) + _field_bytes(2, type_proto)


def _attr_int(name: str, val: int) -> bytes:
    return _field_str(1, name) + _field_varint(3, int(val)) + _field_varint(20, 2)  # INT=2


def _attr_ints(name: str, vals: Sequence[int]) -> bytes:
    body = [_field_str(1, name), _field_varint(20, 7)]  # INTS=7
    for v in vals:
        body.append(_field_varint(8, int(v)))
    return b"".join(body)


def _attr_float(name: str, val: float) -> bytes:
    return _field_str(1, name) + _field_float(2, float(val)) + _field_varint(20, 1)  # FLOAT=1


def _node_proto(
    op_type: str,
    inputs: Sequence[str],
    outputs: Sequence[str],
    attrs: Sequence[bytes] = (),
    name: str = "",
) -> bytes:
    parts = [_field_str(1, i) for i in inputs]
    parts += [_field_str(2, o) for o in outputs]
    if name:
        parts.append(_field_str(3, name))
    parts.append(_field_str(4, op_type))
    for a in attrs:
        parts.append(_field_bytes(5, a))
    return b"".join(parts)


def _model_proto(
    nodes: Sequence[bytes],
    initializers: Sequence[Tuple[str, np.ndarray]],
    inputs: Sequence[bytes],
    outputs: Sequence[bytes],
    opset: int = 17,
) -> bytes:
    graph_parts = [
        *(_field_bytes(1, n) for n in nodes),
        _field_str(2, "go24_graph"),
        *(_field_bytes(5, _tensor_proto(k, v)) for k, v in initializers),
        *(_field_bytes(11, vi) for vi in inputs),
        *(_field_bytes(12, vo) for vo in outputs),
    ]
    graph_bytes = b"".join(graph_parts)
    opset_bytes = _field_varint(2, opset)
    return b"".join([
        _field_varint(1, 9),  # ir_version = 9
        _field_str(2, "go24-pure-onnx"),
        _field_str(3, "1.0"),
        _field_bytes(7, graph_bytes),
        _field_bytes(8, opset_bytes),
    ])


def build_tiny_conv_classifier_onnx(
    weights: np.ndarray,
    bias: np.ndarray,
    image_size: int = 224,
) -> bytes:
    """Builds a minimal valid ONNX graph `(1,3,H,W) -> logits(1,C)` via GlobalAveragePool + Gemm."""
    num_classes, in_ch = weights.shape
    nodes = [
        _node_proto("GlobalAveragePool", ["input"], ["pooled"], name="gap"),
        _node_proto("Flatten", ["pooled"], ["flat"], attrs=[_attr_int("axis", 1)], name="flatten"),
        _node_proto(
            "Gemm",
            ["flat", "fc_w", "fc_b"],
            ["logits"],
            attrs=[_attr_int("transB", 1)],
            name="classifier",
        ),
    ]
    inits = [
        ("fc_w", weights.astype(np.float32)),
        ("fc_b", bias.astype(np.float32)),
    ]
    ins = [_value_info_proto("input", [None, in_ch, image_size, image_size])]
    outs = [_value_info_proto("logits", [None, num_classes])]
    return _model_proto(nodes, inits, ins, outs)


def build_multiscale_conv_mlp_onnx(
    conv_kernels: np.ndarray,
    conv_bias: np.ndarray,
    scaler_mean: np.ndarray,
    scaler_std: np.ndarray,
    w1: np.ndarray,
    b1: np.ndarray,
    w2: Optional[np.ndarray] = None,
    b2: Optional[np.ndarray] = None,
    image_size: int = 224,
) -> bytes:
    """Exports a real multi-scale spatial Conv + Abs + AvgPool(1x1 & 4x4) + StandardScaler + MLP ONNX graph.

    Emits both `logits` (1, num_classes) and L2-normalized penultimate `embedding` (1, hidden_or_feat).
    """
    conv_kernels.shape[0]
    nodes = [
        # 3x3 fixed+learned filter bank (Sobel, Laplacian, Color opponent, Gabor-like)
        _node_proto(
            "Conv",
            ["input", "conv_w", "conv_b"],
            ["conv_out"],
            attrs=[_attr_ints("pads", [1, 1, 1, 1])],
            name="conv_bank",
        ),
        _node_proto("Abs", ["conv_out"], ["abs_conv"], name="abs_feat"),
        # Coarse 1x1 mean + 4x4 spatial grid mean over filtered maps + 4x4 spatial mean of raw input
        _node_proto("GlobalAveragePool", ["conv_out"], ["g_raw"], name="gap_raw"),
        _node_proto("Flatten", ["g_raw"], ["f_raw"], attrs=[_attr_int("axis", 1)], name="fl_raw"),
        _node_proto("GlobalAveragePool", ["abs_conv"], ["g_abs"], name="gap_abs"),
        _node_proto("Flatten", ["g_abs"], ["f_abs"], attrs=[_attr_int("axis", 1)], name="fl_abs"),
        # 4x4 spatial grid over 224x224 -> kernel=56, stride=56
        _node_proto(
            "AveragePool",
            ["abs_conv"],
            ["grid_abs"],
            attrs=[_attr_ints("kernel_shape", [56, 56]), _attr_ints("strides", [56, 56])],
            name="pool_4x4_abs",
        ),
        _node_proto("Flatten", ["grid_abs"], ["f_grid_abs"], attrs=[_attr_int("axis", 1)], name="fl_grid_abs"),
        _node_proto(
            "AveragePool",
            ["input"],
            ["grid_rgb"],
            attrs=[_attr_ints("kernel_shape", [56, 56]), _attr_ints("strides", [56, 56])],
            name="pool_4x4_rgb",
        ),
        _node_proto("Flatten", ["grid_rgb"], ["f_grid_rgb"], attrs=[_attr_int("axis", 1)], name="fl_grid_rgb"),
        # Concat feature vector: n_filters + n_filters + n_filters*16 + 3*16
        _node_proto(
            "Concat",
            ["f_raw", "f_abs", "f_grid_abs", "f_grid_rgb"],
            ["feat_concat"],
            attrs=[_attr_int("axis", 1)],
            name="concat_feats",
        ),
        _node_proto("Sub", ["feat_concat", "sc_mean"], ["feat_sub"], name="scaler_sub"),
        _node_proto("Div", ["feat_sub", "sc_std"], ["feat_scaled"], name="scaler_div"),
    ]

    inits: List[Tuple[str, np.ndarray]] = [
        ("conv_w", conv_kernels.astype(np.float32)),
        ("conv_b", conv_bias.astype(np.float32)),
        ("sc_mean", scaler_mean.reshape(1, -1).astype(np.float32)),
        ("sc_std", scaler_std.reshape(1, -1).astype(np.float32)),
    ]

    if w2 is not None and b2 is not None:
        # Hidden MLP layer -> ReLU -> Embedding + Linear Logits head
        nodes.extend([
            _node_proto("Gemm", ["feat_scaled", "w1", "b1"], ["h1_pre"], attrs=[_attr_int("transB", 1)], name="fc1"),
            _node_proto("Relu", ["h1_pre"], ["h1"], name="relu1"),
            _node_proto("Gemm", ["h1", "w2", "b2"], ["logits"], attrs=[_attr_int("transB", 1)], name="fc2"),
            # L2 normalize h1 to emit normalized embedding
            _node_proto("Mul", ["h1", "h1"], ["h1_sq"], name="emb_sq"),
            _node_proto("ReduceSum", ["h1_sq", "reduce_axes"], ["h1_sum"], attrs=[_attr_int("keepdims", 1)], name="emb_sum"),
            _node_proto("Add", ["h1_sum", "eps"], ["h1_safe"], name="emb_eps"),
            _node_proto("Sqrt", ["h1_safe"], ["h1_norm"], name="emb_sqrt"),
            _node_proto("Div", ["h1", "h1_norm"], ["embedding"], name="emb_div"),
        ])
        inits.extend([
            ("w1", w1.astype(np.float32)),
            ("b1", b1.astype(np.float32)),
            ("w2", w2.astype(np.float32)),
            ("b2", b2.astype(np.float32)),
            ("reduce_axes", np.array([1], dtype=np.int64)),
            ("eps", np.array([1e-12], dtype=np.float32)),
        ])
        num_classes = w2.shape[0]
        emb_dim = w1.shape[0]
    else:
        nodes.extend([
            _node_proto("Gemm", ["feat_scaled", "w1", "b1"], ["logits"], attrs=[_attr_int("transB", 1)], name="fc_out"),
            _node_proto("Mul", ["feat_scaled", "feat_scaled"], ["fs_sq"], name="emb_sq"),
            _node_proto("ReduceSum", ["fs_sq", "reduce_axes"], ["fs_sum"], attrs=[_attr_int("keepdims", 1)], name="emb_sum"),
            _node_proto("Add", ["fs_sum", "eps"], ["fs_safe"], name="emb_eps"),
            _node_proto("Sqrt", ["fs_safe"], ["fs_norm"], name="emb_sqrt"),
            _node_proto("Div", ["feat_scaled", "fs_norm"], ["embedding"], name="emb_div"),
        ])
        inits.extend([
            ("w1", w1.astype(np.float32)),
            ("b1", b1.astype(np.float32)),
            ("reduce_axes", np.array([1], dtype=np.int64)),
            ("eps", np.array([1e-12], dtype=np.float32)),
        ])
        num_classes = w1.shape[0]
        emb_dim = w1.shape[1]

    ins = [_value_info_proto("input", [None, 3, image_size, image_size])]
    outs = [
        _value_info_proto("logits", [None, num_classes]),
        _value_info_proto("embedding", [None, emb_dim]),
    ]
    return _model_proto(nodes, inits, ins, outs)
