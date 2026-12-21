#!/usr/bin/env python3
"""
Pure Python + NumPy + PyTorch GGUF v3 reader/writer for Qwen4-35B-A3B MTP head distillation.

Matches llama.cpp / ggml ground truth:
  - GGUF v3 binary format: vendor/llama.cpp/ggml/include/gguf.h, ggml/src/gguf.cpp
  - Q8_0 block layout:     vendor/llama.cpp/ggml/src/ggml-common.h (block_q8_0, QK8_0 = 32)
  - Q8_0 quant/dequant:    vendor/llama.cpp/ggml/src/ggml-quants.c
                           (quantize_row_q8_0_ref, dequantize_row_q8_0)

Dimension convention:
  GGML stores tensor dimensions as ne = (ne0, ne1, ..., ne_{d-1}) where ne0 is the
  fastest-varying (contiguous) dimension. In C / NumPy / PyTorch row-major order,
  the shape is reversed: (ne_{d-1}, ..., ne1, ne0).
"""

from __future__ import annotations

import argparse
import dataclasses
import math
import os
import struct
import tempfile
from typing import Any, BinaryIO, Dict, Iterable, List, Optional, Tuple

import numpy as np
import torch


# ---------------------------------------------------------------------------
# GGUF v3 constants & enums (ggml/include/gguf.h)
# ---------------------------------------------------------------------------

GGUF_MAGIC = b"GGUF"
GGUF_VERSION = 3
GGUF_DEFAULT_ALIGNMENT = 32

GGUF_TYPE_UINT8 = 0
GGUF_TYPE_INT8 = 1
GGUF_TYPE_UINT16 = 2
GGUF_TYPE_INT16 = 3
GGUF_TYPE_UINT32 = 4
GGUF_TYPE_INT32 = 5
GGUF_TYPE_FLOAT32 = 6
GGUF_TYPE_BOOL = 7
GGUF_TYPE_STRING = 8
GGUF_TYPE_ARRAY = 9
GGUF_TYPE_UINT64 = 10
GGUF_TYPE_INT64 = 11
GGUF_TYPE_FLOAT64 = 12

_GGUF_SCALAR_STRUCT: Dict[int, str] = {
    GGUF_TYPE_UINT8: "<B",
    GGUF_TYPE_INT8: "<b",
    GGUF_TYPE_UINT16: "<H",
    GGUF_TYPE_INT16: "<h",
    GGUF_TYPE_UINT32: "<I",
    GGUF_TYPE_INT32: "<i",
    GGUF_TYPE_FLOAT32: "<f",
    GGUF_TYPE_BOOL: "<?",
    GGUF_TYPE_UINT64: "<Q",
    GGUF_TYPE_INT64: "<q",
    GGUF_TYPE_FLOAT64: "<d",
}

_GGUF_SCALAR_SIZE: Dict[int, int] = {
    t: struct.calcsize(fmt) for t, fmt in _GGUF_SCALAR_STRUCT.items()
}


# ---------------------------------------------------------------------------
# GGML tensor types (ggml/include/ggml.h)
# ---------------------------------------------------------------------------

GGML_TYPE_F32 = 0
GGML_TYPE_F16 = 1
GGML_TYPE_Q4_0 = 2
GGML_TYPE_Q4_1 = 3
GGML_TYPE_Q5_0 = 6
GGML_TYPE_Q5_1 = 7
GGML_TYPE_Q8_0 = 8
GGML_TYPE_Q8_1 = 9
GGML_TYPE_Q2_K = 10
GGML_TYPE_Q3_K = 11
GGML_TYPE_Q4_K = 12
GGML_TYPE_Q5_K = 13
GGML_TYPE_Q6_K = 14
GGML_TYPE_Q8_K = 15
GGML_TYPE_IQ2_XXS = 16
GGML_TYPE_IQ2_XS = 17
GGML_TYPE_IQ3_XXS = 18
GGML_TYPE_IQ1_S = 19
GGML_TYPE_IQ4_NL = 20
GGML_TYPE_IQ3_S = 21
GGML_TYPE_IQ2_S = 22
GGML_TYPE_IQ4_XS = 23
GGML_TYPE_I8 = 24
GGML_TYPE_I16 = 25
GGML_TYPE_I32 = 26
GGML_TYPE_I64 = 27
GGML_TYPE_F64 = 28
GGML_TYPE_IQ1_M = 29
GGML_TYPE_BF16 = 30
GGML_TYPE_TQ1_0 = 34
GGML_TYPE_TQ2_0 = 35
GGML_TYPE_MXFP4 = 39
GGML_TYPE_NVFP4 = 40
GGML_TYPE_Q1_0 = 41
GGML_TYPE_Q2_0 = 42
GGML_TYPE_F8_E4M3 = 43

# (block_size, type_size_bytes) per ggml_type
GGML_TYPE_TRAITS: Dict[int, Tuple[int, int]] = {
    GGML_TYPE_F32: (1, 4),
    GGML_TYPE_F16: (1, 2),
    GGML_TYPE_Q4_0: (32, 18),
    GGML_TYPE_Q4_1: (32, 20),
    GGML_TYPE_Q5_0: (32, 22),
    GGML_TYPE_Q5_1: (32, 24),
    GGML_TYPE_Q8_0: (32, 34),
    GGML_TYPE_Q8_1: (32, 36),
    GGML_TYPE_Q2_K: (256, 84),
    GGML_TYPE_Q3_K: (256, 110),
    GGML_TYPE_Q4_K: (256, 144),
    GGML_TYPE_Q5_K: (256, 176),
    GGML_TYPE_Q6_K: (256, 210),
    GGML_TYPE_Q8_K: (256, 292),
    GGML_TYPE_IQ2_XXS: (256, 66),
    GGML_TYPE_IQ2_XS: (256, 74),
    GGML_TYPE_IQ3_XXS: (256, 98),
    GGML_TYPE_IQ1_S: (256, 50),
    GGML_TYPE_IQ4_NL: (32, 18),
    GGML_TYPE_IQ3_S: (256, 110),
    GGML_TYPE_IQ2_S: (256, 82),
    GGML_TYPE_IQ4_XS: (256, 136),
    GGML_TYPE_I8: (1, 1),
    GGML_TYPE_I16: (1, 2),
    GGML_TYPE_I32: (1, 4),
    GGML_TYPE_I64: (1, 8),
    GGML_TYPE_F64: (1, 8),
    GGML_TYPE_IQ1_M: (256, 56),
    GGML_TYPE_BF16: (1, 2),
    GGML_TYPE_TQ1_0: (256, 54),
    GGML_TYPE_TQ2_0: (256, 66),
    GGML_TYPE_MXFP4: (32, 17),
    GGML_TYPE_NVFP4: (64, 36),
    GGML_TYPE_Q1_0: (128, 18),
    GGML_TYPE_Q2_0: (32, 10),
    GGML_TYPE_F8_E4M3: (1, 1),
}

GGML_TYPE_NAMES: Dict[int, str] = {
    GGML_TYPE_F32: "F32",
    GGML_TYPE_F16: "F16",
    GGML_TYPE_Q8_0: "Q8_0",
    GGML_TYPE_BF16: "BF16",
    GGML_TYPE_Q4_0: "Q4_0",
    GGML_TYPE_Q4_K: "Q4_K",
    GGML_TYPE_Q6_K: "Q6_K",
}

QK8_0 = 32
Q8_0_BLOCK_BYTES = 34  # 2-byte fp16 scale `d` + 32 int8 quants `qs`
Q8_0_DTYPE = np.dtype([("d", "<f2"), ("qs", "i1", (QK8_0,))], align=False)
assert Q8_0_DTYPE.itemsize == Q8_0_BLOCK_BYTES


# ---------------------------------------------------------------------------
# Helpers & data structures
# ---------------------------------------------------------------------------

def align_up(offset: int, alignment: int) -> int:
    """Round `offset` up to the next multiple of `alignment`."""
    rem = offset % alignment
    return offset if rem == 0 else offset + (alignment - rem)


def ggml_tensor_nbytes(ggml_type: int, ne: Tuple[int, ...]) -> int:
    """Exact serialized byte count for a GGML tensor with dimensions `ne`."""
    if ggml_type not in GGML_TYPE_TRAITS:
        raise ValueError(f"Unsupported ggml_type={ggml_type}")
    blck_size, type_size = GGML_TYPE_TRAITS[ggml_type]
    if len(ne) == 0:
        return 0
    if ne[0] % blck_size != 0:
        raise ValueError(
            f"ne[0]={ne[0]} is not divisible by block_size={blck_size} "
            f"for ggml_type={ggml_type}"
        )
    row_bytes = (ne[0] // blck_size) * type_size
    n_rows = 1
    for d in ne[1:]:
        n_rows *= d
    return row_bytes * n_rows


@dataclasses.dataclass
class GGUFTensorInfo:
    name: str
    ne: Tuple[int, ...]          # GGML order: (ne0, ne1, ...) where ne0 is contiguous
    ggml_type: int
    offset: int                  # byte offset relative to data_offset

    @property
    def torch_shape(self) -> Tuple[int, ...]:
        """Row-major PyTorch/NumPy shape (reversed from GGML `ne`)."""
        return tuple(reversed(self.ne))

    @property
    def numel(self) -> int:
        n = 1
        for d in self.ne:
            n *= d
        return n

    @property
    def nbytes(self) -> int:
        return ggml_tensor_nbytes(self.ggml_type, self.ne)


@dataclasses.dataclass
class GGUFHeader:
    version: int
    n_tensors: int
    n_kv: int
    metadata: Dict[str, Any]
    tensors: List[GGUFTensorInfo]
    alignment: int
    kv_end_offset: int           # byte offset immediately after the last KV entry
    header_end_offset: int       # byte offset immediately after the last tensor info entry
    data_offset: int             # aligned start of the tensor data binary blob


# ---------------------------------------------------------------------------
# Vectorized NumPy quantize / dequantize (Q8_0, F32, F16, BF16)
# ---------------------------------------------------------------------------

def _quantize_q8_0_chunk(blocks_f32: np.ndarray) -> bytes:
    """Quantize a contiguous [nb, 32] float32 array to GGML Q8_0 bytes."""
    amax = np.max(np.abs(blocks_f32), axis=1)                       # [nb] float32
    d_f32 = amax / np.float32(127.0)                                # [nb] float32
    nonzero = d_f32 != np.float32(0.0)
    safe_d = np.where(nonzero, d_f32, np.float32(1.0))
    id_f32 = np.where(nonzero, np.float32(1.0) / safe_d, np.float32(0.0))

    scaled = blocks_f32 * id_f32[:, None]                           # [nb, 32] float32
    # Exact C roundf() (round half away from zero) via float64 to avoid 0.49999997f + 0.5f == 1.0f
    scaled_f64 = scaled.astype(np.float64)
    rounded = np.trunc(scaled_f64 + np.copysign(0.5, scaled_f64))
    qs = np.clip(rounded, -127.0, 127.0).astype(np.int8)

    out = np.empty(blocks_f32.shape[0], dtype=Q8_0_DTYPE)
    out["d"] = d_f32.astype("<f2")
    out["qs"] = qs
    return out.tobytes()


def quantize_q8_0(arr: np.ndarray, chunk_blocks: int = 524_288) -> bytes:
    """
    Quantize a float32 NumPy array to GGML Q8_0 bytes, matching
    `quantize_row_q8_0_ref` in vendor/llama.cpp/ggml/src/ggml-quants.c:

        for each block of 32 floats:
            amax = max(|x|)
            d    = amax / 127.0f
            id   = d ? 1.0f / d : 0.0f
            block.d     = fp16(d)
            block.qs[j] = int8(roundf(x[j] * id))   # C roundf: half away from zero

    Processes in bounded chunks (default 524K blocks = 16.7M floats) so even
    huge tensors like `output.weight` [248320, 2048] use < 500 MB temporary RAM.
    """
    x = np.ascontiguousarray(arr, dtype=np.float32).reshape(-1)
    if x.size % QK8_0 != 0:
        raise ValueError(f"Q8_0 requires numel % {QK8_0} == 0, got {x.size}")
    nb = x.size // QK8_0
    blocks_f32 = x.reshape(nb, QK8_0)
    if nb <= chunk_blocks:
        return _quantize_q8_0_chunk(blocks_f32)
    parts = [
        _quantize_q8_0_chunk(blocks_f32[start : start + chunk_blocks])
        for start in range(0, nb, chunk_blocks)
    ]
    return b"".join(parts)


def write_quantized_tensor(dst: BinaryIO, arr: np.ndarray, ggml_type: int, chunk_blocks: int = 524_288) -> int:
    """Stream-quantize a float32 NumPy array directly to `dst`, avoiding multi-GB RAM spikes."""
    if ggml_type == GGML_TYPE_Q8_0:
        x = np.ascontiguousarray(arr, dtype=np.float32).reshape(-1)
        if x.size % QK8_0 != 0:
            raise ValueError(f"Q8_0 requires numel % {QK8_0} == 0, got {x.size}")
        nb = x.size // QK8_0
        blocks_f32 = x.reshape(nb, QK8_0)
        written = 0
        for start in range(0, nb, chunk_blocks):
            chunk_bytes = _quantize_q8_0_chunk(blocks_f32[start : start + chunk_blocks])
            dst.write(chunk_bytes)
            written += len(chunk_bytes)
        return written
    encoded = quantize_tensor(arr, ggml_type)
    dst.write(encoded)
    return len(encoded)


def dequantize_q8_0(raw: bytes, shape: Tuple[int, ...]) -> np.ndarray:
    """
    Dequantize GGML Q8_0 bytes to a float32 NumPy array of `shape`, matching
    `dequantize_row_q8_0` in vendor/llama.cpp/ggml/src/ggml-quants.c.
    """
    numel = math.prod(shape)
    if numel % QK8_0 != 0:
        raise ValueError(f"Q8_0 requires numel % {QK8_0} == 0, got {numel}")
    nb = numel // QK8_0
    expected_bytes = nb * Q8_0_BLOCK_BYTES
    if len(raw) != expected_bytes:
        raise ValueError(f"Q8_0 byte length mismatch: got {len(raw)}, expected {expected_bytes}")

    blocks = np.frombuffer(raw, dtype=Q8_0_DTYPE, count=nb)
    d = blocks["d"].astype(np.float32)[:, None]                     # [nb, 1]
    qs = blocks["qs"].astype(np.float32)                            # [nb, 32]
    return (qs * d).reshape(shape)


def dequantize_bf16(raw: bytes, shape: Tuple[int, ...]) -> np.ndarray:
    """Dequantize GGML BF16 bytes (uint16 high bits of IEEE-754 float32) to float32."""
    numel = math.prod(shape)
    u16 = np.frombuffer(raw, dtype="<u2", count=numel)
    u32 = u16.astype(np.uint32) << np.uint32(16)
    return u32.view(np.float32).reshape(shape).copy()


def quantize_bf16(arr: np.ndarray) -> bytes:
    """Quantize float32 NumPy array to GGML BF16 bytes (round-to-nearest-even)."""
    f32 = np.ascontiguousarray(arr, dtype="<f4").reshape(-1)
    u32 = f32.view("<u4")
    # Preserve NaN while rounding finite values to nearest-even
    is_nan = (u32 & np.uint32(0x7FFFFFFF)) > np.uint32(0x7F800000)
    rounding_bias = ((u32 >> np.uint32(16)) & np.uint32(1)) + np.uint32(0x7FFF)
    bf16 = ((u32 + rounding_bias) >> np.uint32(16)).astype("<u2")
    if np.any(is_nan):
        bf16 = np.where(is_nan, np.uint16(0x7FC0), bf16).astype("<u2")
    return bf16.tobytes()


def dequantize_tensor(raw: bytes, ggml_type: int, shape: Tuple[int, ...]) -> np.ndarray:
    """Dequantize raw GGUF tensor bytes to a writable float32 NumPy array."""
    numel = math.prod(shape)
    if ggml_type == GGML_TYPE_F32:
        return np.frombuffer(raw, dtype="<f4", count=numel).reshape(shape).copy()
    if ggml_type == GGML_TYPE_F16:
        return np.frombuffer(raw, dtype="<f2", count=numel).astype(np.float32).reshape(shape)
    if ggml_type == GGML_TYPE_BF16:
        return dequantize_bf16(raw, shape)
    if ggml_type == GGML_TYPE_Q8_0:
        return dequantize_q8_0(raw, shape)
    raise NotImplementedError(
        f"Dequantization not implemented for ggml_type={ggml_type} "
        f"({GGML_TYPE_NAMES.get(ggml_type, 'unknown')})"
    )


def quantize_tensor(arr: np.ndarray, ggml_type: int) -> bytes:
    """Encode a float32 NumPy array into raw GGUF tensor bytes for `ggml_type`."""
    if ggml_type == GGML_TYPE_F32:
        return np.ascontiguousarray(arr, dtype="<f4").tobytes()
    if ggml_type == GGML_TYPE_F16:
        return np.ascontiguousarray(arr, dtype="<f2").tobytes()
    if ggml_type == GGML_TYPE_BF16:
        return quantize_bf16(arr)
    if ggml_type == GGML_TYPE_Q8_0:
        return quantize_q8_0(arr)
    raise NotImplementedError(
        f"Quantization not implemented for ggml_type={ggml_type} "
        f"({GGML_TYPE_NAMES.get(ggml_type, 'unknown')})"
    )


# ---------------------------------------------------------------------------
# GGUF v3 binary parser
# ---------------------------------------------------------------------------

def _read_exact(f: BinaryIO, n: int) -> bytes:
    buf = f.read(n)
    if len(buf) != n:
        raise EOFError(f"Unexpected EOF: wanted {n} bytes, got {len(buf)}")
    return buf


def _read_gguf_string(f: BinaryIO) -> str:
    (length,) = struct.unpack("<Q", _read_exact(f, 8))
    raw = _read_exact(f, length)
    return raw.decode("utf-8", errors="replace")


def _read_gguf_value(f: BinaryIO, vtype: int) -> Any:
    if vtype == GGUF_TYPE_STRING:
        return _read_gguf_string(f)
    if vtype == GGUF_TYPE_ARRAY:
        elem_type, count = struct.unpack("<IQ", _read_exact(f, 12))
        if elem_type in _GGUF_SCALAR_STRUCT:
            elem_size = _GGUF_SCALAR_SIZE[elem_type]
            raw = _read_exact(f, count * elem_size)
            fmt = _GGUF_SCALAR_STRUCT[elem_type]
            # Fast unpack for large numeric arrays (e.g. token_type of length 248320)
            return list(struct.unpack(f"<{count}{fmt[1]}", raw))
        return [_read_gguf_value(f, elem_type) for _ in range(count)]
    if vtype in _GGUF_SCALAR_STRUCT:
        fmt = _GGUF_SCALAR_STRUCT[vtype]
        return struct.unpack(fmt, _read_exact(f, _GGUF_SCALAR_SIZE[vtype]))[0]
    raise ValueError(f"Unknown GGUF value type: {vtype}")


def read_gguf_header(path: str) -> GGUFHeader:
    """Parse GGUF v3 header, all metadata KVs, and tensor directory (no tensor data read)."""
    with open(path, "rb") as f:
        magic = _read_exact(f, 4)
        if magic != GGUF_MAGIC:
            raise ValueError(f"Not a GGUF file: magic={magic!r}")
        version, n_tensors, n_kv = struct.unpack("<IQQ", _read_exact(f, 20))
        if version != GGUF_VERSION:
            raise ValueError(f"Unsupported GGUF version {version} (expected {GGUF_VERSION})")

        metadata: Dict[str, Any] = {}
        for _ in range(n_kv):
            key = _read_gguf_string(f)
            (vtype,) = struct.unpack("<I", _read_exact(f, 4))
            metadata[key] = _read_gguf_value(f, vtype)

        kv_end_offset = f.tell()

        tensors: List[GGUFTensorInfo] = []
        for _ in range(n_tensors):
            name = _read_gguf_string(f)
            (n_dims,) = struct.unpack("<I", _read_exact(f, 4))
            ne = struct.unpack(f"<{n_dims}Q", _read_exact(f, 8 * n_dims))
            ggml_type, offset = struct.unpack("<IQ", _read_exact(f, 12))
            tensors.append(GGUFTensorInfo(name=name, ne=ne, ggml_type=ggml_type, offset=offset))

        header_end_offset = f.tell()
        alignment = int(metadata.get("general.alignment", GGUF_DEFAULT_ALIGNMENT))
        data_offset = align_up(header_end_offset, alignment) if n_tensors > 0 else header_end_offset

    return GGUFHeader(
        version=version,
        n_tensors=n_tensors,
        n_kv=n_kv,
        metadata=metadata,
        tensors=tensors,
        alignment=alignment,
        kv_end_offset=kv_end_offset,
        header_end_offset=header_end_offset,
        data_offset=data_offset,
    )


# ---------------------------------------------------------------------------
# Public API: load_mtp_gguf & export_mtp_gguf
# ---------------------------------------------------------------------------

def load_mtp_gguf(
    path: str,
    tensor_names: Optional[Iterable[str]] = None,
    skip_tensors: Optional[Iterable[str]] = None,
) -> Tuple[Dict[str, Any], Dict[str, torch.Tensor]]:
    """
    Load a GGUF file and dequantize tensors into PyTorch float32 tensors with
    row-major PyTorch shapes (reversed from GGML `ne` dims).

    Args:
        path: Path to GGUF file (e.g. mtp-Qwen4-35B-A3B-Q8_0.gguf).
        tensor_names: Optional whitelist of tensor names to load (default: all).
        skip_tensors: Optional set of tensor names to skip.

    Returns:
        (meta_dict, tensors_dict) where each tensor is a contiguous `torch.float32` Tensor.
    """
    header = read_gguf_header(path)
    allow = set(tensor_names) if tensor_names is not None else None
    skip = set(skip_tensors) if skip_tensors is not None else set()

    tensors: Dict[str, torch.Tensor] = {}
    with open(path, "rb") as f:
        for info in header.tensors:
            if allow is not None and info.name not in allow:
                continue
            if info.name in skip:
                continue
            f.seek(header.data_offset + info.offset)
            raw = _read_exact(f, info.nbytes)
            arr = dequantize_tensor(raw, info.ggml_type, info.torch_shape)
            tensors[info.name] = torch.from_numpy(arr)

    return header.metadata, tensors


def _copy_range(src: BinaryIO, dst: BinaryIO, src_offset: int, nbytes: int, chunk_size: int = 8 * 1024 * 1024) -> None:
    """Copy `nbytes` verbatim from `src` at `src_offset` into `dst` without loading whole tensor in RAM."""
    src.seek(src_offset)
    remaining = nbytes
    while remaining > 0:
        to_read = min(chunk_size, remaining)
        buf = src.read(to_read)
        if len(buf) != to_read:
            raise EOFError(f"Short read while copying template bytes: wanted {to_read}, got {len(buf)}")
        dst.write(buf)
        remaining -= to_read


def _write_gguf_string(dst: BinaryIO, s: str) -> None:
    b = s.encode("utf-8")
    dst.write(struct.pack("<Q", len(b)))
    dst.write(b)


def export_mtp_gguf(
    template_gguf_path: str,
    updated_tensors_dict: Dict[str, torch.Tensor],
    out_gguf_path: str,
) -> None:
    """
    Export a new GGUF file using `template_gguf_path` as the exact binary template:
      - Copies the binary GGUF header + ALL metadata KVs verbatim from `template_gguf_path`.
      - Keeps every tensor NOT in `updated_tensors_dict` byte-for-byte identical
        (including `token_embd.weight`, `output.weight`, `blk.40.indexer.*`).
      - Quantizes each tensor in `updated_tensors_dict` to its ORIGINAL GGML type in the
        template (`Q8_0` for weights, `F32` for norms, etc.) with exact `alignment`-byte
        (default 32-byte) alignment matching `gguf_write_out` in `gguf.cpp`.
    """
    header = read_gguf_header(template_gguf_path)
    alignment = header.alignment

    template_names = {t.name for t in header.tensors}
    unknown = set(updated_tensors_dict.keys()) - template_names
    if unknown:
        raise KeyError(f"updated_tensors_dict contains tensors not in template GGUF: {sorted(unknown)}")

    # Compute aligned offsets for the output tensor directory (same order, same types/shapes)
    out_offsets: List[int] = []
    cur_off = 0
    for info in header.tensors:
        out_offsets.append(cur_off)
        cur_off = align_up(cur_off + info.nbytes, alignment)

    out_dir = os.path.dirname(os.path.abspath(out_gguf_path))
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)

    with open(template_gguf_path, "rb") as src, open(out_gguf_path, "wb") as dst:
        # 1. Copy exact binary GGUF header + ALL metadata KVs verbatim
        _copy_range(src, dst, 0, header.kv_end_offset)

        # 2. Write tensor info table with exact aligned offsets
        for info, out_off in zip(header.tensors, out_offsets):
            _write_gguf_string(dst, info.name)
            dst.write(struct.pack("<I", len(info.ne)))
            dst.write(struct.pack(f"<{len(info.ne)}Q", *info.ne))
            dst.write(struct.pack("<IQ", info.ggml_type, out_off))

        # 3. Pad to alignment boundary before tensor data blob
        pos = dst.tell()
        pad_len = align_up(pos, alignment) - pos
        if pad_len:
            dst.write(b"\x00" * pad_len)
        out_data_offset = dst.tell()

        # 4. Write each tensor (either quantized update or verbatim raw copy) + trailing alignment pad
        for info, out_off in zip(header.tensors, out_offsets):
            assert dst.tell() == out_data_offset + out_off, (
                f"Offset mismatch for {info.name}: {dst.tell()} != {out_data_offset + out_off}"
            )
            if info.name in updated_tensors_dict:
                t = updated_tensors_dict[info.name]
                if isinstance(t, torch.Tensor):
                    arr = t.detach().to(device="cpu", dtype=torch.float32).contiguous().numpy()
                else:
                    arr = np.ascontiguousarray(t, dtype=np.float32)

                if arr.shape != info.torch_shape:
                    if arr.size == info.numel:
                        arr = arr.reshape(info.torch_shape)
                    else:
                        raise ValueError(
                            f"Shape mismatch for {info.name}: got {arr.shape}, "
                            f"expected {info.torch_shape} (ggml ne={info.ne})"
                        )

                written = write_quantized_tensor(dst, arr, info.ggml_type)
                if written != info.nbytes:
                    raise RuntimeError(
                        f"Encoded size mismatch for {info.name}: got {written}, expected {info.nbytes}"
                    )
            else:
                _copy_range(src, dst, header.data_offset + info.offset, info.nbytes)

            # Pad after each tensor to `alignment`, matching gguf_writer::write_tensor_data
            t_pad = align_up(info.nbytes, alignment) - info.nbytes
            if t_pad:
                dst.write(b"\x00" * t_pad)


# ---------------------------------------------------------------------------
# Self-test
# ---------------------------------------------------------------------------

def run_self_test(gguf_path: str) -> None:
    print(f"[self-test] Inspecting {gguf_path} ...")
    header = read_gguf_header(gguf_path)
    file_size = os.path.getsize(gguf_path)
    print(
        f"  GGUF v{header.version}: n_kv={header.n_kv}, n_tensors={header.n_tensors}, "
        f"alignment={header.alignment}, data_offset={header.data_offset}, file_size={file_size}"
    )

    # 1. Synthetic Q8_0 quantize/dequantize error test
    rng = np.random.default_rng(42)
    synth = rng.standard_normal((128, 256), dtype=np.float32)
    synth[0, :] = 0.0  # edge case: all-zero blocks
    synth_q = quantize_q8_0(synth)
    synth_dq = dequantize_q8_0(synth_q, synth.shape)
    synth_max_err = float(np.max(np.abs(synth - synth_dq)))
    # Per-block theoretical max err is ~ amax / 254 (~0.015 for N(0,1) with amax~3.5); check relative err
    synth_rel_err = float(np.max(np.abs(synth - synth_dq)) / np.max(np.abs(synth)))
    print(f"  Synthetic Q8_0: max_abs_err={synth_max_err:.6f}, rel_err={synth_rel_err:.6f}")
    assert synth_rel_err < 1e-2, f"Synthetic Q8_0 relative error too high: {synth_rel_err}"
    assert np.all(synth_dq[0] == 0.0), "All-zero block failed to round-trip to 0"

    # Re-quantizing already-dequantized Q8_0 should be near-exact (< 1e-4)
    synth_q2 = quantize_q8_0(synth_dq)
    synth_dq2 = dequantize_q8_0(synth_q2, synth.shape)
    requant_err = float(np.max(np.abs(synth_dq - synth_dq2)))
    print(f"  Synthetic Q8_0 idempotence err={requant_err:.8f}")
    assert requant_err < 1e-4, f"Q8_0 idempotence error too high: {requant_err}"

    # 2. Load blk.40.* trainable tensors (leave token_embd, output, indexer untouched)
    frozen_names = {"token_embd.weight", "output.weight"}
    blk40_names = [
        t.name for t in header.tensors
        if t.name.startswith("blk.40.") and ".indexer." not in t.name
    ]
    print(f"  Loading {len(blk40_names)} trainable blk.40.* tensors for round-trip export ...")
    _, orig_blk40 = load_mtp_gguf(gguf_path, tensor_names=blk40_names)

    with tempfile.TemporaryDirectory() as tmpdir:
        out_path = os.path.join(tmpdir, "roundtrip.gguf")
        print(f"  Exporting round-trip GGUF -> {out_path} ...")
        export_mtp_gguf(gguf_path, orig_blk40, out_path)

        # 3. Verify structure & binary header / KV identity
        out_header = read_gguf_header(out_path)
        assert out_header.version == header.version
        assert out_header.n_kv == header.n_kv
        assert out_header.n_tensors == header.n_tensors
        assert out_header.kv_end_offset == header.kv_end_offset
        assert out_header.data_offset == header.data_offset
        assert os.path.getsize(out_path) == file_size, (
            f"File size mismatch: {os.path.getsize(out_path)} != {file_size}"
        )

        with open(gguf_path, "rb") as f_orig, open(out_path, "rb") as f_out:
            assert f_orig.read(header.data_offset) == f_out.read(out_header.data_offset), (
                "Header + metadata + tensor directory bytes differ!"
            )

            # Check every untouched tensor is byte-for-byte identical
            for info in header.tensors:
                if info.name in orig_blk40:
                    continue
                f_orig.seek(header.data_offset + info.offset)
                f_out.seek(out_header.data_offset + info.offset)
                rem = info.nbytes
                while rem > 0:
                    chunk = min(8 * 1024 * 1024, rem)
                    assert f_orig.read(chunk) == f_out.read(chunk), (
                        f"Untouched tensor {info.name} is NOT byte-for-byte identical!"
                    )
                    rem -= chunk
                print(f"  [OK] Untouched tensor byte-identical: {info.name} ({info.nbytes:,} B)")

        # 4. Re-load updated blk.40.* tensors and check quant/dequant error
        _, rt_blk40 = load_mtp_gguf(out_path, tensor_names=blk40_names)
        worst_err = 0.0
        worst_name = ""
        for name in blk40_names:
            diff = float((orig_blk40[name] - rt_blk40[name]).abs().max().item())
            if diff > worst_err:
                worst_err = diff
                worst_name = name
        print(f"  [OK] Re-loaded {len(blk40_names)} blk.40.* tensors: worst max_abs_err={worst_err:.8f} ({worst_name})")
        assert worst_err < 1e-2, f"Round-trip error too large: {worst_err} on {worst_name}"

    print("[self-test] ALL CHECKS PASSED!")


def main() -> None:
    parser = argparse.ArgumentParser(description="GGUF v3 I/O and Q8_0 self-test for Qwen4 MTP")
    parser.add_argument("--self-test", metavar="GGUF_PATH", help="Run round-trip self-test on MTP GGUF")
    args = parser.parse_args()
    if args.self_test:
        run_self_test(args.self_test)
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
