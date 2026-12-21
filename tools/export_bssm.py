#!/usr/bin/env python3
"""Export Mamba / Mamba-2 / Reversible-SSM weights to `.bssm` v1 (4096B page-aligned).

Uses only Python stdlib for `.bssm` binary encoding so it works offline and
serves as the cross-language writer verified against `bgustssm` Rust `mmap`.
Optional `safetensors` + `numpy` are imported lazily only for `--hf-dir`.
"""

from __future__ import annotations

import argparse
import json
import struct
import zlib
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

BSSM_MAGIC = b"BSSM\x00\x00\x00\x00"
BSSM_VERSION_V1 = 1
HEADER_SIZE = 64
TENSOR_ENTRY_SIZE = 128
PAGE_ALIGNMENT = 4096

ARCH_MAP = {
    "mamba1": 1,
    "mamba2": 2,
    "reversible_mamba2": 3,
    "hybrid_mamba2": 4,
}

DTYPE_F32 = 0


def align_up(value: int, align: int = PAGE_ALIGNMENT) -> int:
    rem = value % align
    return value if rem == 0 else value + (align - rem)


@dataclass
class BssmConfig:
    arch: int
    quant: int
    n_layers: int
    d_model: int
    d_state: int
    d_conv: int
    expand: int
    n_heads: int
    vocab_size: int
    flags: int = 0


@dataclass
class TensorSpec:
    name: str
    dtype: int
    shape: tuple[int, ...]
    data: bytes


def write_bssm(path: Path, cfg: BssmConfig, tensors: Iterable[TensorSpec]) -> None:
    tensor_list = list(tensors)
    table_end = HEADER_SIZE + len(tensor_list) * TENSOR_ENTRY_SIZE
    data_offset = align_up(max(table_end, PAGE_ALIGNMENT), PAGE_ALIGNMENT)

    entries_meta: list[tuple[TensorSpec, int, int]] = []
    cur_offset = data_offset
    for t in tensor_list:
        name_bytes = t.name.encode("utf-8")
        if not name_bytes or len(name_bytes) > 63:
            raise ValueError(f"invalid tensor name length: {t.name!r}")
        if not (1 <= len(t.shape) <= 4):
            raise ValueError(f"ndim must be 1..=4 for {t.name!r}")
        crc = zlib.crc32(t.data) & 0xFFFFFFFF
        entries_meta.append((t, cur_offset, crc))
        cur_offset = align_up(cur_offset + len(t.data), PAGE_ALIGNMENT)

    table_buf = bytearray()
    for t, offset, crc in entries_meta:
        entry = bytearray(TENSOR_ENTRY_SIZE)
        nb = t.name.encode("utf-8")
        entry[0 : len(nb)] = nb
        struct.pack_into("<II", entry, 64, t.dtype, len(t.shape))
        for i, dim in enumerate(t.shape):
            struct.pack_into("<Q", entry, 72 + i * 8, dim)
        struct.pack_into("<QQII", entry, 104, offset, len(t.data), crc, 0)
        table_buf.extend(entry)

    header_prefix = struct.pack(
        "<8sIIIIIIIIIIII",
        BSSM_MAGIC,
        BSSM_VERSION_V1,
        cfg.arch,
        cfg.quant,
        cfg.n_layers,
        cfg.d_model,
        cfg.d_state,
        cfg.d_conv,
        cfg.expand,
        cfg.n_heads,
        cfg.vocab_size,
        len(tensor_list),
        data_offset,
    )
    assert len(header_prefix) == 56
    header_crc = zlib.crc32(table_buf, zlib.crc32(header_prefix)) & 0xFFFFFFFF
    header = header_prefix + struct.pack("<II", header_crc, cfg.flags)
    assert len(header) == HEADER_SIZE

    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as f:
        f.write(header)
        f.write(table_buf)
        if data_offset > table_end:
            f.write(b"\x00" * (data_offset - table_end))
        for idx, (t, offset, _) in enumerate(entries_meta):
            f.write(t.data)
            written_end = offset + len(t.data)
            next_start = (
                entries_meta[idx + 1][1]
                if idx + 1 < len(entries_meta)
                else align_up(written_end, PAGE_ALIGNMENT)
            )
            if next_start > written_end:
                f.write(b"\x00" * (next_start - written_end))


def export_synthetic(out_path: Path) -> None:
    cfg = BssmConfig(
        arch=ARCH_MAP["reversible_mamba2"],
        quant=DTYPE_F32,
        n_layers=2,
        d_model=16,
        d_state=8,
        d_conv=4,
        expand=2,
        n_heads=4,
        vocab_size=64,
        flags=1,
    )
    norm_f = struct.pack("<16f", *([1.0] * 16))
    a_log = struct.pack("<256f", *([-0.5 + 0.001 * i for i in range(256)]))
    tensors = [
        TensorSpec("backbone.norm_f.weight", DTYPE_F32, (16,), norm_f),
        TensorSpec("backbone.layers.0.mixer.A_log", DTYPE_F32, (32, 8), a_log),
    ]
    write_bssm(out_path, cfg, tensors)


def export_hf_dir(hf_dir: Path, out_path: Path, arch_name: str) -> None:
    from safetensors import safe_open  # type: ignore

    cfg_json = json.loads((hf_dir / "config.json").read_text(encoding="utf-8"))
    d_model = int(cfg_json.get("d_model") or cfg_json.get("hidden_size"))
    n_layers = int(cfg_json.get("n_layer") or cfg_json.get("num_hidden_layers"))
    d_state = int(cfg_json.get("state_size") or cfg_json.get("d_state", 16))
    d_conv = int(cfg_json.get("conv_kernel") or cfg_json.get("d_conv", 4))
    expand = int(cfg_json.get("expand", 2))
    n_heads = int(cfg_json.get("num_heads") or cfg_json.get("n_heads", 1))
    vocab_size = int(cfg_json["vocab_size"])

    cfg = BssmConfig(
        arch=ARCH_MAP[arch_name],
        quant=DTYPE_F32,
        n_layers=n_layers,
        d_model=d_model,
        d_state=d_state,
        d_conv=d_conv,
        expand=expand,
        n_heads=n_heads,
        vocab_size=vocab_size,
    )

    tensors: list[TensorSpec] = []
    for st_file in sorted(hf_dir.glob("*.safetensors")):
        with safe_open(str(st_file), framework="numpy") as f:
            for key in f.keys():
                arr = f.get_tensor(key).astype("<f4", copy=False)
                tensors.append(TensorSpec(key[:63], DTYPE_F32, tuple(arr.shape), arr.tobytes()))
    write_bssm(out_path, cfg, tensors)


def main() -> None:
    parser = argparse.ArgumentParser(description="Export Mamba/SSM weights to .bssm v1")
    parser.add_argument("--out", required=True, type=Path, help="Output .bssm file path")
    parser.add_argument("--synthetic", action="store_true", help="Generate synthetic test .bssm")
    parser.add_argument("--hf-dir", type=Path, help="Hugging Face model directory with safetensors")
    parser.add_argument("--arch", default="mamba2", choices=sorted(ARCH_MAP.keys()))
    args = parser.parse_args()

    if args.synthetic:
        export_synthetic(args.out)
    elif args.hf_dir:
        export_hf_dir(args.hf_dir, args.out, args.arch)
    else:
        parser.error("specify either --synthetic or --hf-dir")


if __name__ == "__main__":
    main()
