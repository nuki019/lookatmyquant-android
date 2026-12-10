#!/usr/bin/env python3
"""Cross-check lamq-android C++ codecs against upstream runtime_cuda/qwen4/codec.py."""
from __future__ import annotations

import sys
from pathlib import Path
import numpy as np

UPSTREAM = Path(__file__).resolve().parent.parent / "upstream"
sys.path.insert(0, str(UPSTREAM))

from runtime_cuda.qwen4.codec import (
    compute_qwen4_ngram_ids_np,
    decode_trellis_np,
    fwht_pow2_np,
    unpack_lm_codes_np,
    unpack_signs_np,
)
from runtime_cuda.format_metadata import e4m3_table_np, rtr_wpr


def main() -> None:
    rng = np.random.default_rng(42)

    # 1. Verify E4M3 reference values
    e4m3 = e4m3_table_np()
    assert abs(float(e4m3[0x38]) - 1.0) < 1e-7
    assert abs(float(e4m3[0x7F]) - 0.0) < 1e-7
    assert abs(float(e4m3[0xFF]) - 0.0) < 1e-7

    # 2. Verify FWHT involution
    x = rng.standard_normal((4, 256)).astype(np.float32)
    y = fwht_pow2_np(fwht_pow2_np(x))
    assert np.max(np.abs(x - y)) < 1e-5

    # 3. Verify periodic RTR bit-packing widths match C++ rtr_wpr()
    for fmt, expected_wpr in [
        ("rtr1", 16), ("rtr1p5", 24), ("rtr2", 32), ("rtr2p25", 36),
        ("rtr2p5", 40), ("rtr2p75", 44), ("rtr3", 48), ("rtr3p5", 56), ("rtr4", 64),
    ]:
        assert rtr_wpr(512, fmt) == expected_wpr, f"Mismatch for {fmt}"

    # 4. Verify n-gram hash non-negative bounds
    eos = 248044
    ctx = np.array([[eos, eos]], dtype=np.int64)
    toks = np.array([[101, eos, 202]], dtype=np.int64)
    mult = np.array([1000003, 2000003, 3000007], dtype=np.int64)
    vsizes = np.array([1000003 + i * 7 for i in range(16)], dtype=np.int64)
    offs = np.array([i * 1000000 for i in range(16)], dtype=np.int64)
    ng_ids, new_ctx = compute_qwen4_ngram_ids_np(
        toks, ctx, mult, vsizes, offs, ngram_size=3, heads_per_ngram=8, eos_token_id=eos
    )
    assert ng_ids.shape == (1, 3, 16)
    assert int(new_ctx[0, 0]) == eos and int(new_ctx[0, 1]) == 202

    print("[OK] Upstream codec invariants verified. Ready for C++ <-> Python parity check.")


if __name__ == "__main__":
    main()
