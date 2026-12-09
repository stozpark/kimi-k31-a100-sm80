# SPDX-License-Identifier: Apache-2.0
"""Opt-in SM80 QDQ helpers. No scale-rule or precision change.

The direct round path produces the decoded E4M3FN value without materializing
an intermediate FP8 byte. Keep the reference codec available for parity.
"""
import os

import torch

from vllm.logger import init_logger
from vllm.triton_utils import tl, triton

logger = init_logger(__name__)

INPUT_CONFIGS = ((4, 512, 2), (1, 64, 1), (1, 128, 1),
                 (1, 256, 1), (1, 512, 2), (2, 128, 1), (2, 256, 2))
EPILOGUE_CONFIGS = ((128, 4), (32, 1), (64, 1), (128, 1),
                    (128, 2), (256, 2), (256, 4))


@triton.jit
def round_e4m3_to_f32(x):
    """Equivalent to decode(encode(x)), including RNE ties and signed zero.

    Normal E4M3 magnitudes have 3 fraction bits in FP32; rounding the
    FP32 significand directly skips the exponent rebias and byte roundtrip.
    Subnormals use the same 2^-9 grid and magic-add RNE as the stock codec.
    NaNs are canonicalized with their original sign, infinities saturate.
    """
    x = x.to(tl.float32)
    bits = x.to(tl.uint32, bitcast=True)
    sign = bits & 0x80000000
    ax = tl.minimum(tl.abs(x), 448.0)
    abits = ax.to(tl.uint32, bitcast=True)
    lsb = (abits >> 20) & 1
    normal = (abits + 0x7FFFF + lsb) & 0x7FF00000
    sub_code = (ax * 512.0 + 12582912.0).to(
        tl.uint32, bitcast=True) - 0x4B400000
    sub = (sub_code.to(tl.float32) * (1.0 / 512.0)).to(
        tl.uint32, bitcast=True)
    mag = tl.where(ax >= 0.015625, normal, sub)
    mag = tl.where(x != x, 0x7FC00000, mag).to(tl.uint32)
    return (sign | mag).to(tl.float32, bitcast=True)


def input_config(x):
    """None preserves stock dispatch. No host sync or value-dependent guard."""
    mode = os.getenv("KIMI_SM80_QDQ_INPUT", "stock")
    direct = os.getenv("KIMI_SM80_QDQ_ROUND", "stock") in ("input", "both")
    if mode == "stock" and not direct:
        return None
    if not (x.ndim == 2 and 1 <= x.shape[0] <= 8 and x.shape[1] % 32 == 0
            and x.dtype == torch.bfloat16 and x.is_contiguous() and x.is_cuda
            and torch.cuda.get_device_capability(x.device) == (8, 0)):
        return None
    from vllm import envs
    if envs.VLLM_BATCH_INVARIANT:
        return None
    tile = INPUT_CONFIGS[0] if mode == "stock" else tuple(map(int, mode.split(",")))
    if tile not in INPUT_CONFIGS:
        raise ValueError("unsupported SM80 input QDQ geometry")
    logger.info_once("SM80 Marlin low-M input QDQ: tile=%s direct_round=%s", tile, direct)
    return (*tile, direct)


def epilogue_config():
    mode = os.getenv("KIMI_SM80_QDQ_EPILOGUE", "stock")
    direct = os.getenv("KIMI_SM80_QDQ_ROUND", "stock") in ("epilogue", "both")
    tile = EPILOGUE_CONFIGS[0] if mode == "stock" else tuple(map(int, mode.split(",")))
    if tile not in EPILOGUE_CONFIGS:
        raise ValueError("unsupported SM80 epilogue QDQ geometry")
    return (*tile, direct)
