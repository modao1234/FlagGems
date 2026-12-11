# Copyright 2026 FlagOS Contributors
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import logging

import torch
import triton
import triton.language as tl

from flag_gems.fused.swiglu import swiglu as _generic_swiglu
from flag_gems.runtime import torch_device_fn

logger = logging.getLogger(__name__)


@triton.jit
def _swiglu_packed(
    X,
    Y,
    rows,
    H: tl.constexpr,
    BLOCK_ROWS: tl.constexpr,
    BLOCK_COLS: tl.constexpr,
    ROUND_AND_REUSE: tl.constexpr = False,
    FULL_TILES: tl.constexpr = False,
):
    col = tl.program_id(0) * BLOCK_COLS + tl.arange(0, BLOCK_COLS)
    row = tl.program_id(1) * BLOCK_ROWS + tl.arange(0, BLOCK_ROWS)
    col = col[None, :]
    row = row[:, None]
    if FULL_TILES:
        mask = None
        other = None
    else:
        mask = (row < rows) & (col < H)
        other = 0
    offset = row * (2 * H) + col
    gate = tl.load(X + offset, mask, other).to(tl.float32)
    up = tl.load(X + offset + H, mask, other).to(tl.float32)
    if ROUND_AND_REUSE:
        # Match H3: round the SiLU result to BF16 before multiplying by up.
        log2_e: tl.constexpr = 1.4426950408889634
        activated = gate * (1.0 / (1.0 + tl.exp2(-log2_e * gate)))
        activated = activated.to(tl.bfloat16).to(tl.float32)
        tl.store(X + offset, activated * up, mask)
    else:
        tl.store(Y + row * H + col, gate * tl.sigmoid(gate) * up, mask)


def _is_packed_bf16(input_tensor):
    return (
        input_tensor.ndim >= 2
        and input_tensor.is_cuda
        and input_tensor.dtype == torch.bfloat16
        and input_tensor.is_contiguous()
        and input_tensor.shape[-1] == 14336
        and 400000 <= input_tensor.numel() < (1 << 31)
    )


def _launch_packed_swiglu(input_tensor, out, *, round_and_reuse=False):
    width = input_tensor.shape[-1] // 2
    rows = input_tensor.numel() // input_tensor.shape[-1]
    block_rows, block_cols = 8, 1024
    grid = (triton.cdiv(width, block_cols), triton.cdiv(rows, block_rows))
    with torch_device_fn.device(input_tensor.device):
        _swiglu_packed[grid](
            input_tensor,
            out,
            rows,
            width,
            block_rows,
            block_cols,
            ROUND_AND_REUSE=round_and_reuse,
            FULL_TILES=(
                round_and_reuse
                and rows % block_rows == 0
                and width % block_cols == 0
            ),
            num_warps=8,
        )


def swiglu(input_tensor, quantizer=None):
    if not _is_packed_bf16(input_tensor) or quantizer is not None:
        return _generic_swiglu(input_tensor, quantizer)

    logger.debug("GEMS_HYGON SWIGLU")
    out = torch.empty(
        input_tensor.shape[:-1] + (input_tensor.shape[-1] // 2,),
        device=input_tensor.device,
        dtype=input_tensor.dtype,
    )
    _launch_packed_swiglu(input_tensor, out)
    return out


def try_swiglu_with_activation_rounding_(input_tensor):
    """Return the updated gate view, or None if the Hygon fast path cannot run."""
    if (
        not _is_packed_bf16(input_tensor)
        or torch.is_grad_enabled()
        or torch.compiler.is_compiling()
    ):
        return None

    logger.debug("GEMS_HYGON SWIGLU_WITH_ACTIVATION_ROUNDING_")
    _launch_packed_swiglu(input_tensor, input_tensor, round_and_reuse=True)
    torch.autograd.graph.increment_version(input_tensor)
    return input_tensor[..., : input_tensor.shape[-1] // 2]
