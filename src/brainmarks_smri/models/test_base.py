import pytest
import torch
import torch.nn as nn

from brainmarks_smri.models.base import capture_block_outputs, resolve_depth


def test_resolve_depth():
    assert resolve_depth(None, 12) == 12
    assert resolve_depth(4, 12) == 4
    assert resolve_depth(1.0, 24) == 24
    assert resolve_depth(1 / 3, 32) == 11
    assert resolve_depth(0.5, 6) == 3
    assert resolve_depth(0.01, 12) == 1
    for depth in (0, 13, 1.5):
        with pytest.raises(ValueError):
            resolve_depth(depth, 12)


def test_capture_block_outputs():
    blocks = nn.ModuleList([nn.Linear(4, 4) for _ in range(3)])
    x = torch.randn(2, 4)
    with capture_block_outputs(blocks, [1, 2, 3, 2]) as outputs:
        first = blocks[0](x)
        second = blocks[1](first)
        blocks[2](second)
    # the last block is left to the caller
    assert sorted(outputs) == [1, 2]
    torch.testing.assert_close(outputs[1], first)
    torch.testing.assert_close(outputs[2], second)
    # hooks are removed on exit
    assert all(not block._forward_hooks for block in blocks)
