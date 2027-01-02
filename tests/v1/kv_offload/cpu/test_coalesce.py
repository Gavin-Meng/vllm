# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Unit tests for contiguous-run coalescing in `CopyPlanner`."""

import numpy as np
import pytest

from vllm.v1.kv_offload.cpu.coalesce import fill_direct_group

PAGE = 4096


def _make_out(n: int, dtype=np.uint64):
    return (
        np.empty(n, dtype=np.uint64),
        np.empty(n, dtype=np.uint64),
        np.empty(n, dtype=dtype),
    )


@pytest.mark.parametrize("sizes_dtype", [np.uint64, np.int64])
def test_fill_direct_group_accepts_2d_sizes(sizes_dtype: type) -> None:
    """2D `sizes` matching `dev_ptrs.shape` must coalesce without IndexError."""
    dev = (np.arange(16, dtype=np.uint64).reshape(4, 4) + 1) * PAGE
    cpu = (np.arange(16, dtype=np.uint64).reshape(4, 4) + 10) * PAGE
    sizes_2d = np.full((4, 4), PAGE, dtype=sizes_dtype)
    out = _make_out(16, dtype=sizes_dtype)

    n = fill_direct_group(dev, cpu, sizes_2d, True, None, out, 0)
    assert n == 4
    np.testing.assert_array_equal(out[0][:n], dev[:, 0])
    np.testing.assert_array_equal(out[1][:n], cpu[:, 0])
    np.testing.assert_array_equal(out[2][:n], np.full(4, 4 * PAGE, dtype=sizes_dtype))


@pytest.mark.parametrize("sizes_dtype", [np.uint64, np.int64])
def test_fill_direct_group_preserves_exact_sizes_above_2_to_53(
    sizes_dtype: type,
) -> None:
    """Coalesced byte sizes above 2**53 must stay exact (no float64 promotion)."""
    # (1 << 54) + 1 is odd and exceeds IEEE-754 float64 exact integer range (2**53).
    big_page = (1 << 54) + 1
    base = 100
    dev = np.array(
        [
            [i * big_page for i in range(4)],
            [(4 + i) * big_page for i in range(4)],
        ],
        dtype=np.uint64,
    )
    cpu = np.array(
        [
            [base + i * big_page for i in range(4)],
            [base + (4 + i) * big_page for i in range(4)],
        ],
        dtype=np.uint64,
    )
    sizes = np.full(8, big_page, dtype=sizes_dtype)
    out = _make_out(8, dtype=np.uint64)

    n = fill_direct_group(dev, cpu, sizes, True, None, out, 0)
    assert n == 2
    np.testing.assert_array_equal(
        out[2][:n], np.array([4 * big_page, 4 * big_page], dtype=np.uint64)
    )


def test_fill_direct_group_splits_runs_crossing_pin_bounds() -> None:
    """Coalesced runs crossing registration boundaries split accurately."""
    dev = np.array([[0x10000 + i * PAGE for i in range(6)]], dtype=np.uint64)
    cpu = np.array([[0x1000 + i * PAGE for i in range(6)]], dtype=np.uint64)
    sizes = np.full(6, PAGE, dtype=np.int64)
    # Boundary in the middle of the contiguous 6-page run (after page 2) and
    # another exact boundary after page 4.
    pin_bounds = np.array(
        [0x1000 + 2 * PAGE, 0x1000 + 4 * PAGE, np.iinfo(np.uint64).max],
        dtype=np.uint64,
    )
    out = _make_out(6, dtype=np.int64)

    n = fill_direct_group(dev, cpu, sizes, True, pin_bounds, out, 0)
    assert n == 3
    np.testing.assert_array_equal(
        out[0][:n], [0x10000, 0x10000 + 2 * PAGE, 0x10000 + 4 * PAGE]
    )
    np.testing.assert_array_equal(
        out[1][:n], [0x1000, 0x1000 + 2 * PAGE, 0x1000 + 4 * PAGE]
    )
    np.testing.assert_array_equal(out[2][:n], [2 * PAGE, 2 * PAGE, 2 * PAGE])


def test_fill_direct_group_heterogeneous_rows_and_zero_size() -> None:
    """Different page sizes per row and zero-sized rows must not merge across gaps."""
    dev = np.array(
        [
            [0, 100, 200, 300],
            [500, 700, 800, 1500],
            [2000, 2000, 2000, 2000],
        ],
        dtype=np.uint64,
    )
    cpu = np.array(
        [
            [10, 110, 210, 310],
            [510, 710, 810, 1510],
            [2010, 2010, 2010, 2010],
        ],
        dtype=np.uint64,
    )
    sizes = np.array(
        [100] * 4 + [100] * 4 + [0] * 4,
        dtype=np.uint64,
    )
    out = _make_out(12)

    n = fill_direct_group(dev, cpu, sizes, True, None, out, 0)
    # Row 0 merges into 1 op; row 1 has gaps at idx 1 & 3 -> 3 ops; row 2 has
    # page==0 -> 4 ops.
    assert n == 8
    np.testing.assert_array_equal(
        out[0][:n], [0, 500, 700, 1500, 2000, 2000, 2000, 2000]
    )
    np.testing.assert_array_equal(
        out[1][:n], [10, 510, 710, 1510, 2010, 2010, 2010, 2010]
    )
    np.testing.assert_array_equal(out[2][:n], [400, 100, 200, 100, 0, 0, 0, 0])


def test_fill_direct_group_edge_shapes() -> None:
    """Empty rows, single-column rows, and coalesce=False copy directly."""
    # Empty group (0 rows)
    empty = np.empty((0, 4), dtype=np.uint64)
    empty_sizes = np.empty(0, dtype=np.uint64)
    out = _make_out(16)
    assert fill_direct_group(empty, empty, empty_sizes, True, None, out, 2) == 2

    # Single-column group
    dev1 = np.array([[10], [20]], dtype=np.uint64)
    cpu1 = np.array([[100], [200]], dtype=np.uint64)
    sizes1 = np.array([PAGE, PAGE], dtype=np.uint64)
    n = fill_direct_group(dev1, cpu1, sizes1, True, None, out, 0)
    assert n == 2
    np.testing.assert_array_equal(out[0][:n], [10, 20])

    # coalesce=False leaves contiguous blocks unmerged
    dev = np.arange(8, dtype=np.uint64).reshape(2, 4) * PAGE
    cpu = np.arange(8, dtype=np.uint64).reshape(2, 4) * PAGE
    sizes = np.full(8, PAGE, dtype=np.uint64)
    n = fill_direct_group(dev, cpu, sizes, False, None, out, 0)
    assert n == 8
    np.testing.assert_array_equal(out[2][:n], sizes)


def test_fill_direct_group_full_row_int64_no_overflow() -> None:
    """Full-row coalesce with int64 sizes > 2**63-1 widens to uint64."""
    p0 = (1 << 60) + 1
    ncols = 8
    nrows = 2
    dev = (np.arange(nrows * ncols, dtype=np.uint64) * np.uint64(p0)).reshape(
        nrows, ncols
    )
    cpu = (np.arange(nrows * ncols, dtype=np.uint64) * np.uint64(p0)).reshape(
        nrows, ncols
    )
    sizes = np.full((nrows, ncols), p0, dtype=np.int64)
    out = _make_out(nrows)
    n = fill_direct_group(dev, cpu, sizes, True, None, out, 0)
    assert n == nrows
    expected = np.uint64(p0) * np.uint64(ncols)
    assert expected > np.uint64((1 << 63) - 1)
    assert out[2].dtype == np.uint64
    assert np.array_equal(out[2][:n], np.full(nrows, expected, dtype=np.uint64))
