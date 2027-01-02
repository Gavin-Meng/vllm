# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Contiguous-run coalescing on `CopyPlanner`'s group-wide CPU address columns."""

import numpy as np

CopyOutputs = tuple[np.ndarray, np.ndarray, np.ndarray]  # (dev, cpu, sizes)


def _split_and_emit(
    dev_flat: np.ndarray,
    cpu_flat: np.ndarray,
    sizes_flat: np.ndarray,
    pin_bounds: np.ndarray,
    out: CopyOutputs,
    op_idx: int,
) -> int:
    """Write descriptors, splitting only runs that cross `pin_bounds`."""
    out_dev, out_cpu, out_sizes = out

    def copy_range(lo: int, hi: int, dst_idx: int) -> int:
        n = hi - lo
        if n > 0:
            out_dev[dst_idx : dst_idx + n] = dev_flat[lo:hi]
            out_cpu[dst_idx : dst_idx + n] = cpu_flat[lo:hi]
            out_sizes[dst_idx : dst_idx + n] = sizes_flat[lo:hi]
        return dst_idx + n

    if not len(pin_bounds):
        return copy_range(0, len(sizes_flat), op_idx)

    i0 = np.searchsorted(pin_bounds, cpu_flat, side="right")
    ends = cpu_flat + sizes_flat.astype(np.uint64, copy=False)
    cross_mask = ends > pin_bounds[i0]
    if not cross_mask.any():
        return copy_range(0, len(sizes_flat), op_idx)

    # Exclusive ends on a boundary belong to the preceding registration.
    cross = np.flatnonzero(cross_mask)
    i1 = np.searchsorted(pin_bounds, ends[cross], side="left")
    prev = 0
    for j, stop in zip(cross.tolist(), i1.tolist()):
        op_idx = copy_range(prev, j, op_idx)
        d_ptr, c_ptr, rem = int(dev_flat[j]), int(cpu_flat[j]), int(sizes_flat[j])
        for b_idx in range(int(i0[j]), stop):
            cut = int(pin_bounds[b_idx])
            seg = cut - c_ptr
            out_dev[op_idx], out_cpu[op_idx], out_sizes[op_idx] = d_ptr, c_ptr, seg
            op_idx += 1
            d_ptr += seg
            c_ptr = cut
            rem -= seg
        out_dev[op_idx], out_cpu[op_idx], out_sizes[op_idx] = d_ptr, c_ptr, rem
        op_idx += 1
        prev = j + 1
    return copy_range(prev, len(sizes_flat), op_idx)


def _emit_runs(
    dev_flat: np.ndarray,
    cpu_flat: np.ndarray,
    sizes_flat: np.ndarray,
    pin_bounds: np.ndarray | None,
    out: CopyOutputs,
    op_idx: int,
) -> int:
    if pin_bounds is not None:
        return _split_and_emit(dev_flat, cpu_flat, sizes_flat, pin_bounds, out, op_idx)
    end = op_idx + sizes_flat.size
    out[0][op_idx:end] = dev_flat
    out[1][op_idx:end] = cpu_flat
    out[2][op_idx:end] = sizes_flat
    return end


def fill_direct_group(
    dev_ptrs: np.ndarray,
    cpu_ptrs: np.ndarray,
    sizes: np.ndarray,
    coalesce: bool,
    pin_bounds: np.ndarray | None,
    out: CopyOutputs,
    op_idx: int,
) -> int:
    """Merge adjacent copies only within a row and on both sides of the copy."""
    nrows, ncols = dev_ptrs.shape
    total = nrows * ncols
    dev_flat, cpu_flat = dev_ptrs.ravel(), cpu_ptrs.ravel()
    sizes_flat = sizes.ravel()
    if coalesce and ncols > 1 and nrows > 0:
        # Each row copies a fixed number of bytes per block. A gap on either
        # side (including padding in partial pages) starts a new run.
        page = sizes_flat[::ncols]
        p0 = page[0]
        diff = np.empty(total, dtype=np.uint64)
        np.subtract(dev_flat[1:], dev_flat[:-1], out=diff[:-1])
        rb = ncols - 1
        if p0 != 0 and (page == p0).all():
            # Common case: every row copies the same nonzero page size. Reuse
            # one contiguous 1D diff buffer to check whether all rows coalesce
            # to a single descriptor without allocating 2D intermediates.
            diff[rb::ncols] = p0
            diff[-1] = p0
            if (diff == p0).all():
                np.subtract(cpu_flat[1:], cpu_flat[:-1], out=diff[:-1])
                diff[rb::ncols] = p0
                if (diff == p0).all():
                    return _emit_runs(
                        dev_flat[::ncols],
                        cpu_flat[::ncols],
                        np.full(
                            nrows,
                            np.uint64(p0) * np.uint64(ncols),
                            dtype=np.uint64,
                        ),
                        pin_bounds,
                        out,
                        op_idx,
                    )
            # At least one side has a gap; reuse `diff` for the device side.
            # Row-boundary transitions land at `breaks[ncols::ncols]` and are
            # overwritten with True below.
            breaks = np.empty(total, dtype=np.bool_)
            breaks[1:] = diff[:-1] != p0
            breaks[0::ncols] = True
            if not breaks.all():
                np.subtract(cpu_flat[1:], cpu_flat[:-1], out=diff[:-1])
                breaks[1:] |= diff[:-1] != p0
        else:
            page_1d = np.repeat(page, ncols)
            breaks = np.empty(total, dtype=np.bool_)
            breaks[1:] = diff[:-1] != page_1d[:-1]
            breaks[0::ncols] = True
            if (page == 0).any():
                breaks |= page_1d == 0
            if not breaks.all():
                np.subtract(cpu_flat[1:], cpu_flat[:-1], out=diff[:-1])
                breaks[1:] |= diff[:-1] != page_1d[:-1]

        if not breaks.all():
            idx = np.flatnonzero(breaks)
            dev_flat, cpu_flat = dev_flat[idx], cpu_flat[idx]
            lengths = np.empty(idx.size, dtype=np.uint64)
            if idx.size > 1:
                lengths[:-1] = idx[1:] - idx[:-1]
            lengths[-1] = total - int(idx[-1])
            # Widen signed sizes to uint64 before multiplying: int64 * uint64
            # promotes to float64 in NumPy and loses precision above 2**53.
            sizes_out = sizes_flat[idx].astype(np.uint64, copy=False) * lengths
            return _emit_runs(dev_flat, cpu_flat, sizes_out, pin_bounds, out, op_idx)

    return _emit_runs(dev_flat, cpu_flat, sizes_flat, pin_bounds, out, op_idx)
