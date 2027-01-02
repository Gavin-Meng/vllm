# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import pytest
import torch
from PIL import Image

from vllm.multimodal.inputs import (
    MultiModalBatchedField,
    MultiModalFieldElem,
    MultiModalFlatField,
    MultiModalKwargsItem,
    MultiModalSharedField,
    PlaceholderRange,
    batched_tensors_equal,
    nested_tensors_equal,
)
from vllm.multimodal.utils import (
    argsort_mm_positions,
    encode_image_url,
    group_and_batch_mm_items,
)


@pytest.mark.parametrize(
    "case",
    [
        # Single modality
        ## Internally sorted
        dict(
            mm_positions={
                "image": [
                    PlaceholderRange(offset=0, length=2),
                    PlaceholderRange(offset=3, length=2),
                ]
            },
            expected_modality_idxs=[
                ("image", 0),
                ("image", 1),
            ],
        ),
        ## Internally unsorted
        dict(
            mm_positions={
                "image": [
                    PlaceholderRange(offset=3, length=2),
                    PlaceholderRange(offset=0, length=2),
                ]
            },
            expected_modality_idxs=[
                ("image", 1),
                ("image", 0),
            ],
        ),
        # Two modalities
        ## Internally sorted
        dict(
            mm_positions={
                "image": [
                    PlaceholderRange(offset=7, length=4),
                    PlaceholderRange(offset=11, length=5),
                ],
                "audio": [
                    PlaceholderRange(offset=0, length=2),
                    PlaceholderRange(offset=2, length=3),
                ],
            },
            expected_modality_idxs=[
                ("audio", 0),
                ("audio", 1),
                ("image", 0),
                ("image", 1),
            ],
        ),
        ## Interleaved, internally sorted
        dict(
            mm_positions={
                "image": [
                    PlaceholderRange(offset=0, length=4),
                    PlaceholderRange(offset=8, length=2),
                ],
                "audio": [
                    PlaceholderRange(offset=5, length=2),
                    PlaceholderRange(offset=11, length=4),
                ],
            },
            expected_modality_idxs=[
                ("image", 0),
                ("audio", 0),
                ("image", 1),
                ("audio", 1),
            ],
        ),
        ## Interleaved, internally unsorted
        dict(
            mm_positions={
                "image": [
                    PlaceholderRange(offset=8, length=2),
                    PlaceholderRange(offset=0, length=4),
                ],
                "audio": [
                    PlaceholderRange(offset=11, length=4),
                    PlaceholderRange(offset=5, length=2),
                ],
            },
            expected_modality_idxs=[
                ("image", 1),
                ("audio", 1),
                ("image", 0),
                ("audio", 0),
            ],
        ),
        # Three modalities
        ## Internally sorted
        dict(
            mm_positions={
                "image": [
                    PlaceholderRange(offset=15, length=7),
                    PlaceholderRange(offset=22, length=8),
                ],
                "audio": [
                    PlaceholderRange(offset=0, length=2),
                ],
                "video": [
                    PlaceholderRange(offset=3, length=4),
                    PlaceholderRange(offset=7, length=5),
                    PlaceholderRange(offset=12, length=6),
                ],
            },
            expected_modality_idxs=[
                ("audio", 0),
                ("video", 0),
                ("video", 1),
                ("video", 2),
                ("image", 0),
                ("image", 1),
            ],
        ),
        ## Interleaved, internally sorted
        dict(
            mm_positions={
                "image": [
                    PlaceholderRange(offset=0, length=2),
                    PlaceholderRange(offset=2, length=3),
                    PlaceholderRange(offset=20, length=4),
                ],
                "audio": [
                    PlaceholderRange(offset=5, length=2),
                ],
                "video": [
                    PlaceholderRange(offset=8, length=5),
                ],
            },
            expected_modality_idxs=[
                ("image", 0),
                ("image", 1),
                ("audio", 0),
                ("video", 0),
                ("image", 2),
            ],
        ),
        ## Interleaved, internally unsorted
        dict(
            mm_positions={
                "image": [
                    PlaceholderRange(offset=0, length=2),
                    PlaceholderRange(offset=20, length=4),
                    PlaceholderRange(offset=2, length=3),
                ],
                "audio": [
                    PlaceholderRange(offset=5, length=2),
                ],
                "video": [
                    PlaceholderRange(offset=8, length=5),
                ],
            },
            expected_modality_idxs=[
                ("image", 0),
                ("image", 2),
                ("audio", 0),
                ("video", 0),
                ("image", 1),
            ],
        ),
    ],
)
def test_argsort_mm_positions(case):
    mm_positions = case["mm_positions"]
    expected_modality_idxs = case["expected_modality_idxs"]

    modality_idxs = argsort_mm_positions(mm_positions)

    assert modality_idxs == expected_modality_idxs


def test_group_and_batch_mm_items_split_by_fieldset():
    elem = MultiModalFieldElem(
        data=torch.empty(1, dtype=torch.uint8),
        field=MultiModalBatchedField(),
    )
    item1 = MultiModalKwargsItem({"x": elem, "y": elem})
    item2 = MultiModalKwargsItem({"y": elem, "x": elem})
    item3 = MultiModalKwargsItem({"x": elem, "y": elem, "z": elem})
    item4 = MultiModalKwargsItem({"x": elem})
    item5 = MultiModalKwargsItem({"x": elem, "y": elem})

    res = group_and_batch_mm_items([item1, item2, item3, item4, item5])
    assert [num_items for num_items, _ in res] == [2, 1, 1, 1]


@pytest.mark.cpu_test
@pytest.mark.parametrize("layout", ["stack", "concat", "padded_concat"])
@pytest.mark.parametrize(
    ("left_dtype", "right_dtype"),
    [
        (torch.float16, torch.float32),
        (torch.float16, torch.bfloat16),
        (torch.int32, torch.int64),
        (torch.uint8, torch.bfloat16),
        (torch.bfloat16, torch.bfloat16),
        (torch.float16, torch.float16),
        (torch.float32, torch.float32),
    ],
)
def test_group_and_batch_mm_items_promotes_dtype(layout, left_dtype, right_dtype):
    field = (
        MultiModalBatchedField()
        if layout == "stack"
        else MultiModalFlatField(slices=[slice(None)])
    )
    width = 2 if layout == "padded_concat" else 1
    left = torch.ones(1, width, dtype=left_dtype)
    if (left_dtype, right_dtype) == (torch.float16, torch.bfloat16):
        right = torch.tensor([[2.0**-25]], dtype=right_dtype)  # Rounds to zero in FP16.
    elif (left_dtype, right_dtype) == (torch.int32, torch.int64):
        right = torch.tensor([[2**31]], dtype=right_dtype)  # Outside the int32 range.
    elif left_dtype == torch.uint8:
        right = torch.tensor([[127.5]], dtype=right_dtype)
    else:
        # Just above a BF16 midpoint: an intermediate FP16 cast changes rounding.
        right = torch.nextafter(torch.tensor([[1.00390625]]), torch.tensor(torch.inf))
        right = right.to(right_dtype)
    pin = torch.cuda.is_available()
    for tensors in ([left, right], [right, left]):
        items = [
            MultiModalKwargsItem({"x": MultiModalFieldElem(data=t, field=field)})
            for t in tensors
        ]
        [(count, data)] = group_and_batch_mm_items(items, pin_memory=pin)
        if layout == "stack":
            expected = torch.stack(tensors)
        else:
            expected = torch.cat(
                [torch.nn.functional.pad(t, (0, width - t.size(1))) for t in tensors]
            )
        actual = data["x"]
        assert count == 2 and isinstance(actual, torch.Tensor)
        assert actual.is_pinned() == pin
        torch.testing.assert_close(actual, expected, rtol=0, atol=0, check_dtype=False)
        assert actual.dtype == expected.dtype


def test_group_and_batch_mm_items_splits_shared_data_by_dtype():
    elem1 = MultiModalFieldElem(
        data=torch.zeros(1, dtype=torch.int32),
        field=MultiModalSharedField(batch_size=1),
    )
    elem2 = MultiModalFieldElem(
        data=torch.zeros(1, dtype=torch.float32),
        field=MultiModalSharedField(batch_size=1),
    )
    elem3 = MultiModalFieldElem(
        data=[torch.zeros(1, dtype=torch.int32), torch.zeros(1, dtype=torch.float32)],
        field=MultiModalSharedField(batch_size=1),
    )

    res = group_and_batch_mm_items(
        [
            MultiModalKwargsItem({"x": elem1}),
            MultiModalKwargsItem({"x": elem2}),
            MultiModalKwargsItem({"x": elem3}),
        ]
    )

    assert [num_items for num_items, _ in res] == [1, 1, 1]


def test_encode_image_url_uncommon_format_has_valid_mimetype():
    """A format missing from mimetypes.types_map must still produce a
    well-formed type/subtype media type, not a bare 'image'."""
    # ".tga" is not registered in mimetypes.types_map, so it exercises the
    # fallback path; Pillow can still encode it.
    url = encode_image_url(Image.new("RGB", (2, 2)), format="TGA")
    mimetype = url.removeprefix("data:").split(";", 1)[0]
    assert mimetype == "image/tga"


def test_group_and_batch_mm_items_split_by_shared_data():
    elem1 = MultiModalFieldElem(
        data=torch.zeros(1, dtype=torch.uint8),
        field=MultiModalSharedField(batch_size=1),
    )
    elem2 = MultiModalFieldElem(
        data=torch.zeros(2, dtype=torch.uint8),
        field=MultiModalSharedField(batch_size=1),
    )
    item1 = MultiModalKwargsItem({"x": elem1})
    item2 = MultiModalKwargsItem({"x": elem1})
    item3 = MultiModalKwargsItem({"x": elem2})
    item4 = MultiModalKwargsItem({"x": elem1})
    item5 = MultiModalKwargsItem({"x": elem2})

    res = group_and_batch_mm_items([item1, item2, item3, item4, item5])
    assert [num_items for num_items, _ in res] == [2, 1, 1, 1]


def test_batched_tensors_equal_requires_matching_keys():
    t = torch.tensor([1, 2, 3], dtype=torch.int64)
    empty: dict[str, torch.Tensor] = {}

    assert batched_tensors_equal(empty, empty)
    assert batched_tensors_equal({"a": t}, {"a": t.clone()})
    assert not batched_tensors_equal({"a": t}, {"a": t, "b": t})
    assert not batched_tensors_equal({"a": t, "b": t}, {"a": t})
    assert not batched_tensors_equal({"a": t}, {"b": t})
    assert not batched_tensors_equal({"a": t}, {"a": t.to(torch.int32)})


def test_nested_tensors_equal_dtypes_shapes_identity_and_containers(monkeypatch):
    t_i64 = torch.tensor([1, 2, 3], dtype=torch.int64)
    t_i32 = t_i64.to(torch.int32)
    t_f32 = torch.tensor([1.0, 2.0], dtype=torch.float32)
    t_bf16 = t_f32.to(torch.bfloat16)
    t_inf = torch.tensor([1.0, float("inf")], dtype=torch.float32)
    t_nan = torch.tensor([1.0, float("nan")], dtype=torch.float32)

    assert nested_tensors_equal(t_i64, t_i64.clone())
    assert nested_tensors_equal(t_f32, t_bf16, check_dtype=False)
    assert not nested_tensors_equal(t_f32, t_bf16, check_dtype=True)
    assert not nested_tensors_equal(t_i64, t_i32, check_dtype=True)
    assert nested_tensors_equal(t_i64, t_i32, check_dtype=False)
    assert not nested_tensors_equal(torch.zeros(2, 3), torch.zeros(3, 2))
    assert not nested_tensors_equal(torch.zeros(2, 3), torch.zeros(6))
    assert nested_tensors_equal(t_inf, t_inf)
    assert not nested_tensors_equal(t_nan, t_nan)
    assert nested_tensors_equal([t_i64, (t_f32,)], [t_i64.clone(), (t_f32.clone(),)])
    assert not nested_tensors_equal([t_i64], (t_i64,))
    assert not nested_tensors_equal(t_i64, [t_i64])
    assert not nested_tensors_equal([t_i64], t_i64)
    assert not nested_tensors_equal(t_i64, None)
    assert not nested_tensors_equal(None, t_i64)
    assert not nested_tensors_equal(1, t_i64)
    assert nested_tensors_equal(3.14, 3.14)
    assert not nested_tensors_equal(float("nan"), float("nan"))

    # Dtype mismatch with check_dtype=True must short-circuit before
    # invoking torch.equal (which ignores dtypes and casts/scans elements).
    def _fail_torch_equal(*args, **kwargs):
        raise AssertionError("torch.equal should have been short-circuited")

    monkeypatch.setattr(torch, "equal", _fail_torch_equal)
    assert not nested_tensors_equal(t_f32, t_bf16, check_dtype=True)
    assert not nested_tensors_equal(t_i64, t_i32, check_dtype=True)
    assert not nested_tensors_equal(t_i64, [t_i64])


def test_multimodal_field_elem_equality_compares_field_attrs_first(monkeypatch):
    data = torch.tensor([1, 2, 3], dtype=torch.int64)
    nested = [torch.tensor([1, 2], dtype=torch.int64)]

    # Differing field attributes must compare unequal even with identical data.
    assert MultiModalFieldElem(
        data, MultiModalBatchedField(keep_on_cpu=False)
    ) != MultiModalFieldElem(data, MultiModalBatchedField(keep_on_cpu=True))
    assert MultiModalFieldElem(
        data, MultiModalFlatField(slices=[slice(0, 2)], dim=0)
    ) != MultiModalFieldElem(data, MultiModalFlatField(slices=[slice(0, 2)], dim=1))
    assert MultiModalFieldElem(
        data, MultiModalFlatField(slices=[slice(0, 2)], dim=0)
    ) != MultiModalFieldElem(data, MultiModalFlatField(slices=[slice(0, 3)], dim=0))
    assert MultiModalFieldElem(
        data, MultiModalSharedField(batch_size=1)
    ) != MultiModalFieldElem(data, MultiModalSharedField(batch_size=4))

    # Matching fields with matching data (regardless of skip_mm_cache or None).
    shared_field = MultiModalSharedField(batch_size=2)
    assert MultiModalFieldElem(
        data, shared_field, skip_mm_cache=False
    ) == MultiModalFieldElem(data.clone(), shared_field, skip_mm_cache=True)
    assert MultiModalFieldElem(None, shared_field) == MultiModalFieldElem(
        None, MultiModalSharedField(batch_size=2)
    )
    assert MultiModalFieldElem(None, shared_field) != MultiModalFieldElem(
        None, MultiModalSharedField(batch_size=3)
    )
    assert MultiModalFieldElem(None, shared_field) != MultiModalFieldElem(
        nested, shared_field
    )
    assert MultiModalFieldElem(nested, shared_field) != MultiModalFieldElem(
        None, shared_field
    )

    # Field mismatch must short-circuit before comparing tensor data.
    def _fail_torch_equal(*args, **kwargs):
        raise AssertionError("torch.equal should not run when fields differ")

    monkeypatch.setattr(torch, "equal", _fail_torch_equal)
    assert MultiModalFieldElem(
        data, MultiModalBatchedField(keep_on_cpu=False)
    ) != MultiModalFieldElem(data, MultiModalBatchedField(keep_on_cpu=True))
    assert MultiModalFieldElem(data, MultiModalBatchedField()) != MultiModalFieldElem(
        data, MultiModalFlatField(slices=[slice(0, 3)])
    )
