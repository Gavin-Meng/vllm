# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import random
from types import SimpleNamespace

import pytest

from tests.v1.core.utils import create_requests, create_scheduler
from vllm.sampling_params import RepetitionDetectionParams, SamplingParams
from vllm.v1 import utils as v1_utils
from vllm.v1.core.kv_cache_manager import KVCacheBlocks
from vllm.v1.core.sched.async_scheduler import AsyncScheduler
from vllm.v1.core.sched.output import IterationDetails
from vllm.v1.core.sched.scheduler import Scheduler
from vllm.v1.core.sched.utils import check_stop
from vllm.v1.outputs import DraftTokenIds, ModelRunnerOutput
from vllm.v1.request import Request, RequestStatus


def test_record_function_or_nullcontext_caches_noop_and_preserves_custom(monkeypatch):
    monkeypatch.setattr(v1_utils, "_PROFILER_FUNC", None)
    monkeypatch.setattr(v1_utils.envs, "VLLM_CUSTOM_SCOPES_FOR_PROFILING", False)
    monkeypatch.setattr(v1_utils.envs, "VLLM_NVTX_SCOPES_FOR_PROFILING", False)

    ctx1 = v1_utils.record_function_or_nullcontext("scope_a")
    ctx2 = v1_utils.record_function_or_nullcontext("scope_b")
    assert ctx1 is ctx2
    with ctx1, ctx2:
        pass

    entered: list[str] = []
    exited: list[str] = []

    class _CustomCtx:
        def __init__(self, name: str) -> None:
            self._name = name

        def __enter__(self):
            entered.append(self._name)
            return self

        def __exit__(self, *exc_info):
            exited.append(self._name)

    monkeypatch.setattr(v1_utils, "_PROFILER_FUNC", _CustomCtx)
    with v1_utils.record_function_or_nullcontext("custom_scope"):
        pass
    assert entered == ["custom_scope"]
    assert exited == ["custom_scope"]


def test_check_stop_direct_paths():
    sp = SamplingParams(
        max_tokens=4,
        min_tokens=2,
        stop_token_ids=[77],
        repetition_detection=RepetitionDetectionParams(
            max_pattern_size=2,
            min_pattern_size=2,
            min_count=2,
        ),
    )
    sp.update_from_generation_config({}, 2)
    req = Request(
        request_id="r0",
        prompt_token_ids=[1, 2, 3],
        mm_features=None,
        sampling_params=sp,
        pooling_params=None,
    )

    req.append_output_token_ids(77)
    assert check_stop(req, max_model_len=10)
    assert req.status == RequestStatus.FINISHED_STOPPED
    assert req.stop_reason == 77

    req2 = Request(
        request_id="r1",
        prompt_token_ids=[1, 2, 3],
        mm_features=None,
        sampling_params=sp,
        pooling_params=None,
    )
    req2.append_output_token_ids([10, 20, 30, 10])
    assert check_stop(req2, max_model_len=10)
    assert req2.status == RequestStatus.FINISHED_LENGTH_CAPPED

    sp3 = SamplingParams(
        max_tokens=10,
        repetition_detection=RepetitionDetectionParams(
            max_pattern_size=2,
            min_pattern_size=2,
            min_count=2,
        ),
    )
    sp3.update_from_generation_config({}, 2)
    req3 = Request(
        request_id="r2",
        prompt_token_ids=[1, 2, 3],
        mm_features=None,
        sampling_params=sp3,
        pooling_params=None,
    )
    req3.append_output_token_ids([10, 20, 10, 20])
    assert check_stop(req3, max_model_len=20)
    assert req3.status == RequestStatus.FINISHED_REPETITION
    assert req3.stop_reason == "repetition_detected"


def test_make_cached_request_data_empty_blocks_pp_and_iteration_details():
    scheduler = create_scheduler(
        model="facebook/opt-125m",
        max_num_seqs=4,
        max_num_batched_tokens=64,
        max_model_len=256,
        num_blocks=64,
        block_size=16,
        async_scheduling=False,
    )
    reqs = create_requests(num_requests=3, num_tokens=16, max_tokens=32, block_size=16)
    for req in reqs:
        scheduler.add_request(req)
        req.num_computed_tokens = 16
        req.is_prefill_chunk = False
    reqs[0].append_output_token_ids(10)
    reqs[1].append_output_token_ids(11)
    reqs[1].is_prefill_chunk = True

    non_empty_blocks = KVCacheBlocks(([SimpleNamespace(block_id=7)],))
    req_to_new_blocks = {
        reqs[0].request_id: scheduler.kv_cache_manager.empty_kv_cache_blocks,
        reqs[1].request_id: non_empty_blocks,
        reqs[2].request_id: scheduler.kv_cache_manager.empty_kv_cache_blocks,
    }

    # Verify both the empty-blocks fast path and the PP token-slicing path.
    scheduler.use_pp = True
    details = IterationDetails()
    cached = scheduler._make_cached_request_data(
        running_reqs=reqs,
        num_scheduled_tokens={
            reqs[0].request_id: 1,
            reqs[1].request_id: 4,
            reqs[2].request_id: 2,
        },
        spec_decode_tokens={reqs[1].request_id: [99, 100]},
        req_to_new_blocks=req_to_new_blocks,
        iteration_details=details,
    )
    assert cached.req_ids == [r.request_id for r in reqs]
    assert cached.new_block_ids == [None, ([7],), None]
    assert cached.num_output_tokens == [1, 1, 0]
    assert cached.new_token_ids == [[10], [11], []]
    assert details.num_decode_requests == 2
    assert details.num_decode_tokens == 3


@pytest.mark.parametrize("async_scheduling", [False, True])
@pytest.mark.parametrize("seed", [11, 29])
def test_scheduler_mixed_transitions_and_shuffled_worker_order(
    async_scheduling: bool,
    seed: int,
) -> None:
    """Exercise schedule() and update_from_output() across chunked prefill,
    decode, speculative decoding, EOS/stop/repetition/length termination,
    shuffled worker outputs, and mid-flight aborts."""
    rng = random.Random(seed)
    scheduler = create_scheduler(
        model="facebook/opt-125m",
        max_num_seqs=16,
        max_num_batched_tokens=64,
        max_model_len=128,
        num_blocks=36,
        block_size=16,
        enable_chunked_prefill=True,
        async_scheduling=async_scheduling,
        enable_prefix_caching=True,
        num_speculative_tokens=2,
        per_request_spec_decode_metrics="detailed",
    )

    reqs: list[Request] = []
    for i in range(18):
        prompt_len = rng.randint(4, 34)
        max_tokens = rng.randint(3, 18)
        if i % 4 == 0:
            sp = SamplingParams(
                max_tokens=max_tokens,
                min_tokens=rng.randint(0, 3),
                stop_token_ids=[55, 77],
                repetition_detection=RepetitionDetectionParams(
                    max_pattern_size=3,
                    min_pattern_size=2,
                    min_count=2,
                ),
            )
        elif i % 4 == 1:
            sp = SamplingParams(
                max_tokens=max_tokens,
                ignore_eos=False,
                stop_token_ids=[88],
            )
        else:
            sp = SamplingParams(max_tokens=max_tokens, ignore_eos=True)
        reqs.extend(
            create_requests(
                num_requests=1,
                num_tokens=prompt_len,
                max_tokens=max_tokens,
                block_size=16,
                sampling_params=sp,
                req_ids=[f"r{i}"],
                stop_token_ids=list(sp.stop_token_ids),
            )
        )

    for req in reqs:
        scheduler.add_request(req)

    eos_id = reqs[0].sampling_params.eos_token_id
    assert eos_id is not None

    steps = 0
    saw_spec = False
    saw_finish = False
    for step in range(80):
        sched_out = scheduler.schedule()
        steps += 1
        scheduled_ids = list(sched_out.num_scheduled_tokens.keys())
        spec_req_id, spec_tokens = (
            next(iter(sched_out.scheduled_spec_decode_tokens.items()))
            if sched_out.scheduled_spec_decode_tokens
            else (None, None)
        )
        if spec_req_id is not None:
            saw_spec = True

        if not scheduled_ids and not scheduler.requests:
            break

        worker_ids = list(scheduled_ids)
        rng.shuffle(worker_ids)

        sampled_token_ids: list[list[int]] = []
        num_drafted: list[int] = []
        num_verified: list[int] = []
        for rid in worker_ids:
            req = scheduler.requests.get(rid)
            is_prefill = (
                req is not None and req.num_computed_tokens < req.num_prompt_tokens
            )
            if is_prefill and step % 3 == 0:
                sampled_token_ids.append([])
                num_drafted.append(0)
                num_verified.append(0)
                continue
            if rid == spec_req_id and spec_tokens:
                k_draft = len(spec_tokens)
                k_acc = rng.randint(0, k_draft)
                sampled_token_ids.append(
                    [1000 + step * 10 + j for j in range(1 + k_acc)]
                )
                num_drafted.append(k_draft)
                num_verified.append(k_draft)
                continue
            roll = rng.random()
            if roll < 0.06:
                sampled_token_ids.append([eos_id])
            elif roll < 0.12:
                sampled_token_ids.append([rng.choice([55, 77, 88])])
            elif roll < 0.18:
                last = req.output_token_ids[-1] if req and req.output_token_ids else 42
                sampled_token_ids.append([last])
            else:
                rid_offset = sum((idx + 1) * ord(c) for idx, c in enumerate(rid))
                sampled_token_ids.append([100 + ((step * 7 + rid_offset) % 50)])
            num_drafted.append(0)
            num_verified.append(0)

        mro = ModelRunnerOutput(
            req_ids=worker_ids,
            sampled_token_ids=sampled_token_ids,
            logprobs=None,
            prompt_logprobs_dict={},
            pooler_output=[],
            num_drafted_tokens_per_req=num_drafted if spec_req_id is not None else None,
            num_verified_tokens_per_req=(
                num_verified if spec_req_id is not None else None
            ),
        )
        eco = scheduler.update_from_output(sched_out, mro)
        if any(
            out.finish_reason is not None
            for client_out in eco.values()
            for out in client_out.outputs
        ):
            saw_finish = True

        running_ids = [r.request_id for r in scheduler.running]
        if running_ids and step % 2 == 0:
            target = rng.choice(running_ids)
            scheduler.update_draft_token_ids(
                DraftTokenIds(req_ids=[target], draft_token_ids=[[-1, -2]])
            )
        if step == 15 and scheduler.running:
            scheduler.finish_requests(
                scheduler.running[-1].request_id,
                finished_status=RequestStatus.FINISHED_ABORTED,
            )

    assert steps >= 15
    assert saw_spec
    assert saw_finish
    assert isinstance(
        create_scheduler(model="facebook/opt-125m", async_scheduling=async_scheduling),
        AsyncScheduler if async_scheduling else Scheduler,
    )
