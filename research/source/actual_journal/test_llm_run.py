"""Local control-flow checks. These tests do not run a 7B model."""
import json
from types import SimpleNamespace

import numpy as np
import pytest

from llm_run import compare, placement, validate_trace


def test_zero_trace_negative_control(tmp_path):
    trace = tmp_path / "trace"
    assert validate_trace(trace, "stock", 12)["calls"] == 0
    trace.touch()
    with pytest.raises(ValueError, match="No actual routed"):
        validate_trace(trace, "hook", 12)


def test_hook_and_native_trace_checks(tmp_path):
    trace = tmp_path / "trace"
    row = dict(pid=12, op="rope_neox", backend="cpu", requested_backend="cuda",
               heads=1, positions=2, head_dim=4, rotation_pairs=4, input_bytes=32,
               output_bytes=32, position_bytes=8, transfer_d2h_bytes=40, transfer_h2d_bytes=32,
               finite=True, native_checked=False)
    trace.write_text(json.dumps(row))
    assert validate_trace(trace, "hook", 12)["calls"] == 1
    with pytest.raises(ValueError):
        validate_trace(trace, "stock", 12)
    with pytest.raises(ValueError):
        validate_trace(trace, "hook", 13)
    row.update(native_checked=True, relative_l2=1e-7, transfer_d2h_bytes=72)
    trace.write_text(json.dumps(row))
    assert validate_trace(trace, "validation", 12)["native_checked"]
    row.update(relative_l2=1e-2)
    trace.write_text(json.dumps(row))
    with pytest.raises(ValueError):
        validate_trace(trace, "validation", 12)


def test_quality_requires_common_tokens_and_compares_whole_vocabulary(tmp_path):
    p = dict(name="example", prompt_token_ids=[0, 1], forced_token_ids=[1, 0], greedy_token_ids=[0, 0])
    shared = dict(parameters=1, metadata={}, vocabulary_size=3, settings={}, placement={}, binaries={},
                  prompts=[p], teacher_logit_positions=2, budget_mib=0)
    a = dict(shared, mode="stock", logits_file="a.npy")
    b = dict(shared, mode="hook", logits_file="b.npy")
    params = SimpleNamespace(max_logit_rel=1e-3, max_nll_delta=.02)
    x = np.array([[3, 2, 1], [4, 0, 1]], dtype=np.float32)
    np.save(tmp_path / a["logits_file"], x)
    np.save(tmp_path / b["logits_file"], x)
    assert compare(a, b, tmp_path, params)["passed"]
    # The greedy token is unchanged while a non-leading logit changes.
    x[1, 2] = -30
    np.save(tmp_path / b["logits_file"], x)
    assert not compare(a, b, tmp_path, params)["passed"]
    with pytest.raises(ValueError, match="Inputs"):
        compare(a, dict(b, prompts=[dict(p, forced_token_ids=[2, 1])]), tmp_path, params)


def test_gpu_placement_is_verified():
    log = "llama: offloaded 29/29 layers to GPU\nllama: CUDA0 model buffer size = 4321.50 MiB\n"
    assert placement(log, -1)["offloaded_layers"] == 29
    with pytest.raises(ValueError):
        placement(log.replace("29/29", "4/29"), -1)


def test_optimized_control_clears_flags_and_never_traces(tmp_path):
    from llm_run import arm_environment, DISABLE_FLAGS
    path = tmp_path / "stock.jsonl"
    base = {key: "1" for key in (*DISABLE_FLAGS, "THPU_HOOK_VALIDATE")}
    env = arm_environment(base, "native_optimized", path)
    assert env["THPU_HOOK_MODE"] == "off"
    assert all(key not in env for key in (*DISABLE_FLAGS, "THPU_HOOK_VALIDATE"))
    assert validate_trace(path, "native_optimized", 1)["calls"] == 0
    path.write_text("{}\n")
    with pytest.raises(ValueError):
        validate_trace(path, "native_optimized", 1)
    for mode in ("stock", "hook", "validation"):
        env = arm_environment({}, mode, path)
        assert all(env[key] == "1" for key in DISABLE_FLAGS)
        assert env["THPU_HOOK_MODE"] == ("off" if mode == "stock" else "on")


def test_unique_crossing_requires_both_native_controls_to_fail():
    from llm_run import capacity_outcomes
    rows = {"stock": {"status": "device_allocation_failed"}, "native_optimized": {"status": "ok"},
            "hook": {"status": "ok"}}
    current = {"quality_passed": True, "status": "completed"}
    result = capacity_outcomes(4096, rows, True, current)
    assert result["crossing_vs_stock"] and not result["unique_crossing_vs_both_controls"]
    rows["native_optimized"]["status"] = "device_allocation_failed"
    assert capacity_outcomes(4096, rows, True, current)["unique_crossing_vs_both_controls"]
    for budget, roomy_ok, settings in ((0, True, current), (4096, False, current),
                                       (4096, True, dict(current, quality_passed=False)),
                                       (4096, True, dict(current, status="incomplete"))):
        assert not capacity_outcomes(budget, rows, roomy_ok, settings)["unique_crossing_vs_both_controls"]


def test_near_equal_logits_still_need_exact_greedy_and_teacher_argmax(tmp_path):
    p = dict(name="tie", prompt_token_ids=[0], forced_token_ids=[0], greedy_token_ids=[0])
    shared = dict(parameters=1, metadata={}, vocabulary_size=3, settings={}, placement={}, binaries={},
                  prompts=[p], teacher_logit_positions=1, budget_mib=0)
    a = dict(shared, mode="stock", logits_file="a.npy")
    b = dict(shared, mode="hook", logits_file="b.npy")
    params = SimpleNamespace(max_logit_rel=1e-3, max_nll_delta=.02)
    x = np.array([[1.00001, 1, -1]], dtype=np.float32)
    np.save(tmp_path / "a.npy", x)
    np.save(tmp_path / "b.npy", x)
    flipped_greedy = dict(b, prompts=[dict(p, greedy_token_ids=[1])])
    assert not compare(a, flipped_greedy, tmp_path, params)["passed"]
    np.save(tmp_path / "b.npy", x[:, [1, 0, 2]])
    result = compare(a, b, tmp_path, params)
    assert result["prompts"][0]["worst_logit_relative_l2"] < params.max_logit_rel
    assert result["prompts"][0]["worst_token_nll_delta_nats"] < params.max_nll_delta
    assert result["prompts"][0]["teacher_top1_agreement"] == 0.0
    assert not result["passed"]
