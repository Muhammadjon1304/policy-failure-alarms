"""CPU tests for the free-scope changes: no-wrist DP inputs, 128 px logs, camera-aware scoring, paths."""
import os
import sys

import numpy as np
import pytest
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from fa.dino import GRID, neighbourhood_mask, patch_scores  # noqa: E402
from fa.policies import dp_obs_dict  # noqa: E402
from fa.score import _hist, check_sizes, counterfactual, logged_cams  # noqa: E402

WRIST_KEYS = ["agentview_rgb", "eye_in_hand_rgb", "ee_pos", "ee_ori", "gripper_states", "task_onehot"]
NOWRIST_KEYS = [k for k in WRIST_KEYS if k != "eye_in_hand_rgb"]


def _obs(rng, size=256):
    return {"agent": rng.integers(0, 255, (size, size, 3), dtype=np.uint8),
            "wrist": rng.integers(0, 255, (size, size, 3), dtype=np.uint8),
            "state": rng.normal(size=8).astype(np.float32)}


def test_dp_obs_dict_follows_shape_meta():
    rng = np.random.default_rng(0)
    hist = [_obs(rng), _obs(rng)]
    d = dp_obs_dict(hist, 3, NOWRIST_KEYS, 128, 10)
    assert list(d) == NOWRIST_KEYS  # wrist image is NOT fed to the no-wrist model
    assert d["agentview_rgb"].shape == (2, 3, 128, 128)
    assert d["task_onehot"][0].argmax().item() == 3 and d["task_onehot"].sum().item() == 2
    assert torch.allclose(d["ee_ori"][1], torch.from_numpy(hist[1]["state"][3:6]))
    d2 = dp_obs_dict(hist, 0, WRIST_KEYS, 128, 10)
    assert d2["eye_in_hand_rgb"].shape == (2, 3, 128, 128)
    with pytest.raises(KeyError):
        dp_obs_dict(hist, 0, NOWRIST_KEYS + ["joint_states"], 128, 10)


def test_logged_128_frame_equals_policy_input():
    """A frame logged at 128 must give DP exactly the input it saw live (256 -> 128 INTER_AREA once)."""
    from fa.imgutil import area_resize as log_resize
    rng = np.random.default_rng(1)
    o = _obs(rng)
    logged = {"agent": log_resize(o["agent"], 128), "wrist": o["wrist"], "state": o["state"]}
    live = dp_obs_dict([o], 0, ["agentview_rgb"], 128, 10)["agentview_rgb"]
    replay = dp_obs_dict([logged], 0, ["agentview_rgb"], 128, 10)["agentview_rgb"]
    assert torch.equal(live, replay)
    assert log_resize(o["agent"], 0) is o["agent"]


def _fake_feats(imgs):
    """Patch features of an (N,H,W,3) image on the 16x16 grid (block = H // 16)."""
    x = torch.from_numpy(imgs).float() / 255
    N, H = x.shape[0], x.shape[1]
    b = H // GRID
    proj = torch.randn(3 * b * b, 64, generator=torch.Generator().manual_seed(0))
    blocks = x.reshape(N, GRID, b, GRID, b, 3).permute(0, 1, 3, 2, 4, 5).reshape(N, GRID * GRID, -1)
    pat = F.normalize(blocks @ proj, dim=-1)
    return F.normalize(pat.mean(1), dim=-1), pat


def test_counterfactual_at_128px_uses_8px_blocks():
    rng = np.random.default_rng(0)
    mem_frames = rng.integers(0, 255, (4, 128, 128, 3), dtype=np.uint8)
    live = mem_frames[2].copy()
    live[3 * 8:4 * 8, 11 * 8:12 * 8] = [0, 255, 0]
    mc, mp = _fake_feats(mem_frames)
    lc, lp = _fake_feats(live[None])
    mem = {"agent_cls": mc, "agent_pat": mp, "agent_frames": torch.from_numpy(mem_frames),
           "state": torch.zeros(4, 8), "state_std": torch.ones(8)}
    nmask = neighbourhood_mask(device="cpu")
    s, _, _ = patch_scores(lp[0], mp, nmask)
    tau = 0.5 * s.max().item()
    cf, om = counterfactual(live, lp[0], lc[0], torch.zeros(8), mem, "agent", tau, nmask, "targeted",
                            np.random.default_rng(0), k=4)
    assert om.sum() == 1 and om[3, 11]
    assert (cf != live).any(-1).sum() == 64  # one 8x8 block
    assert np.array_equal(cf, mem_frames[2])


def test_nowrist_logs_and_size_guard():
    rng = np.random.default_rng(0)
    L = {"agent": rng.integers(0, 255, (3, 128, 128, 3), dtype=np.uint8),
         "prev_agent": rng.integers(0, 255, (3, 128, 128, 3), dtype=np.uint8),
         "state": np.zeros((3, 8), np.float32), "prev_state": np.ones((3, 8), np.float32), "t": np.arange(3)}
    cams = logged_cams(L)
    assert cams == ["agent"]
    h = _hist(L, 1, 2, cams)
    assert len(h) == 2 and set(h[1]) == {"agent", "state"} and h[0]["state"][0] == 1
    check_sizes(L, {"agent_frames": torch.zeros(2, 128, 128, 3)}, cams)
    with pytest.raises(ValueError):
        check_sizes(L, {"agent_frames": torch.zeros(2, 256, 256, 3)}, cams)


def test_paths_env(monkeypatch, tmp_path):
    from fa import paths
    monkeypatch.setenv("FA_DATA", str(tmp_path / "d"))
    monkeypatch.setenv("FA_RUNS", str(tmp_path / "r"))
    assert paths.data_dir("memory", "x") == str(tmp_path / "d" / "memory" / "x")
    assert paths.runs_dir("rollouts") == str(tmp_path / "r" / "rollouts")


def test_kaggle_restore(tmp_path):
    """restore() copies data/ and runs/ from attached inputs, honours --include, never overwrites."""
    from fa.kaggle_sync import find_roots, restore
    inp = tmp_path / "input" / "prev-notebook"
    (inp / "data" / "dp_runs" / "w" / "checkpoints").mkdir(parents=True)
    (inp / "data" / "dp_runs" / "w" / "checkpoints" / "latest.ckpt").write_text("ckpt")
    (inp / "data" / "big_raw.hdf5").write_text("raw")
    (inp / "runs" / "rollouts" / "dp_wrist").mkdir(parents=True)
    (inp / "runs" / "rollouts" / "dp_wrist" / "results_shard0.jsonl").write_text("{}\n")
    assert find_roots(str(tmp_path / "input")) == [str(inp)]
    dd, rd = tmp_path / "d", tmp_path / "r"
    n = restore(str(tmp_path / "input"), ["data/dp_runs/**", "runs/**"], str(dd), str(rd))
    assert n == 2
    assert (dd / "dp_runs" / "w" / "checkpoints" / "latest.ckpt").read_text() == "ckpt"
    assert not (dd / "big_raw.hdf5").exists()
    (rd / "rollouts" / "dp_wrist" / "results_shard0.jsonl").write_text("newer\n")
    assert restore(str(tmp_path / "input"), None, str(dd), str(rd)) == 1  # only big_raw is new
    assert (rd / "rollouts" / "dp_wrist" / "results_shard0.jsonl").read_text() == "newer\n"
