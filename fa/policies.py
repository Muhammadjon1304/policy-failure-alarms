"""Uniform wrappers around the two frozen policies.

Both expose:
    query_period : int     -- env steps executed open-loop per query (action chunk)
    history      : int     -- number of observation frames the policy consumes
    reset()
    predict(obs_hist, instruction, task_idx, seed) -> np.ndarray (chunk, 7)
        obs_hist: list (len == history, oldest first) of dicts
                  {"agent": HxWx3 uint8, "wrist": HxWx3 uint8, "state": (8,) float}
                  Images are RAW env orientation (as MuJoCo returns them).
        Returned actions are in env action space with a CONTINUOUS gripper in
        [-1, 1] (-1 open, +1 close). This is what action drift is measured on.
    to_env(action) -> list  -- binarise gripper etc. before env.step

`seed` makes stochastic policies reproducible: calling predict twice with the
same seed on two different observations uses identical diffusion noise.
"""
from __future__ import annotations

import os
import sys
from typing import List

import numpy as np
import torch


# ============================================================= OpenVLA-OFT
class OFTPolicy:
    history = 1
    cams = ("agent", "wrist")

    def __init__(
        self,
        checkpoint: str,
        suite: str,
        num_images_in_input: int = 2,
        use_proprio: bool = True,
        unnorm_key: str = "",
        oft_root: str = os.environ.get("OFT_ROOT", os.path.expanduser("~/work/openvla-oft")),
    ):
        sys.path.insert(0, oft_root)
        from experiments.robot.libero.run_libero_eval import GenerateConfig
        from experiments.robot.openvla_utils import (
            get_action_head,
            get_processor,
            get_proprio_projector,
            resize_image_for_policy,
        )
        from experiments.robot.robot_utils import get_action, get_image_resize_size, get_model
        from prismatic.vla.constants import NUM_ACTIONS_CHUNK

        self._get_action = get_action
        self._resize = resize_image_for_policy
        self.query_period = NUM_ACTIONS_CHUNK  # 8 for LIBERO
        self.num_images = num_images_in_input
        self.cams = ("agent", "wrist") if num_images_in_input > 1 else ("agent",)

        cfg = GenerateConfig(
            pretrained_checkpoint=checkpoint,
            task_suite_name=suite,
            num_images_in_input=num_images_in_input,
            use_proprio=use_proprio,
            center_crop=True,
            num_open_loop_steps=NUM_ACTIONS_CHUNK,
        )
        self.cfg = cfg
        self.model = get_model(cfg)
        self.proprio_projector = get_proprio_projector(cfg, self.model.llm_dim, proprio_dim=8) if use_proprio else None
        self.action_head = get_action_head(cfg, self.model.llm_dim)
        self.processor = get_processor(cfg)
        cfg.unnorm_key = unnorm_key or self._pick_unnorm_key(suite)
        self.resize_size = get_image_resize_size(cfg)

        # Hook: capture the action-head input (policy embedding) for baselines.
        self.last_embedding = None

        def _hook(_m, inp):
            self.last_embedding = inp[0].detach().float().mean(dim=1).cpu().numpy()

        self.action_head.model.register_forward_pre_hook(_hook)

    def _pick_unnorm_key(self, suite):
        keys = list(self.model.norm_stats.keys())
        for k in (suite, f"{suite}_no_noops"):
            if k in keys:
                return k
        if len(keys) == 1:
            return keys[0]
        raise KeyError(f"Pass --unnorm_key; checkpoint has norm_stats keys {keys}")

    def reset(self):
        pass

    def predict(self, obs_hist, instruction, task_idx=None, seed=None) -> np.ndarray:
        o = obs_hist[-1]
        agent = o["agent"][::-1, ::-1]  # OFT was trained on 180-deg rotated images
        wrist = o["wrist"][::-1, ::-1]
        observation = {
            "full_image": self._resize(np.ascontiguousarray(agent), self.resize_size),
            "wrist_image": self._resize(np.ascontiguousarray(wrist), self.resize_size),
            "state": o["state"],
        }
        acts = self._get_action(
            self.cfg,
            self.model,
            observation,
            instruction,
            processor=self.processor,
            action_head=self.action_head,
            proprio_projector=self.proprio_projector,
            noisy_action_projector=None,
            use_film=False,
        )
        a = np.asarray(acts, dtype=np.float32).reshape(-1, 7).copy()
        # OFT gripper: [0,1] with 1=open  ->  env convention [-1,1] with +1=close (continuous)
        a[:, -1] = -(2.0 * a[:, -1] - 1.0)
        return a

    @staticmethod
    def to_env(a: np.ndarray) -> list:
        a = a.copy()
        a[-1] = 1.0 if a[-1] > 0 else -1.0
        return a.tolist()


# ========================================================= Diffusion Policy
def _dp_img(x: np.ndarray, size: int) -> torch.Tensor:
    from fa.imgutil import area_resize

    x = area_resize(x, size)
    return torch.from_numpy(np.ascontiguousarray(x)).permute(2, 0, 1).float() / 255.0


def dp_obs_dict(obs_hist, task_idx: int, obs_keys, img_size: int = 128, n_tasks: int = 10) -> dict:
    """(T, ...) tensors for exactly the keys in obs_keys (the checkpoint's shape_meta['obs']).
    Feeding a key the model does not know makes DP's normalizer raise, so nothing else is added."""
    onehot = np.zeros(n_tasks, np.float32)
    onehot[task_idx] = 1.0
    make = {
        "agentview_rgb": lambda: torch.stack([_dp_img(o["agent"], img_size) for o in obs_hist]),
        "eye_in_hand_rgb": lambda: torch.stack([_dp_img(o["wrist"], img_size) for o in obs_hist]),
        "ee_pos": lambda: torch.stack([torch.from_numpy(o["state"][:3]) for o in obs_hist]),
        "ee_ori": lambda: torch.stack([torch.from_numpy(o["state"][3:6]) for o in obs_hist]),
        "gripper_states": lambda: torch.stack([torch.from_numpy(o["state"][6:8]) for o in obs_hist]),
        "task_onehot": lambda: torch.from_numpy(np.stack([onehot] * len(obs_hist))),
    }
    unknown = [k for k in obs_keys if k not in make]
    if unknown:
        raise KeyError(f"checkpoint expects observation keys we cannot build: {unknown}")
    return {k: make[k]() for k in obs_keys}


class DPPolicy:
    """Diffusion Policy checkpoint (DDPM or DDIM workspace). The observation dict is built from the
    checkpoint's shape_meta, so the same class serves dp_wrist (agent + wrist) and dp_nowrist (agent only)."""
    history = 2
    KEY_OF_CAM = {"agent": "agentview_rgb", "wrist": "eye_in_hand_rgb"}

    def __init__(self, checkpoint: str, device: str = "", img_size: int = 128, n_tasks: int = 10,
                 num_inference_steps: int = 0):
        import dill
        import hydra

        # FA_DEVICE overrides; otherwise first GPU, or CPU on a CPU-only machine (Kaggle CPU check)
        device = device or os.environ.get("FA_DEVICE") or ("cuda:0" if torch.cuda.is_available() else "cpu")

        payload = torch.load(open(checkpoint, "rb"), pickle_module=dill, map_location="cpu", weights_only=False)
        cfg = payload["cfg"]
        cls = hydra.utils.get_class(cfg._target_)
        ws = cls(cfg, output_dir="/tmp/dp_eval")
        ws.load_payload(payload, exclude_keys=None, include_keys=None)
        policy = ws.ema_model if cfg.training.use_ema else ws.model
        if num_inference_steps:
            policy.num_inference_steps = int(num_inference_steps)
        self.policy = policy.to(device).eval()
        self.device = device
        self.query_period = int(cfg.n_action_steps)
        self.history = int(cfg.n_obs_steps)
        obs_meta = dict(cfg.shape_meta["obs"])
        self.obs_keys = list(obs_meta.keys())
        self.cams = tuple(c for c, k in self.KEY_OF_CAM.items() if k in obs_meta)
        self.img_size = int(obs_meta["agentview_rgb"]["shape"][-1]) if "agentview_rgb" in obs_meta else img_size
        self.n_tasks = int(obs_meta["task_onehot"]["shape"][0]) if "task_onehot" in obs_meta else n_tasks
        self.last_embedding = None

        enc = self.policy.obs_encoder

        def _hook(_m, _inp, out):
            self.last_embedding = out.detach().float().reshape(1, -1).cpu().numpy()

        enc.register_forward_hook(_hook)

    def reset(self):
        pass

    def _obs_dict(self, obs_hist, task_idx):
        return {k: v[None].to(self.device) for k, v in dp_obs_dict(obs_hist, task_idx, self.obs_keys,
                                                                   self.img_size, self.n_tasks).items()}

    @torch.no_grad()
    def predict(self, obs_hist, instruction=None, task_idx=0, seed=None, n_samples: int = 1) -> np.ndarray:
        if seed is not None:
            torch.manual_seed(seed)  # same seed -> same initial noise AND same per-step DDPM noise
        obs = self._obs_dict(obs_hist, task_idx)
        if n_samples > 1:
            obs = {k: v.expand(n_samples, *v.shape[1:]) for k, v in obs.items()}
        out = self.policy.predict_action(obs)["action"].float().cpu().numpy()
        return out[0] if n_samples == 1 else out

    @staticmethod
    def to_env(a: np.ndarray) -> list:
        a = a.copy()
        a[-1] = 1.0 if a[-1] > 0 else -1.0
        return a.tolist()


class DummyPolicy:
    """No-GPU stand-in (small random actions) to test the simulator + logging pipeline."""
    history, query_period, last_embedding = 2, 8, None
    cams = ("agent", "wrist")

    def reset(self):
        pass

    def predict(self, obs_hist, instruction=None, task_idx=0, seed=None, n_samples=1):
        rng = np.random.default_rng(seed)
        return (rng.normal(0, 0.3, (8, 7))).astype(np.float32)

    to_env = staticmethod(lambda a: np.clip(a, -1, 1).tolist())


def load_policy(kind: str, ckpt: str, suite: str, **kw):
    if kind == "dummy":
        return DummyPolicy()
    if kind == "oft":
        return OFTPolicy(ckpt, suite, **kw)
    if kind == "dp":
        return DPPolicy(ckpt, **kw)
    raise ValueError(kind)
