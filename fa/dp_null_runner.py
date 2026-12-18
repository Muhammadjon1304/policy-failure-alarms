"""Diffusion Policy's training loop requires an env runner. We evaluate in our own
LIBERO-Plus rollout script instead, so this runner does nothing."""
from diffusion_policy.env_runner.base_image_runner import BaseImageRunner


class NullRunner(BaseImageRunner):
    def __init__(self, output_dir, **kwargs):
        super().__init__(output_dir)

    def run(self, policy):
        return {"test_mean_score": 0.0}
