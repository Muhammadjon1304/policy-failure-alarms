"""Diffusion Policy dataset for our LIBERO HDF5 (fa.dp_convert output).

Upstream RobomimicReplayImageDataset.get_normalizer only accepts low-dim keys ending in
'pos' / 'quat' / 'qpos' and raises RuntimeError('unsupported') for anything else. Our
keys ee_ori, gripper_states and task_onehot would hit that, so this subclass gives
every other low-dim key a min-max range normaliser (the same as for '*pos' keys).
Actions are LIBERO delta actions (already in [-1, 1]) -> identity normaliser, as upstream.
"""
from diffusion_policy.common.normalize_util import (array_to_stats, get_identity_normalizer_from_stat,
                                                    get_image_range_normalizer, get_range_normalizer_from_stat)
from diffusion_policy.dataset.robomimic_replay_image_dataset import RobomimicReplayImageDataset
from diffusion_policy.model.common.normalizer import LinearNormalizer


class LiberoReplayImageDataset(RobomimicReplayImageDataset):
    def get_normalizer(self, **kwargs) -> LinearNormalizer:
        assert not self.abs_action, "LIBERO uses delta actions"
        normalizer = LinearNormalizer()
        normalizer["action"] = get_identity_normalizer_from_stat(array_to_stats(self.replay_buffer["action"]))
        for key in self.lowdim_keys:
            stat = array_to_stats(self.replay_buffer[key])
            if key.endswith("quat"):
                normalizer[key] = get_identity_normalizer_from_stat(stat)
            else:
                normalizer[key] = get_range_normalizer_from_stat(stat)
        for key in self.rgb_keys:
            normalizer[key] = get_image_range_normalizer()
        return normalizer
