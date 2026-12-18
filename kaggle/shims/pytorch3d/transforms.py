"""Minimal stand-in for pytorch3d.transforms, put on PYTHONPATH by kaggle/setup_cell.sh only when the real
pytorch3d is not importable.

diffusion_policy's RotationTransformer looks these functions up by name when a dataset is built, but it only
CALLS them for absolute actions (abs_action=True). LIBERO uses delta actions (abs_action=False), so they are
never called in this project. If one ever is, it fails loudly instead of returning a wrong rotation.
"""


def _unavailable(name):
    def f(*args, **kwargs):
        raise NotImplementedError(
            f"pytorch3d.transforms.{name} is a stub (kaggle/shims): absolute-action rotation conversion is "
            "not supported here; LIBERO uses delta actions (abs_action=False)")
    f.__name__ = name
    return f


_NAMES = [f"{a}_to_matrix" for a in ("axis_angle", "euler_angles", "quaternion", "rotation_6d")] + \
         [f"matrix_to_{a}" for a in ("axis_angle", "euler_angles", "quaternion", "rotation_6d")]
for _n in _NAMES:
    globals()[_n] = _unavailable(_n)
__all__ = list(_NAMES)
