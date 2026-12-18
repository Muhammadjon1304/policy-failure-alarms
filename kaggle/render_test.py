"""Minimal MuJoCo offscreen render (no robosuite/LIBERO): python kaggle/render_test.py  (backend from MUJOCO_GL)."""
import os

import mujoco

XML = '<mujoco><worldbody><light pos="0 0 3"/><geom type="sphere" size=".1"/></worldbody></mujoco>'
m = mujoco.MjModel.from_xml_string(XML)
d = mujoco.MjData(m)
mujoco.mj_forward(m, d)
r = mujoco.Renderer(m, 64, 64)
r.update_scene(d)
print(f"MUJOCO_GL={os.environ.get('MUJOCO_GL')}: render OK, mean pixel {r.render().mean():.1f}")
