"""MuJoCo block-slide simulator: the task push, for the true block and for every candidate model.

A box rests on a plane. It has two slide joints (x and z): it can slide along x and sit on
the floor under gravity, but cannot tip or rotate, so the only horizontal force besides the
push is contact (Coulomb) friction. A motor on the x joint applies a rectangular force pulse
of magnitude F for duration T.

Analytic check (F > mu·m·g):  d = (F/m)·(F/m − mu·g)·T² / (2·mu·g)
`analytic_distance` implements it; `scripts/sanity_check.py` and the tests compare the two.

We rebuild the MjModel for each (mass, friction) rather than editing `model.body_mass` in
place: editing in place skips MuJoCo's derived constants and silently gives wrong dynamics.
"""
from __future__ import annotations

import mujoco

_XML = """
<mujoco model="block_slide">
  <option timestep="{dt}" gravity="0 0 -{g}" cone="elliptic" impratio="10"/>
  <worldbody>
    <geom name="floor" type="plane" size="100 5 0.1" friction="1 0.005 0.0001"/>
    <body name="block" pos="0 0 {h}">
      <joint name="slide_x" type="slide" axis="1 0 0"/>
      <joint name="slide_z" type="slide" axis="0 0 1"/>
      <geom name="block" type="box" size="{h} {h} {h}" mass="{mass}" priority="1"
            friction="{mu} 0.005 0.0001"/>
    </body>
  </worldbody>
  <actuator><motor name="push" joint="slide_x" gear="1" ctrllimited="false"/></actuator>
</mujoco>
"""


class BlockSlideSim:
    def __init__(self, physics: dict):
        self.dt = float(physics["timestep"])
        self.g = float(physics["gravity"])
        self.h = float(physics["block_half_size"])
        self.horizon = float(physics["horizon"])
        self._models: dict[tuple[float, float], mujoco.MjModel] = {}

    def _model(self, mass: float, mu: float) -> mujoco.MjModel:
        key = (round(float(mass), 9), round(float(mu), 9))
        if key not in self._models:
            xml = _XML.format(dt=self.dt, g=self.g, h=self.h, mass=mass, mu=mu)
            self._models[key] = mujoco.MjModel.from_xml_string(xml)
            if len(self._models) > 256:  # continuous truth: don't grow forever
                self._models.pop(next(iter(self._models)))
        return self._models[key]

    def push(self, mass: float, mu: float, force: float, duration: float) -> float:
        """Apply one pulse to a block at rest at x = 0; return where it is at the horizon."""
        m = self._model(mass, mu)
        d = mujoco.MjData(m)
        mujoco.mj_step(m, d, nstep=100)          # settle onto the floor, then zero x
        d.qpos[0] = 0.0
        d.qvel[:] = 0.0
        mujoco.mj_forward(m, d)
        n_pulse = int(round(duration / self.dt))
        n_total = int(round(self.horizon / self.dt))
        d.ctrl[0] = force
        mujoco.mj_step(m, d, nstep=n_pulse)
        d.ctrl[0] = 0.0
        mujoco.mj_step(m, d, nstep=n_total - n_pulse)
        return float(d.qpos[0])


def analytic_distance(mass: float, mu: float, force: float, duration: float, g: float = 9.81) -> float:
    a = force / mass - mu * g
    if a <= 0:
        return 0.0
    return (force / mass) * a * duration**2 / (2 * mu * g)
