"""Set F's parallel blades on batch 1's T1 box test (appendix F, "Parallel blades").

Each finger is a parallelogram on today's shaft: a 110 mm crank on the pivot (`jR`, `jL`, geared as in batch 1 and
driven at the crank's torque), a carrier on its end held upright by a joint equality (the follower's job), and the
blade hanging from the carrier's pins on a free hinge with stops, the bushings' tip play. Only the blade's 50 x 60 mm
polyurethane pad touches the box; the blade stands 7 mm behind its face. The geometry is the geometry check's
(`set-f/tools/blade_geom.py`): the pad's face sits 2.22 + 110 sin(theta) from the centreline and the blade's tip
110 cos(theta) + 166.2 below the pivot line, theta the crank's angle from straight down. The squeeze is the crank
torque over 0.110 cos(theta) m, with no pin friction.

The run, its readings and the box limits are batch 1's (`mj1._run`): close, settle, lift, hold, shake, stops and the
power cut on the cranks' brake. Not modelled: the crank, follower and carrier as colliding bodies (the geometry check
covers their clearance), the feeler (1 mm behind the pad's face, softly sprung), and the blades' weight on the drive
(every finger body is gravity-compensated, as in batch 1; its mass still acts in the shake and the stops).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import mujoco
import numpy as np

from .mj1 import E_H, GRIP, OBJ, PAD_DENSITY, TABLE, TABLE_FRICTION, _El, _fmt, _run
from .objects import G, GraspObject
from .pads import foundation_stiffness, series, shear_stiffness
from .scenario import Scenario
from .screen1 import Limits

SHAFT_X = 19.0  # mm
LINK = 110.0  # mm, crank and follower
FACE_X0 = 2.22  # mm: the pad's face from the centreline is FACE_X0 + LINK sin(theta)
TIP_DZ = 166.2  # mm: the blade's tip below the crank's end
PAD_H = 50.0  # mm in the plane, the blade's lowest 50 mm
PAD_W = 60.0  # mm out of the plane
PAD_T = 4.0  # mm of polyurethane
PAD_SHORE = 50.0  # set L's polyurethane
BLADE_T = 8.0  # mm
BLADE_BACK = 7.0  # mm from the pad's face to the blade
BLADE_KG = 0.73  # per side
BLADE_W = 60.0  # mm out of the plane
PHI_MAX = math.radians(45.0)


def face_x(theta: float) -> float:
    return FACE_X0 + LINK * math.sin(theta)


def theta_at(x_face: float) -> float:
    return math.asin(max(min((x_face - FACE_X0) / LINK, 1.0), -1.0))


@dataclass
class BladeJaw:
    """What `mj1._run` reads from a jaw."""
    phi_meet: float = theta_at(2.0)
    phi_max: float = PHI_MAX
    symmetric: bool = True
    concept: str = "F"


class _Build:
    def __init__(self, obj: GraspObject, sc: Scenario, b1: dict, friction_scale: float):
        sim = sc.sim
        self.dt = float(sim.get("timestep_s", 1e-4))
        self.fine_dt = float(sim.get("fine_timestep_s", self.dt / 2))
        self.substeps = max(1, int(b1.get("substeps", 1)))
        self.pitch = float(b1.get("blade_pad_pitch_mm", sim.get("pad_element_pitch_mm", 4.0)))
        self.fine = float(b1.get("fine_pitch_mm", 1.5))
        self.f_el = float(sim.get("element_frequency_hz", 250.0))
        self.zeta = float(sim.get("element_damping_ratio", 0.3))
        self.contact_tc = float(sim.get("contact_timeconst_s", 2 * self.dt))
        self.k_obj = obj.material.k_surface
        self.mu_pad = obj.material.friction * friction_scale
        self.mu_bare = obj.material.bare_friction * friction_scale
        self.obj = obj
        self.elements: list[_El] = []
        self.body_geoms: dict[str, int] = {}

    def armature(self, k: float, mass: float) -> float:
        w = 2 * math.pi * self.f_el
        return max(k / (w * w) - mass, 0.0)

    def pad_xml(self, side: int, tag: str, x_face: float, z_top: float) -> str:
        """The pad's sprung elements in the blade's frame (x outward for R, z up), its face at x_face (mm, signed)
        and its top at z_top (mm)."""
        w = min(PAD_W * 1e-3, self.obj.width)
        n = max(int(round(PAD_H / self.pitch)), 5)
        seg = PAD_H / n
        nX = -float(side)  # the face's normal, toward the box
        sh_k = shear_stiffness(PAD_SHORE, PAD_T * 1e-3) * PAD_H * 1e-3 * w
        pad_mass = PAD_DENSITY * PAD_H * PAD_T * 1e-6 * w
        sh_arm = self.armature(sh_k, pad_mass)
        sh_damp = 2 * self.zeta * math.sqrt(sh_k * (pad_mass + sh_arm))
        fname = f"{tag}_pad"
        out = [f'<body name="{fname}_shear" pos="0 0 0" gravcomp="1">'
               f'<joint name="{fname}_shear" type="slide" axis="0 0 1" stiffness="{_fmt(sh_k)}" damping="{_fmt(sh_damp)}" '
               f'armature="{_fmt(sh_arm)}" range="{_fmt(-PAD_T * 0.5e-3)} {_fmt(PAD_T * 0.5e-3)}"/>'
               f'<inertial pos="0 0 0" mass="{_fmt(pad_mass * 0.5)}" diaginertia="1e-7 1e-7 1e-7"/>']
        area = w * seg * 1e-3
        k_pad = foundation_stiffness(PAD_SHORE, PAD_H * 1e-3, w, PAD_T * 1e-3)
        kk = series(k_pad, self.k_obj) * area
        m_el = PAD_DENSITY * area * 2 * E_H * 1e-3
        arm = self.armature(kk, m_el)
        damp = 2 * self.zeta * math.sqrt(kk * (m_el + arm))
        beta = math.pi / 2  # the element's local z along x
        for j in range(n):
            zc = z_top - (j + 0.5) * seg
            X = (x_face - nX * E_H) * 1e-3
            jn = f"{fname}_e{j}"
            out.append(
                f'<body name="{jn}" pos="{_fmt((X, 0, zc * 1e-3))}" gravcomp="1">'
                f'<joint name="{jn}" type="slide" axis="{_fmt((nX, 0, 0))}" stiffness="{_fmt(kk)}" damping="{_fmt(damp)}" '
                f'armature="{_fmt(arm)}" range="{_fmt(-0.85 * PAD_T * 1e-3)} 0.0002"/>'
                f'<inertial pos="0 0 0" mass="{_fmt(m_el)}" diaginertia="1e-9 1e-9 1e-9"/>'
                f'<geom name="{jn}" type="box" euler="0 {_fmt(beta)} 0" size="{_fmt((seg / 2 * 1e-3, w / 2, E_H * 1e-3))}" '
                f'mass="0" friction="{_fmt(self.mu_pad)} 0.005 0.0001" priority="2" contype="{GRIP}" conaffinity="{OBJ | TABLE}" '
                f'solref="{_fmt(self.contact_tc)} 1" rgba="0.15 0.15 0.15 1"/></body>')
            self.elements.append(_El(jn, jn, side, "pad", "pad", area, seg, w, seg, 0.0, u=zc, v=x_face))
        out.append("</body>")
        return "".join(out)

    def finger_xml(self, side: int, play: float) -> str:
        """Crank on the pivot, carrier on its end, blade on the carrier's pins. Carrier and blade frames are the
        world's while the equality holds and the play sits mid-range."""
        tag = "R" if side > 0 else "L"
        ax = f"0 {-side} 0"
        # In the carrier's frame the pad's face is FACE_X0 - SHAFT_X from the crank's end, inward.
        x_face = side * (FACE_X0 - SHAFT_X)
        x_blade = x_face + side * (BLADE_BACK + BLADE_T / 2)
        z_tip = -TIP_DZ
        z_pad_top = z_tip + PAD_H
        blade_len = TIP_DZ
        play_rad = play / TIP_DZ  # +-play mm at the tip
        gname = f"{tag}_blade"
        self.body_geoms[gname] = side
        blade = (f'<geom name="{gname}" type="box" pos="{_fmt((x_blade * 1e-3, 0, -blade_len / 2 * 1e-3))}" '
                 f'size="{_fmt((BLADE_T / 2 * 1e-3, BLADE_W / 2 * 1e-3, blade_len / 2 * 1e-3))}" mass="0" '
                 f'friction="{_fmt(self.mu_bare)} 0.005 0.0001" priority="1" contype="{GRIP}" conaffinity="{OBJ | TABLE}" '
                 f'rgba="0.55 0.6 0.68 1"/>')
        return (f'<body name="finger{tag}" pos="{_fmt((side * SHAFT_X * 1e-3, 0, 0))}" gravcomp="1">'
                f'<joint name="j{tag}" type="hinge" axis="{ax}" range="{_fmt(BladeJaw.phi_meet)} {_fmt(PHI_MAX + 1e-3)}" '
                f'armature="{_fmt(float(self.b1_closing.get("armature_kgm2", 0.015)))}" damping="0" '
                f'solreffriction="{_fmt(2 * self.dt)} 1" solimpfriction="0.999 0.9999 0.001 0.5 2"/>'
                f'<inertial pos="0 0 {_fmt(-LINK * 0.5e-3)}" mass="0.05" diaginertia="1e-4 1e-4 1e-4"/>'
                f'<body name="carrier{tag}" pos="0 0 {_fmt(-LINK * 1e-3)}" gravcomp="1">'
                f'<joint name="p{tag}" type="hinge" axis="{ax}"/>'
                f'<inertial pos="0 0 0" mass="0.02" diaginertia="1e-5 1e-5 1e-5"/>'
                f'<body name="blade{tag}" pos="0 0 0" gravcomp="1">'
                f'<joint name="play{tag}" type="hinge" axis="{ax}" range="{_fmt(-play_rad)} {_fmt(play_rad)}" damping="0.05" '
                f'solreflimit="{_fmt(2 * self.dt)} 1" solimplimit="0.999 0.9999 0.001 0.5 2"/>'
                f'<inertial pos="{_fmt((x_blade * 1e-3, 0, -blade_len / 2 * 1e-3))}" mass="{_fmt(BLADE_KG)}" '
                f'diaginertia="{_fmt((BLADE_KG * blade_len ** 2 / 12e6,) * 3)}"/>'
                f"{blade}{self.pad_xml(side, tag, x_face, z_pad_top)}</body></body></body>")


def simulate_blades(obj: GraspObject, sc: Scenario, b1: dict, *, pad_top_mm: float, lateral: float = 0.0,
                    tau: float = 3.5, friction_scale: float = 1.0, brake: float = 30.0, play_mm: float = 0.25,
                    stops: list[float] | None = None, power_s: float | None = None, record: bool = False) -> dict[str, Any]:
    """One T1 run of set F's blades on a box. `pad_top_mm`: the pad's top above the box's bottom at the grip;
    `lateral` (mm) moves the box off the centreline; `tau` is the crank's torque per finger (N m); `play_mm` the tip's
    play each way."""
    if obj.kind != "box":
        raise ValueError("set F's box test runs on boxes")
    lim = Limits.from_config(b1, "T1", friction_scale=friction_scale)
    b = _Build(obj, sc, b1, lim.friction_scale)
    b.b1_closing = b1.get("closing", {})
    half = obj.thickness * 1e3 / 2
    plan = {}
    for side in (1, -1):
        xf = half + side * lateral
        touch = theta_at(xf)
        app = theta_at(xf + lim.clearance_box)
        if app >= PHI_MAX or (xf + lim.clearance_box - FACE_X0) / LINK >= 1.0:
            return {"ok": False, "reason": "does not fit between the open blades", "lateral_mm": lateral}
        plan[side] = (app, touch)
    phi0 = max(plan[1][0], plan[-1][0])
    phi_touch = max(plan[1][1], plan[-1][1])
    # The pivot line's height puts the pad's top at pad_top_mm with the cranks at the touch.
    z_piv = (pad_top_mm + (TIP_DZ - PAD_H) + LINK * math.cos(phi_touch)) * 1e-3
    fingers = "".join(b.finger_xml(s, play_mm) for s in (1, -1))
    jaw = BladeJaw()
    H = obj.height
    com_z = H / 2 - obj.com_below_top
    I = max(obj.inertia, 1e-7)
    obj_xml = (
        f'<body name="obj" pos="{_fmt((lateral * 1e-3, 0, H / 2))}">'
        '<joint name="ox" type="slide" axis="1 0 0"/><joint name="oz" type="slide" axis="0 0 1"/>'
        '<joint name="oth" type="hinge" axis="0 1 0"/>'
        f'<inertial pos="0 0 {_fmt(com_z)}" mass="{_fmt(obj.mass)}" diaginertia="{_fmt((I, I, I))}"/>'
        f'<geom name="obj" type="box" size="{_fmt((obj.thickness / 2, obj.width / 2, H / 2))}" mass="0" '
        f'friction="{_fmt(obj.material.friction)} 0.005 0.0001" contype="{OBJ}" conaffinity="{GRIP | TABLE}" rgba="0.9 0.75 0.35 1"/>'
        "</body>")
    table = (f'<geom name="table" type="box" pos="0 0 -0.01" size="0.4 0.4 0.01" friction="{TABLE_FRICTION} 0.005 0.0001" '
             f'priority="1" contype="{TABLE}" conaffinity="{GRIP | OBJ}" rgba="0.8 0.8 0.8 1"/>')
    k_servo = float(sc.sim.get("servo_kp", 2.0e6))
    kv_servo = 2 * math.sqrt(k_servo * (1.0 + 2 * BLADE_KG + obj.mass))
    eq_ref = f'solref="{_fmt(4 * b.dt)} 1"'
    xml = f"""<mujoco model="setf_blades_t1">
  <compiler angle="radian" autolimits="true" inertiafromgeom="false"/>
  <option timestep="{_fmt(b.dt / b.substeps)}" gravity="0 0 {-G}" integrator="implicitfast" cone="elliptic" impratio="10" iterations="60" ls_iterations="20">
    <flag warmstart="enable"/>
  </option>
  <default><geom condim="3" solref="{_fmt(b.contact_tc)} 1" solimp="0.95 0.99 0.0005 0.5 2"/></default>
  <worldbody>
    {table}
    <body name="base" pos="0 0 {_fmt(z_piv)}" gravcomp="1">
      <joint name="base_x" type="slide" axis="1 0 0"/><joint name="base_z" type="slide" axis="0 0 1"/>
      <inertial pos="0 0 0" mass="1.0" diaginertia="1e-3 1e-3 1e-3"/>
      {fingers}
    </body>
    {obj_xml}
  </worldbody>
  <equality>
    <joint name="gear" joint1="jL" joint2="jR" polycoef="0 1 0 0 0" {eq_ref}/>
    <joint name="parR" joint1="pR" joint2="jR" polycoef="0 -1 0 0 0" {eq_ref}/>
    <joint name="parL" joint1="pL" joint2="jL" polycoef="0 -1 0 0 0" {eq_ref}/>
  </equality>
  <actuator>
    <position name="servo_x" joint="base_x" kp="{_fmt(k_servo)}" kv="{_fmt(kv_servo)}"/>
    <position name="servo_z" joint="base_z" kp="{_fmt(k_servo)}" kv="{_fmt(kv_servo)}"/>
    <motor name="driveR" joint="jR" gear="1"/>
    <motor name="driveL" joint="jL" gear="1"/>
  </actuator>
</mujoco>"""
    model = mujoco.MjModel.from_xml_string(xml)
    model.opt.disableflags |= int(mujoco.mjtDisableBit.mjDSBL_AUTORESET)
    data = mujoco.MjData(model)
    for tag in "RL":
        data.qpos[model.jnt_qposadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, f"p{tag}")]] = -phi0
    row = _run(model, data, jaw, obj, sc, b1, lim, b, "T1", pad_top_mm, lateral, phi0, phi_touch, tau, brake, None, stops,
               power_s, record, [], [], "obj", True, plan)
    fill = obj.fill_height * 1e3
    row.update({
        "pad_top_mm": pad_top_mm, "pad_top_above_fill_mm": pad_top_mm - fill, "fill_height_mm": fill,
        "crank_touch_deg": math.degrees(phi_touch), "squeeze_N": tau / (LINK * 1e-3 * math.cos(phi_touch)),
        "tip_play_mm": play_mm, "pad_shore": PAD_SHORE, "pad_mm": [PAD_H, PAD_W, PAD_T], "blade_kg": BLADE_KG,
    })
    del row["depth_mm"]
    return row
