"""Set F's floating feeler tips (deck card 2, appendix B and F) entering a tight row, in MuJoCo's x-z plane.

The target stands between two neighbours on the jaw axis, `gap` mm from each (one row may set each side apart), all T3's
Family Size boxes. A neighbour slides and leans on the shelf until the next box, `blocked` mm further out, stops it, or
stands free with no next box. Each parallel blade carries a 316 module from which the feeler hangs: a 0.5 mm 301 plate,
its flat face toward the target and one 15 deg bevel toward the neighbour, ending in a nose of radius `nose_r`. The
feeler and its head float together, up on a coil and leaf pair (5 N preset, 0.37 N/mm, 4 mm to the upper stop) and
sideways on two strips (1.72 N/mm, +-0.5 mm), backed by the stop rail 0.5 mm behind. The head's clamp strip stands 1 mm
nearer the target than the feeler's face and its bottom 21 mm above the nose.

The arm aims each feeler's nose at its gap's centre. It starts `clear` mm above the box tops, ramps to 50 mm/s over the first `ramp` mm and descends until
the noses are `entry` mm below the tops, or until either feeler's 5 ms vertical load reads `trigger` N on the wrist,
when it stops within `stop_mm` (a constant deceleration). The blades then close on `squeeze` N each only if both
feelers sit on their lower stops; the parallel blades drop tan(theta) per mm of close. Then it lifts 50 mm on a 0.5 s
minimum-jerk curve and holds 1 s.

Scored (appendix F): each neighbour's push, 5 ms, under 5 N; the box tops' load, 5 ms, under 15 N; and, where the
feelers enter, a hold within 15 N (the target's slip on the feelers under 2 mm, neighbours dragged up under 2 mm).
"""
from __future__ import annotations

import collections
import math
from typing import Any

import mujoco
import numpy as np

from .mj1 import _fmt, _min_jerk
from .objects import G, GraspObject

T_F, L_F = 0.5e-3, 25e-3          # feeler thickness and length below the head's bottom ... nose to the clamp
BEVEL_DEG = 15.0
HEAD_ABOVE = 21e-3                 # the head's bottom above the nose
HEAD_FRONT, HEAD_BACK, HEAD_H = 1e-3, 11e-3, 10e-3   # the head's front ahead of the feeler's face, its back, height
Y_HALF = 20e-3
K_UP, PRESET, FLOAT = 370.0, 5.0, 4e-3
K_SIDE, SIDE = 1720.0, 0.5e-3
M_FEELER, M_BLADE = 0.03, 0.73
FACE_TO_PAD = 2e-3                 # the feeler's face behind the pad's face
CRANK, FACE_X0 = 0.110, 2.22e-3


def _feeler_mesh(side: int, nose_r: float) -> str:
    """The feeler's convex hull: the flat face at u = 0, the bevel to u = T_F, from the nose (z = 0) to L_F."""
    r = nose_r
    hb = r + (T_F - r) / math.tan(math.radians(BEVEL_DEG))
    pts = [(0.0, L_F), (T_F, L_F), (T_F, hb)]
    for k in range(25):
        a = math.pi + k * (math.pi / 2) / 24 - math.pi / 2  # the lower quarter-circles toward both faces
        pts.append((r + r * math.cos(a), r + r * math.sin(a)))
    for k in range(13):
        a = math.pi + k * (math.pi / 2) / 12
        pts.append((r + r * math.cos(a), r + r * math.sin(a)))
    verts = []
    for u, z in pts:
        for y in (-Y_HALF, Y_HALF):
            verts += [side * u, y, z]
    return " ".join(_fmt(v) for v in verts)


def _carton(name: str, x: float, T: float, W: float, H: float, m: float, I: float, com_z: float, r: float,
            rgba: str, free: bool = True) -> tuple[str, list[str]]:
    joints = (f'<joint name="{name}x" type="slide" axis="1 0 0"/><joint name="{name}z" type="slide" axis="0 0 1"/>'
              f'<joint name="{name}th" type="hinge" axis="0 1 0"/>') if free else ""
    inert = f'<inertial pos="0 0 {_fmt(com_z)}" mass="{_fmt(m)}" diaginertia="{_fmt((I, I, I))}"/>' if free else ""
    g = [f'<geom name="{name}" type="box" size="{_fmt((T / 2, W / 2, (H - r) / 2))}" pos="0 0 {_fmt(-r / 2)}" '
         f'mass="0" contype="0" conaffinity="0" rgba="{rgba}"/>']
    names = [name]
    if r > 0:
        g.append(f'<geom name="{name}_top" type="box" size="{_fmt((T / 2 - r, W / 2, r / 2))}" '
                 f'pos="0 0 {_fmt(H / 2 - r / 2)}" mass="0" contype="0" conaffinity="0" rgba="{rgba}"/>')
        names.append(f"{name}_top")
        for s, tag in ((1, "R"), (-1, "L")):
            g.append(f'<geom name="{name}_r{tag}" type="cylinder" size="{_fmt(r)} {_fmt(W / 2)}" '
                     f'pos="{_fmt((s * (T / 2 - r), 0, H / 2 - r))}" euler="{_fmt(math.pi / 2)} 0 0" mass="0" '
                     f'contype="0" conaffinity="0" rgba="{rgba}"/>')
            names.append(f"{name}_r{tag}")
    return f'<body name="{name}" pos="{_fmt((x, 0, H / 2))}">{joints}{inert}{"".join(g)}</body>', names


def simulate_t2f(box: GraspObject, gap: float | tuple[float, float] = 1.3, *, mu: float = 0.30, lateral: float = 0.0,
                 entry: float = 15.0, nose_r: float = 0.1, edge_r: float = 0.0,
                 blocked: float | tuple[float | None, float | None] | None = 1.3, squeeze: float = 15.0,
                 trigger: float = 4.5, stop_mm: float = 2.0, clear: float = 3.0, ramp: float = 1.0,
                 descend: float = 0.05, shelf_mu: float = 0.35, carton_mu: float = 0.4, dt: float = 5e-5,
                 contact_tc: float = 5e-4, sides: tuple[str, str] = ("box", "box"), wall_k: float = 4.0,
                 wall_t: float = 4.0, open_aim_gap: float = 1.3, wall_r: float = 0.0, side_friction_N: float = 0.0,
                 place: dict | None = None, record: bool = False) -> dict[str, Any]:
    """One run. Lengths in mm; `gap` and `blocked` are (R, L) or one value for both; `blocked` None leaves that
    neighbour free (no next box). `sides` (R, L) puts a "box" beside the target, a case "wall" (`wall_t` thick, as
    tall as the box, its top `wall_k` N/mm stiff sideways, square-edged), or leaves the side "open", the space a
    previous pick left, where the arm aims the nose as for an `open_aim_gap` gap. `wall_r` (mm) rounds the wall's
    box-facing top corner. `side_friction_N` puts friction loss on the target's slides (N) and hinge (N times half its
    height), for its printed faces on the end wall and its row neighbour out of the plane.

    `place` runs SIM's placing mode instead of a pick: the target hangs in the hand, closed at `squeeze` N a side with the
    noses `entry` mm below its top, its bottom `place["start_mm"]` (20) above the case floor; `gap` is then the slot's
    clearance a side, and `lateral` moves the slot, not the box. The hand descends to `place["past_mm"]` (1) past the
    seat with the usual trigger and stop. Seated is the box's bottom within `place["seat_mm"]` (0.5) of the floor with
    both feelers on their lower stops; the squeeze then falls to zero over 0.1 s, the blades hold where they are, and the
    hand lifts 50 mm over 0.5 s and holds 0.5 s."""
    gR, gL = (gap, gap) if not isinstance(gap, (tuple, list)) else gap
    bR, bL = (blocked, blocked) if not isinstance(blocked, (tuple, list)) else blocked
    T, W, H = box.thickness, box.width, box.height
    m, I = box.mass, max(box.inertia, 1e-7)
    com_z = H / 2 - box.com_below_top
    placing = place is not None
    place = {"start_mm": 20.0, "past_mm": 1.0, "seat_mm": 0.5, **(place or {})}
    xl = 0.0 if placing else lateral * 1e-3
    xs = lateral * 1e-3 if placing else xl  # the slot's (the neighbours' and walls') reference
    r_e = edge_r * 1e-3
    r_w = wall_r * 1e-3
    row: dict[str, Any] = {"gap_R_mm": gR, "gap_L_mm": gL, "mu": mu, "lateral_mm": lateral, "entry_mm": entry,
                           "nose_r_mm": nose_r, "edge_r_mm": edge_r, "blocked_R_mm": bR, "blocked_L_mm": bL,
                           "squeeze_N": squeeze, "trigger_N": trigger, "stop_mm": stop_mm, "descend_mm_s": descend * 1e3,
                           "ramp_mm": ramp, "contact_tc_s": contact_tc, "side_R": sides[0], "side_L": sides[1],
                           "wall_k_N_mm": wall_k if "wall" in sides else None, "wall_r_mm": wall_r if "wall" in sides else None,
                           "side_friction_N": side_friction_N, "mode": "place" if placing else "pick",
                           "box": "T3 Family Size", "box_mass_kg": m, "box_mm": (T * 1e3, H * 1e3)}
    world, pairs, assets = [], [], []
    tc_box = 0.002
    pr_box = f'condim="3" solref="{_fmt(tc_box)} 1" solimp="0.95 0.99 0.0005 0.5 2"'
    pr_f = f'condim="3" solref="{_fmt(contact_tc)} 1" solimp="0.95 0.99 0.0002 0.5 2"'
    fr = lambda mu_: f'friction="{_fmt((mu_, mu_, 0.005, 1e-4, 1e-4))}"'
    world.append('<geom name="table" type="box" pos="0 0 -0.01" size="0.8 0.4 0.01" contype="0" conaffinity="0" '
                 'rgba="0.8 0.8 0.8 1"/>')
    xml_t, g_t = _carton("obj", xl, T, W, H, m, I, com_z, r_e, "0.9 0.75 0.35 1")
    if placing:
        xml_t = xml_t.replace(f'pos="{_fmt((xl, 0, H / 2))}"', f'pos="{_fmt((xl, 0, H / 2 + place["start_mm"] * 1e-3))}"', 1)
    if side_friction_N > 0:
        fl = side_friction_N
        xml_t = (xml_t.replace('<joint name="objx" type="slide" axis="1 0 0"/>',
                               f'<joint name="objx" type="slide" axis="1 0 0" frictionloss="{_fmt(fl)}"/>')
                 .replace('<joint name="objz" type="slide" axis="0 0 1"/>',
                          f'<joint name="objz" type="slide" axis="0 0 1" frictionloss="{_fmt(fl)}"/>')
                 .replace('<joint name="objth" type="hinge" axis="0 1 0"/>',
                          f'<joint name="objth" type="hinge" axis="0 1 0" frictionloss="{_fmt(fl * H / 2)}"/>'))
    world.append(xml_t)
    boxes = {"obj": g_t}
    pairs.append(f'<pair geom1="obj" geom2="table" {fr(shelf_mu)} {pr_box}/>')
    kinds = {"R": sides[0], "L": sides[1]}
    for s, tag, g_, b_ in ((1, "R", gR, bR), (-1, "L", gL, bL)):
        if kinds[tag] == "open":
            continue
        if kinds[tag] == "wall":
            tw = wall_t * 1e-3
            rw = min(r_w, tw)
            wg = [f'<geom name="n{tag}" type="box" size="{_fmt((tw / 2, W / 2, (H - rw) / 2))}" pos="0 0 {_fmt(-rw / 2)}" '
                  f'mass="0" contype="0" conaffinity="0" rgba="0.6 0.45 0.3 1"/>']
            names = [f"n{tag}"]
            if rw > 0:
                # The fold: the box-facing top corner rounded to rw, as `_carton` rounds the box folds.
                if tw - rw > 1e-6:
                    wg.append(f'<geom name="n{tag}_top" type="box" size="{_fmt(((tw - rw) / 2, W / 2, rw / 2))}" '
                              f'pos="{_fmt((s * rw / 2, 0, H / 2 - rw / 2))}" mass="0" contype="0" conaffinity="0" '
                              f'rgba="0.6 0.45 0.3 1"/>')
                    names.append(f"n{tag}_top")
                wg.append(f'<geom name="n{tag}_r" type="cylinder" size="{_fmt(rw)} {_fmt(W / 2)}" '
                          f'pos="{_fmt((-s * (tw / 2 - rw), 0, H / 2 - rw))}" euler="{_fmt(math.pi / 2)} 0 0" mass="0" '
                          f'contype="0" conaffinity="0" rgba="0.6 0.45 0.3 1"/>')
                names.append(f"n{tag}_r")
            world.append(f'<body name="n{tag}" pos="{_fmt((xs + s * (T / 2 + g_ * 1e-3 + tw / 2), 0, H / 2))}">'
                         f'<joint name="n{tag}x" type="slide" axis="1 0 0" stiffness="{_fmt(wall_k * 1e3)}" damping="20"/>'
                         f'<inertial pos="0 0 0" mass="0.3" diaginertia="1e-3 1e-3 1e-3"/>{"".join(wg)}</body>')
            boxes[f"n{tag}"] = names
            pairs.append(f'<pair geom1="obj" geom2="n{tag}" {fr(carton_mu)} {pr_box}/>')
            for gn in names[1:]:
                for tg in g_t:
                    pairs.append(f'<pair geom1="{tg}" geom2="{gn}" {fr(carton_mu)} {pr_box}/>')
            continue
        x_n = xs + s * (T + g_ * 1e-3)
        xml_n, g_n = _carton(f"n{tag}", x_n, T, W, H, m, I, com_z, r_e, "0.85 0.7 0.4 1")
        world.append(xml_n)
        boxes[f"n{tag}"] = g_n
        pairs += [f'<pair geom1="n{tag}" geom2="table" {fr(shelf_mu)} {pr_box}/>',
                  f'<pair geom1="obj" geom2="n{tag}" {fr(carton_mu)} {pr_box}/>']
        if b_ is not None:
            world.append(f'<geom name="next{tag}" type="box" pos="{_fmt((x_n + s * (T + b_ * 1e-3), 0, H / 2))}" '
                         f'size="{_fmt((T / 2, W / 2, H / 2))}" contype="0" conaffinity="0" rgba="0.7 0.7 0.7 0.4"/>')
            pairs.append(f'<pair geom1="n{tag}" geom2="next{tag}" {fr(carton_mu)} {pr_box}/>')
    # The arm aims for centred boxes, each nose's lowest point (nose_r out from the flat face) on its gap's centre.
    aim = {s: T / 2 + (open_aim_gap if kinds[tag] == "open" else g_) * 1e-3 / 2 - nose_r * 1e-3
           for s, tag, g_ in ((1, "R", gR), (-1, "L", gL))}
    if placing:
        aim = {1: T / 2, -1: T / 2}  # the flat faces on the held box
    pad_x = (aim[1] + aim[-1]) / 2 - FACE_TO_PAD
    th = math.asin(max(0.0, pad_x - FACE_X0) / CRANK)
    drop = math.tan(th)
    row.update(crank_deg=math.degrees(th), drop_per_mm=drop, aim_R_mm=aim[1] * 1e3, aim_L_mm=aim[-1] * 1e3)
    blades, f_geoms = [], {}
    for s, tag in ((1, "R"), (-1, "L")):
        assets.append(f'<mesh name="feel{tag}" vertex="{_feeler_mesh(s, nose_r * 1e-3)}"/>')
        hx = s * ((HEAD_BACK - HEAD_FRONT) / 2)
        hw = (HEAD_BACK + HEAD_FRONT) / 2
        f_geoms[tag] = [f"feel{tag}", f"head{tag}"]
        blades.append(
            f'<body name="blade{tag}" pos="{_fmt((s * aim[s], 0, 0))}">'
            f'<joint name="bx{tag}" type="slide" axis="{-s} 0 0" damping="5"/>'
            f'<joint name="bz{tag}" type="slide" axis="0 0 1"/>'
            f'<inertial pos="0 0 0.1" mass="{_fmt(M_BLADE)}" diaginertia="1e-3 1e-3 1e-3"/>'
            f'<body name="feeler{tag}" pos="0 0 0" gravcomp="1">'
            f'<joint name="fz{tag}" type="slide" axis="0 0 1" range="0 {_fmt(FLOAT)}" stiffness="{_fmt(K_UP)}" '
            f'springref="{_fmt(-PRESET / K_UP)}" damping="0.5" solreflimit="{_fmt(4 * dt)} 1"/>'
            f'<joint name="fx{tag}" type="slide" axis="{-s} 0 0" range="{_fmt(-SIDE)} {_fmt(SIDE)}" '
            f'stiffness="{_fmt(K_SIDE)}" damping="0.5" solreflimit="{_fmt(4 * dt)} 1"/>'
            f'<inertial pos="0 0 0.012" mass="{_fmt(M_FEELER)}" diaginertia="1e-6 1e-6 1e-6"/>'
            f'<geom name="feel{tag}" type="mesh" mesh="feel{tag}" mass="0" contype="0" conaffinity="0" rgba="0.6 0.6 0.65 1"/>'
            f'<geom name="head{tag}" type="box" size="{_fmt((hw, Y_HALF, HEAD_H / 2))}" '
            f'pos="{_fmt((hx, 0, HEAD_ABOVE + HEAD_H / 2))}" mass="0" contype="0" conaffinity="0" rgba="0.2 0.4 0.9 1"/>'
            "</body></body>")
        for bn, gs in boxes.items():
            for gname in gs:
                for fg in f_geoms[tag]:
                    pairs.append(f'<pair geom1="{fg}" geom2="{gname}" {fr(mu)} {pr_f}/>')
    z0 = H + clear * 1e-3
    if placing:
        z0 = H + place["start_mm"] * 1e-3 - entry * 1e-3
    xml = f"""<mujoco model="t2f">
  <compiler angle="radian" autolimits="true" inertiafromgeom="false"/>
  <option timestep="{_fmt(dt)}" gravity="0 0 {-G}" integrator="implicitfast" cone="elliptic" impratio="10" iterations="80" ls_iterations="30"/>
  <asset>{''.join(assets)}</asset>
  <worldbody>
    {''.join(world)}
    <body name="base" pos="0 0 {_fmt(z0)}">
      <joint name="base_z" type="slide" axis="0 0 1"/>
      <inertial pos="0 0 0" mass="1.0" diaginertia="1e-3 1e-3 1e-3"/>
      {''.join(blades)}
    </body>
  </worldbody>
  <contact>{''.join(pairs)}</contact>
  <equality>
    {'<weld name="holder" body1="obj" solref="0.002 1"/>' if placing else ''}
    <joint joint1="bzR" joint2="bxR" polycoef="0 {_fmt(-drop)} 0 0 0" solref="{_fmt(4 * dt)} 1"/>
    <joint joint1="bzL" joint2="bxL" polycoef="0 {_fmt(-drop)} 0 0 0" solref="{_fmt(4 * dt)} 1"/>
  </equality>
  <actuator>
    <position name="servo_z" joint="base_z" kp="2e6" kv="{_fmt(2 * math.sqrt(2e6 * 3.5))}"/>
    <motor name="driveR" joint="bxR" gear="1"/>
    <motor name="driveL" joint="bxL" gear="1"/>
  </actuator>
</mujoco>"""
    model = mujoco.MjModel.from_xml_string(xml)
    model.opt.disableflags |= int(mujoco.mjtDisableBit.mjDSBL_AUTORESET)
    data = mujoco.MjData(model)
    return _run(model, data, row, boxes, kinds, f_geoms, dict(H=H, T=T, entry=entry * 1e-3, clear=clear * 1e-3,
                                                       ramp=ramp * 1e-3, v=descend, trigger=trigger,
                                                       stop=stop_mm * 1e-3, squeeze=squeeze, dt=dt, wall_k=wall_k,
                                                       place=place if placing else None), record)


def _run(model, data, row, boxes, kinds, f_geoms, p, record) -> dict[str, Any]:
    gid = lambda n: mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, n)
    jq = lambda n: model.jnt_qposadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, n)]
    jv = lambda n: model.jnt_dofadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, n)]

    def qp(n):
        j = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, n)
        return float(data.qpos[model.jnt_qposadr[j]]) if j >= 0 else 0.0
    others = [n for n in boxes if n != "obj"]
    movers = ["obj"] + others
    box_of = {gid(g): bn for bn, gs in boxes.items() for g in gs}
    tagged = {gid(g): tag for tag, gs in f_geoms.items() for g in gs}
    dt, H = p["dt"], p["H"]
    n5 = max(1, int(round(0.005 / dt)))
    buf = collections.defaultdict(lambda: collections.deque(maxlen=n5))
    pk = collections.defaultdict(float)
    f6 = np.zeros(6)
    a_ramp = p["v"] ** 2 / (2 * p["ramp"])
    a_stop = p["v"] ** 2 / (2 * p["stop"])
    z, v, phase, t = 0.0, 0.0, "descend", 0.0
    t_stop = t_close = t_lift = None
    trig_at = None
    reached = 0.0
    base0 = {n: (qp(f"{n}x"), qp(f"{n}z"), qp(f"{n}th")) for n in boxes}
    ext = collections.defaultdict(lambda: [0.0, 0.0])
    float_max = {"R": 0.0, "L": 0.0}
    aim_err = {"R": 0.0, "L": 0.0}
    side_min = {"R": 0.0, "L": 0.0}
    target_ref = slip_pk = drag_pk = None
    trace = collections.defaultdict(list)
    kp_b, kv_b = 2e5, 2 * math.sqrt(2e5 * 0.8)
    # Through the parallel coupling the blade's weight closes it with m g tan(theta); the drive carries it.
    ff = -M_BLADE * 9.81 * row["drop_per_mm"]
    pl = p.get("place")
    D = p["clear"] + p["entry"]
    t_go = 0.0
    walls = [t_ for t_ in ("R", "L") if kinds[t_] == "wall"]
    held_ref = q_hold = None
    if pl is not None:
        D = (pl["start_mm"] + pl["past_mm"]) * 1e-3
        p = {**p, "clear": 0.0}
        t_go = 0.15  # the weld lets go at 0.1 s, once the squeeze holds the box
        eq_h = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_EQUALITY, "holder")
    t_end = 10.0
    while t < t_end:
        if pl is not None and t < t_go:
            if t >= 0.1 and data.eq_active[eq_h]:
                data.eq_active[eq_h] = 0
            for tag in ("R", "L"):
                data.ctrl[1 if tag == "R" else 2] = ff + p["squeeze"]
            data.ctrl[0] = 0.0
            mujoco.mj_step(model, data)
            t = data.time
            continue
        # The arm: ramp, steady descent, stop at the trigger or the entry depth.
        if phase == "descend":
            if z < p["ramp"] and v < p["v"]:
                v = min(p["v"], v + a_ramp * dt)
            if z >= D:
                v, phase, t_stop, row["stopped_by"] = 0.0, "settle", t, "entry depth"
        elif phase == "braking":
            v = max(0.0, v - a_stop * dt)
            if v <= 0.0:
                phase, t_stop = "settle", t
        z += v * dt
        if phase == "lift":
            s = (t - t_lift) / 0.5
            pz, _ = _min_jerk(s)
            data.ctrl[0] = -(D_reached) + 0.05 * pz
        else:
            data.ctrl[0] = -z
        for tag in ("R", "L"):
            q, qd = data.qpos[jq(f"bx{tag}")], data.qvel[jv(f"bx{tag}")]
            i = 1 if tag == "R" else 2
            if pl is not None:
                if phase in ("descend", "braking", "settle"):
                    data.ctrl[i] = ff + p["squeeze"]
                else:
                    fade = max(0.0, 1.0 - (t - t_rel) / 0.1)
                    data.ctrl[i] = ff + p["squeeze"] * fade - kp_b * (q - q_hold[tag]) * (1.0 - fade) - kv_b * qd * (1.0 - fade)
                continue
            if phase in ("descend", "braking", "settle"):
                aim_err[tag] = max(aim_err[tag], abs(q))
            data.ctrl[i] = ff + (p["squeeze"] if phase in ("close", "lift", "hold") else -kp_b * q - kv_b * qd)
        mujoco.mj_step(model, data)
        t = data.time
        # Contact loads on the boxes from the feelers and heads, in world axes.
        acc = collections.defaultdict(float)
        for i in range(data.ncon):
            c = data.contact[i]
            g1, g2 = c.geom1, c.geom2
            if g1 in tagged and g2 in box_of:
                fg, bg, sg = g1, g2, 1.0
            elif g2 in tagged and g1 in box_of:
                fg, bg, sg = g2, g1, -1.0
            else:
                continue
            mujoco.mj_contactForce(model, data, i, f6)
            f_box = sg * (np.asarray(c.frame).reshape(3, 3).T @ f6[:3])
            tag, bn = tagged[fg], box_of[bg]
            acc[f"{bn}_x"] += f_box[0]
            acc[f"{bn}_down"] += max(0.0, -f_box[2])
            acc[f"feel{tag}_up"] += max(0.0, -f_box[2])
        for k in ("nR_x", "nL_x", "obj_x", "obj_down", "nR_down", "nL_down", "feelR_up", "feelL_up"):
            buf[k].append(abs(acc.get(k, 0.0)))
        for t_ in walls:
            buf[f"wall{t_}_spring"].append(p["wall_k"] * 1e3 * abs(qp(f"n{t_}x")))
        avg = {k: sum(b_) / len(b_) for k, b_ in buf.items()}
        ent = phase in ("descend", "braking", "settle")
        if pl is not None and phase == "release":
            ent = False
        for k, v_ in avg.items():
            key = f"{k}_{'entry' if ent else 'hold'}"
            pk[key] = max(pk[key], v_)
        for tag in ("R", "L"):
            float_max[tag] = max(float_max[tag], data.qpos[jq(f"fz{tag}")])
            side_min[tag] = min(side_min[tag], data.qpos[jq(f"fx{tag}")])
        reached = max(reached, z - p["clear"])
        if phase in ("descend", "braking", "settle"):
            for n in movers:
                dx, dth = qp(f"{n}x") - base0[n][0], qp(f"{n}th") - base0[n][2]
                ext[n][0] = max(ext[n][0], abs(dx + dth * H / 2))
                ext[n][1] = max(ext[n][1], abs(dx - dth * H / 2))
        if phase == "descend" and max(avg.get("feelR_up", 0), avg.get("feelL_up", 0)) >= p["trigger"]:
            phase, trig_at = "braking", reached
            row["stopped_by"] = "trigger"
        if phase == "settle" and t - t_stop >= 0.1:
            row["push_settled_N"] = max([0.0] + [avg.get(f"n{t_}_x", 0.0) for t_ in ("R", "L") if kinds[t_] == "box"])
            on_stop = all(data.qpos[jq(f"fz{tg}")] < 0.1e-3 for tg in ("R", "L"))
            row["on_lower_stops"] = bool(on_stop)
            row["float_at_check_R_mm"] = float(data.qpos[jq("fzR")]) * 1e3
            row["float_at_check_L_mm"] = float(data.qpos[jq("fzL")]) * 1e3
            if pl is not None:
                bottom = pl["start_mm"] * 1e-3 + qp("objz") - abs(qp("objth")) * p["T"] / 2
                row["seat_height_mm"] = bottom * 1e3
                row["seated"] = bool(bottom <= pl["seat_mm"] * 1e-3)
                if not (row["seated"] and on_stop):
                    break
                phase, t_rel = "release", t
                q_hold = {tg: float(data.qpos[jq(f"bx{tg}")]) for tg in ("R", "L")}
                held_ref = {n: qp(f"{n}z") for n in movers if n == "obj" or kinds.get(n[1:]) == "box"}
                continue
            if not on_stop or row.get("stopped_by") == "trigger":
                break
            phase, t_close = "close", t
        if phase == "release" and t - t_rel >= 0.1:
            phase, t_lift, D_reached = "lift", t, z
        if pl is not None and phase == "lift":
            drag_pk = max([drag_pk or 0.0] + [qp(f"{n}z") - held_ref[n] for n in held_ref if n != "obj"])
            row["held_box_drag_mm"] = max(row.get("held_box_drag_mm", 0.0), (qp("objz") - held_ref["obj"]) * 1e3)
            if t - t_lift >= 1.0:
                row["lifted_out"] = True
                break
        if phase == "close" and t - t_close >= 0.3:
            phase, t_lift, D_reached = "lift", t, z
            target_ref = data.qpos[jq("objz")] - data.qpos[jq("base_z")]
            nb_ref = {n: qp(f"{n}z") for n in others if kinds[n[1]] == "box"}
        if phase == "lift" and pl is None:
            rel = data.qpos[jq("objz")] - data.qpos[jq("base_z")]
            slip_pk = max(slip_pk or 0.0, abs(rel - target_ref))
            drag_pk = max([drag_pk or 0.0] + [qp(f"{n}z") - nb_ref[n] for n in nb_ref])
            if t - t_lift >= 1.5:
                break
            if abs(rel - target_ref) > 0.02:
                row["dropped"] = True
                break
        if record and int(round(t / dt)) % 20 == 0:
            for k, v_ in (("t", t), ("z", z), ("fzR", data.qpos[jq("fzR")]), ("fzL", data.qpos[jq("fzL")]),
                          ("pushR", avg.get("nR_x", 0)), ("pushL", avg.get("nL_x", 0)), ("upR", avg.get("feelR_up", 0)),
                          ("upL", avg.get("feelL_up", 0)), ("nRx", qp("nRx")), ("nLx", qp("nLx")), ("objx", qp("objx")),
                          ("objth", qp("objth"))):
                trace[k].append(float(v_))
    for n in movers:
        x0, z0_, th0 = base0[n]
        dx, dth = qp(f"{n}x") - x0, qp(f"{n}th") - th0
        row[f"{n}_moved_top_mm"] = abs(dx + dth * H / 2) * 1e3     # the top edge's move
        row[f"{n}_slid_mm"] = abs(dx - dth * H / 2) * 1e3           # the bottom's move: slide, not lean
        row[f"{n}_lean_deg"] = math.degrees(dth)
        row[f"{n}_entry_top_mm"], row[f"{n}_entry_base_mm"] = ext[n][0] * 1e3, ext[n][1] * 1e3
    row.update({
        "reached_mm": reached * 1e3, "trigger_at_mm": None if trig_at is None else trig_at * 1e3,
        "entered": row.get("stopped_by") == "entry depth",
        "float_R_mm": float_max["R"] * 1e3, "float_L_mm": float_max["L"] * 1e3,
        "blade_off_aim_um": max(aim_err.values()) * 1e6,
        "side_R_mm": -side_min["R"] * 1e3, "side_L_mm": -side_min["L"] * 1e3,
        "push_R_N": pk.get("nR_x_entry", 0.0), "push_L_N": pk.get("nL_x_entry", 0.0),
        "push_R_hold_N": pk.get("nR_x_hold", 0.0), "push_L_hold_N": pk.get("nL_x_hold", 0.0),
        "tops_N": max(pk.get("nR_down_entry", 0.0), pk.get("nL_down_entry", 0.0), pk.get("obj_down_entry", 0.0)),
        "wrist_R_N": pk.get("feelR_up_entry", 0.0), "wrist_L_N": pk.get("feelL_up_entry", 0.0),
        "slip_mm": None if slip_pk is None else slip_pk * 1e3, "drag_mm": None if drag_pk is None else drag_pk * 1e3,
        "dropped": bool(row.get("dropped", False)), "t_end_s": t,
    })
    # The 5 N cap is the neighbours'. A case wall's load (SIM, 5:34 PM PST) is the larger of the feelers' push on it and
    # its spring force, 5 ms, in the entry and the hold: capped at 5 N but reported apart, its fails flagged on their own.
    push = max([0.0] + [row[f"push_{t_}{h}_N"] for t_ in ("R", "L") if kinds[t_] == "box" for h in ("", "_hold")])
    row["push_box_N"] = push
    wall = 0.0
    for t_ in walls:
        for h in ("entry", "hold"):
            wall = max(wall, pk.get(f"n{t_}_x_{h}", 0.0), pk.get(f"wall{t_}_spring_{h}", 0.0))
    row["wall_load_N"] = wall if walls else None
    row["wall_over_cap"] = bool(walls) and wall >= 5.0
    if pl is not None:
        row["tops_N"] = max(pk.get("nR_down_entry", 0.0), pk.get("nL_down_entry", 0.0),
                            pk.get("nR_down_hold", 0.0), pk.get("nL_down_hold", 0.0))
        row["held_box_down_N"] = max(pk.get("obj_down_entry", 0.0), pk.get("obj_down_hold", 0.0))
    fails = []
    if push >= 5.0:
        fails.append("neighbour pushed 5 N")
    if row["tops_N"] >= 15.0:
        fails.append("box top 15 N")
    if pl is not None:
        placed = bool(row.get("seated") and row.get("on_lower_stops") and row.get("lifted_out")
                      and (drag_pk or 0.0) <= 2e-3 and row.get("held_box_drag_mm", 0.0) <= 2.0)
        row["drag_mm"] = None if drag_pk is None else drag_pk * 1e3
        if row.get("lifted_out") and (drag_pk or 0.0) > 2e-3:
            fails.append("dragged up on the lift-out")
        row["placed"] = placed and not fails
        row["entered"] = bool(row.get("seated"))
        row["fails"] = fails
        row["outcome"] = ("places" if row["placed"] else "floats, not placed" if not fails else "fails")
    else:
        if row["entered"]:
            if row["dropped"] or (row["slip_mm"] or 0) > 2.0:
                fails.append("slips")
            if (row["drag_mm"] or 0) > 2.0:
                fails.append("neighbour dragged up")
        row["fails"] = fails
        row["outcome"] = ("enters and holds" if row["entered"] and not fails else
                          "floats at the trigger, no close" if not row["entered"] else "enters")
    row["passed"] = not fails
    if fails:
        row["result_class"] = "fail"
    else:
        row["result_class"] = (("places" if row.get("placed") else "not placed") if pl is not None else
                               ("pick" if row["entered"] else "safe float"))
        if row["wall_over_cap"]:
            row["result_class"] += ", wall over 5 N"
    if record:
        row["trace"] = {k: v_ for k, v_ in trace.items()}
    return row
