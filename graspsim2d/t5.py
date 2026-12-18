"""T5, the two-arm lift (test conditions revision 2.18), in MuJoCo's x-z plane: W along x, gravity -z.

A gripper at each end of the case's W opens into the L, its fingers 90 deg apart: the spec's outside finger
lies level under the bottom edge and the thumb faces the side wall. Seen in the jaw plane, the left gripper is
the right one turned about the vertical, so it is the right one mirrored, and an asymmetric pair keeps its
outside finger under the case at both ends. Each arm moves in until the case meets the hub or a finger; the jaw
closes until both fingers touch, and a stiff position servo holds it there. The arms squeeze, lift together,
hold, shake and make the stop along W; the power cut then sets both drives to zero with the brake on.

The hub is a contact body: the brackets' plan footprints, treated as full height. The case is rigid, on a deck
cut away under each gripped edge. Pad and bare-face elements come from the batch-1 builder, on the case's
C-flute; their load is read from their springs (test conditions 2.16).
"""

from __future__ import annotations

import collections
import math
from dataclasses import replace
from typing import Any

import mujoco
import numpy as np
from shapely.ops import unary_union

from .jaw import Jaw, convex_pieces
from .mj1 import (BAD_STATE, DROP, GRIP, OBJ, RETURN_G, STOP_SPEED, TABLE, _Builder, _envelope, _fmt, _min_jerk, _p,
                  body_mass, element_springs, spring_loads)
from .objects import G, GraspObject, Material
from .scenario import Scenario
from .sensor import Rolling, Wrench, hub_depth, layer_depth, worst

UNSTABLE = "simulation went unstable"
HUB, DECK = 8, 16
HUB_WIDTH_MM = 60.0  # out of plane; the contact is planar, so it only sizes the mesh
TOUCH_N = 0.5  # N on a finger that counts as touching the case
APPROACH_N = 1.0  # N on a gripper that ends its arm's approach
CONTACT_N = 1e-3  # N on a finger or hub that marks its first contact in the close record
LOADED_N = 20.0  # N (5 ms) on a finger or pivoting pad that counts as loaded, for the pad's readings


def case_object(cfg: dict[str, Any], key: str, materials: dict[str, Material], mass: float | None = None) -> GraspObject:
    """One T5 case as a rigid box: W across the arms, D out of plane, H tall."""
    c = cfg["cases"][key]
    W, D, H = (float(c[k]) * 1e-3 for k in ("W_mm", "D_mm", "H_mm"))
    m = float(c["mass_kg"] if mass is None else mass)
    base = materials[str(cfg.get("material", "c_flute"))]
    # The sheet reading compresses half the caliper from each side; a case wall takes the thumb on one face.
    mat = replace(base, k_surface=base.k_surface / 2.0,
                  allow_pressure=float(c.get("thumb_limit_kPa", cfg.get("thumb_limit_kPa", 105.0))) * 1e3)
    return GraspObject(id=f"t5_{key}", label=str(c.get("label", key)), kind="case", thickness=W, height=H, width=D,
                       mass=m, com_below_top=H / 2, inertia=m * (W * W + H * H) / 12.0, material=mat)


def root_margins(b1: dict[str, Any], static_MPa: float, hold_MPa: float, factor: float) -> dict[str, float]:
    """Revision 2.39: the root against the finger material's allowables. Static on the 5 ms peak (the strength
    check reads it at 23 kg); fatigue on the hold's working stress x `factor` (the duty reads it at 12 kg), as an
    amplitude at R = 0 or as a peak, whichever the material's allowable is."""
    al = ((b1.get("finger_materials") or {}).get(b1.get("finger_material", "pa12")) or {}).get("allowables") or {}

    def margin(allow: float, demand: float) -> float:
        if not math.isfinite(demand):
            return math.nan
        return allow / demand if demand > 1e-9 else 99.0

    out = {"root_static_margin": math.nan, "root_fatigue_margin": math.nan}
    if al.get("static_MPa"):
        out["root_static_margin"] = margin(float(al["static_MPa"]), float(al.get("static_kt", 1.0)) * static_MPa)
    peak = float(al.get("fatigue_kt", 1.0)) * factor * hold_MPa
    if al.get("fatigue_amplitude_MPa"):
        out["root_fatigue_margin"] = margin(float(al["fatigue_amplitude_MPa"]), peak / 2.0)
    elif al.get("fatigue_peak_MPa"):
        out["root_fatigue_margin"] = margin(float(al["fatigue_peak_MPa"]), peak)
    return out


def footprint(best: dict[str, Any], allow_kPa: float, humid_kPa: float, pitch_mm: float, flush_mm: float) -> dict[str, Any]:
    """SIM round 12's footprint rule on a 5 ms window's loaded face, with the contact's whole normal force: a flush
    face (tilt x length at most `flush_mm`) is read over its whole drawn area when the resultant lies in its middle
    third, else over three times the resultant's distance from the loaded end at twice the mean; anything else is an
    edge, read as force per width against the pressure limit x the board's flute pitch. Revision 2.41: a floor read
    whole (S4's) is read over its ruled area while its resultant lies in its band and under the ruled share of the load
    sits off it; otherwise its loaded face is read as above."""
    out: dict[str, Any] = {"footprint": "", "footprint_mm2": math.nan, "rated": math.nan, "rated_unit": "",
                           "rated_margin": math.nan, "rated_margin_humid": math.nan}
    N, L, w = float(best.get("N", 0.0)), best.get("face_len_mm", math.nan), best.get("face_w_mm", math.nan)
    if best.get("floor_in_band"):
        area = float(best["floor_mm2"])
        p = N / area * 1e3
        out.update(footprint="floor, in its band", footprint_mm2=area, rated=p, rated_unit="kPa",
                   rated_margin=allow_kPa / max(p, 1e-9), rated_margin_humid=humid_kPa / max(p, 1e-9))
        return out
    if not best.get("face") or not (math.isfinite(L) and math.isfinite(w) and w > 0):
        return out
    tilt, frac, e = best.get("face_tilt_deg", math.nan), best.get("face_res_frac", math.nan), best.get("face_res_end_mm", 0.0)
    if math.isfinite(tilt) and math.radians(tilt) * L <= flush_mm:
        whole = 1.0 / 3.0 <= frac <= 2.0 / 3.0
        area = float(best.get("face_mm2", L * w)) if whole else 3.0 * max(e, 1e-6) * w
        p = (1.0 if whole else 2.0) * N / area * 1e3
        out.update(footprint="flush" if whole else "flush, off its middle third", footprint_mm2=area, rated=p,
                   rated_unit="kPa", rated_margin=allow_kPa / max(p, 1e-9), rated_margin_humid=humid_kPa / max(p, 1e-9))
    else:
        q = N / w
        out.update(footprint="edge", rated=q, rated_unit="N/mm", rated_margin=allow_kPa * pitch_mm / 1e3 / max(q, 1e-9),
                   rated_margin_humid=humid_kPa * pitch_mm / 1e3 / max(q, 1e-9))
    return out


def mirrored(jaw: Jaw) -> Jaw:
    """The jaw seen from the other side: each finger's geometry on the other side of the centreline."""
    sides = {s: replace(jaw.sides[-s], side=s, faces=[replace(f, side=s) for f in jaw.sides[-s].faces]) for s in (1, -1)}
    return replace(jaw, sides=sides)


class _GripperBuilder(_Builder):
    """The batch-1 finger builder with every name prefixed by its gripper."""

    def __init__(self, prefix: str, *args: Any, pivot: dict[str, Any] | None = None, **kw: Any):
        super().__init__(*args, **kw)
        self.prefix = prefix
        self.pivot = pivot
        self.pad_hinges: dict[str, dict[str, Any]] = {}  # finger tag: the pivoting pad's hinge, faces and geoms

    def finger_xml(self, side: int) -> tuple[str, float, float]:
        """The finger's geoms and faces. With `pivot`, everything above its `split_v_mm` (finger-local) goes on the
        pivoting pad's own body, hinged at (`u_mm`, `v_mm`) within +/-`range_deg`."""
        js = self.jaw.sides[side]
        tag = self.prefix + ("R" if side > 0 else "L")
        pv = self.pivot
        lower, upper, mass_lower, mass_upper = list(js.body_mj), [], None, []
        if pv is not None:
            from shapely.geometry import box as sbox
            from .outline import _polys
            split = float(pv["split_v_mm"])
            lo_box, hi_box = sbox(-1e4, -1e4, 1e4, split), sbox(-1e4, split, 1e4, 1e4)
            cut = lambda polys, b: [g for p in polys for g in _polys(p.intersection(b)) if g.area > 0.3]
            lower, upper = cut(js.body_mj, lo_box), cut(js.body_mj, hi_box)
            src = js.mass_mj if js.mass_mj is not None else js.body_mj
            mass_lower, mass_upper = cut(src, lo_box), cut(src, hi_box)
        out, pad_out = [], []
        k = 0
        for into, polys, label in ((out, lower, "body"), (pad_out, upper, "padbody")):
            for poly in polys:
                for piece in convex_pieces(poly):
                    c = piece.centroid
                    w = js.width_at(float(c.x))
                    verts = []
                    for u, v in np.asarray(piece.exterior.coords)[:-1]:
                        X, Z = _p(u, v, side)
                        verts += [X, -w * 0.5e-3, Z, X, w * 0.5e-3, Z]
                    name = f"{tag}m{k}"
                    self.assets.append(f'<mesh name="{name}" vertex="{_fmt(verts)}"/>')
                    gname = f"{tag}_{label}{k}"
                    rgba = "0.55 0.6 0.68 1" if label == "body" else "0.7 0.72 0.78 1"
                    into.append(f'<geom name="{gname}" type="mesh" mesh="{name}" mass="0" friction="{_fmt(self.mu_bare)} 0.005 0.0001" '
                                f'priority="1" contype="{GRIP}" conaffinity="{OBJ | TABLE}" rgba="{rgba}"/>')
                    self.body_geoms[gname] = side
                    self.geom_depth[gname] = layer_depth(self.b1, js, float(c.x), float(c.y), w)
                    k += 1
        if pv is None:
            mass, mom = body_mass(js, self.density)
        else:
            mass, mom = body_mass(replace(js, body_mj=lower, mass_mj=mass_lower), self.density)
        pad_faces = []
        for face in js.faces:
            mid_v = float(np.mean(face.pad.face_samples(9)[0][:, 1]))
            if pv is not None and mid_v > float(pv["split_v_mm"]):
                pad_faces.append(face.name)
                pad_out.append(self.face_xml(face, side, tag))
            else:
                out.append(self.face_xml(face, side, tag))
        if pv is not None:
            out.append(self._pad_body(side, tag, pad_out, mass_upper, pad_faces))
        return "".join(out), mass, mom

    def _pad_body(self, side: int, tag: str, xml: list[str], plate: list, faces: list[str]) -> str:
        """The pivoting pad: its plate's mass (at `density_kg_m3` over `width_mm`), its faces, and the hinge at the
        seat, whose friction the run sets each step from the pad's load."""
        pv = self.pivot
        rho, w = float(pv.get("density_kg_m3", 2700.0)), float(pv.get("width_mm", 120.0)) * 1e-3
        m, mu_, mv_, I0 = 0.0, 0.0, 0.0, 0.0
        for poly in plate:
            a = poly.area * 1e-6
            mi = rho * a * w
            c = poly.centroid
            m, mu_, mv_ = m + mi, mu_ + mi * c.x, mv_ + mi * c.y
            b = poly.bounds
            I0 += mi * ((b[2] - b[0]) ** 2 + (b[3] - b[1]) ** 2) * 1e-6 / 12.0
        cu, cv = (mu_ / m, mv_ / m) if m > 0 else (float(pv["u_mm"]), float(pv["v_mm"]))
        for poly in plate:
            mi = rho * poly.area * 1e-6 * w
            I0 += mi * ((poly.centroid.x - cu) ** 2 + (poly.centroid.y - cv) ** 2) * 1e-6
        m = max(m, 1e-3)
        if pv.get("mass_kg") is not None:
            # The whole pad (plate, polyurethane, dome, ring), its centre of mass `com_behind_mm` behind the seat's
            # centre; the plate's inertia scaled to it.
            I0 *= float(pv["mass_kg"]) / m
            m = float(pv["mass_kg"])
            cu = float(pv.get("seat_u_mm", pv["u_mm"]))
            cv = float(pv.get("seat_v_mm", pv["v_mm"])) - float(pv.get("com_behind_mm", 8.0))
        CX, CZ = _p(cu, cv, side)
        HX, HZ = _p(float(pv["u_mm"]), float(pv["v_mm"]), side)
        T0, T1 = np.array(_p(0.0, 0.0, side)), np.array(_p(1.0, 0.0, side))
        rng = math.radians(float(pv.get("range_deg", 3.0)))
        name = f"{tag}_pivot"
        self.pad_hinges[tag] = {"joint": name, "faces": faces, "mass_kg": m, "inertia_kgm2": I0,
                                "u_mm": float(pv["u_mm"]), "v_mm": float(pv["v_mm"]),
                                "tangent": (T1 - T0) / np.linalg.norm(T1 - T0)}
        grav = "0" if pv.get("gravity", True) else "1"
        return (f'<body name="{tag}pad" pos="0 0 0" gravcomp="{grav}">'
                f'<joint name="{name}" type="hinge" pos="{_fmt((HX, 0, HZ))}" axis="0 {-side} 0" range="{_fmt(-rng)} {_fmt(rng)}" '
                f'armature="{_fmt(float(pv.get("armature_kgm2", 0.0)))}" damping="0" frictionloss="0" '
                f'solreffriction="{_fmt(2 * self.dt)} 1" solimpfriction="0.999 0.9999 0.001 0.5 2"/>'
                f'<inertial pos="{_fmt((CX, 0, CZ))}" mass="{_fmt(m)}" diaginertia="{_fmt((max(I0, 1e-7),) * 3)}"/>'
                f'{"".join(xml)}</body>')


def hub_region(sc: Scenario):
    """The brackets' plan footprints in gripper coordinates (mm): x across, z along the centreline, tips at -z."""
    outlines = [b.outline for b in sc.keep_out.brackets if b.outline is not None]
    if not outlines:
        from shapely.geometry import Point
        return unary_union([Point(x, z).buffer(r, 32) for x, z, r in sc.keep_out.circles])
    return unary_union(outlines)


def _hub_xml(region, prefix: str, mirror: bool, mu: float, width_mm: float, assets: list[str]) -> tuple[str, list[str]]:
    geoms, names = [], []
    sx = -1.0 if mirror else 1.0
    for k, piece in enumerate(convex_pieces(region)):
        verts = []
        for x, z in np.asarray(piece.exterior.coords)[:-1]:
            verts += [sx * x * 1e-3, -width_mm * 0.5e-3, z * 1e-3, sx * x * 1e-3, width_mm * 0.5e-3, z * 1e-3]
        assets.append(f'<mesh name="{prefix}hubm{k}" vertex="{_fmt(verts)}"/>')
        nm = f"{prefix}_hub{k}"
        names.append(nm)
        geoms.append(f'<geom name="{nm}" type="mesh" mesh="{prefix}hubm{k}" mass="0" friction="{_fmt(mu)} 0.005 0.0001" '
                     f'priority="1" contype="{HUB}" conaffinity="{OBJ}" rgba="0.35 0.35 0.4 1"/>')
    return "".join(geoms), names


class T5Timeline:
    """Carriage motion from the end of the squeeze: settle, lift, hold, shake, final hold, the stop along W, and
    the power cut, which comes after the stop or, for the mid-move cut, before it."""

    def __init__(self, sc: Scenario, t0: float, shake_g: float, shake_hz: tuple[float, float], shake_s: float,
                 stop_g: float | None, power_s: float, cut_before_stop: bool = False, stop_sign: float = 1.0,
                 final_s: float | None = None):
        self.sc = sc
        self.t_settle = t0 + sc.settle_time
        self.t_lift = self.t_settle + sc.lift_time
        self.t_hold = self.t_lift + max(sc.hold_time, 0.5)
        self.t_shake = self.t_hold + shake_s
        self.t_final = self.t_shake + (sc.final_hold_time if final_s is None else final_s)
        self.shake_s = shake_s
        self.ramp = float(sc.raw.get("sequence", {}).get("shake", {}).get("ramp_s", 0.5))
        self.wx, self.wz = 2 * math.pi * shake_hz[0], 2 * math.pi * shake_hz[1]
        a = shake_g * G
        self.ax = a / self.wx ** 2 if self.wx > 0 else 0.0
        self.az = a / self.wz ** 2 if self.wz > 0 else 0.0
        self.stop = None
        t = self.t_final + (0.2 if cut_before_stop else 0.0)
        if stop_g:
            a1, a2 = stop_g * G, RETURN_G * G
            self.stop = (t, STOP_SPEED / a1, STOP_SPEED / a2, stop_sign, a1, a2)
            t_stop_end = t + STOP_SPEED / a1 + STOP_SPEED / a2 + 0.2
        else:
            t_stop_end = t
        self.t_stop_end = t_stop_end
        self.t_power = self.t_final if cut_before_stop else t_stop_end
        self.t_end = (t_stop_end if cut_before_stop else self.t_power) + power_s

    def stop_state(self, t: float) -> tuple[float, float]:
        if self.stop is None or t <= self.stop[0]:
            return 0.0, 0.0
        t0, T1, T2, sgn, a1, a2 = self.stop
        s = t - t0
        if s < T1:
            return sgn * (-0.5 * a1 * s * s), sgn * (-a1 * s)
        d1 = -0.5 * a1 * T1 * T1
        if s < T1 + T2:
            r = s - T1
            return sgn * (d1 - STOP_SPEED * r + 0.5 * a2 * r * r), sgn * (-STOP_SPEED + a2 * r)
        return sgn * (d1 - STOP_SPEED * T2 + 0.5 * a2 * T2 * T2), 0.0

    def __call__(self, t: float) -> tuple[float, float, float, float]:
        sc = self.sc
        x = z = vx = vz = 0.0
        if t > self.t_settle:
            s = (t - self.t_settle) / sc.lift_time
            p, dp = _min_jerk(s)
            z = sc.lift_height * p
            vz = sc.lift_height * dp / sc.lift_time if s < 1 else 0.0
        if self.t_hold < t < self.t_shake:
            ts = t - self.t_hold
            e, de = _envelope(ts, self.shake_s, self.ramp)
            x += self.ax * e * math.sin(self.wx * ts)
            vx += self.ax * (de * math.sin(self.wx * ts) + e * self.wx * math.cos(self.wx * ts))
            z += self.az * e * math.sin(self.wz * ts)
            vz += self.az * (de * math.sin(self.wz * ts) + e * self.wz * math.cos(self.wz * ts))
        xs, vxs = self.stop_state(t)
        return x + xs, z, vx + vxs, vz

    def phase(self, t: float) -> str:
        if t < self.t_settle:
            return "settle"
        if t < self.t_lift:
            return "lift"
        if t < self.t_hold:
            return "hold"
        if t < self.t_shake:
            return "shake"
        if t < self.t_final:
            return "final"
        if self.stop is not None and self.stop[0] <= t < self.t_stop_end:
            return "stop"
        return "power" if t >= self.t_power else "final"


def simulate_t5(jaw: Jaw, case: GraspObject, sc: Scenario, b1: dict[str, Any], *, com_offset: float = 0.0,
                squeeze: float | None = None, friction_scale: float = 1.0, bare_mu: float | None = None,
                brake: float = 30.0, stop_g: float | None = None, cut_before_stop: bool = False,
                power_s: float | None = None, shake_g: float | None = None, hub_contact: bool = True,
                approach: str = "close", hold: str = "servo", record: bool = False,
                close_dump: bool = False, close_only: bool = False,
                pivot_pad: dict[str, Any] | None = None, approach_push_N: float | None = None) -> dict[str, Any]:
    """One T5 run. `com_offset` (fraction of W) moves the centre of mass toward gripper A, the +x gripper, which
    the stop also loads. `squeeze` is N per side; `bare_mu` replaces the bare printed finger's friction on the
    case; `brake` is N m per gripper; `stop_g=0` leaves out the stop. `hub_contact=False` releases the hub once
    the jaw has closed, so only the fingers carry the case: the hand checks' load path.

    `approach="seated"` is revision 2.13's stop-seated cradle: the jaw stays on its stops and skips the closing
    step. `hold` is what holds the opening once the jaw has closed or seated: "servo" (the drive's position servo),
    "stops" (each finger on its own stop, the gear coupling released) or "thumb_stop" (the outside finger's stop
    removed, so its moment crosses the mesh to the thumb's); with the stops the drive is off, on gear friction.

    `close_dump` adds `close_dump` to the result: each contact's samples from the run's first contact through the end
    of the squeeze, each finger's and hub's speed at its first contact and the drive torque. It reads the run without
    changing it; the rows score the same window themselves (`*_close_*`, revision 2.35).

    `close_only` stops the run at the end of the squeeze and returns the close alone: the close window, the first
    contacts and the drive's record, with nothing rated. Nothing before the squeeze's end depends on the stop, the
    cut or the timeline, so it matches the close of every run of the same case and position.

    `pivot_pad` hinges each finger's pad on its seat (appendix F's pivoting pad, the in-plane half of its ball seat):
    `split_v_mm` (finger-local; everything above it is the pad), the hinge at (`u_mm`, `v_mm`), `range_deg` either
    way, and friction `mu` x the pad's load x `r_mm`, plus `preload_N` x `mu` x `r_mm`, set each step from the pad's
    contact force. Optional: `density_kg_m3` and `width_mm` for the plate's mass, `armature_kgm2`; or `mass_kg` for the
    whole pad, its centre of mass `com_behind_mm` behind the seat's centre (`seat_u_mm`, `seat_v_mm`, by default the
    hinge), under gravity unless `gravity` is false; `tilt0_deg` starts every pad at that tilt. The rows read each pad's
    acceleration along its face while it is free of the case (`pad_acc_*`)."""
    if approach not in ("close", "seated") or hold not in ("servo", "stops", "thumb_stop"):
        raise ValueError(f"unknown T5 approach {approach!r} or hold {hold!r}")
    cfg = b1.get("t5", {}) or {}
    W, H, D = case.thickness, case.height, case.width
    hf = float(cfg.get("hub_front_mm", 48.5)) * 1e-3
    app = float(cfg.get("approach_mm", 30.0)) * 1e-3
    # The L is 45 deg per finger, or the stroke's end where the reading stops it short (44.5 deg from a -0.5 deg meet).
    l_angle = math.radians(float(cfg.get("preset_deg", 45.0)))
    preset = min(l_angle, jaw.phi_max)
    stop_phi = jaw.phi_max
    if approach == "seated" or hold != "servo":
        # A stop that holds the L is set at 45 deg per finger, "never short" (S4's and S5's specs), so it can sit up to
        # half a degree past a stroke read 45 deg from where the fingers meet.
        stop_phi = max(jaw.phi_max, l_angle)
        if approach == "seated":
            preset = stop_phi
    squeeze = float(cfg.get("squeeze_N", 30.0)) if squeeze is None else float(squeeze)
    stop_g = float(cfg.get("stop_g", 1.0)) if stop_g is None else stop_g
    power_s = float((b1.get("power_cut") or {}).get("hold_s", 5.0)) if power_s is None else power_s
    shake_g = float((b1.get("shake_g") or {}).get("T5", 0.25)) if shake_g is None else shake_g
    if bare_mu is not None:
        case = replace(case, material=replace(case.material, bare_friction=bare_mu / friction_scale))
    # A jaw whose pads meet well open (set L's, at 36 deg) still reaches the L if its stroke ends at the L's angle.
    if preset < min(jaw.phi_meet + math.radians(30.0), l_angle - 1e-9):
        return {"ok": False, "reason": f"the stroke ends at {math.degrees(jaw.phi_max):.1f} deg, short of the L"}

    region = hub_region(sc)
    # Rev 2.34: the hub stays the printed tube, at printed PA12's bare friction whatever the fingers are; on the PA12
    # baseline that is the fingers' own, sensitivity and all.
    mu_hub = None if b1.get("finger_material", "pa12") == "pa12" else case.material.printed * friction_scale
    com_x = com_offset * W
    m = case.mass
    k_servo = float(sc.sim.get("servo_kp", 2.0e6))
    kv_carr = 2 * math.sqrt(k_servo * (2.0 + 1.2 + m))
    kv_arm = 2 * math.sqrt(k_servo * (0.6 + m / 2))
    kept_xml: dict[str, str] = {}

    def build(dx: float, dz: float):
        """The model with each arm `dx` further out and `dz` higher than the hub-at-the-corner start."""
        builders = {}
        grippers_xml = []
        assets: list[str] = []
        hub_names: dict[str, list[str]] = {}
        for g, sgn, jw in (("A", 1.0, jaw), ("B", -1.0, mirrored(jaw))):
            b = _GripperBuilder(g, jw, case, sc, b1, 0.0, {1: preset, -1: preset}, friction_scale, 1.0, 0.0,
                                pivot=pivot_pad)
            builders[g] = b
            fingers = []
            for side in (1, -1):
                xml, m_f, mom = b.finger_xml(side)
                nm = f"{g}{'R' if side > 0 else 'L'}"
                fingers.append(
                    f'<body name="finger{nm}" pos="{_fmt((side * jw.pivot_x * 1e-3, 0, 0))}" gravcomp="1">'
                    f'<joint name="j{nm}" type="hinge" axis="0 {-side} 0" range="{_fmt(jw.phi_meet)} {_fmt(stop_phi + 1e-3)}" '
                    f'armature="{_fmt(float(b1.get("closing", {}).get("armature_kgm2", 0.015)))}" damping="0" '
                    f'solreffriction="{_fmt(2 * b.dt)} 1" solimpfriction="0.999 0.9999 0.001 0.5 2"/>'
                    f'<inertial pos="0 0 {_fmt(-jw.reach * 0.5e-3)}" mass="{_fmt(max(m_f, 1e-3))}" diaginertia="{_fmt((max(mom, 1e-6),) * 3)}"/>'
                    f"{xml}</body>")
            hub_xml, hub_names[g] = _hub_xml(region, g, sgn < 0, b.mu_bare if mu_hub is None else mu_hub, HUB_WIDTH_MM,
                                             b.assets)
            theta = sgn * 0.75 * math.pi
            x0 = sgn * (W / 2 + hf / math.sqrt(2) + app + dx)
            z0 = -hf / math.sqrt(2) + dz
            grippers_xml.append(
                f'<body name="arm{g}" pos="{_fmt((x0, 0, z0))}" gravcomp="1">'
                f'<joint name="a{g}" type="slide" axis="1 0 0"/>'
                '<inertial pos="0 0 0" mass="0.6" diaginertia="1e-3 1e-3 1e-3"/>'
                f'<body name="grip{g}" euler="0 {_fmt(theta)} 0" gravcomp="1">{hub_xml}{"".join(fingers)}</body></body>')
            assets += b.assets
        bA = builders["A"]
        if any(e.seg <= 2.0 + 1e-9 for bb in builders.values() for e in bb.elements):
            bA.substeps = max(bA.substeps, int(round(bA.dt / bA.fine_dt)))
        dt = bA.dt / bA.substeps
        slot = float(cfg.get("slot_mm", 120.0)) * 1e-3
        deck_half = W / 2 - slot
        deck = ""
        if deck_half > 0:
            deck = (f'<geom name="deck" type="box" pos="0 0 -0.01" size="{_fmt((deck_half, 0.4, 0.01))}" '
                    f'friction="{_fmt(float(cfg.get("deck_friction", 0.4)))} 0.005 0.0001" priority="1" contype="{DECK}" '
                    f'conaffinity="{OBJ}" rgba="0.8 0.8 0.8 1"/>')
        xml = f"""<mujoco model="t5">
  <compiler angle="radian" autolimits="true" inertiafromgeom="false"/>
  <option timestep="{_fmt(dt)}" gravity="0 0 {-G}" integrator="implicitfast" cone="elliptic" impratio="10" iterations="60" ls_iterations="20">
    <flag warmstart="enable"/>
  </option>
  <default><geom condim="3" solref="{_fmt(bA.contact_tc)} 1" solimp="0.95 0.99 0.0005 0.5 2"/></default>
  <asset>{''.join(assets)}</asset>
  <worldbody>
    {deck}
    <body name="case" pos="0 0 {_fmt(H / 2 + 2e-4)}">
      <joint name="cx" type="slide" axis="1 0 0"/><joint name="cz" type="slide" axis="0 0 1"/>
      <joint name="cth" type="hinge" axis="0 1 0"/>
      <inertial pos="{_fmt((com_x, 0, 0))}" mass="{_fmt(m)}" diaginertia="{_fmt((case.inertia,) * 3)}"/>
      <geom name="case" type="box" size="{_fmt((W / 2, D / 2, H / 2))}" mass="0" friction="{_fmt(case.material.friction)} 0.005 0.0001"
            contype="{OBJ}" conaffinity="{GRIP | HUB | DECK}" rgba="0.75 0.6 0.4 1"/>
    </body>
    <body name="carriage" pos="0 0 0" gravcomp="1">
      <joint name="kx" type="slide" axis="1 0 0"/><joint name="kz" type="slide" axis="0 0 1"/>
      <inertial pos="0 0 0" mass="2.0" diaginertia="1e-3 1e-3 1e-3"/>
      {''.join(grippers_xml)}
    </body>
  </worldbody>
  <equality>
    <joint name="gearA" joint1="jAL" joint2="jAR" polycoef="0 1 0 0 0" solref="{_fmt(4 * bA.dt)} 1"/>
    <joint name="gearB" joint1="jBL" joint2="jBR" polycoef="0 1 0 0 0" solref="{_fmt(4 * bA.dt)} 1"/>
  </equality>
  <actuator>
    <position name="kx" joint="kx" kp="{_fmt(k_servo)}" kv="{_fmt(kv_carr)}"/>
    <position name="kz" joint="kz" kp="{_fmt(k_servo)}" kv="{_fmt(kv_carr)}"/>
    <position name="pA" joint="aA" kp="{_fmt(k_servo)}" kv="{_fmt(kv_arm)}"/>
    <position name="pB" joint="aB" kp="{_fmt(k_servo)}" kv="{_fmt(kv_arm)}"/>
    <motor name="fA" joint="aA" gear="1"/>
    <motor name="fB" joint="aB" gear="1"/>
    <motor name="dAR" joint="jAR" gear="1"/><motor name="dAL" joint="jAL" gear="1"/>
    <motor name="dBR" joint="jBR" gear="1"/><motor name="dBL" joint="jBL" gear="1"/>
  </actuator>
</mujoco>"""
        model = mujoco.MjModel.from_xml_string(xml)
        model.opt.disableflags |= int(mujoco.mjtDisableBit.mjDSBL_AUTORESET)
        kept_xml["xml"] = xml
        return model, builders, hub_names

    model, builders, hub_names = build(0.0, 0.0)
    dx, dz = _start_shift(model, preset, W, app, float(cfg.get("under_edge_mm", 2.0)) * 1e-3)
    if dx > 1e-6 or dz < -1e-6:
        model, builders, hub_names = build(dx, dz)
    data = mujoco.MjData(model)
    res = _run_t5(model, data, jaw, case, sc, b1, cfg, builders, hub_names, preset, squeeze, stop_g, cut_before_stop,
                  power_s, shake_g, brake, k_servo, com_offset, hub_contact, record, approach, hold, stop_phi, close_dump,
                  close_only, pivot_pad, approach_push_N)
    if record:
        res["model_xml"] = kept_xml["xml"]
    res.update(approach=approach, hold=hold, shake_g=shake_g, preset_deg=math.degrees(preset),
               stop_deg_jaw=math.degrees(stop_phi), stop_type=jaw.stop_type or "",
               start_out_mm=dx * 1e3, start_down_mm=-dz * 1e3)
    return res


def _geom_points(model, data, i: int) -> np.ndarray:
    """A geom's corners in the world: a mesh's vertices, or the corners of its bounding box."""
    R = data.geom_xmat[i].reshape(3, 3)
    if model.geom_type[i] == mujoco.mjtGeom.mjGEOM_MESH:
        mid = model.geom_dataid[i]
        a, n = model.mesh_vertadr[mid], model.mesh_vertnum[mid]
        v = model.mesh_vert[a:a + n].astype(float)
    else:
        c, h = model.geom_aabb[i][:3], model.geom_aabb[i][3:]
        v = np.array([c + h * np.array([sx, sy, sz]) for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)])
    return data.geom_xpos[i] + v @ R.T


def _hub_readings(g: str, sustained: list[float], t: list[float], forces: list[np.ndarray], phases: list[str],
                  event: tuple[str, float], sample_s: float, avg_s: float, t_close: float = -math.inf) -> dict[str, Any]:
    """Revision 2.35's hub force for one gripper: sustained, the mean over the final hold's last 1 s; peak, the
    largest `avg_s` average from the run's first contact to 5 s after the stop (or, with no stop, the power cut), so
    the seat, the settle and the lift count, with that window's mean push outward along W and down, its start after
    the event (negative before it) and its phase. Revision 2.34's peak, from the end of the close (`t_close`), and
    revision 2.21's, from the event on, are kept beside it."""
    out = {f"{g}_hub_sustained_N": float(np.mean(sustained)) if sustained else math.nan,
           f"{g}_hub_peak_5ms_N": math.nan, f"{g}_hub_peak_5ms_out_N": math.nan, f"{g}_hub_peak_5ms_down_N": math.nan,
           f"{g}_hub_peak_5ms_after_s": math.nan, f"{g}_hub_peak_5ms_phase": "", f"{g}_hub_window_peak_N": math.nan,
           f"{g}_hub_peak_5ms_from_close_N": math.nan, f"{g}_hub_peak_5ms_from_event_N": math.nan,
           "hub_peak_from": "first contact", "hub_peak_event": event[0]}
    n = max(1, int(round(avg_s / sample_s)))
    if len(forces) < n:
        return out
    F = np.asarray(forces)
    T = np.asarray(t)
    mag = np.linalg.norm(F, axis=1)
    avg = np.convolve(mag, np.ones(n) / n, "valid")
    k = int(np.argmax(avg))
    sgn = 1.0 if g == "A" else -1.0
    out.update({f"{g}_hub_peak_5ms_N": float(avg[k]), f"{g}_hub_peak_5ms_out_N": sgn * float(F[k:k + n, 0].mean()),
                f"{g}_hub_peak_5ms_down_N": -float(F[k:k + n, 2].mean()), f"{g}_hub_peak_5ms_after_s": float(T[k] - event[1]),
                f"{g}_hub_peak_5ms_phase": phases[k + n // 2], f"{g}_hub_window_peak_N": float(mag.max())})
    for key, t0 in (("from_close", t_close), ("from_event", event[1])):
        after = T[:len(avg)] >= t0
        if after.any():
            out[f"{g}_hub_peak_5ms_{key}_N"] = float(avg[after].max())
    return out


def _start_shift(model, preset: float, W: float, app: float, under: float) -> tuple[float, float]:
    """How far to start gripper A out (dx) and down (dz) so that, in the L, its outside finger lies under the case's
    bottom edge and nothing above that edge comes within the approach distance of the wall. With the hub at the
    corner the tip-bearing fingers already sit about 30 mm under the edge; a cradle's 38 mm steps don't."""
    data = mujoco.MjData(model)
    for f in ("AR", "AL"):
        data.qpos[model.jnt_qposadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, f"j{f}")]] = preset
    mujoco.mj_kinematics(model, data)
    out_pts, all_pts = [], []
    for i in range(model.ngeom):
        nm = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, i) or ""
        if not (nm.startswith("AR") or nm.startswith("AL") or nm.startswith("A_hub")):
            continue
        p = _geom_points(model, data, i)
        all_pts.append(p)
        if nm.startswith("AR"):
            out_pts.append(p)
    z_top = max(float(p[:, 2].max()) for p in out_pts)
    dz = min(0.0, -under - z_top)
    pts = np.vstack(all_pts)
    above = pts[pts[:, 2] + dz > 0.0]
    gap = float(above[:, 0].min()) - W / 2 if len(above) else math.inf
    return max(0.0, app - gap), dz


def _run_t5(model, data, jaw: Jaw, case: GraspObject, sc: Scenario, b1: dict, cfg: dict, builders: dict, hub_names: dict,
            preset: float, squeeze: float, stop_g: float, cut_before_stop: bool, power_s: float, shake_g: float,
            brake: float, k_servo: float, com_offset: float, hub_contact: bool, record: bool,
            approach: str = "close", hold: str = "servo", stop_phi: float | None = None,
            close_dump: bool = False, close_only: bool = False, pivot_pad: dict[str, Any] | None = None,
            approach_push_N: float | None = None) -> dict[str, Any]:
    name = lambda kind, n: mujoco.mj_name2id(model, kind, n)
    jid = lambda n: name(mujoco.mjtObj.mjOBJ_JOINT, n)
    gid = lambda n: name(mujoco.mjtObj.mjOBJ_GEOM, n)
    aid = lambda n: name(mujoco.mjtObj.mjOBJ_ACTUATOR, n)
    qadr = lambda n: model.jnt_qposadr[jid(n)]
    vadr = lambda n: model.jnt_dofadr[jid(n)]
    W, H = case.thickness, case.height
    G_ = ("A", "B")
    # Per gripper: the outside finger is side +1 of the spec's jaw; gripper B carries it on its -1 side.
    out_side = {"A": "R", "B": "L"}
    thumb_side = {"A": "L", "B": "R"}
    fingers = {g: {"out": f"{g}{out_side[g]}", "thumb": f"{g}{thumb_side[g]}"} for g in G_}
    for g in G_:
        for f in ("R", "L"):
            data.qpos[qadr(f"j{g}{f}")] = preset
            if (pivot_pad or {}).get("tilt0_deg") and jid(f"{g}{f}_pivot") >= 0:
                data.qpos[qadr(f"{g}{f}_pivot")] = math.radians(float(pivot_pad["tilt0_deg"]))
    mujoco.mj_forward(model, data)
    case_geom = gid("case")
    case_body = name(mujoco.mjtObj.mjOBJ_BODY, "case")
    # Geom tables: gripper, part (0 outside finger, 1 thumb, 2 hub), element index.
    ng = model.ngeom
    g_grip = np.full(ng, -1, dtype=int)
    g_part = np.full(ng, -1, dtype=int)
    g_el = np.full(ng, -1, dtype=int)
    els = []
    for gi, g in enumerate(G_):
        b = builders[g]
        for nm in hub_names[g]:
            g_grip[gid(nm)], g_part[gid(nm)] = gi, 2
        for gname in b.body_geoms:
            i = gid(gname)
            tag = gname.split("_", 1)[0]
            g_grip[i], g_part[i] = gi, 0 if tag == fingers[g]["out"] else 1
        for e in b.elements:
            i = gid(e.geom)
            tag = e.geom.split("_", 1)[0]
            g_grip[i], g_part[i] = gi, 0 if tag == fingers[g]["out"] else 1
            g_el[i] = len(els)
            els.append((gi, g_part[i], e, i))
    n_el = len(els)
    # The pivoting pads: each finger's hinge, its dof, and the geoms on its body (plate pieces and face elements).
    pads: dict[str, dict[str, Any]] = {}
    g_pad = np.full(ng, -1, dtype=int)
    for g in G_:
        for f in fingers[g].values():
            h = builders[g].pad_hinges.get(f)
            if h is None:
                continue
            k = len(pads)
            j = jid(h["joint"])
            pb = name(mujoco.mjtObj.mjOBJ_BODY, f"{f}pad")
            pads[f] = {"k": k, "jid": j, "q": int(model.jnt_qposadr[j]), "v": int(model.jnt_dofadr[j]),
                       "range": float(model.jnt_range[j, 1]), "body": pb, **h}
            g_pad[model.geom_bodyid == pb] = k
            for _, _, e, i in els:
                if e.face in h["faces"] and e.geom.startswith(f + "_"):
                    g_pad[i] = k
    pad_of = {p["k"]: f for f, p in pads.items()}
    pv_mu = float((pivot_pad or {}).get("mu", 0.0))
    pv_r = float((pivot_pad or {}).get("r_mm", 15.0)) * 1e-3
    pv_pre = float((pivot_pad or {}).get("preload_N", 0.0))
    el_gp = np.array([gi * 2 + p for gi, p, _, _ in els], dtype=int)
    el_area = np.array([e.area for _, _, e, _ in els])
    el_grip = np.array([e.kind != "bare" for _, _, e, _ in els])
    el_sp = element_springs(model, [e for _, _, e, _ in els])
    body_of = {f: name(mujoco.mjtObj.mjOBJ_BODY, f"finger{f}") for g in G_ for f in fingers[g].values()}
    axis_y = {f: (-1.0 if f.endswith("R") else 1.0) for f in body_of}
    q_f = {f: qadr(f"j{f}") for f in body_of}
    v_f = {f: vadr(f"j{f}") for f in body_of}
    a_drive = {f: aid(f"d{f}") for f in body_of}
    a_pos = {g: aid(f"p{g}") for g in G_}
    a_frc = {g: aid(f"f{g}") for g in G_}
    q_arm = {g: qadr(f"a{g}") for g in G_}
    a_kx, a_kz = aid("kx"), aid("kz")
    q_cx, q_cz, q_cth = qadr("cx"), qadr("cz"), qadr("cth")
    kv_pos = {g: float(-model.actuator_biasprm[a_pos[g], 2]) for g in G_}
    kv_k = float(-model.actuator_biasprm[a_kx, 2])
    kp_j = float(cfg.get("jaw_servo_Nm_rad", 2.0e4))
    inertia_j = float(b1.get("closing", {}).get("armature_kgm2", 0.015))
    kv_j = 2 * math.sqrt(kp_j * inertia_j)
    tau = jaw.torque
    w_close = float(cfg.get("close_rad_s", 0.3))
    kv_drive = tau / 0.2
    # SIM round 19: the close is a speed servo that drives and brakes within its torque, as a geared drive's is. On the
    # hub path the arm's stop on the hub's impact swings the fingers shut, and with no joint damping a push-only
    # governor lets them coast in; `close_brakes: false` keeps that governor, as the rows before round 19 ran.
    # SIM round 20: `close_torque_Nm` (per finger) caps the drive in the close alone. The hold after it is the stiff
    # servo's, so it doesn't change.
    tau_close = float(cfg.get("close_torque_Nm") or tau)
    brake_floor = -tau_close if cfg.get("close_brakes", True) else 0.0
    # SIM round 12: rated runs cap the jaw drive at its peak, both finger motors together, and the brake at 30 N m; a
    # run that needs more back-drives and is scored as it falls. `cap_drive: false` leaves the hold servo uncapped.
    drv = b1.get("drive_Nm_per_gripper") or {}
    u_cap = float(drv.get("peak", 25.0)) / 2.0 if cfg.get("cap_drive", True) else math.inf
    continuous = [float(x) for x in (drv.get("continuous") or [7.0, 10.0])]
    fatigue_factor = float(cfg.get("root_fatigue_factor", 1.5))
    allow_kPa = case.material.allow_pressure / 1e3
    humid_kPa = allow_kPa * float(b1.get("humid_factor", 0.6)) if allow_kPa > float(cfg.get("bed_limit_kPa", 25.0)) else allow_kPa
    pitch_mm, flush_mm = float(cfg.get("edge_pitch_mm", 8.0)), float(cfg.get("flush_mm", 0.25))
    v_app = float(cfg.get("approach_m_s", 0.1))
    app = float(cfg.get("approach_mm", 30.0)) * 1e-3
    sq_s = float(cfg.get("squeeze_s", 0.4))
    inward = {"A": -1.0, "B": 1.0}
    dt = model.opt.timestep
    # Every physics step is read, for the arms' and the jaws' contact detection and for every 5 ms average: the
    # model's first impacts last about 0.25 ms. The close record keeps one sample in `dump_every` (0.4 ms; 0 keeps
    # every step).
    dump_every = max(1, int(round(float(cfg.get("close_dump_sample_s", 4 * builders["A"].substeps * dt)) / dt)))
    # Rev 2.34: each gripper's wrist sensor, over its fingers, their elements and its hub; SIM round 18 reads it
    # through the close too, for information.
    s_geoms = {g: {**builders[g].geom_depth, **{nm: hub_depth(b1) for nm in hub_names[g]}} for g in G_}
    sensors = {g: Wrench(model, b1, f"grip{g}", s_geoms[g], dt, mirror=g == "B") for g in G_}
    close_sensors = {g: Wrench(model, b1, f"grip{g}", s_geoms[g], dt, mirror=g == "B") for g in G_}
    j_f = {f: jid(f"j{f}") for f in body_of}
    eq_gear = {g: name(mujoco.mjtObj.mjOBJ_EQUALITY, f"gear{g}") for g in G_}
    stop_phi = jaw.phi_max if stop_phi is None else stop_phi
    gear_friction = float(cfg.get("gear_friction_Nm", 1.0))  # per gripper, with the drive off
    # SIM round 20: `close_gear_friction` puts the gear's friction on each finger through the close, until its jaw holds.
    close_friction = gear_friction / 2.0 if cfg.get("close_gear_friction") else 0.0
    ccfg = (cfg.get("cases") or {}).get(case.id[3:] if case.id.startswith("t5_") else case.id, {}) or {}
    perf_z = (1.0 - float(ccfg["perforation_from_top"])) * H if ccfg.get("perforation_from_top") is not None else None

    def side_of(f):
        """The spec's finger a gripper's finger is: outside (+1) or thumb (-1)."""
        return 1 if f in (fingers[g]["out"] for g in G_) else -1

    def root_bound(M, f):
        """2D bound on the root stress (MPa): the finger's moment about its pivot over the section beside the
        hub cut, the notch taken through the full width (6 M / w t^2)."""
        src = getattr(jaw, "source", None)
        sf = getattr(src, "right" if side_of(f) > 0 else "left", None)
        t = getattr(getattr(sf, "finger", None), "ligament", math.inf)
        w = jaw.sides[side_of(f)].width_at(30.0)
        if not (math.isfinite(t) and t > 0 and w > 0 and math.isfinite(M)):
            return math.nan
        return 6.0 * abs(M) / (w * 1e-3 * (t * 1e-3) ** 2) / 1e6

    def case_contacts():
        n = data.ncon
        if n == 0:
            return None
        con = data.contact
        g1, g2 = con.geom1[:n], con.geom2[:n]
        adr = con.efc_address[:n]
        sel = ((g1 == case_geom) | (g2 == case_geom)) & (adr >= 0)
        if not sel.any():
            return None
        idx = np.nonzero(sel)[0]
        a = adr[idx]
        fr = con.frame[idx]
        f_on2 = (data.efc_force[a][:, None] * fr[:, 0:3] + data.efc_force[a + 1][:, None] * fr[:, 3:6]
                 + data.efc_force[a + 2][:, None] * fr[:, 6:9])
        other = np.where(g1[idx] == case_geom, g2[idx], g1[idx])
        # Force on the gripper part (or deck) from the case.
        f_part = np.where((g1[idx] == case_geom)[:, None], f_on2, -f_on2)
        return other, f_part, con.pos[idx], data.efc_force[a], con.dist[idx]

    def limit_load(f):
        """The moment (N m) a finger's stroke-end limit, its stop, carries; the meet's limit doesn't count."""
        if float(data.qpos[q_f[f]]) < 0.5 * (jaw.phi_meet + stop_phi):
            return 0.0
        ne = data.nefc
        sel = (data.efc_type[:ne] == int(mujoco.mjtConstraint.mjCNSTR_LIMIT_JOINT)) & (data.efc_id[:ne] == j_f[f])
        return float(np.abs(data.efc_force[:ne][sel]).sum())

    def measure():
        """Per finger: force, opening moment about its pivot, normal load and load-weighted distance from the
        pivot; per gripper: hub force; per element: load from its spring, or from contact at its stop."""
        out = {"F": {}, "M": {}, "N": {}, "r": {}, "hub": {}, "deck": 0.0, "span": {}, "zc": {}, "zmin": {}, "zmax": {},
               "pen_hub": {g: 0.0 for g in G_}, "pen_finger": {g: 0.0 for g in G_},
               "pad_F": {f: 0.0 for f in pads}, "pad_N": {f: 0.0 for f in pads}, "pad_M": {f: 0.0 for f in pads}}
        Fc = np.zeros(n_el)
        c = case_contacts()
        if c is not None and pads:
            other, f_part, pos, fn, _ = c
            kk = g_pad[other]
            for k_ in np.unique(kk[kk >= 0]):
                f = pad_of[int(k_)]
                s = kk == k_
                anc = data.xanchor[pads[f]["jid"]]
                r_ = pos[s] - anc
                Fv = f_part[s].sum(axis=0)
                out["pad_F"][f] = float(np.linalg.norm(Fv[[0, 2]]))
                out["pad_N"][f] = float(np.abs(fn[s]).sum())
                out["pad_M"][f] = float((r_[:, 2] * f_part[s][:, 0] - r_[:, 0] * f_part[s][:, 2]).sum())
        for gi, g in enumerate(G_):
            out["hub"][g] = np.zeros(3)
            for part, f in ((0, fingers[g]["out"]), (1, fingers[g]["thumb"])):
                out["F"][f], out["M"][f], out["N"][f], out["r"][f] = np.zeros(3), 0.0, 0.0, math.nan
                out["span"][f], out["zc"][f], out["zmin"][f], out["zmax"][f] = 0.0, math.nan, math.nan, math.nan
        if c is not None:
            other, f_part, pos, fn, dist = c
            gr, pt, el = g_grip[other], g_part[other], g_el[other]
            ok = el >= 0
            np.add.at(Fc, el[ok], fn[ok])
            out["deck"] = float(np.sum(np.where(gr < 0, f_part[:, 2], 0.0)))
            z_bottom = float(data.xpos[case_body][2]) - H / 2
            for gi, g in enumerate(G_):
                h = (gr == gi) & (pt == 2)
                out["hub"][g] = f_part[h].sum(axis=0) if h.any() else np.zeros(3)
                if h.any():
                    out["pen_hub"][g] = max(0.0, float(-dist[h].min()))
                fs_ = (gr == gi) & (pt < 2)
                if fs_.any():
                    out["pen_finger"][g] = max(0.0, float(-dist[fs_].min()))
                for part, f in ((0, fingers[g]["out"]), (1, fingers[g]["thumb"])):
                    s = (gr == gi) & (pt == part)
                    if not s.any():
                        continue
                    piv = data.xpos[body_of[f]]
                    r = pos[s] - piv
                    Ff = f_part[s]
                    my = r[:, 2] * Ff[:, 0] - r[:, 0] * Ff[:, 2]
                    out["F"][f] = Ff.sum(axis=0)
                    out["M"][f] = float(my.sum() * axis_y[f])
                    wts = np.abs(fn[s])
                    out["N"][f] = float(wts.sum())
                    if wts.sum() > 1e-6:
                        rr = np.linalg.norm(r[:, [0, 2]], axis=1)
                        out["r"][f] = float(np.average(rr, weights=wts))
                        live = wts > 0.1
                        if live.any():
                            out["span"][f] = float(rr[live].max() - rr[live].min())
                            zz = pos[s][live, 2] - z_bottom
                            out["zc"][f] = float(np.average(zz, weights=wts[live]))
                            out["zmin"][f], out["zmax"][f] = float(zz.min()), float(zz.max())
        spring = spring_loads(data, el_sp, el_grip)
        Fe = np.where(np.isnan(spring), Fc, spring)
        out["Fe"], out["Fc"] = Fe, Fc
        return out

    # Revision 2.31's window: each finger's force on the case from the end of the close (or the seat) to the power cut,
    # through every phase, scored as its largest 5 ms average; with the face that carries it, where on that face its
    # resultant sits and the face's tilt to the case, for the footprint rule. The drive torque is read over the same span.
    n5 = max(1, int(round(float(cfg.get("contact_average_s", 0.005)) / dt)))
    faces_of: dict[str, tuple[list[str], list[np.ndarray]]] = {}
    el_s = np.zeros(n_el)
    el_u = np.array([e.u for _, _, e, _ in els])
    face_ext: dict[tuple[str, str], tuple[float, float, float, float]] = {}
    # Revision 2.41: a design whose outside finger's floor is read whole (S4's: `bare9`, the land `bare5` and the land
    # corner's element on `bare6`, over 4,965 mm^2 while the resultant lies in u 76.0 - 104.0).
    floor = (cfg.get("floors") or {}).get(jaw.concept)
    floor_of = {fingers[g]["out"] for g in G_} if floor else set()

    def axis(P: np.ndarray) -> np.ndarray | None:
        """The principal direction of a face's element centres, or None for a one-element face."""
        if len(P) < 2:
            return None
        return np.linalg.svd(P - P.mean(axis=0), full_matrices=False)[2][0]

    for g in G_:
        for part, f in ((0, fingers[g]["out"]), (1, fingers[g]["thumb"])):
            idx = np.nonzero(el_gp == G_.index(g) * 2 + part)[0]
            names = sorted({els[i][2].face for i in idx})
            groups = [idx[[els[i][2].face == nm for i in idx]] for nm in names]
            faces_of[f] = (names, groups)
            R = data.xmat[body_of[f]].reshape(3, 3)
            for nm, ix in zip(names, groups):
                P = np.array([(R.T @ (data.geom_xpos[els[i][3]] - data.xpos[body_of[f]]))[[0, 2]] for i in ix]) * 1e3
                d = axis(P)
                s = (P - P.mean(axis=0)) @ d if d is not None else np.zeros(len(ix))
                el_s[ix] = s
                seg = np.array([els[i][2].seg for i in ix])
                face_ext[(f, nm)] = (float((s - seg / 2).min()), float((s + seg / 2).max()), float(els[ix[0]][2].w * 1e3),
                                     builders[g].drawn[(els[ix[0]][2].side, nm)])
    w_buf = {f: collections.deque(maxlen=n5) for f in body_of}
    w_best: dict[str, dict[str, Any]] = {f: {"N": 0.0} for f in body_of}
    w_one = {f: (0.0, "") for f in body_of}
    w_tau = {g: (0.0, "") for g in G_}
    w_tau_buf = {g: collections.deque(maxlen=n5) for g in G_}
    w_tau5 = {g: (0.0, "") for g in G_}
    w_M_buf = {f: collections.deque(maxlen=n5) for f in body_of}
    w_M5 = {f: (0.0, "") for f in body_of}
    # Rev 2.34: every contact's 5 ms peak in each phase, the cut included.
    roll = {(g, part): Rolling(n5) for g in G_ for part in ("out", "thumb", "hub")}
    # Rev 2.35's close window: each contact's 5 ms peak from the run's first finger or hub contact through the
    # approach, the close or the seat, and the squeeze, where it joins the window above.
    croll = {(g, part): Rolling(n5) for g in G_ for part in ("out", "thumb", "hub")}
    t_first = math.nan
    # SIM round 18's validity check: the case leaving the deck (the deck at 0 N) after the first contact and before
    # the squeeze marks a missed detection. A first impact read at every step makes the case hop off the deck for up
    # to about 12 ms (the 5 kg case on the hub path), so a run is flagged when the deck reads 0 N for longer than
    # `deck_off_flag_s`. The seated approach's cradle lifts the case by design, so its seat isn't checked.
    deck_flag_s = float(cfg.get("deck_off_flag_s", 0.05))
    deck_off = {"s": math.nan, "phase": "", "min_N": math.inf, "run_s": 0.0, "longest_s": 0.0, "total_s": 0.0}
    # SIM round 17: each gripper's actuator torque over the whole run, every sample over the cap flagged.
    drive_cap = float((b1.get("drive_Nm_per_gripper") or {}).get("peak", 25.0))
    drive_max = {g: (0.0, "") for g in G_}
    drive_over = {g: 0 for g in G_}

    def face_tilt(f: str, nm: str) -> float:
        """The face's angle (deg) to the nearer of the case's axes at this instant, or nan for a one-element face."""
        ix = faces_of[f][1][faces_of[f][0].index(nm)]
        d = axis(np.array([data.geom_xpos[els[i][3]][[0, 2]] for i in ix]))
        if d is None:
            return math.nan
        a = math.degrees(math.atan2(d[1], d[0])) - math.degrees(float(data.qpos[q_cth]))
        a = abs((a + 90.0) % 180.0 - 90.0)
        return min(a, abs(90.0 - a))

    def window(t: float, ph: str, ms: dict[str, Any]) -> None:
        for g in G_:
            tq = abs(float(data.actuator_force[a_drive[fingers[g]["out"]]]) + float(data.actuator_force[a_drive[fingers[g]["thumb"]]]))
            if tq > w_tau[g][0]:
                w_tau[g] = (tq, ph)
            w_tau_buf[g].append(tq)
            if len(w_tau_buf[g]) == n5 and sum(w_tau_buf[g]) / n5 > w_tau5[g][0]:
                w_tau5[g] = (sum(w_tau_buf[g]) / n5, ph)
        Fc = ms["Fc"]
        for f in body_of:
            names, groups = faces_of[f]
            fF = np.array([Fc[ix].sum() for ix in groups])
            fM = np.array([(Fc[ix] * el_s[ix]).sum() for ix in groups])
            N, r = ms["N"][f], ms["r"][f]
            w_M_buf[f].append(abs(ms["M"][f]))
            if len(w_M_buf[f]) == n5 and sum(w_M_buf[f]) / n5 > w_M5[f][0]:
                w_M5[f] = (sum(w_M_buf[f]) / n5, ph)
            if N > w_one[f][0]:
                w_one[f] = (N, ph)
            buf = w_buf[f]
            fU = np.array([(Fc[ix] * el_u[ix]).sum() for ix in groups]) if f in floor_of else None
            buf.append((t, ph, N, N * r if math.isfinite(r) else 0.0, fF, fM, fU))
            if len(buf) < n5:
                continue
            avg = sum(b[2] for b in buf) / n5
            if avg <= w_best[f]["N"]:
                continue
            fFa, fMa = sum(b[4] for b in buf) / n5, sum(b[5] for b in buf) / n5
            k = int(np.argmax(fFa)) if len(fFa) else -1
            best = {"N": avg, "t": buf[n5 // 2][0], "phase": buf[n5 // 2][1],
                    "r_mm": sum(b[3] for b in buf) / max(sum(b[2] for b in buf), 1e-9) * 1e3,
                    "face": names[k] if k >= 0 else "", "face_N": float(fFa[k]) if k >= 0 else 0.0,
                    "faces": {names[i]: round(float(fFa[i]), 2) for i in range(len(names)) if fFa[i] > 0.5}}
            if k >= 0 and fFa[k] > 1e-9:
                lo, hi, w_mm, a_mm2 = face_ext[(f, names[k])]
                s = float(fMa[k] / fFa[k])
                best.update(face_len_mm=hi - lo, face_w_mm=w_mm, face_mm2=a_mm2, face_res_frac=(s - lo) / max(hi - lo, 1e-9),
                            face_res_end_mm=min(s - lo, hi - s), face_tilt_deg=face_tilt(f, names[k]))
            if f in floor_of:
                on = [i for i, nm in enumerate(names) if nm in floor["faces"]]
                fUa = sum(b[6] for b in buf) / n5
                F_fl = float(sum(fFa[i] for i in on))
                u_fl = float(sum(fUa[i] for i in on)) / F_fl if F_fl > 1e-9 else math.nan
                lo_u, hi_u = (float(x) for x in floor["band_u_mm"])
                off = max(avg - F_fl, 0.0)
                best.update(floor_N=F_fl, floor_u_mm=u_fl, floor_off_N=off, floor_mm2=float(floor["area_mm2"]),
                            floor_in_band=bool(F_fl > 1e-9 and lo_u <= u_fl <= hi_u
                                               and off < float(floor.get("off_share", 0.02)) * avg))
            w_best[f] = best

    # The close record (the coordinator, 10:35 AM PST): every sample from the run's first contact through the
    # approach, the close or the seat, and the squeeze, a margin either side: revision 2.35's close window.
    d_margin = float(cfg.get("close_dump_margin_s", 0.01))
    d_pre: collections.deque = collections.deque(maxlen=max(1, int(round(d_margin / (dump_every * dt)))))
    d_rows: list[dict[str, Any]] = []
    d_state = {"on": False, "done": not close_dump}
    d_body = {f: body_of[f] for f in body_of}
    d_body.update({f"{g}_hub": int(model.geom_bodyid[gid(hub_names[g][0])]) for g in G_ if hub_names[g]})
    d_geoms = {f: set(np.nonzero((g_grip == G_.index(f[0])) & (g_part == (0 if f == fingers[f[0]]["out"] else 1)))[0])
               for f in body_of}
    d_geoms.update({f"{g}_hub": set(np.nonzero((g_grip == G_.index(g)) & (g_part == 2))[0]) for g in G_})
    d_first: dict[str, dict[str, Any]] = {}
    d_prev: dict[str, tuple] = {}
    el_of = {f: np.nonzero(el_gp == G_.index(g) * 2 + part)[0]
             for g in G_ for part, f in ((0, fingers[g]["out"]), (1, fingers[g]["thumb"]))}
    v_arm = {g: vadr(f"a{g}") for g in G_}
    jacp, jacr = np.zeros((3, model.nv)), np.zeros((3, model.nv))

    def twist(b: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """A body's angular velocity, its frame origin's velocity and that origin, in the world."""
        o = data.xpos[b].copy()
        mujoco.mj_jac(model, data, jacp, jacr, o, b)
        return jacr @ data.qvel, jacp @ data.qvel, o

    def at(tw: tuple[np.ndarray, np.ndarray, np.ndarray], p: np.ndarray) -> np.ndarray:
        return tw[1] + np.cross(tw[0], p - tw[2])

    def part_N(nm: str, ms: dict[str, Any]) -> float:
        return float(np.linalg.norm(ms["hub"][nm[0]])) if nm.endswith("_hub") else ms["N"][nm]

    def touch_point(nm: str) -> tuple[np.ndarray, np.ndarray] | None:
        """A part's contacts with the case: their force-weighted point and normal, from the case into the part."""
        P, n, w = np.zeros(3), np.zeros(3), 0.0
        f6 = np.zeros(6)
        for k in range(data.ncon):
            con = data.contact[k]
            if con.efc_address < 0 or case_geom not in (con.geom1, con.geom2):
                continue
            other, sgn = (con.geom2, 1.0) if con.geom1 == case_geom else (con.geom1, -1.0)
            if other not in d_geoms[nm]:
                continue
            mujoco.mj_contactForce(model, data, k, f6)
            if f6[0] > 0.0:
                P, n, w = P + f6[0] * con.pos, n + f6[0] * sgn * con.frame[:3], w + f6[0]
        if w <= 0.0 or np.linalg.norm(n) < 1e-12:
            return None
        return P / w, n / np.linalg.norm(n)

    def dump_sample(t: float, ph: str, ms: dict[str, Any], keep: bool) -> None:
        # Each part's speed at its first contact, at that step and at the one before, at the point it touches.
        if len(d_first) < len(d_body):
            tw_case = twist(case_body)
            for nm, b in d_body.items():
                if nm in d_first:
                    continue
                tw = twist(b)
                N = part_N(nm, ms)
                if N <= CONTACT_N:
                    d_prev[nm] = (tw, tw_case)
                    continue
                first: dict[str, Any] = {"t": round(t, 6), "phase": ph, "N": N}
                if nm in body_of:
                    first.update(q_deg=math.degrees(float(data.qpos[q_f[nm]])), w_rad_s=float(data.qvel[v_f[nm]]),
                                 tau_Nm=float(data.actuator_force[a_drive[nm]]))
                tp = touch_point(nm)
                if tp is not None:
                    p, n = tp
                    rel = at(tw, p) - at(tw_case, p)
                    first.update(point_mm=[float(p[0]) * 1e3, float(p[2]) * 1e3], normal=[float(n[0]), float(n[2])],
                                 closing_m_s=float(-rel @ n), speed_m_s=float(np.linalg.norm(rel)))
                    if nm in d_prev:
                        rel0 = at(d_prev[nm][0], p) - at(d_prev[nm][1], p)
                        first.update(closing_before_m_s=float(-rel0 @ n), speed_before_m_s=float(np.linalg.norm(rel0)))
                d_first[nm] = first
        if not keep:
            return
        row: dict[str, Any] = {"t": round(t, 6), "phase": ph}
        for f in body_of:
            ix = el_of[f]
            fc = ms["Fc"][ix]
            row.update({f"{f}_N": ms["N"][f], f"{f}_Fx": float(ms["F"][f][0]), f"{f}_Fz": float(ms["F"][f][2]),
                        f"{f}_body_N": max(0.0, ms["N"][f] - float(fc.sum())),
                        f"{f}_kPa": float(np.max(ms["Fe"][ix] / el_area[ix])) / 1e3 if len(ix) else 0.0,
                        f"{f}_r_mm": ms["r"][f] * 1e3, f"{f}_span_mm": ms["span"][f] * 1e3,
                        f"{f}_zc_mm": ms["zc"][f] * 1e3, f"{f}_zmin_mm": ms["zmin"][f] * 1e3,
                        f"{f}_zmax_mm": ms["zmax"][f] * 1e3, f"{f}_q_deg": math.degrees(float(data.qpos[q_f[f]])),
                        f"{f}_w_rad_s": float(data.qvel[v_f[f]]), f"{f}_tau_Nm": float(data.actuator_force[a_drive[f]]),
                        f"{f}_faces": [float(ms["Fc"][g_ix].sum()) for g_ix in faces_of[f][1]]})
        for g in G_:
            hv = ms["hub"][g]
            row.update({f"{g}_hub_N": float(np.linalg.norm(hv)), f"{g}_hub_Fx": float(hv[0]), f"{g}_hub_Fz": float(hv[2]),
                        f"{g}_drive_Nm": abs(float(data.actuator_force[a_drive[fingers[g]["out"]]])
                                             + float(data.actuator_force[a_drive[fingers[g]["thumb"]]])),
                        f"{g}_arm_mm": float(data.qpos[q_arm[g]]) * 1e3, f"{g}_arm_m_s": float(data.qvel[v_arm[g]])})
        row.update({"cx_mm": float(data.qpos[q_cx]) * 1e3, "cz_mm": float(data.qpos[q_cz]) * 1e3,
                    "cth_deg": math.degrees(float(data.qpos[q_cth])), "deck_N": ms["deck"]})
        if d_state["on"]:
            d_rows.append(row)
        elif math.isfinite(t_first):
            d_state["on"] = True
            d_rows.extend(d_pre)
            d_rows.append(row)
        else:
            d_pre.append(row)
        if math.isfinite(t_sq_end) and t > tl.t_stop_end + d_margin:
            d_state["done"] = True

    def dump_result() -> dict[str, Any]:
        def sig(v: Any) -> Any:
            return float(f"{v:.5g}") if isinstance(v, float) and math.isfinite(v) else v

        cols = {k: [r[k] if k == "t" else sig(r[k]) for r in d_rows] for k in (d_rows[0] if d_rows else {})
                if not k.endswith("_faces")}
        faces = {f: {nm: [sig(r[f"{f}_faces"][i]) for r in d_rows] for i, nm in enumerate(faces_of[f][0])} for f in body_of}
        return {"from_s": d_rows[0]["t"] if d_rows else math.nan, "to_s": d_rows[-1]["t"] if d_rows else math.nan,
                "complete": d_state["done"], "sample_s": dump_every * dt, "margin_s": d_margin, "t_first_contact_s": t_first,
                "t_approach_s": t_app_end, "t_close_s": t_close_end, "t_squeeze_end_s": t_sq_end, "approach": approach,
                "preset_deg": math.degrees(preset), "close_rad_s": w_close, "close_brakes": brake_floor < 0.0,
                "close_torque_Nm": tau_close, "close_gear_friction_Nm": close_friction, "hold_s": dict(t_hold),
                "approach_m_s": v_app, "seat_m_s": v_seat,
                "contact_N": CONTACT_N, "fingers": fingers,
                "first_contact": {nm: {k: sig(v) for k, v in d.items()} for nm, d in d_first.items()},
                "samples": cols,
                "faces": {f: {nm: v for nm, v in d.items() if max(v, default=0.0) > 0.01} for f, d in faces.items()},
                "units": {"N, Fx, Fz, body_N": "N on the part from the case; x along W, z up; body_N off the elements",
                          "kPa": "the part's peak element pressure", "r_mm": "load-weighted distance from the pivot",
                          "span_mm": "contact span along the finger", "zc_mm, zmin_mm, zmax_mm": "above the case's bottom",
                          "q_deg, w_rad_s": "the finger's hinge", "tau_Nm": "the finger's drive",
                          "drive_Nm": "the gripper's drive torque, as the window reads it",
                          "arm_mm, arm_m_s": "the arm's slide", "cx_mm, cz_mm, cth_deg": "the case",
                          "first_contact": "closing_m_s is the touch point's speed into the case along the contact "
                                           "normal; _before is the sample before contact"}}

    def fail(reason: str) -> dict[str, Any]:
        out: dict[str, Any] = {"ok": False, "reason": reason}
        if close_dump:
            out["close_dump"] = dump_result()
        return out

    # State machine: approach, close, squeeze, then the timeline.
    phase = "approach"
    arm_done = {g: False for g in G_}
    jaw_hold = {g: None for g in G_}
    t_hold = {g: math.nan for g in G_}
    jaw_note = {g: "" for g in G_}
    stall = {g: 0.0 for g in G_}
    first_touch = {g: math.nan for g in G_}
    t_app_end = t_close_end = t_sq_end = math.nan
    tl: T5Timeline | None = None
    brake_on = None
    ref = None
    unstable, unstable_s = False, math.nan
    dropped_in = ""
    t_limit = app / v_app + 2.0
    # `approach_push_N`: past first touch each arm goes over to force control and pushes until its thumb's 5 ms load
    # reaches 0.95 of it (a force-controlled arm on the wrist sensor), or for at most `push_max_s`, then holds there.
    push_N = float(approach_push_N or 0.0)
    push_max_s = 1.0
    push_t0 = {g: None for g in G_}
    push_buf = {g: collections.deque(maxlen=n5) for g in G_}
    push_out = {g: {} for g in G_}
    rec = {k: [] for k in ("t", "phase", "cz", "cth", "tauA", "tauB", "MAo", "MAt", "MBo", "MBt", "hubA", "hubB")} if record else {}
    stats: dict[str, Any] = {
        "hold": {"tau": {g: [] for g in G_}, "M": {f: [] for g in G_ for f in fingers[g].values()},
                 "hub": {g: [] for g in G_}, "r": {f: [] for g in G_ for f in fingers[g].values()},
                 "N": {f: [] for g in G_ for f in fingers[g].values()}},
        "peak_tau": {g: 0.0 for g in G_}, "peak_M": {f: 0.0 for g in G_ for f in fingers[g].values()},
        "peak_hub": {g: 0.0 for g in G_}, "peak_hub_phase": {g: "" for g in G_}, "peak_hub_stop": {g: 0.0 for g in G_},
        "peak_hub_stop_xz": {g: (0.0, 0.0) for g in G_},
        "peak_p": {f: 0.0 for g in G_ for f in fingers[g].values()},
        "peak_at": {f: None for g in G_ for f in fingers[g].values()},
        "peak_N": {f: 0.0 for g in G_ for f in fingers[g].values()},
        "brake_stop": {g: 0.0 for g in G_}, "brake_sat": {g: False for g in G_},
        "tilt": 0.0, "slip": 0.0, "power_slip": 0.0, "stop_slip": 0.0, "stop_tilt": 0.0,
        "peak_tau_phase": {g: "" for g in G_}, "brake_use": {g: 0.0 for g in G_},
        "stop_M": {f: 0.0 for g in G_ for f in fingers[g].values()}, "stop_tau": {g: 0.0 for g in G_},
    }
    stats.update({
        "slip_all": 0.0, "power_tilt": 0.0, "print_slip": 0.0, "failed_at_g": math.nan,
        "off_stop": {f: math.nan for f in body_of}, "stop_load": {f: 0.0 for f in body_of},
        "pen_hub": {g: 0.0 for g in G_}, "pen_finger": {g: 0.0 for g in G_},
    })
    for k in ("span", "zc", "zmin", "zmax", "stop_load"):
        stats["hold"][k] = {f: [] for f in body_of}
    pstat = {f: {"tilt_max": 0.0, "tilt_max_phase": "", "tilt_max_s": math.nan, "at_stop_s": 0.0, "at_stop_phases": set(),
                 "F_max": 0.0, "F_max_phase": "", "fric_max": 0.0, "tilt_max_tl": 0.0, "tilt_stop_max": 0.0,
                 "cop_max_mm": 0.0, "cop_max_phase": "", "bufF": collections.deque(maxlen=n5),
                 "bufM": collections.deque(maxlen=n5), "el_kPa": 0.0, "el_kPa_phase": "", "el_kPa_u": math.nan,
                 "el_kPa_F": math.nan, "x_prev": None, "v_prev": None,
                 "a1": collections.deque(maxlen=max(1, int(round(1e-3 / dt)))), "a5": collections.deque(maxlen=n5),
                 "acc1": (0.0, "", math.nan), "acc5": (0.0, "", math.nan), "acc1_app": (0.0, math.nan),
                 "acc5_app": (0.0, math.nan),
                 "els": np.array([ix for ix, (_, _, e, gi) in enumerate(els) if g_pad[gi] == p["k"] and e.kind == "pad"],
                                 dtype=int)}
             for f, p in pads.items()}
    p_ring, p_sum, p_fill = np.zeros((n5, n_el)), np.zeros(n_el), 0
    # A finger whose 5 ms load passes LOADED_N is on its stop while its angle stays at the stop's.
    off_loaded = {f: (0.0, "") for f in body_of}
    n_buf = {f: collections.deque(maxlen=n5) for f in body_of}
    frames: dict[str, list] = {"t": [], "phase": [], "qpos": [], "Fe": []}
    frame_s = float((pivot_pad or {}).get("frame_s", 0.002))
    capped = {g: False for g in G_}
    cap_s = {g: 0.0 for g in G_}
    cap_phase = {g: "" for g in G_}
    backdrive = {g: 0.0 for g in G_}
    ref_power = None
    ref_stop = None
    ref_print = None
    stops_on = False
    v_seat = float(cfg.get("seat_m_s", 0.05))
    seat_extra = float(cfg.get("seat_extra_mm", 3.0)) * 1e-3
    seat_max = float(cfg.get("seat_max_mm", 60.0)) * 1e-3
    t_seat_off = math.nan
    z_base = 0.0
    i = -1
    t_end = math.inf
    hub_win = (math.inf, -math.inf)
    hub_peak_end = math.inf
    hub_from = ("", math.nan)
    hub_sus = {g: [] for g in G_}
    hub_pk = {"t": [], "ph": [], **{g: [] for g in G_}}

    def start_squeeze(t):
        """The jaw has closed or seated: the arms go over to force control, the tips-only path releases the hub,
        and the stop-held runs turn the drive off and leave the opening to the stops."""
        nonlocal phase, t_close_end, stops_on
        phase, t_close_end = "squeeze", t
        for g in G_:
            model.actuator_gainprm[a_pos[g], 0] = 0.0
            model.actuator_biasprm[a_pos[g], 1] = 0.0
            if not hub_contact:
                for nm in hub_names[g]:
                    model.geom_contype[gid(nm)] = model.geom_conaffinity[gid(nm)] = 0
        if hold != "servo":
            stops_on = True
            for f in body_of:
                model.dof_frictionloss[v_f[f]] = gear_friction / 2.0
            for g in G_:
                if hold == "stops":
                    data.eq_active[eq_gear[g]] = 0
                else:
                    model.jnt_range[j_f[fingers[g]["out"]], 1] = stop_phi + 0.6

    while data.time < t_end:
        i += 1
        t = data.time
        # Arms.
        for g in G_:
            if phase == "approach" and not arm_done[g]:
                data.ctrl[a_pos[g]] = inward[g] * v_app * t
        # Jaws.
        for g in G_:
            capped[g] = False
            for f in fingers[g].values():
                phi = float(data.qpos[q_f[f]])
                om = float(data.qvel[v_f[f]])
                if brake_on is not None or stops_on:
                    u = 0.0
                elif jaw_hold[g] is not None:
                    u = kp_j * (jaw_hold[g] - phi) - kv_j * om
                elif phase == "close":
                    u = -min(max(kv_drive * (w_close + om), brake_floor), tau_close)
                else:
                    u = kp_j * (preset - phi) - kv_j * om
                if abs(u) > u_cap:
                    u = math.copysign(u_cap, u)
                    capped[g] = True
                data.ctrl[a_drive[f]] = u
        if tl is not None:
            x, z, vx, vz = tl(t)
            data.ctrl[a_kx] = x + kv_k / k_servo * vx
            data.ctrl[a_kz] = z_base + z + kv_k / k_servo * vz
            if brake_on is None and t >= tl.t_power:
                for f in body_of:
                    model.dof_frictionloss[v_f[f]] = brake / 2.0
                brake_on = t
        t_step = data.time
        mujoco.mj_step(model, data)
        if (data.time < t_step or any(data.warning[w].number for w in BAD_STATE) or not np.isfinite(data.qacc).all()):
            unstable, unstable_s = True, t_step
            break
        t = data.time
        ms = measure()
        ph_now = phase if tl is None else tl.phase(t)
        if pads:
            # 5 ms averages, as every T5 load is read: each element's load, each pad's load and moment about its
            # hinge, each finger's load. Single steps carry the contact's chatter.
            k5 = p_fill % n5
            p_sum += ms["Fe"] - p_ring[k5]
            p_ring[k5] = ms["Fe"]
            p_fill += 1
            p_full = p_fill >= n5
        for f, p in pads.items():
            Fp = ms["pad_F"][f]
            model.dof_frictionloss[p["v"]] = pv_mu * (Fp + pv_pre) * pv_r
            q = math.degrees(float(data.qpos[p["q"]]))
            st = pstat[f]
            on = math.isfinite(t_first)
            if on and abs(q) > st["tilt_max"]:
                st["tilt_max"], st["tilt_max_phase"], st["tilt_max_s"] = abs(q), ph_now, t
            if on and abs(q) >= math.degrees(p["range"]) - 0.01:
                st["at_stop_s"] += dt
                st["at_stop_phases"].add(ph_now)
            st["fric_max"] = max(st["fric_max"], pv_mu * (Fp + pv_pre) * pv_r)
            # The seat's acceleration along the pad's face, averaged over 1 ms and 5 ms, while the pad is unloaded.
            x_ = data.xanchor[p["jid"]].copy()
            if st["x_prev"] is not None:
                v_ = (x_ - st["x_prev"]) / dt
                if st["v_prev"] is not None:
                    tw = data.xmat[p["body"]].reshape(3, 3) @ np.array([p["tangent"][0], 0.0, p["tangent"][1]])
                    a_t = float((v_ - st["v_prev"]) @ tw) / dt / G
                    st["a1"].append(a_t)
                    st["a5"].append(a_t)
                    # Free of the case for the last 5 ms: the motion the preload's friction alone must hold.
                    free = Fp == 0.0 and (not st["bufF"] or max(st["bufF"]) == 0.0)
                    for key, buf in (("acc1", st["a1"]), ("acc5", st["a5"])):
                        if len(buf) == buf.maxlen and free:
                            a_m = abs(sum(buf) / buf.maxlen)
                            if a_m > st[key][0]:
                                st[key] = (a_m, ph_now, t)
                            if ph_now == "approach" and a_m > st[key + "_app"][0]:
                                st[key + "_app"] = (a_m, t)
                st["v_prev"] = v_
            st["x_prev"] = x_
            st["bufF"].append(Fp)
            st["bufM"].append(ms["pad_M"][f])
            if len(st["bufF"]) == n5 and on:
                F5, M5 = sum(st["bufF"]) / n5, sum(st["bufM"]) / n5
                if F5 > st["F_max"]:
                    st["F_max"], st["F_max_phase"] = F5, ph_now
                if F5 > LOADED_N:
                    off = abs(M5) / F5 * 1e3
                    if off > st["cop_max_mm"]:
                        st["cop_max_mm"], st["cop_max_phase"] = off, ph_now
                if p_full:
                    pk = p_sum[st["els"]] / n5 / el_area[st["els"]]
                    j_ = int(np.argmax(pk))
                    if pk[j_] > st["el_kPa"] * 1e3:
                        e_ = els[int(st["els"][j_])][2]
                        st["el_kPa"], st["el_kPa_phase"], st["el_kPa_u"] = float(pk[j_]) / 1e3, ph_now, float(e_.u)
                        st["el_kPa_F"] = float(F5)
            if tl is not None:
                st["tilt_max_tl"] = max(st["tilt_max_tl"], abs(q))
                if ph_now == "stop":
                    st["tilt_stop_max"] = max(st["tilt_stop_max"], abs(q))
        if pads:
            for f in body_of:
                nb = n_buf[f]
                nb.append(ms["N"][f])
                if tl is not None and len(nb) == n5 and sum(nb) / n5 > LOADED_N:
                    off = math.degrees(stop_phi - float(data.qpos[q_f[f]]))
                    if off > off_loaded[f][0]:
                        off_loaded[f] = (off, ph_now)
        if record and pivot_pad is not None and (not frames["t"] or t - frames["t"][-1] >= frame_s - 1e-9):
            frames["t"].append(t)
            frames["phase"].append(ph_now)
            frames["qpos"].append(data.qpos.astype(np.float32).copy())
            frames["Fe"].append(ms["Fe"].astype(np.float32).copy())
        for g in G_:
            if capped[g]:
                cap_s[g] += dt
                cap_phase[g] = cap_phase[g] or ph_now
            if jaw_hold[g] is not None and brake_on is None:
                backdrive[g] = max(backdrive[g], float(data.qpos[q_f[fingers[g]["out"]]]) - jaw_hold[g])
        load = {g: ms["N"][fingers[g]["out"]] + ms["N"][fingers[g]["thumb"]] + float(np.linalg.norm(ms["hub"][g])) for g in G_}
        if not math.isfinite(t_first) and max(load.values()) > CONTACT_N:
            t_first = t
        if not d_state["done"]:
            dump_sample(t, ph_now, ms, i % dump_every == 0)
        if math.isfinite(t_first) and phase in ("approach", "close", "seat", "squeeze"):
            for g in G_:
                croll[(g, "out")].add(ms["N"][fingers[g]["out"]], phase)
                croll[(g, "thumb")].add(ms["N"][fingers[g]["thumb"]], phase)
                croll[(g, "hub")].add(float(np.linalg.norm(ms["hub"][g])), phase)
                close_sensors[g].sample(model, data, t, phase, True, False)
            if phase in ("approach", "close"):
                on_deck = -ms["deck"]
                deck_off["min_N"] = min(deck_off["min_N"], on_deck)
                if on_deck < CONTACT_N:
                    if not math.isfinite(deck_off["s"]):
                        deck_off.update(s=t, phase=phase)
                    deck_off["run_s"] += dt
                    deck_off["total_s"] += dt
                    deck_off["longest_s"] = max(deck_off["longest_s"], deck_off["run_s"])
                else:
                    deck_off["run_s"] = 0.0
        for g in G_:
            tq = abs(float(data.actuator_force[a_drive[fingers[g]["out"]]])
                     + float(data.actuator_force[a_drive[fingers[g]["thumb"]]]))
            if tq > drive_max[g][0]:
                drive_max[g] = (tq, ph_now)
            if tq > drive_cap:
                drive_over[g] += 1
        if phase in ("squeeze", "timeline"):
            ph_s = "squeeze" if tl is None else tl.phase(t)
            for g in G_:
                sensors[g].sample(model, data, t, ph_s, brake_on is None or cut_before_stop, hub_win[0] <= t <= hub_win[1])
                roll[(g, "out")].add(ms["N"][fingers[g]["out"]], ph_s)
                roll[(g, "thumb")].add(ms["N"][fingers[g]["thumb"]], ph_s)
                roll[(g, "hub")].add(float(np.linalg.norm(ms["hub"][g])), ph_s)
        if math.isfinite(t_first) and t <= hub_peak_end:
            hub_pk["t"].append(t)
            hub_pk["ph"].append(ph_now)
            for g in G_:
                hub_pk[g].append(ms["hub"][g].copy())
        if phase in ("squeeze", "timeline") and (brake_on is None or cut_before_stop):
            # Through the cut on revision 2.18's mid-move cut, as its damage limits are.
            window(t, "squeeze" if tl is None else tl.phase(t), ms)
        if phase == "approach":
            for g in G_:
                if arm_done[g]:
                    continue
                if push_t0[g] is None and load[g] > APPROACH_N:
                    if push_N <= 0.0:
                        arm_done[g] = True
                        data.ctrl[a_pos[g]] = float(data.qpos[q_arm[g]])
                        continue
                    push_t0[g] = t
                    push_out[g] = {"x0": float(data.qpos[q_arm[g]])}
                    model.actuator_gainprm[a_pos[g], 0] = 0.0
                    model.actuator_biasprm[a_pos[g], 1] = 0.0
                if push_t0[g] is not None:
                    push_buf[g].append(float(ms["N"][fingers[g]["thumb"]]))
                    data.ctrl[a_frc[g]] = inward[g] * push_N * min((t - push_t0[g]) / 0.1, 1.0)
                    avg = sum(push_buf[g]) / len(push_buf[g])
                    reached = len(push_buf[g]) == n5 and avg >= 0.95 * push_N
                    if reached or t - push_t0[g] > push_max_s:
                        model.actuator_gainprm[a_pos[g], 0] = k_servo
                        model.actuator_biasprm[a_pos[g], 1] = -k_servo
                        data.ctrl[a_pos[g]] = float(data.qpos[q_arm[g]])
                        data.ctrl[a_frc[g]] = 0.0
                        arm_done[g] = True
                        push_out[g].update(s=t - push_t0[g], thumb_N=avg, reached=bool(reached),
                                           travel_mm=abs(float(data.qpos[q_arm[g]]) - push_out[g]["x0"]) * 1e3)
            if all(arm_done.values()):
                phase, t_app_end = "close", t
                if close_friction > 0.0 and approach != "seated":
                    for f in body_of:
                        model.dof_frictionloss[v_f[f]] = close_friction
                if approach == "seated":
                    # Revision 2.13: the jaw stays on its stops, and the arms rise to lift the case onto the cradle
                    # before they squeeze.
                    for g in G_:
                        jaw_hold[g], t_hold[g] = preset, t
                        jaw_note[g] = "seated on its stops"
                    phase = "seat"
            elif t > t_limit:
                return fail("the arms' approach found no contact")
            continue
        if phase == "seat":
            rise = v_seat * (t - t_app_end)
            data.ctrl[a_kz] = rise + kv_k / k_servo * v_seat
            if record:
                rec.setdefault("seat", []).append((t, rise, float(data.qpos[q_cz]), float(data.qpos[q_cx]),
                                                   math.degrees(float(data.qpos[q_cth])), ms["deck"],
                                                   ms["N"][fingers["A"]["out"]], ms["N"][fingers["A"]["thumb"]],
                                                   float(np.linalg.norm(ms["hub"]["A"]))))
            # Seated once the case itself has risen off the deck: the deck's reading chatters while a step settles on
            # the wall.
            if float(data.qpos[q_cz]) > 1e-3 and not math.isfinite(t_seat_off):
                t_seat_off = t
            if math.isfinite(t_seat_off) and t - t_seat_off >= seat_extra / v_seat:
                z_base = rise
                start_squeeze(t)
            elif rise > seat_max:
                return fail(f"the cradle never lifted the case off the deck in {seat_max * 1e3:.0f} mm")
            continue
        if phase == "close":
            for g in G_:
                if jaw_hold[g] is not None:
                    continue
                f_o, f_t = fingers[g]["out"], fingers[g]["thumb"]
                touch_o, touch_t = ms["N"][f_o] > TOUCH_N, ms["N"][f_t] > TOUCH_N
                if (touch_o or touch_t) and not math.isfinite(first_touch[g]):
                    first_touch[g] = float(data.qpos[q_f[f_o]])
                om = abs(float(data.qvel[v_f[f_o]]))
                stall[g] = stall[g] + dt if (om < 0.02 and (touch_o or touch_t)) else 0.0
                if (touch_o and touch_t) or stall[g] > 0.03:
                    jaw_hold[g], t_hold[g] = float(data.qpos[q_f[f_o]]), t
                    if close_friction > 0.0:
                        for f in fingers[g].values():
                            model.dof_frictionloss[v_f[f]] = 0.0
                    jaw_note[g] = "both fingers touch" if touch_o and touch_t else (
                        "only the outside finger touches" if touch_o else "only the thumb touches")
            if all(v is not None for v in jaw_hold.values()):
                start_squeeze(t)
            elif t - t_app_end > (preset - jaw.phi_meet) / w_close + 1.0:
                return fail("the jaw never touched the case")
            continue
        if phase == "squeeze":
            ramp = min((t - t_close_end) / (0.5 * sq_s), 1.0)
            for g in G_:
                data.ctrl[a_frc[g]] = inward[g] * squeeze * ramp
            if t - t_close_end >= sq_s:
                for g in G_:
                    model.actuator_gainprm[a_pos[g], 0] = k_servo
                    model.actuator_biasprm[a_pos[g], 1] = -k_servo
                    data.ctrl[a_pos[g]] = float(data.qpos[q_arm[g]])
                phase, t_sq_end = "timeline", t
                if close_only:
                    d_state["done"] = True
                    break
                tl = T5Timeline(sc, t, shake_g, (sc.shake_lateral_hz, sc.shake_vertical_hz), float(b1.get("shake_s", 3.0)),
                                stop_g, power_s, cut_before_stop, final_s=cfg.get("final_hold_s"))
                t_end = tl.t_end
                # The hub: sustained over the final hold's last 1 s; peak from the run's first contact to 5 s after
                # the stop (or, with no stop, the power cut), revision 2.35.
                hub_win = (tl.t_final - float(cfg.get("hub_sustained_s", 1.0)), tl.t_final)
                hub_from = ("stop", tl.stop[0]) if tl.stop is not None else ("power cut", tl.t_power)
                hub_peak_end = hub_from[1] + float(cfg.get("hub_peak_window_s", 5.0))
            continue
        ph = tl.phase(t)
        tau_g = {g: -(float(data.actuator_force[a_drive[fingers[g]["out"]]]) + float(data.actuator_force[a_drive[fingers[g]["thumb"]]]))
                 for g in G_}
        if record:
            rec["t"].append(t), rec["phase"].append(ph), rec["cz"].append(float(data.qpos[q_cz])), rec["cth"].append(float(data.qpos[q_cth]))
            rec["tauA"].append(tau_g["A"]), rec["tauB"].append(tau_g["B"])
            rec["MAo"].append(ms["M"][fingers["A"]["out"]]), rec["MAt"].append(ms["M"][fingers["A"]["thumb"]])
            rec["MBo"].append(ms["M"][fingers["B"]["out"]]), rec["MBt"].append(ms["M"][fingers["B"]["thumb"]])
            rec["hubA"].append(float(np.linalg.norm(ms["hub"]["A"]))), rec["hubB"].append(float(np.linalg.norm(ms["hub"]["B"])))
        if hub_win[0] <= t <= hub_win[1]:
            for g in G_:
                hub_sus[g].append(float(np.linalg.norm(ms["hub"][g])))
        rel = np.array([data.qpos[q_cx] - data.qpos[qadr("kx")], data.qpos[q_cz] - data.qpos[qadr("kz")]])
        if ref_print is None:
            ref_print = rel.copy()
        if brake_on is None:
            # The thumb's slide on the print: the case against the arms from the end of the squeeze to the cut.
            stats["print_slip"] = max(stats["print_slip"], float(np.linalg.norm(rel - ref_print)))
        # The whole window is scored, the settle and the lift included (SIM rounds 12, 15 and 17). Only the slip waits
        # for the hold: it is measured from where the case sits once lifted, with the jaw's angle off its stops.
        if ref is None and ph not in ("settle", "lift"):
            ref = rel.copy()
            for f in body_of:
                stats["off_stop"][f] = math.degrees(stop_phi - float(data.qpos[q_f[f]]))
        slip = float(np.linalg.norm(rel - ref)) if ref is not None else 0.0
        tilt = abs(math.degrees(float(data.qpos[q_cth])))
        stats["slip_all"] = max(stats["slip_all"], slip)
        if brake_on is None:
            stats["slip"] = max(stats["slip"], slip)
            stats["tilt"] = max(stats["tilt"], tilt)
        else:
            stats["power_tilt"] = max(stats["power_tilt"], tilt)
        for g in G_:
            stats["pen_hub"][g] = max(stats["pen_hub"][g], ms["pen_hub"][g])
            stats["pen_finger"][g] = max(stats["pen_finger"][g], ms["pen_finger"][g])
        for f in body_of:
            stats["stop_load"][f] = max(stats["stop_load"][f], limit_load(f))
        # The damage limits hold to the power cut, and through it for revision 2.18's mid-move cut.
        scored = brake_on is None or cut_before_stop
        for g in G_:
            for f in fingers[g].values():
                m_ = (el_gp == G_.index(g) * 2 + (0 if f == fingers[g]["out"] else 1)) & (ms["Fe"] > 1e-6)
                if m_.any() and scored:
                    p = ms["Fe"][m_] / el_area[m_]
                    k = int(np.argmax(p))
                    if p[k] > stats["peak_p"][f]:
                        ei = int(np.nonzero(m_)[0][k])
                        r_ = data.geom_xpos[els[ei][3]][[0, 2]] - data.xpos[body_of[f]][[0, 2]]
                        stats["peak_p"][f] = float(p[k])
                        stats["peak_at"][f] = (ei, float(ms["Fe"][ei]), float(np.linalg.norm(r_)) * 1e3, ph)
                stats["peak_M"][f] = max(stats["peak_M"][f], ms["M"][f])
            if brake_on is None and abs(tau_g[g]) > stats["peak_tau"][g]:
                stats["peak_tau"][g], stats["peak_tau_phase"][g] = abs(tau_g[g]), ph
            hub_n = float(np.linalg.norm(ms["hub"][g]))
            if hub_n > stats["peak_hub"][g]:
                stats["peak_hub"][g], stats["peak_hub_phase"][g] = hub_n, ph
            if ph == "stop" and hub_n > stats["peak_hub_stop"][g]:
                # The case on the hub: outward along W and down.
                sgn = 1.0 if g == "A" else -1.0
                stats["peak_hub_stop"][g] = hub_n
                stats["peak_hub_stop_xz"][g] = (sgn * float(ms["hub"][g][0]), -float(ms["hub"][g][2]))
        if ph == "hold" and t > tl.t_lift + 0.2:
            for g in G_:
                stats["hold"]["tau"][g].append(tau_g[g])
                stats["hold"]["hub"][g].append(ms["hub"][g].copy())
                for f in fingers[g].values():
                    stats["hold"]["M"][f].append(ms["M"][f])
                    stats["hold"]["N"][f].append(ms["N"][f])
                    stats["hold"]["stop_load"][f].append(limit_load(f))
                    if math.isfinite(ms["r"][f]):
                        stats["hold"]["r"][f].append(ms["r"][f])
                        stats["hold"]["span"][f].append(ms["span"][f])
                    for k in ("zc", "zmin", "zmax"):
                        if math.isfinite(ms[k][f]):
                            stats["hold"][k][f].append(ms[k][f])
        if ph == "stop":
            if ref_stop is None:
                ref_stop = (rel.copy(), float(data.qpos[q_cth]))
            stats["stop_slip"] = max(stats["stop_slip"], float(np.linalg.norm(rel - ref_stop[0])))
            stats["stop_tilt"] = max(stats["stop_tilt"], abs(math.degrees(float(data.qpos[q_cth]) - ref_stop[1])))
            for g in G_:
                stats["stop_tau"][g] = max(stats["stop_tau"][g], abs(tau_g[g]))
                for f in fingers[g].values():
                    stats["stop_M"][f] = max(stats["stop_M"][f], ms["M"][f])
        for g in G_:
            for f in fingers[g].values():
                stats["peak_N"][f] = max(stats["peak_N"][f], ms["N"][f])
        if brake_on is not None:
            if ref_power is None:
                ref_power = rel.copy()
            stats["power_slip"] = max(stats["power_slip"], float(np.linalg.norm(rel - ref_power)))
            # The brake's own rows: the joints' friction loss, apart from the gear coupling and the stroke limits.
            ne = data.nefc
            fric = data.efc_type[:ne] == int(mujoco.mjtConstraint.mjCNSTR_FRICTION_DOF)
            ids, frc = data.efc_id[:ne], data.efc_force[:ne]
            for g in G_:
                per = [float(np.abs(frc[fric & (ids == v_f[f])]).sum()) for f in fingers[g].values()]
                stats["brake_use"][g] = max(stats["brake_use"][g], sum(per))
                if ph == "stop":
                    stats["brake_stop"][g] = max(stats["brake_stop"][g], sum(per))
                if max(per) >= 0.98 * brake / 2.0:
                    stats["brake_sat"][g] = True
        if slip > DROP:
            dropped_in = ph
            if ph == "shake":
                stats["failed_at_g"] = shake_g * _envelope(t - tl.t_hold, tl.shake_s, tl.ramp)[0]
            elif ph == "stop" and tl.stop is not None:
                stats["failed_at_g"] = tl.stop[4] / G
            break

    def mean(v):
        return float(np.mean(v)) if len(v) else math.nan

    def pad_fields(res: dict[str, Any]) -> None:
        """The pivoting pads' readings, the loaded fingers off their stops and the geared hold's mesh."""
        if not pads:
            return
        for g in G_:
            for part, f in (("out", fingers[g]["out"]), ("thumb", fingers[g]["thumb"])):
                st = pstat.get(f)
                if st is None:
                    continue
                res.update({f"{g}_{part}_pad_tilt_max_deg": st["tilt_max"], f"{g}_{part}_pad_tilt_max_phase": st["tilt_max_phase"],
                            f"{g}_{part}_pad_tilt_timeline_deg": st["tilt_max_tl"],
                            f"{g}_{part}_pad_tilt_stop_deg": st["tilt_stop_max"],
                            f"{g}_{part}_pad_tilt_end_deg": math.degrees(float(data.qpos[pads[f]["q"]])),
                            f"{g}_{part}_pad_at_stop_s": st["at_stop_s"],
                            f"{g}_{part}_pad_at_stop_phases": ", ".join(sorted(st["at_stop_phases"])),
                            f"{g}_{part}_pad_load_5ms_N": st["F_max"], f"{g}_{part}_pad_load_5ms_phase": st["F_max_phase"],
                            f"{g}_{part}_pad_el_5ms_kPa": st["el_kPa"], f"{g}_{part}_pad_el_5ms_phase": st["el_kPa_phase"],
                            f"{g}_{part}_pad_el_5ms_u_mm": st["el_kPa_u"], f"{g}_{part}_pad_el_5ms_load_N": st["el_kPa_F"],
                            f"{g}_{part}_pad_friction_max_Nm": st["fric_max"],
                            f"{g}_{part}_pad_acc_1ms_g": st["acc1"][0], f"{g}_{part}_pad_acc_1ms_phase": st["acc1"][1],
                            f"{g}_{part}_pad_acc_5ms_g": st["acc5"][0], f"{g}_{part}_pad_acc_5ms_phase": st["acc5"][1],
                            f"{g}_{part}_pad_acc_approach_1ms_g": st["acc1_app"][0], f"{g}_{part}_pad_acc_approach_1ms_at_s": st["acc1_app"][1],
                            f"{g}_{part}_pad_acc_approach_5ms_g": st["acc5_app"][0], f"{g}_{part}_pad_acc_approach_5ms_at_s": st["acc5_app"][1],
                            f"{g}_{part}_pad_acc_1ms_at_s": st["acc1"][2], f"{g}_{part}_pad_acc_5ms_at_s": st["acc5"][2],
                            f"{g}_{part}_pad_cop_max_mm": st["cop_max_mm"], f"{g}_{part}_pad_cop_max_phase": st["cop_max_phase"]})
        for g in G_:
            for part, f in (("out", fingers[g]["out"]), ("thumb", fingers[g]["thumb"])):
                res[f"{g}_{part}_off_stop_loaded_deg"], res[f"{g}_{part}_off_stop_loaded_phase"] = off_loaded[f]
        any_p = next(iter(pads.values()))
        res.update(pad_el_5ms_kPa=max(s["el_kPa"] for s in pstat.values()),
                   pad_cop_max_mm=max(s["cop_max_mm"] for s in pstat.values()),
                   pad_tilt_max_deg=max(s["tilt_max"] for s in pstat.values()),
                   pad_at_stop_s=max(s["at_stop_s"] for s in pstat.values()),
                   pad_range_deg=math.degrees(any_p["range"]), pad_mu=pv_mu, pad_r_mm=pv_r * 1e3, pad_preload_N=pv_pre,
                   pad_hinge_u_mm=any_p["u_mm"], pad_hinge_v_mm=any_p["v_mm"], pad_mass_kg=any_p["mass_kg"],
                   pad_inertia_kgm2=any_p["inertia_kgm2"],
                   off_stop_loaded_max_deg=max(v[0] for v in off_loaded.values()), stop_deg_per_finger=math.degrees(stop_phi))
        res.update(pad_acc_approach_1ms_g=max(s["acc1_app"][0] for s in pstat.values()),
                   pad_acc_approach_5ms_g=max(s["acc5_app"][0] for s in pstat.values()),
                   pad_acc_free_1ms_g=max(s["acc1"][0] for s in pstat.values()),
                   pad_acc_free_5ms_g=max(s["acc5"][0] for s in pstat.values()),
                   pad_tilt0_deg=float((pivot_pad or {}).get("tilt0_deg", 0.0)))
        res["approach_push_N"] = push_N
        for g in G_:
            for k, v in push_out[g].items():
                if k != "x0":
                    res[f"{g}_push_{k}"] = v
        if record:
            res["frames"] = frames_result()

    def frames_result() -> dict[str, Any]:
        return {"t": np.asarray(frames["t"]), "phase": frames["phase"], "qpos": np.asarray(frames["qpos"]),
                "Fe": np.asarray(frames["Fe"]), "el_area": el_area, "el_geom": [e.geom for _, _, e, _ in els],
                "pad_joints": {f: p["joint"] for f, p in pads.items()}}

    def peak_at(f):
        """Where a finger's peak element pressure was: the element, its load, its distance from the pivot, the phase."""
        if stats["peak_at"][f] is None:
            return ""
        ei, F, r, ph = stats["peak_at"][f]
        e = els[ei][2]
        return f"{e.kind} {e.face}, {e.seg:.1f} x {e.w * 1e3:.0f} mm, {F:.1f} N, {r:.0f} mm from the pivot, in the {ph}"

    res: dict[str, Any] = {"ok": not unstable, "reason": UNSTABLE if unstable else "", "unstable_s": unstable_s,
                           "reset_flag": unstable, "substeps": builders["A"].substeps, "case_id": case.id, "case_label": case.label,
                           "hub_contact": hub_contact,
                           "mass_kg": case.mass, "com_offset_W": com_offset, "squeeze_N": squeeze, "stop_g": stop_g,
                           "cut_before_stop": cut_before_stop, "brake_Nm": brake, "power_s": power_s,
                           "mu_bare": builders["A"].mu_bare, "mu_pad": builders["A"].mu_pad,
                           "mu_hub": float(model.geom_friction[gid(hub_names["A"][0]), 0]) if hub_names["A"] else math.nan,
                           "finger_material": b1.get("finger_material", "pa12"),
                           "finger_density_kg_m3": builders["A"].density,
                           "dropped_in": dropped_in, "t_first_contact_s": t_first, "t_approach_s": t_app_end,
                           "t_close_s": t_close_end, "t_squeeze_end_s": t_sq_end, "contact_average_s": n5 * dt,
                           "sample_s": dt, "deck_off_before_squeeze": deck_off["longest_s"] > deck_flag_s,
                           "deck_off_s": deck_off["s"], "deck_off_phase": deck_off["phase"],
                           "deck_off_longest_s": deck_off["longest_s"], "deck_off_total_s": deck_off["total_s"],
                           "deck_min_before_squeeze_N": deck_off["min_N"] if math.isfinite(deck_off["min_N"]) else math.nan,
                           "drive_cap_Nm": drive_cap, "drive_over_cap": any(drive_over.values()),
                           "drive_capped_at_Nm": 2.0 * u_cap if math.isfinite(u_cap) else math.nan,
                           "drive_capped_any": any(cap_s[g] > 0.0 for g in G_), "drive_continuous_Nm": continuous,
                           "close_rad_s": w_close, "close_brakes": brake_floor < 0.0, "close_torque_Nm": tau_close,
                           "close_gear_friction_Nm": close_friction, "root_fatigue_factor": fatigue_factor,
                           "edge_pitch_mm": pitch_mm, "flush_mm": flush_mm}

    def close_fields(g: str) -> dict[str, Any]:
        out: dict[str, Any] = {}
        for part in ("out", "thumb", "hub"):
            cp = croll[(g, part)].by_phase
            k = max(cp, key=cp.get) if cp else ""
            out[f"{g}_{part}_close_5ms_N"] = cp[k] if k else 0.0
            out[f"{g}_{part}_close_5ms_phase"] = k
            out[f"{g}_{part}_close_phase_5ms_N"] = croll[(g, part)].phases()
        out[f"{g}_drive_max_Nm"], out[f"{g}_drive_max_phase"] = drive_max[g]
        out[f"{g}_drive_over_cap_s"] = drive_over[g] * dt
        out.update({k: v for k, v in close_sensors[g].readings(f"{g}_close_").items() if not k.endswith("_hold")})
        return out

    if close_only:
        for g in G_:
            res.update({f"{g}_touch_deg": math.degrees(jaw_hold[g]) if jaw_hold[g] is not None else math.nan,
                        f"{g}_first_touch_deg": math.degrees(first_touch[g]) if math.isfinite(first_touch[g]) else math.nan,
                        f"{g}_close": jaw_note[g], f"{g}_hold_s": t_hold[g]})
            res.update(close_fields(g))
        res.update(close_only=True, thumb_limit_kPa=case.material.allow_pressure / 1e3, supported=None, passed=None,
                   score=None, limiting="", margins={})
        pad_fields(res)
        if close_dump:
            res["close_dump"] = dump_result()
        return res
    for g in G_:
        f_o, f_t = fingers[g]["out"], fingers[g]["thumb"]
        hub = np.array(stats["hold"]["hub"][g]) if stats["hold"]["hub"][g] else np.zeros((1, 3))
        res.update({
            f"{g}_touch_deg": math.degrees(jaw_hold[g]) if jaw_hold[g] is not None else math.nan,
            f"{g}_first_touch_deg": math.degrees(first_touch[g]) if math.isfinite(first_touch[g]) else math.nan,
            f"{g}_close": jaw_note[g], f"{g}_hold_s": t_hold[g],
            f"{g}_hold_Nm": mean(stats["hold"]["tau"][g]),
            f"{g}_peak_Nm": stats["peak_tau"][g], f"{g}_peak_phase": stats["peak_tau_phase"][g],
            f"{g}_out_M_hold_Nm": mean(stats["hold"]["M"][f_o]), f"{g}_thumb_M_hold_Nm": mean(stats["hold"]["M"][f_t]),
            f"{g}_out_M_peak_Nm": stats["peak_M"][f_o], f"{g}_thumb_M_peak_Nm": stats["peak_M"][f_t],
            f"{g}_out_N_hold": mean(stats["hold"]["N"][f_o]), f"{g}_thumb_N_hold": mean(stats["hold"]["N"][f_t]),
            f"{g}_out_bearing_mm": mean(stats["hold"]["r"][f_o]) * 1e3, f"{g}_thumb_bearing_mm": mean(stats["hold"]["r"][f_t]) * 1e3,
            f"{g}_hub_hold_N": float(np.linalg.norm(hub.mean(axis=0))), f"{g}_hub_hold_x": float(hub.mean(axis=0)[0]),
            f"{g}_hub_hold_z": float(hub.mean(axis=0)[2]), f"{g}_hub_peak_N": stats["peak_hub"][g],
            f"{g}_hub_peak_phase": stats["peak_hub_phase"][g],
            f"{g}_hub_stop_peak_N": stats["peak_hub_stop"][g] if tl.stop is not None else math.nan,
            f"{g}_hub_stop_out_N": stats["peak_hub_stop_xz"][g][0] if tl.stop is not None else math.nan,
            f"{g}_hub_stop_down_N": stats["peak_hub_stop_xz"][g][1] if tl.stop is not None else math.nan,
            f"{g}_thumb_kPa": stats["peak_p"][f_t] / 1e3, f"{g}_out_kPa": stats["peak_p"][f_o] / 1e3,
            f"{g}_thumb_peak_at": peak_at(f_t), f"{g}_out_peak_at": peak_at(f_o),
            f"{g}_stop_Nm": stats["stop_tau"][g], f"{g}_stop_out_M_Nm": stats["stop_M"][f_o],
            f"{g}_stop_thumb_M_Nm": stats["stop_M"][f_t], f"{g}_brake_use_Nm": stats["brake_use"][g],
            f"{g}_brake_stop_Nm": stats["brake_stop"][g], f"{g}_brake_saturated": stats["brake_sat"][g],
            f"{g}_out_peak_N": stats["peak_N"][f_o], f"{g}_thumb_peak_N": stats["peak_N"][f_t],
        })
        res.update(_hub_readings(g, hub_sus[g], hub_pk["t"], hub_pk[g], hub_pk["ph"], hub_from, dt,
                                 float(cfg.get("hub_peak_avg_s", 0.005)), t_close_end))
        res.update(sensors[g].readings(f"{g}_"))
        for part in ("out", "thumb", "hub"):
            res[f"{g}_{part}_phase_5ms_N"] = roll[(g, part)].phases()
        res.update(close_fields(g))
        n_hub = res[f"{g}_hub_hold_N"]
        n_all = n_hub + res[f"{g}_out_N_hold"] + res[f"{g}_thumb_N_hold"]
        res[f"{g}_hub_share"] = n_hub / n_all if n_all > 1e-9 else math.nan
        res[f"{g}_hub_pen_mm"] = stats["pen_hub"][g] * 1e3
        res[f"{g}_finger_pen_mm"] = stats["pen_finger"][g] * 1e3
        res[f"{g}_window_peak_Nm"], res[f"{g}_window_peak_Nm_phase"] = w_tau[g]
        res[f"{g}_window_5ms_Nm"], res[f"{g}_window_5ms_Nm_phase"] = w_tau5[g]
        for part, f in (("out", f_o), ("thumb", f_t)):
            wb = w_best[f]
            res[f"{g}_{part}_5ms_N"] = wb["N"]
            res[f"{g}_{part}_5ms_phase"] = wb.get("phase", "")
            res[f"{g}_{part}_5ms_s"] = wb.get("t", math.nan)
            res[f"{g}_{part}_5ms_r_mm"] = wb.get("r_mm", math.nan)
            res[f"{g}_{part}_5ms_faces"] = wb.get("faces", {})
            for k in ("face", "face_N", "face_len_mm", "face_w_mm", "face_mm2", "face_res_frac", "face_res_end_mm",
                      "face_tilt_deg"):
                res[f"{g}_{part}_5ms_{k}"] = wb.get(k, "" if k == "face" else math.nan)
            if f in floor_of:
                for k in ("floor_N", "floor_u_mm", "floor_off_N", "floor_mm2", "floor_in_band"):
                    res[f"{g}_{part}_5ms_{k}"] = wb.get(k, False if k == "floor_in_band" else math.nan)
            res[f"{g}_{part}_window_peak_N"], res[f"{g}_{part}_window_peak_phase"] = w_one[f]
            res[f"{g}_{part}_contact_mm"] = mean(stats["hold"]["span"][f]) * 1e3
            res[f"{g}_{part}_off_stop_deg"] = stats["off_stop"][f]
            res[f"{g}_{part}_stop_load_Nm"] = stats["stop_load"][f]
            res[f"{g}_{part}_stop_load_hold_Nm"] = mean(stats["hold"]["stop_load"][f])
            res[f"{g}_{part}_root_MPa"] = root_bound(stats["peak_M"][f], f)
            res[f"{g}_{part}_root_hold_MPa"] = root_bound(res[f"{g}_{part}_M_hold_Nm"], f)
            res[f"{g}_{part}_M_5ms_Nm"], res[f"{g}_{part}_M_5ms_phase"] = w_M5[f]
            res[f"{g}_{part}_root_5ms_MPa"] = root_bound(w_M5[f][0], f)
            res.update({f"{g}_{part}_{k}": v for k, v in root_margins(
                b1, res[f"{g}_{part}_root_5ms_MPa"], res[f"{g}_{part}_root_hold_MPa"], fatigue_factor).items()})
            res.update({f"{g}_{part}_5ms_{k}": v for k, v in footprint(wb, allow_kPa, humid_kPa, pitch_mm, flush_mm).items()})
        res[f"{g}_drive_capped_s"], res[f"{g}_drive_capped_phase"] = cap_s[g], cap_phase[g]
        res[f"{g}_backdrive_deg"] = math.degrees(backdrive[g])
        h = abs(res[f"{g}_hold_Nm"])
        for k, c_Nm in (("lo", continuous[0]), ("hi", continuous[-1])):
            res[f"{g}_hold_continuous_margin_{k}"] = math.nan if not math.isfinite(h) else c_Nm / h if h > 1e-9 else 99.0
        res[f"{g}_thumb_height_mm"] = mean(stats["hold"]["zc"][f_t]) * 1e3
        lo, hi = mean(stats["hold"]["zmin"][f_t]) * 1e3, mean(stats["hold"]["zmax"][f_t]) * 1e3
        res[f"{g}_thumb_zmin_mm"], res[f"{g}_thumb_zmax_mm"] = lo, hi
        if perf_z is not None and math.isfinite(lo):
            zp = perf_z * 1e3
            res[f"{g}_thumb_perf_mm"] = 0.0 if lo <= zp <= hi else min(abs(lo - zp), abs(hi - zp))
    res.update(worst(res, "AB"))
    res.update({"tilt_deg": stats["tilt"], "slip_mm": stats["slip"] * 1e3, "stop_slip_mm": stats["stop_slip"] * 1e3,
                "stop_tilt_deg": stats["stop_tilt"], "power_slip_mm": stats["power_slip"] * 1e3,
                "power_tilt_deg": stats["power_tilt"], "slip_all_mm": stats["slip_all"] * 1e3,
                "print_slip_mm": stats["print_slip"] * 1e3, "failed_at_g": stats["failed_at_g"],
                "power_cut_held": (not dropped_in) and not unstable and stats["power_slip"] < DROP})
    pad_fields(res)
    thumb_lim = case.material.allow_pressure / 1e3
    thumb = max(res["A_thumb_kPa"], res["B_thumb_kPa"])
    res["thumb_limit_kPa"] = thumb_lim
    res["thumb_bed_margin"] = float(cfg.get("bed_limit_kPa", 25.0)) / max(thumb, 1e-9)
    if record:
        res["trace"] = rec
    if close_dump:
        res["close_dump"] = dump_result()
    if unstable:
        # Test conditions 2.15: a run that blew up is never scored; batch 1 reruns it at a finer timestep.
        res.update(supported=None, passed=None, score=None, limiting="", margins={}, power_cut_held=None)
        return res
    tilt = max(stats["tilt"], stats["power_tilt"]) if cut_before_stop else stats["tilt"]
    margins = {"slip": DROP / max(stats["slip"], 1e-9),
               "tilt": float(cfg.get("max_tilt_deg", 10.0)) / max(tilt, 1e-9),
               "thumb": thumb_lim / max(thumb, 1e-9)}
    if ccfg.get("print_slip_mm") is not None:
        # The shipper: the thumb slides at most 2 mm on the print and bears at least 25 mm from a perforation.
        margins["print slip"] = float(ccfg["print_slip_mm"]) / max(res["print_slip_mm"], 1e-9)
    if perf_z is not None:
        clear = min(res.get(f"{g}_thumb_perf_mm", math.inf) for g in G_)
        if math.isfinite(clear):
            margins["perforation"] = clear / float(ccfg.get("perforation_clear_mm", 25.0))
    if cut_before_stop:
        # Revision 2.18: the mid-move cut passes only if the case stays held through the stop and the 5 s after it.
        margins["power cut"] = DROP / max(stats["power_slip"], 1e-9)
    res["margins"] = margins
    res["score"] = float(min(margins.values()))
    res["limiting"] = min(margins, key=margins.get)
    # Every other run reports the power cut at its end (test conditions, T5 Power cut row) without failing on it.
    res["supported"] = not dropped_in if cut_before_stop else dropped_in in ("", "power")
    res["passed"] = bool(res["supported"] and res["score"] >= 1.0)
    return res
