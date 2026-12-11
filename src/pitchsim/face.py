"""M7 "Face the pitcher": aim a pitch at a plate target, bank aimed M2 pitches, re-aim cheaply.

M6 samples where a pitch crosses the plate; M2 supplies release point, speed and spin; M1 + M3
fly it. M2's own release angles are discarded (they model where he aims, which is M6's job), so
each bank pitch is aimed with `aim_velocity` at its type's mean location, and the browser later
shifts it to the sampled target with `reaim_knots` (checked by `reaim_error_in`).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import least_squares

from pitchsim.export import KNOT_S, _sampled
from pitchsim.generative import fit_pitch_type, generated_release_state, sample
from pitchsim.physics import FRONT_OF_PLATE_Y, PhysicsParams, simulate, simulate_batch
from pitchsim.seam import predict_push
from pitchsim.validation import FT_PER_S_TO_MPH


def plate_crossing(tr: dict) -> tuple[float, float]:
    """(x, z) in ft where a physics.simulate result crosses y = 17/12 ft (its last point)."""
    return float(tr["pos"][-1, 0]), float(tr["pos"][-1, 2])


def _direction(h_deg: float, v_deg: float, speed_fps: float) -> np.ndarray:
    """Velocity (ft/s) of given speed with Statcast-style release angles (see generative)."""
    d = np.array([np.tan(np.radians(h_deg)), -1.0, np.tan(np.radians(v_deg))])
    return speed_fps * d / np.linalg.norm(d)


def aim_velocity(rel_pos_ft, speed_fps: float, spin_rpm: float, axis_deg: float,
                 params: PhysicsParams, push, target_xz_ft) -> np.ndarray:
    """Release velocity (ft/s, norm = speed_fps) whose M1 + M3 flight crosses y = 17/12 ft at target.

    Solves the two release angles (horizontal, vertical) with least squares on the plate miss;
    speed is held fixed, so only the direction changes. Start: the straight line to the target
    (drag, gravity and Magnus then need a ~1-3 deg correction). push: (x, z) ft/s^2 from M3.
    """
    pos = np.asarray(rel_pos_ft, float)
    tx, tz = target_xz_ft
    run = pos[1] - FRONT_OF_PLATE_Y
    guess = np.degrees(np.arctan([(tx - pos[0]) / run, (tz - pos[2]) / run]))

    def miss(a):
        tr = simulate(pos, _direction(a[0], a[1], speed_fps), spin_rpm, axis_deg, params,
                      extra_acc=np.asarray(push, float))
        x, z = plate_crossing(tr)
        return [(x - tx) * 12, (z - tz) * 12]       # inches

    sol = least_squares(miss, guess, xtol=1e-12, ftol=1e-12, gtol=1e-12, diff_step=1e-6)
    err = float(np.hypot(*miss(sol.x)))
    if err > 0.01:      # never let a non-converged pitch into the bank
        raise ValueError(f"aim_velocity did not converge: plate miss {err:.4f} in (> 0.01 in)")
    return _direction(sol.x[0], sol.x[1], speed_fps)


def aim_velocities(rel_pos_ft, speed_fps, spin_rpm, axis_deg, params: PhysicsParams, push,
                   target_xz_ft) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """`aim_velocity` for N pitches at once: (v0, plate pos, plate velocity, flight time).

    Fixed-point "aim off": throw straight at a point, see how far it misses, move the point by
    the miss, repeat. Gravity and spin barely depend on a degree of direction, so it converges in
    a few rounds, and simulate_batch flies all N pitches in each one (per-pitch least squares made
    an export take ~9 minutes). Raises like aim_velocity if any pitch misses by > 0.01 in.
    """
    pos, speed = np.asarray(rel_pos_ft, float), np.asarray(speed_fps, float)
    target = np.broadcast_to(np.asarray(target_xz_ft, float), (len(pos), 2))
    aim, run = target.copy(), pos[:, 1] - FRONT_OF_PLATE_Y
    for _ in range(12):
        d = np.column_stack([(aim[:, 0] - pos[:, 0]) / run, -np.ones(len(pos)),
                             (aim[:, 1] - pos[:, 2]) / run])
        v = speed[:, None] * d / np.linalg.norm(d, axis=1, keepdims=True)
        p1, v1, t = simulate_batch(pos, v, spin_rpm, axis_deg, params.cd, params.spin_efficiency,
                                   rho=params.rho, extra_acc=np.asarray(push, float))
        miss = p1[:, [0, 2]] - target
        worst = float(np.hypot(*miss.T).max() * 12)
        if worst < 1e-4:
            break
        aim = aim - miss
    if not worst <= 0.01:       # also catches NaN
        raise ValueError(f"aim_velocities did not converge: worst plate miss {worst:.4f} in")
    return v, p1, v1, t


def reaim_knots(sim: dict, dx_ft: float, dz_ft: float) -> dict:
    """Shift Hermite knots so the plate end moves by exactly (dx, dz); release is untouched.

    A small release-angle change is, to first order, a shift that grows linearly with distance
    from release: u = (y0 - y) / (y0 - y_end) runs 0 -> 1, and x, z gain u * (dx, dz). The
    velocities gain (dx, dz) * (-vy) / (y0 - y_end) (d u / dt), so the Hermite tangents agree
    with the shifted positions. y and T are unchanged. Drag/Magnus second-order effects are what
    `reaim_error_in` measures.
    """
    rows = [list(r) for r in sim["s"]]
    y0, y1 = rows[0][1], rows[-1][1]
    if y0 == y1:
        raise ValueError("reaim_knots needs knots spanning a distance in y (y0 == y_end)")
    out = []
    for x, y, z, vx, vy, vz in rows:
        u = (y0 - y) / (y0 - y1)
        k = -vy / (y0 - y1)
        out.append([x + u * dx_ft, y, z + u * dz_ft, vx + k * dx_ft, vy, vz + k * dz_ft])
    return {"s": out, "T": sim["T"]}


def make_bank(train: pd.DataFrame, rho, fits: dict, loc_means: dict, n_per_type: int = 200,
              seed: int = 0, full_path: bool = True) -> dict[str, list[dict]]:
    """Per pitch type, n M2 pitches aimed (M1 + M3) at that type's mean plate location.

    train: seam.fit_pitch_types training frame (rho and release angles present). rho: scalar or
    array, the training games' median air density (lb/ft^3). loc_means[type]: (x, z) ft.
    Entries: sim knots, plate [x, z, T], aim [x, z], release [x, y, z], speed_mph, spin_rpm,
    spin_axis_deg, extension_ft, push [x, z] (needed to re-simulate), break_in [x, z] (real
    plate minus a no-spin flight, as in the export). The sampled release seam features are
    release-only, so predict_push is valid on them. full_path=False stores only the first and last
    knot (fast; for statistics, not for drawing).
    """
    rho_med = float(np.median(rho))
    bank = {}
    for ptype, tf in fits.items():
        if ptype not in loc_means:
            continue
        model = fit_pitch_type(train[train["pitch_type"] == ptype], mixture=True, seed=seed)
        gen = sample(model, n_per_type, seed)
        pos, _ = generated_release_state(gen)
        speed = gen["release_speed"].to_numpy() / FT_PER_S_TO_MPH
        push = predict_push(tf.per, gen)
        params = PhysicsParams(cd=tf.cd, spin_efficiency=tf.eff, rho=rho_med)
        p0 = PhysicsParams(cd=tf.cd, spin_efficiency=0.0, rho=rho_med)
        aim = np.asarray(loc_means[ptype], float)
        spin, axis = gen["release_spin_rate"].to_numpy(), gen["spin_axis"].to_numpy()
        v, p1, v1, t1 = aim_velocities(pos, speed, spin, axis, params, push, aim)
        plate0, _, _ = simulate_batch(pos, v, spin, axis, p0.cd, 0.0, rho=rho_med)
        entries = []
        for i in range(len(gen)):
            if full_path:
                tr = simulate(pos[i], v[i], spin[i], axis[i], params, extra_acc=push[i])
                sim, plate, _ = _sampled(tr, KNOT_S)
            else:
                sim = {"s": [[*pos[i], *v[i]], [*p1[i], *v1[i]]], "T": float(t1[i])}
                plate = [float(p1[i, 0]), float(p1[i, 2]), float(t1[i])]
            entries.append({
                "sim": sim, "plate": plate, "aim": aim.tolist(), "release": pos[i].tolist(),
                "speed_mph": float(gen["release_speed"].iloc[i]), "spin_rpm": float(spin[i]),
                "spin_axis_deg": float(axis[i]), "extension_ft": float(gen["release_extension"].iloc[i]),
                "push": push[i].tolist(),
                "break_in": [float(plate[0] - plate0[i, 0]) * 12, float(plate[1] - plate0[i, 2]) * 12]})
        bank[ptype] = entries
    return bank


def reaim_error_in(bank: dict, targets_by_type: dict, params_by_type: dict) -> pd.DataFrame:
    """Error (inches) of `reaim_knots` vs a true re-simulation aimed with `aim_velocity`.

    Pitch i of a type is re-aimed to targets_by_type[type][i % len] (x, z in ft). Columns:
    pitch_type, target_x_ft, target_z_ft, plate_in (distance at the plate end) and path_in
    (max distance over the knots, compared at equal y). The plate end of the shift is exact by
    construction, so path_in (mid-flight, where drag/Magnus act) is the informative number.
    """
    rows = []
    for ptype, entries in bank.items():
        tg = np.atleast_2d(targets_by_type[ptype])
        params = params_by_type[ptype]
        for i, e in enumerate(entries):
            t = tg[i % len(tg)]
            sim = reaim_knots(e["sim"], t[0] - e["aim"][0], t[1] - e["aim"][1])
            v = aim_velocity(e["release"], e["speed_mph"] / FT_PER_S_TO_MPH, e["spin_rpm"],
                             e["spin_axis_deg"], params, e["push"], t)
            tr = simulate(e["release"], v, e["spin_rpm"], e["spin_axis_deg"], params,
                          extra_acc=np.asarray(e["push"]))
            k = np.array(sim["s"])
            y = tr["pos"][::-1, 1]                       # y falls with time; interp needs rising
            tx = np.interp(k[:, 1], y, tr["pos"][::-1, 0])
            tz = np.interp(k[:, 1], y, tr["pos"][::-1, 2])
            d = np.hypot(k[:, 0] - tx, k[:, 2] - tz) * 12
            rows.append({"pitch_type": ptype, "target_x_ft": t[0], "target_z_ft": t[1],
                         "plate_in": float(d[-1]), "path_in": float(d.max())})
    return pd.DataFrame(rows)
