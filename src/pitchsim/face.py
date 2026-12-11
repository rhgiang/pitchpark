"""M7 "Face the pitcher": aim pitches at a plate target (the reference for web/src/face/flight.js).

M6 samples where a pitch crosses the plate; the arm (arm.py) supplies release point, speed,
spin and push; M1 flies it. The release direction is whatever gets it to the target.
"""
from __future__ import annotations

import numpy as np

from pitchsim.physics import FRONT_OF_PLATE_Y, PhysicsParams, simulate_batch


def aim_velocities(rel_pos_ft, speed_fps, spin_rpm, axis_deg, params: PhysicsParams, push,
                   target_xz_ft) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Release velocities (N x 3, ft/s) whose flights cross y = 17/12 ft at target.

    Returns (v0, plate pos, plate velocity, flight time). Fixed-point "aim off": throw straight at
    a point, see how far it misses, move the point by the miss, repeat. Gravity and spin barely
    depend on a degree of direction, so it converges in a few rounds. Raises if any pitch
    misses by > 0.01 in.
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
