"""M7 aiming. Physics only (no real data)."""
import numpy as np
import pytest

from pitchsim.face import aim_velocities
from pitchsim.physics import PhysicsParams, simulate

P = PhysicsParams(cd=0.33, spin_efficiency=0.9, rho=0.0740)
POS = np.array([[-1.8, 54.0, 5.9], [2.0, 53.5, 5.5]])


def test_aim_hits_target_at_the_given_speed():
    push, tg = np.array([[2.0, -3.0], [0.0, 0.0]]), np.array([[0.3, 2.2], [-1.5, 0.4]])
    v, _, _, _ = aim_velocities(POS, [140.0, 125.0], [2300.0, 2700.0], [210.0, 60.0], P, push, tg)
    assert np.allclose(np.linalg.norm(v, axis=1), [140.0, 125.0])
    for i, (spin, axis) in enumerate([(2300.0, 210.0), (2700.0, 60.0)]):
        end = simulate(POS[i], v[i], spin, axis, P, extra_acc=push[i])["pos"][-1]
        assert np.abs(end[[0, 2]] - tg[i]).max() * 12 < 0.01


def test_hopeless_aim_raises():
    with pytest.raises(ValueError, match="did not converge"):   # 10 ft/s never reaches the plate
        aim_velocities(POS, [10.0, 10.0], [2300.0, 2300.0], [210.0, 210.0], P, np.zeros((2, 2)), (0.0, 2.5))
