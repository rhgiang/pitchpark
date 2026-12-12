"""Arm model on SYNTHETIC outings with known day effects."""
import numpy as np
import pandas as pd

from pitchsim.arm import ARM, fit_arm, sample_outing
from pitchsim.realism import icc

SHARED, OWN = 0.8, 0.5      # day sds, in pitch-to-pitch sds


def _truth(seed=0, games=150, n=30):
    rng = np.random.default_rng(seed)
    rows = []
    for g in range(games):
        day = rng.normal(0, SHARED, len(ARM))
        for t in ("FF", "SL"):
            own = rng.normal(0, OWN, len(ARM))
            y = day + own + rng.normal(0, 1, (n, len(ARM))) + 100
            rows.append(pd.DataFrame(y, columns=ARM).assign(game_pk=g, pitch_type=t))
    return pd.concat(rows, ignore_index=True)


def test_day_effects_are_recovered_and_split_into_shared_and_own():
    m = fit_arm(_truth())
    assert np.allclose(np.diag(m.day_shared @ m.day_shared.T), SHARED ** 2, rtol=0.35)
    assert np.allclose(np.diag(m.day_type @ m.day_type.T), OWN ** 2, rtol=0.5)
    assert np.allclose(m.types["FF"]["sd"], 1, atol=0.05) and np.allclose(m.types["FF"]["mean"], 100, atol=0.3)


def test_no_day_effect_stays_near_zero():
    d = _truth()
    d["game_pk"] = np.random.default_rng(1).permutation(d["game_pk"])   # days destroyed
    m = fit_arm(d)
    assert np.diag(m.day_shared @ m.day_shared.T + m.day_type @ m.day_type.T).max() < 0.03


def test_sampled_outings_have_the_fitted_share_of_variance():
    m, rng = fit_arm(_truth()), np.random.default_rng(2)
    y = np.concatenate([sample_outing(m, ["FF"] * 30, rng) for _ in range(300)])
    want = (SHARED ** 2 + OWN ** 2) / (SHARED ** 2 + OWN ** 2 + 1)
    assert abs(icc(y[:, 3], np.repeat(np.arange(300), 30)) - want) < 0.12


def test_a_miss_stays_linked_to_the_release():
    d = _truth()
    d["miss_z"] = 100 - 0.6 * (d["release_extension"] - 100) + 0.8 * np.random.default_rng(3).normal(size=len(d))
    m, rng = fit_arm(d), np.random.default_rng(4)
    y = np.concatenate([sample_outing(m, ["FF"] * 30, rng) for _ in range(300)])
    i, j = ARM.index("release_extension"), ARM.index("miss_z")
    real = np.corrcoef(d["release_extension"], d["miss_z"])[0, 1]
    assert real < -0.5 and abs(np.corrcoef(y[:, i], y[:, j])[0, 1] - real) < 0.1
