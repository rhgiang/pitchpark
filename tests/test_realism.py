"""Realism detector on SYNTHETIC frames with a known answer."""
import numpy as np
import pandas as pd

from pitchsim.realism import ARM_NUMBERS, GROUPS, add_detector_columns, detector_auc, icc, outing_rows


def _frame(seed, shift=0.0, n=1000):
    rng = np.random.default_rng(seed)
    d = pd.DataFrame({c: rng.normal(0, 1, n) for c in ARM_NUMBERS})
    d["release_speed"] += shift
    i = np.arange(n)
    return d.assign(fold=i % 5, game_pk=i % 25, at_bat=i // 100, pitch_number=i // 25 % 4 + 1, balls=0, strikes=0,
                    stand="R", pitch_type=rng.choice(["FF", "SL"], n), result="take")


def _cols(d):
    return add_detector_columns(d, ["FF", "SL"])


def test_detector_is_fooled_by_the_same_distribution_and_catches_a_shift():
    real = _cols(_frame(0))
    assert abs(detector_auc(real, _cols(_frame(1)), list(GROUPS))[0] - 0.5) < 0.06
    assert detector_auc(real, _cols(_frame(1, 1.5)), list(GROUPS))[0] > 0.75
    assert abs(detector_auc(real, _cols(_frame(1, 1.5)), ["location"])[0] - 0.5) < 0.06   # shift is in speed


def test_previous_pitch_never_crosses_an_at_bat():
    d = _cols(_frame(0))
    first = d.groupby(["fold", "game_pk", "at_bat"]).cumcount() == 0
    assert d.loc[first, "d_speed"].isna().all() and d.loc[~first, "d_speed"].notna().all()


def test_icc_recovers_a_known_game_effect():
    rng = np.random.default_rng(0)
    g = np.repeat(np.arange(400), 20)
    day = rng.normal(0, 0.5, 400)[g]                           # variance 0.25 of 1.25 = 0.2
    assert abs(icc(day + rng.normal(0, 1, len(g)), g) - 0.2) < 0.03
    assert abs(icc(rng.normal(0, 1, len(g)), g)) < 0.01


def test_outing_rows_compare_against_the_other_folds():
    real = _frame(0)
    o = outing_rows(real[real.fold == 0].assign(release_speed=lambda x: x.release_speed + 3), real)
    assert (o["m_release_speed"] > 1.5).all() and len(o)
