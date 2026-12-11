"""How real is the whole sim? Two tests that try to catch it (M7 realism check).

1. `detector_auc`: a classifier sees single pitches in context (release, flight, location, count,
   previous pitch, result) and guesses real or sim. 0.5 = it cannot tell.
   Ref: Lopez-Paz & Oquab, "Revisiting Classifier Two-Sample Tests" (ICLR 2017).
2. `icc`: how much of a pitch's variation is *between games*. A single-pitch detector cannot see
   this: a pitcher who has good and bad days and one who re-rolls every pitch from the same
   season-wide cloud throw identical-looking individual pitches.

`sim` and `real` frames share the columns below, one row per pitch, plus `fold` and `game_pk`.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score

# What the detector may look at, in groups so each group can be removed ("ablation"): if taking a
# group away drops the AUC, that group holds clues nothing else has.
GROUPS = {
    "arm": ["release_speed", "release_spin_rate", "axis_sin", "axis_cos", "release_pos_x",
            "release_pos_z", "release_extension"],
    "movement": ["break_x_in", "break_z_in"],
    "location": ["x_ft", "z_ft"],
    "sequence": ["balls", "strikes", "stand_code", "prev_code"],
    "prev_pitch": ["d_x_ft", "d_z_ft", "d_speed"],
    "result": ["result_code"],
}
BASE = ["type_code"]            # always visible: every other number only means something per type
ARM_NUMBERS = ["release_speed", "release_spin_rate", "spin_axis", "release_pos_x", "release_pos_z",
               "release_extension", "break_x_in", "break_z_in", "x_ft", "z_ft"]
RESULTS = ["take", "whiff", "foul", "in_play"]


def add_detector_columns(df: pd.DataFrame, types: list[str]) -> pd.DataFrame:
    """Copy of df in pitch order with the coded / lagged columns GROUPS needs.

    prev_* come from the pitch before in the same (fold, game_pk, at_bat); NaN on the first one.
    """
    d = df.sort_values(["fold", "game_pk", "at_bat", "pitch_number"]).reset_index(drop=True)
    r = np.radians(d["spin_axis"])
    d["axis_sin"], d["axis_cos"] = np.sin(r), np.cos(r)
    codes = {t: i for i, t in enumerate(types)}
    d["type_code"] = d["pitch_type"].map(codes)
    ab = d.groupby(["fold", "game_pk", "at_bat"])
    d["prev_code"] = ab["type_code"].shift(1)
    for new, c in (("d_x_ft", "x_ft"), ("d_z_ft", "z_ft"), ("d_speed", "release_speed")):
        d[new] = d[c] - ab[c].shift(1)
    d["stand_code"] = (d["stand"] == "R").astype(int)
    d["result_code"] = d["result"].map({o: i for i, o in enumerate(RESULTS)})
    return d


def _oof_auc(X: np.ndarray, y: np.ndarray, fold: np.ndarray, cat: list[bool], seed: int) -> list[float]:
    out = []
    for k in np.unique(fold):
        te = fold == k
        m = HistGradientBoostingClassifier(random_state=seed, max_iter=80, learning_rate=0.06,
                                           max_leaf_nodes=15, min_samples_leaf=30,
                                           l2_regularization=1.0, categorical_features=cat)
        out.append(roc_auc_score(y[te], m.fit(X[~te], y[~te]).predict_proba(X[te])[:, 1]))
    return out


CATEGORICAL = {"type_code", "prev_code", "stand_code", "result_code"}


def detector_auc(real: pd.DataFrame, sim: pd.DataFrame, groups: list[str], seed: int = 0
                 ) -> tuple[float, float]:
    """(mean, sd over folds) held-out AUC of real-vs-sim using BASE + these GROUPS.

    Leave one fold out: a fold is a set of real games plus the pitches of the sim that was fitted
    without those games. So the detector is never scored on a game, or a bank pitch, it trained on.
    """
    cols = BASE + [c for g in groups for c in GROUPS[g]]
    X = np.vstack([real[cols].to_numpy(float), sim[cols].to_numpy(float)])
    y = np.r_[np.zeros(len(real)), np.ones(len(sim))].astype(int)
    a = _oof_auc(X, y, np.r_[real["fold"], sim["fold"]], [c in CATEGORICAL for c in cols], seed)
    return float(np.mean(a)), float(np.std(a, ddof=1))


def null_aucs(real: pd.DataFrame, groups: list[str], n: int = 20, seed: int = 0) -> np.ndarray:
    """AUCs when there is nothing to find: real games randomly called "real" or "sim".

    Games, not pitches, get the labels, so luck from a few odd games is in the spread. Half
    the data per class, so it is a little noisier than the real test (a generous yardstick).
    """
    cols = BASE + [c for g in groups for c in GROUPS[g]]
    X, cat = real[cols].to_numpy(float), [c in CATEGORICAL for c in cols]
    games = np.sort(real["game_pk"].unique())
    rng, out = np.random.default_rng(seed), []
    for _ in range(n):
        p = rng.permutation(games)
        lab = {g: i % 2 for i, g in enumerate(p)}          # balanced inside every fold too
        fold = {g: (i // 2) % 5 for i, g in enumerate(p)}
        y, f = real["game_pk"].map(lab).to_numpy(), real["game_pk"].map(fold).to_numpy()
        out.append(np.mean(_oof_auc(X, y, f, cat, seed)))
    return np.array(out)


def icc(values: np.ndarray, games: np.ndarray, min_per_game: int = 5) -> float:
    """Share of variance between games (one-way random effects): 0 = no game-day effect.

    ICC(1) = (MSB - MSW) / (MSB + (n0 - 1) MSW), n0 the usual unequal-size correction. Not clipped
    at 0, so averages over many types are unbiased under "no effect".
    Ref: Shrout & Fleiss, Psychological Bulletin 86 (1979).
    """
    s = pd.Series(np.asarray(values, float)).groupby(np.asarray(games))
    n = s.count()
    keep = n[n >= min_per_game].index
    if len(keep) < 3:
        return float("nan")
    n, mean, var = n[keep], s.mean()[keep], s.var()[keep]
    N, k = n.sum(), len(keep)
    grand = (n * mean).sum() / N
    msb = (n * (mean - grand) ** 2).sum() / (k - 1)
    msw = ((n - 1) * var).sum() / (N - k)
    n0 = (N - (n ** 2).sum() / N) / (k - 1)
    return float((msb - msw) / (msb + (n0 - 1) * msw))


def icc_table(df: pd.DataFrame, min_pitches: int = 60) -> pd.DataFrame:
    """icc of every ARM_NUMBERS column per pitch type (spin axis unwrapped); n is the weight."""
    rows = []
    for t, g in df.groupby("pitch_type"):
        if len(g) < min_pitches:
            continue
        for c in ARM_NUMBERS:
            v = g[c].to_numpy(float)
            if c == "spin_axis":
                r = np.radians(v)
                mid = np.degrees(np.arctan2(np.sin(r).mean(), np.cos(r).mean()))
                v = (v - mid + 180) % 360 - 180
            rows.append({"pitch_type": t, "feature": c, "n": len(g), "icc": icc(v, g["game_pk"])})
    return pd.DataFrame(rows)


# The outing detector reads one row per (game, pitch type): how far today's average sits from his
# norm, and how tight today's pitches are, for each number.
MIN_OUTING = 5


def outing_rows(df: pd.DataFrame, ref: pd.DataFrame) -> pd.DataFrame:
    """One row per (fold, game_pk, pitch_type) with >= MIN_OUTING pitches.

    m_* = (outing mean - ref mean) / ref sd, s_* = log(outing sd / ref sd). ref = real pitches of
    the *other* folds, so a real outing is never its own yardstick.
    """
    rows = []
    for (k, t), g in df.groupby(["fold", "pitch_type"]):
        base = ref[(ref["fold"] != k) & (ref["pitch_type"] == t)][ARM_NUMBERS]
        if len(base) < 30:
            continue
        mu, sd = base.mean(), base.std()
        c = np.radians(base["spin_axis"])           # axis relative to his mean axis
        mid = np.degrees(np.arctan2(np.sin(c).mean(), np.cos(c).mean()))
        wrap = lambda a: (a - mid + 180) % 360 - 180
        mu["spin_axis"], sd["spin_axis"] = wrap(base["spin_axis"]).mean(), wrap(base["spin_axis"]).std()
        for game, o in g.groupby("game_pk"):
            if len(o) < MIN_OUTING:
                continue
            x = o[ARM_NUMBERS].assign(spin_axis=wrap(o["spin_axis"]))
            m, s = (x.mean() - mu) / sd, np.log((x.std() + 1e-6) / sd)
            rows.append({"fold": k, "game_pk": game, "n": len(o),
                         **{f"m_{f}": m[f] for f in ARM_NUMBERS}, **{f"s_{f}": s[f] for f in ARM_NUMBERS}})
    return pd.DataFrame(rows)
