"""Is where a pitch ends up linked to how it left the hand? Real pitches, and then Sim's.

    python scripts/m7_location_link.py ideas   # ~8 min: which extra clue predicts the miss best?
    python scripts/m7_location_link.py check   # after m7_realism.py: does Sim have the same link?

miss = where the pitch crossed the plate minus the average spot for its situation (M6).
`ideas` fits each idea on training games and scores held-out ones (same 5 folds as m7_realism.py):
gain in log-likelihood per pitch over "every miss comes from one Gaussian".
`check` compares release-to-location correlations, real vs Sim, for the Sim pitches saved in
results/m7/realism/ (no pitcher's fold was trained on the games it is compared with).
"""
import contextlib
import io
import sys

import numpy as np
import pandas as pd
from scipy.stats import multivariate_normal
from sklearn.linear_model import Ridge

import m7_realism as M
from m7_export import load_real
from pitchsim.arm import ARM, AXIS, movement_push
from pitchsim.generative import FEATURES, circular_mean_deg, unwrap_deg
from pitchsim.seam import fit_pitch_types
from pitchsim.sequence.location import LocationModel

KEY = ["game_pk", "at_bat_number", "pitch_number"]
HAND = [a for a in ARM if not a.startswith("miss")]
AHEAD = {"0-1": "ahead", "0-2": "two", "1-2": "two", "2-2": "two", "3-2": "full", "2-0": "behind",
         "3-0": "behind", "2-1": "behind", "3-1": "behind"}      # the rest: "even"
PAIRS = [("release_pos_x", "x_ft"), ("release_pos_z", "z_ft"), ("release_extension", "z_ft"),
         ("release_speed", "z_ft"), ("release_spin_rate", "z_ft"), ("break_x_in", "x_ft"), ("break_z_in", "z_ft")]


def loglik(train: np.ndarray, test: np.ndarray) -> np.ndarray:
    return multivariate_normal(train.mean(0), np.cov(train.T)).logpdf(test)


def ideas_fold(slug: str, held: list[int]) -> list[dict]:
    """Held-out log-likelihood sums per pitch type for each idea, one fold."""
    with contextlib.redirect_stdout(io.StringIO()):
        new, pooled, _, _ = load_real(slug, held)
        train, test, fits, _ = fit_pitch_types(new, new["rho"].to_numpy())
    p = pooled.dropna(subset=["x_ft"]).sort_values(KEY).reset_index(drop=True)
    n_fit = p[~p["game_pk"].isin(held)]["pitch_type"].value_counts()
    types = [t for t in fits if n_fit.get(t, 0) >= 30 and (train["pitch_type"] == t).sum() >= 100]
    p = p[p["pitch_type"].isin(types)].copy()
    for t in types:
        i = p["pitch_type"] == t
        m = LocationModel(30).fit(p[i & ~p["game_pk"].isin(held)])
        p.loc[i, ["mx", "mz"]] = p.loc[i, ["x_ft", "z_ft"]].to_numpy() - m.mean(p[i])
    ab = p.groupby(KEY[:2])
    p["prev_mx"], p["prev_mz"] = ab["mx"].shift(1).fillna(0), ab["mz"].shift(1).fillna(0)
    p["same"] = (ab["pitch_type"].shift(1) == p["pitch_type"]).astype(float)
    rows = []
    for t in types:
        n = pd.concat([train, test]).query("pitch_type == @t").dropna(subset=FEATURES)
        push = movement_push(n, fits[t].cd, fits[t].eff, float(train["rho"].median()))
        n = n.assign(push_x=push[:, 0], push_z=push[:, 1])
        d = p[p["pitch_type"] == t].merge(n[KEY + HAND], on=KEY, suffixes=("", "_dup"))
        h = d["game_pk"].isin(held).to_numpy()
        if h.sum() < 5 or (~h).sum() < 60:
            continue
        miss = d[["mx", "mz"]].to_numpy()
        base = loglik(miss[~h], miss[h])
        y = d[HAND].to_numpy(float).copy()
        y[:, AXIS] = unwrap_deg(y[:, AXIS], circular_mean_deg(y[:, AXIS]))
        z = (y - y[~h].mean(0)) / y[~h].std(0)
        prev = d[["prev_mx", "prev_mz"]].to_numpy()
        same = d["same"].to_numpy()[:, None]
        row = {"pitcher": slug, "n": h.sum()}
        for name, X in (("release+spin+movement", z), ("previous miss", np.c_[prev * same, prev * (1 - same)])):
            e = miss - Ridge(20).fit(X[~h], miss[~h]).predict(X)
            row[name] = (loglik(e[~h], e[h]) - base).sum()
        # scatter by count: each count group's own covariance, shrunk to the pooled one (100 pitches)
        g, C0 = d["count"].map(AHEAD).fillna("even").to_numpy(), np.cov(miss[~h].T)
        v = np.zeros(h.sum())
        for k in np.unique(g[h]):
            q = miss[~h & (g == k)]
            q = q - q.mean(0) if len(q) else q
            C = (q.T @ q + 100 * C0) / (len(q) + 100)
            v[g[h] == k] = multivariate_normal(miss[~h].mean(0), C).logpdf(miss[h & (g == k)])
        row["scatter by count"] = (v - base).sum()
        rows.append(row)
    return rows


def ideas() -> None:
    rows = []
    for s in M.SLUGS:
        with contextlib.redirect_stdout(io.StringIO()):
            real = M.real_pitches(s)
        for k in range(M.K):
            held = sorted(int(g) for g in real.loc[real["fold"] == k, "game_pk"].unique())
            rows += [r | {"fold": k} for r in ideas_fold(s, held)]
    d = pd.DataFrame(rows)
    cols = [c for c in d if c not in ("pitcher", "n", "fold")]
    f = d.groupby(["pitcher", "fold"])[cols].sum().div(d.groupby(["pitcher", "fold"])["n"].sum(), axis=0)
    print("gain in held-out log-likelihood (nats per pitch)")
    for c in cols:
        print(f"  {c:24s} {d[c].sum() / d['n'].sum():+.4f}   better in {(f[c] > 0).sum()} of {len(f)} folds")


def check() -> None:
    rows = []
    for s in M.SLUGS:
        sim = pd.read_csv(M.OUT / f"{s}-sim.csv")
        real, _ = M.drop_unmodelled(M.real_pitches(s), sim)
        games = np.random.default_rng(0).permutation(real["game_pk"].unique())
        h = real["game_pk"].isin(games[::2])
        for t, g in real.groupby("pitch_type"):
            frames = {"real": g, "sim": sim[sim["pitch_type"] == t], "half1": g[h[g.index]], "half2": g[~h[g.index]]}
            if min(map(len, frames.values())) < 60:
                continue
            rows += [{"pair": f"{a} -> {b}", "n": len(g)} | {k: f[a].corr(f[b]) for k, f in frames.items()}
                     for a, b in PAIRS]
    d = pd.DataFrame(rows)
    print(d.groupby("pair").apply(lambda g: pd.Series({c: np.average(g[c], weights=g["n"]) for c in ("real", "sim")}),
                                  include_groups=False).round(2).to_string())
    gap = lambda a, b: np.average((d[a] - d[b]).abs(), weights=d["n"])
    print(f"mean gap: sim vs real {gap('sim', 'real'):.3f}; one half of his games vs the other {gap('half1', 'half2'):.3f}")


if __name__ == "__main__":
    {"ideas": ideas, "check": check}[sys.argv[1]]()
