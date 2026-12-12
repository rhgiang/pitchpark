"""The arm, version 2: how a pitch leaves the hand and moves, with good days and bad days.

M2 (generative.py) draws every pitch from one season-wide cloud per pitch type. Real pitches
are not like that: 20-50% of the spread in release point, speed and spin is *between games*
(results/M7-realism.md). So this is a hierarchical (random-effects) model of

    y = mean[type] + sd[type] * (shared day + type day + scatter)

over y = release x, z, extension, speed, spin rate, spin axis, push x, push z, miss x, miss z.
  shared day  one draw per outing, for every pitch type (his release slot today)
  type day    one draw per outing and type (his slider today)
  scatter     one draw per pitch (Gaussian mixture)
"push" is the (x, z) acceleration spin and drag do not explain (M3). M3 predicts its average, which
is right for "where does this pitch go" but makes a sim too regular: two pitches released alike
moved alike to 0.2 in, real ones differ by about 2 in. Here push is drawn like everything else.

"miss" is where the pitch crosses the plate minus the average spot for its situation (M6's
LocationModel). It is in here because a miss is not independent of how the ball was thrown: one
held on to too long has more extension AND ends up low. The model's covariance carries that link.

Estimation is by moments (ANOVA), not full REML: with ~20-30 games per pitcher the covariances are
noisy either way, and this is short. Ref: Searle, Casella & McCulloch, "Variance Components"
(1992), ch. 4; the random-effects model is the same one behind realism.icc.

Caveat: "day" includes tracking-camera calibration differences between ballparks. We cannot
separate those from him; both are in the data a sim is compared with.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.mixture import GaussianMixture

from pitchsim.generative import GRADED, circular_mean_deg, unwrap_deg
from pitchsim.physics import simulate_batch
from pitchsim.statcast import release_state

ARM = GRADED + ["push_x", "push_z", "miss_x", "miss_z"]
AXIS = ARM.index("spin_axis")
MIN_GAME = 5         # a game's mean of a type counts only from this many pitches
MAX_COMPONENTS = 3


def movement_push(df: pd.DataFrame, cd: float, eff: float, rho: float) -> np.ndarray:
    """N x 2 (x, z) push, ft/s^2: Statcast's fitted acceleration minus the M1 flight's average one.

    seam.push_target instead closes the miss at the plate; that also absorbs an error in the fit's
    release velocity. The sim re-aims every pitch, so the plate is hit anyway and what has
    to be right is the movement. rho is one number (not per game) so thin air on the day stays in
    the push, where the day effect picks it up.
    """
    pos, vel = release_state(df)
    spin, axis = df["release_spin_rate"].to_numpy(float), df["spin_axis"].to_numpy(float)
    push = np.zeros((len(df), 2))
    for _ in range(2):      # the push bends the path, which changes drag a little
        _, v1, t = simulate_batch(pos, vel, spin, axis, cd, eff, rho=rho, extra_acc=push)
        push = push + df[["ax", "az"]].to_numpy(float) - ((v1 - vel) / t[:, None])[:, [0, 2]]
    return push


def _root(c: np.ndarray) -> np.ndarray:
    """Matrix L with L L^T = the nearest covariance to c (negative eigenvalues set to 0)."""
    w, v = np.linalg.eigh((c + c.T) / 2)
    return v * np.sqrt(np.clip(w, 0, None))


@dataclass
class ArmModel:
    """Fitted arm; `types[t]` has mean, sd (one number per ARM entry), and the scatter mixture (weights, means, roots)."""
    types: dict[str, dict]
    day_shared: np.ndarray   # square root of the shared-day covariance: shared day = day_shared @ normals
    day_type: np.ndarray     # same, for the per-type day

    def to_json(self) -> dict:
        ls = lambda d: {k: v.tolist() if isinstance(v, np.ndarray) else v for k, v in d.items()}
        return {"features": ARM, "day_shared": self.day_shared.tolist(), "day_type": self.day_type.tolist(),
                "types": {t: ls(m) for t, m in self.types.items()}}


def fit_arm(train: pd.DataFrame, seed: int = 0) -> ArmModel:
    """Fit on training pitches: needs game_pk, pitch_type, the ARM columns (every type >= 30 rows)."""
    types, scatter, means, between, weight = {}, {}, {}, [], []
    for t, g in train.groupby("pitch_type"):
        y = g[ARM].to_numpy(float).copy()
        y[:, AXIS] = unwrap_deg(y[:, AXIS], circular_mean_deg(y[:, AXIS]))
        game = pd.Series(pd.factorize(g["game_pk"])[0])
        n = game.groupby(game).size().to_numpy()
        mean = y.mean(0)
        gm = pd.DataFrame(y).groupby(game).mean().to_numpy()
        e = y - gm[game]
        N, k = len(y), len(n)
        sd = np.sqrt((e ** 2).sum(0) / max(N - k, 1))
        z, d = e / sd, (gm - mean) / sd
        types[t] = {"mean": mean, "sd": sd}
        # each game's own mean was subtracted, which shrinks the leftovers: undo it
        big = n[game] >= 2
        scatter[t] = z[big] * np.sqrt(n[game][big] / (n[game][big] - 1))[:, None]
        means[t] = {pk: (d[i], n[i]) for i, pk in enumerate(pd.factorize(g["game_pk"])[1]) if n[i] >= MIN_GAME}
        if k > 2 and N > k + len(ARM):
            # between-game covariance: what game means vary by beyond their own sampling noise
            n0 = (N - (n ** 2).sum() / N) / (k - 1)
            between.append(((d * n[:, None]).T @ d / (k - 1) - z.T @ z / (N - k)) / n0)
            weight.append(N)

    # Shared day: how two pitch types' game means move together. Their pitch-to-pitch noise is
    # independent, so it averages out of this product and needs no correction.
    c, w = np.zeros((len(ARM), len(ARM))), 0.0
    ts = sorted(means)
    for i, a in enumerate(ts):
        for b in ts[:i]:
            for pk in means[a].keys() & means[b].keys():
                (da, na), (db, nb) = means[a][pk], means[b][pk]
                q = na * nb / (na + nb)
                c += q * (np.outer(da, db) + np.outer(db, da)) / 2
                w += q
    shared = _root(c / w if w else c)
    own = np.average(between, axis=0, weights=weight) - shared @ shared.T if between else np.zeros_like(c)

    for t, z in scatter.items():
        fits = [GaussianMixture(m, random_state=seed, reg_covar=1e-3).fit(z)
                for m in range(1, MAX_COMPONENTS + 1) if len(z) >= 100 or m == 1]
        gmm = min(fits, key=lambda f: f.bic(z))
        centre = gmm.weights_ @ gmm.means_      # the mean lives in types[t]["mean"]
        types[t].update(weights=gmm.weights_, means=gmm.means_ - centre,
                        roots=np.array([_root(s) for s in gmm.covariances_]))
    return ArmModel(types, shared, _root(own))


def sample_outing(model: ArmModel, types: list[str], rng: np.random.Generator) -> np.ndarray:
    """len(types) x len(ARM) pitches of one outing (the browser's engine.js does the same; tests use this)."""
    shared = model.day_shared @ rng.normal(size=len(ARM))
    own = {t: model.day_type @ rng.normal(size=len(ARM)) for t in sorted(model.types)}
    out = []
    for t in types:
        m = model.types[t]
        c = rng.choice(len(m["weights"]), p=m["weights"])
        out.append(m["mean"] + m["sd"] * (shared + own[t] + m["means"][c] + m["roots"][c] @ rng.normal(size=len(ARM))))
    return np.array(out)
