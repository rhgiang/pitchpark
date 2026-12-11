"""M7 realism check: can a classifier tell Sim's pitches from the pitcher's real ones?

    python scripts/m7_realism.py                     # all 8 pitchers -> results/m7/realism/ (local)
    python scripts/m7_realism.py sale-chris --reuse  # re-score the last simulated pitches

Newest season, 5 game folds. For each fold the whole sim (arm, movement, sequence, location,
hitter) is refitted WITHOUT those games, then the browser engine throws the same at-bats (same
games, same batter sides; its own pitches and counts). Real at-bats are kept and dropped by the
same rules as m7_real_stats.py. See src/pitchsim/realism.py for the tests themselves.
"""
from __future__ import annotations

import argparse
import contextlib
import io
import json
import subprocess
import sys
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold

from m6_location import add_location
from m7_export import RAW_DIR, SLUGS, build
from m7_real_stats import _ab_table
from pitchsim.data import load_seasons
from pitchsim.generative import movement_in, round_like_statcast
from pitchsim.realism import (ARM_NUMBERS, GROUPS, add_detector_columns, detector_auc, icc_table,
                              null_aucs, outing_rows)
from pitchsim.sequence.context import add_context
from pitchsim.sequence.hitter import outcome_of
from pitchsim.statcast import _time_to_y, clean, fit_plate_crossing, release_state
from pitchsim.validation import game_folds

warnings.filterwarnings("ignore", category=pd.errors.PerformanceWarning)
ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "m7" / "realism"
K, SEED = 5, 0
KEEP = ["fold", "game_pk", "at_bat", "pitch_number", "balls", "strikes", "stand", "pitch_type",
        "release_speed", "release_spin_rate", "spin_axis", "release_extension", "release_pos_x",
        "release_pos_z", "x_ft", "z_ft", "result", "break_x_in", "break_z_in"]


def real_pitches(slug: str) -> pd.DataFrame:
    """Newest season's graded pitches: complete at-bats (strikeout, walk, in play) only, KEEP columns."""
    raw = load_seasons(sorted(RAW_DIR.glob(f"{SLUGS[slug][0]}_*.csv")))
    raw = raw[raw["game_year"] == raw["game_year"].max()]
    d = add_location(add_context(raw)).reset_index(drop=True)
    d["fold"] = -1
    for k, g in enumerate(game_folds(d, K, SEED)):
        d.loc[d["game_pk"].isin(g), "fold"] = k
    abs_, _ = _ab_table(d)
    d = d.merge(abs_[["game_pk", "at_bat_number"]], on=["game_pk", "at_bat_number"])
    n_ab = d.groupby(["game_pk", "at_bat_number"])["pitch_number"].transform("size")
    c = clean(d.assign(n_ab=n_ab))
    c = c[c["release_spin_rate"].notna() & c["spin_axis"].notna() & c["release_extension"].notna()]
    ok = c.groupby(["game_pk", "at_bat_number"])["n_ab"].transform("size") == c["n_ab"]
    c = c[ok].reset_index(drop=True)      # a pitch with no tracking drops its whole at-bat
    _, v0 = release_state(c)
    _, v1, t = fit_plate_crossing(c)
    t = t - _time_to_y(c["release_pos_y"].to_numpy(), c["vy0"].to_numpy(), c["ay"].to_numpy())
    c["break_x_in"], c["break_z_in"] = movement_in(v0, v1, t)
    c["result"] = c["description"].map(outcome_of)
    c["at_bat"] = c["at_bat_number"]
    return c[KEEP + ["tto"]]


def _build_fold(args) -> str:
    slug, k, held, path = args
    with contextlib.redirect_stdout(io.StringIO()):
        face, _ = build(slug, False, held_out=held, stats_only=True)
    path.write_text(json.dumps(face))
    return f"{slug} fold {k}: {sorted(face['types'])}"


def simulate(slug: str, real: pd.DataFrame) -> pd.DataFrame:
    """Sim pitches for every real at-bat, each thrown by the fold's sim that never saw that game."""
    jobs, types = [], {}
    for k in range(K):
        face = OUT / "faces" / f"{slug}-{k}.json"
        types[k] = set(json.loads(face.read_text())["types"])
        a = real[real["fold"] == k].drop_duplicates(["game_pk", "at_bat"])
        jobs.append({"face": str(face), "seed": 1000 + k,
                     "abs": [{"game_pk": int(r.game_pk), "at_bat": int(r.at_bat), "stand": r.stand, "tto": "1"}
                             for r in a.itertuples()]})
    (OUT / "jobs.json").write_text(json.dumps(jobs))
    subprocess.run(["node", str(ROOT / "scripts" / "m7_sim_pitches.mjs"), str(OUT / "jobs.json"),
                    str(OUT / "pitches.json")], check=True)
    o = json.loads((OUT / "pitches.json").read_text())
    s = pd.DataFrame(o["rows"], columns=o["cols"]).rename(columns={"job": "fold"})
    s["break_x_in"], s["break_z_in"] = movement_in(s[["v0x", "v0y", "v0z"]].to_numpy(),
                                                   s[["v1x", "v1y", "v1z"]].to_numpy(), s["T"].to_numpy())
    # the detector must not win on decimals: Statcast publishes rounded numbers
    return round_like_statcast(s)[KEEP]


def drop_unmodelled(real: pd.DataFrame, sim: pd.DataFrame) -> tuple[pd.DataFrame, float]:
    """Real at-bats that use a type the fold's sim cannot throw are removed (share returned)."""
    bank = sim.groupby("fold")["pitch_type"].agg(set)
    bad = [t not in bank[f] for t, f in zip(real["pitch_type"], real["fold"])]
    key = real["game_pk"].astype(str) + "-" + real["at_bat"].astype(str)
    keep = ~key.isin(key[bad])
    return real[keep], float(1 - keep.mean())


def outing_auc(real_o: pd.DataFrame, sim_o: pd.DataFrame, seed: int = 0) -> tuple[float, float]:
    """(mean, sd) AUC of real-vs-sim outings, all pitchers pooled; a game and its sim twin share a fold."""
    d = pd.concat([real_o.assign(y=0), sim_o.assign(y=1)], ignore_index=True)
    cols = [c for c in d if c[:2] in ("m_", "s_")] + ["n"]
    a = []
    for tr, te in GroupKFold(5, shuffle=True, random_state=seed).split(d, groups=d["game_pk"]):
        m = HistGradientBoostingClassifier(random_state=seed, max_iter=80, learning_rate=0.06, max_leaf_nodes=15)
        m.fit(d[cols].iloc[tr], d["y"].iloc[tr])
        a.append(roc_auc_score(d["y"].iloc[te], m.predict_proba(d[cols].iloc[te])[:, 1]))
    return float(np.mean(a)), float(np.std(a, ddof=1))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("slugs", nargs="*")
    ap.add_argument("--reuse", action="store_true", help="score the pitches saved by the last run")
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    slugs = a.slugs or list(SLUGS)
    (OUT / "faces").mkdir(parents=True, exist_ok=True)

    reals = {}
    for s in slugs:
        with contextlib.redirect_stdout(io.StringIO()):
            reals[s] = real_pitches(s)
    if not a.reuse:
        todo = [(s, k, sorted(int(g) for g in reals[s].loc[reals[s]["fold"] == k, "game_pk"].unique()),
                 OUT / "faces" / f"{s}-{k}.json") for s in slugs for k in range(K)]
        with ProcessPoolExecutor(a.workers) as ex:
            for msg in ex.map(_build_fold, todo):
                print(msg, flush=True)

    rows, iccs, ro, so = [], [], [], []
    every = list(GROUPS)
    for s in slugs:
        path = OUT / f"{s}-sim.csv"
        sim = pd.read_csv(path) if a.reuse else simulate(s, reals[s])
        sim.to_csv(path, index=False)
        real, dropped = drop_unmodelled(reals[s], sim)
        types = sorted(set(real["pitch_type"]) | set(sim["pitch_type"]))
        R, S = add_detector_columns(real, types), add_detector_columns(sim, types)
        auc, sd = detector_auc(R, S, every)
        null = null_aucs(R, every)
        row = {"pitcher": s, "games": R["game_pk"].nunique(), "n_real": len(R), "n_sim": len(S),
               "dropped": dropped, "auc": auc, "sd": sd, "null_mean": null.mean(), "null_95": np.percentile(null, 95)}
        for g in every:
            row[f"without_{g}"] = detector_auc(R, S, [x for x in every if x != g])[0]
            row[f"only_{g}"] = detector_auc(R, S, [g])[0]
        rows.append(row)
        t = icc_table(R).merge(icc_table(S), on=["pitch_type", "feature"], suffixes=("_real", "_sim"))
        iccs.append(t.assign(pitcher=s))
        ro.append(outing_rows(real, real)); so.append(outing_rows(sim, real))
        print(pd.DataFrame([row]).round(3).T.to_string(), "\n", flush=True)
    res, ic = pd.DataFrame(rows), pd.concat(iccs)
    res.to_csv(OUT / "detector.csv", index=False); ic.to_csv(OUT / "icc.csv", index=False)
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 50)
    print(res.round(3).to_string(index=False))
    print(res.drop(columns="pitcher").mean().round(3).to_string())
    w = ic.dropna().groupby("feature").apply(lambda g: pd.Series(
        {c: np.average(g[c], weights=g["n_real"]) for c in ("icc_real", "icc_sim")}), include_groups=False)
    print("\nshare of variance between games (pitch-weighted)\n", w.reindex(ARM_NUMBERS).round(3).to_string())
    print("\nouting detector AUC (mean, sd):", np.round(outing_auc(pd.concat(ro), pd.concat(so)), 3))
    return 0


if __name__ == "__main__":
    sys.exit(main())
