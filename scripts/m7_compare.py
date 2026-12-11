"""Before/after evidence for the Sim realism fix: real vs old Sim vs new Sim.

    python scripts/m7_compare.py [pitcher-slug]     # -> results/m7/realism/compare.{csv,png} (local)

Needs the pitches saved by m7_realism.py, plus the old Sim's in results/m7/realism/baseline/ (from
running m7_realism.py at commit 7f6206f). Two checks:
- spread: Sim's spread / the real spread, for single pitches and for outing averages (1 = same);
- put the old flaw back into the new Sim. If the detector still catches it, the new low score is
  not just a detector gone blind.
"""
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import m7_realism as M
from pitchsim.realism import ARM_NUMBERS, GROUPS, add_detector_columns, detector_auc


def shrink_scatter(sim: pd.DataFrame, keep: float) -> pd.DataFrame:
    """Copy of sim keeping only this share of the movement its release and spin do not explain."""
    d = sim.copy()
    for ix in d.groupby("pitch_type").indices.values():
        if len(ix) < 30:
            continue
        g = d.iloc[ix]
        a = np.radians(g["spin_axis"])
        Z = np.c_[np.ones(len(g)), g[["release_speed", "release_spin_rate", "release_pos_x",
                                      "release_pos_z"]], np.sin(a), np.cos(a)].astype(float)
        for c in ("break_x_in", "break_z_in"):
            y = g[c].to_numpy(float)
            p = Z @ np.linalg.lstsq(Z, y, rcond=None)[0]
            d.iloc[ix, d.columns.get_loc(c)] = p + keep * (y - p)
    return d


def spread_rows(slug, frames):
    r = frames["real"]
    for t, g in r.groupby("pitch_type"):
        if any((d["pitch_type"] == t).sum() < 60 for d in frames.values()):
            continue
        for c in ARM_NUMBERS:
            row = {"pitcher": slug, "type": t, "number": c, "n": len(g)}
            q = np.radians(g[c]) if c == "spin_axis" else None
            for name, d in frames.items():
                h = d[d["pitch_type"] == t]
                v = h[c]
                if q is not None:
                    mid = np.degrees(np.arctan2(np.sin(q).mean(), np.cos(q).mean()))
                    v = (v - mid + 180) % 360 - 180
                by = v.groupby(h["game_pk"])
                row[f"pitch_sd_{name}"] = v.std()
                row[f"outing_sd_{name}"] = by.mean()[by.count() >= 5].std()
            yield row


def plot(slug, frames):
    r = frames["real"]
    types = r["pitch_type"].value_counts().index[:3]
    ink, muted, hues = "#0b0b0b", "#52514e", ["#2a78d6", "#eb6834", "#1baf7a"]
    fig, ax = plt.subplots(2, 3, figsize=(13, 8.4), sharex="row", sharey="row", facecolor="#fcfcfb")
    n_show = 500
    for j, (name, d) in enumerate(frames.items()):
        s = d[d["pitch_type"].isin(types)].sample(n_show, random_state=0)
        for t, c in zip(types, hues):
            g = s[s["pitch_type"] == t]
            ax[0, j].scatter(g["break_x_in"], g["break_z_in"], s=15, c=c, alpha=.7, lw=0, label=t)
        games = d[d["pitch_type"] == types[0]].groupby("game_pk")["release_pos_z"].agg(["mean", "size"])
        z = games.loc[games["size"] >= 5, "mean"].sample(frac=1, random_state=1).to_numpy()
        ax[1, j].scatter(range(1, len(z) + 1), z, s=40, c=hues[0])
        ax[0, j].set_title({"real": "Real pitcher", "before": "Sim before", "now": "Sim now"}[name],
                           fontsize=14, color=ink, weight="bold")
        ax[0, j].set_xlabel("Sideways movement (in)"); ax[1, j].set_xlabel("Outing")
    ax[0, 0].set_ylabel("Vertical movement (in)")
    ax[1, 0].set_ylabel(f"Average {types[0]} release height (ft)")
    ax[0, 2].legend(title="Pitch", frameon=False)
    for a in ax.flat:
        a.set_facecolor("#fcfcfb"); a.grid(color="#e6e5e0", lw=.7); a.set_axisbelow(True)
        a.spines[:].set_visible(False); a.tick_params(colors=muted, length=0)
    fig.suptitle(f"{slug}: movement of {n_show} pitches each (top), release height by outing (bottom)",
                 color=muted, fontsize=12)
    fig.tight_layout()
    fig.savefig(M.OUT / "compare.png", dpi=110)


def main() -> int:
    show = sys.argv[1] if len(sys.argv) > 1 else "sanchez-cristopher"
    rows, aucs = [], []
    for s in M.SLUGS:
        now, before = (pd.read_csv(p / f"{s}-sim.csv") for p in (M.OUT, M.OUT / "baseline"))
        real, _ = M.drop_unmodelled(M.real_pitches(s), now)
        frames = {"real": real, "before": before, "now": now}
        rows += spread_rows(s, frames)
        if s == show:
            plot(s, frames)
        types = sorted(set().union(*(d["pitch_type"] for d in frames.values())))
        R = add_detector_columns(real, types)
        test = {"before": before, "now": now, "now, half the scatter": shrink_scatter(now, .5),
                "now, old flaw put back (10%)": shrink_scatter(now, .1)}
        aucs.append({"pitcher": s} | {k: detector_auc(R, add_detector_columns(d, types), list(GROUPS))[0]
                                      for k, d in test.items()})
    d, a = pd.DataFrame(rows), pd.DataFrame(aucs).set_index("pitcher")
    d.to_csv(M.OUT / "compare.csv", index=False)
    out = {}
    for kind in ("pitch", "outing"):
        for name in ("before", "now"):
            x = d.assign(v=d[f"{kind}_sd_{name}"] / d[f"{kind}_sd_real"]).dropna(subset="v")
            out[f"{kind} {name}"] = x.groupby("number").apply(
                lambda g: np.average(g["v"], weights=g["n"]), include_groups=False)
    print("Sim spread / real spread (1 = same)\n", pd.DataFrame(out).round(2).to_string())
    print("\ndetector AUC\n", a.round(2).to_string(), "\n", a.mean().round(3).to_string())
    return 0


if __name__ == "__main__":
    sys.exit(main())
