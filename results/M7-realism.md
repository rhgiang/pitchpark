# How real is Sim? A detector, and what it found

Question: if you mix a pitcher's real pitches with Sim's, can a classifier tell which is which?
Short answer: it could, easily (AUC **0.87**; 0.5 is a coin flip). The two causes were fixed and it
is now **0.58**, against a real-vs-real yardstick of 0.50 (95th percentile of chance: 0.59).

Reproduce: `python scripts/m7_realism.py` (about 5 minutes, writes `results/m7/realism/`, local).
Code: `src/pitchsim/realism.py` (tests), `src/pitchsim/arm.py` (the fix), `web/src/face/flight.js`.

## How it is measured

- Newest season of all 8 pitchers, 5 folds **of games**. For each fold the whole sim is refitted
  without those games, then the browser's own engine throws the same at-bats (same games and batter
  sides; its own pitches, counts and results).
- **One shared split.** The M7 export splits the arm's data and M6's data separately, so some of M6's
  held-out games were in the arm's training set. Harmless for M7's checks (none of them score the arm), but it would
  leak here, so this test passes one set of held-out games to every model.
- **Pitch detector:** gradient-boosted trees on single pitches in context (release, spin, movement,
  location, count, previous pitch, result). Leave one fold out; mean AUC over folds.
- **Outing detector:** one row per game and pitch type (how far today's average is from his norm,
  how spread out today's pitches are), all pitchers pooled.
- **Yardstick:** the same detectors on real games randomly labelled "real" or "sim" (20 times).
- Sim's numbers are rounded like Statcast's. Real at-bats with a pitch type Sim cannot throw are
  dropped (0-8%). Times through the order is left out of the detector: Sim is always on the first.

## What gave Sim away

| | before | movement scatter only | + game days (now) | yardstick |
|---|---|---|---|---|
| Pitch detector AUC | 0.867 | 0.688 | **0.580** | 0.498 |
| Outing detector AUC | 0.995 | 0.984 | **0.709** | 0.498 |

(Middle columns: mean of three Sim seeds; the pitch AUC ranged 0.575-0.583.)

1. **Movement was too regular.** Sim flew each pitch with M3's *predicted* extra push. A prediction is
   an average, so two pitches released alike moved alike: leftover spread 0.1-0.4 in, against
   1.3-2.8 in for real pitches. Removing movement from the old detector dropped it from 0.87 to 0.60.
2. **No good days or bad days.** Every Sim pitch was drawn from one season-wide cloud. In real data
   a big share of the variation is between games:

| share of variance between games | real | Sim before | Sim now |
|---|---|---|---|
| release height / side | 0.52 / 0.50 | 0.01 / 0.01 | 0.50 / 0.51 |
| extension | 0.36 | 0.01 | 0.32 |
| speed | 0.34 | 0.01 | 0.31 |
| spin rate | 0.27 | 0.00 | 0.27 |
| spin axis | 0.21 | 0.00 | 0.23 |
| movement side / vertical | 0.23 / 0.21 | 0.01 / 0.01 | 0.25 / 0.21 |
| location side / height | 0.05 / 0.04 | 0.00 / 0.00 | 0.00 / 0.00 |

(The last column is close to in-sample: the day sizes are fitted on 80% of the same games. The
detector AUCs are the held-out evidence.)

## The fix

A hierarchical (random-effects) model, `arm.py`:
`pitch = average for the type + today's shift for all his pitches + today's shift for this type + scatter`,
over release point, extension, speed, spin, axis **and** the push. The shared shift is there because
release point moves together across pitch types from game to game (correlation 0.75-0.90), while spin axis and movement do not
(0.1-0.3).

A stored bank of flights cannot represent days, so the browser now flies each pitch itself
(`flight.js`, RK4; within 0.002 in of Python). No pitch repeats, and the Sim files went from 5.4 MB to 0.2 MB
in total. One visit to Sim is one outing. The M7 at-bat check is unchanged, as it should be (189 of 231 inside, was 187):
the fix does not touch pitch choice, location or the hitter.

## Per pitcher (pitch detector, mean of three seeds)

| Sale | Ohtani | Misiorowski | Cease | Yamamoto | King | Sanchez | Schlittler |
|---|---|---|---|---|---|---|---|
| 0.53 | 0.48 | 0.60 | **0.68** | 0.62 | 0.61 | 0.54 | 0.58 |

## Still wrong, and limits

- **Cease (0.68), Yamamoto and King are still catchable**; their fold-to-fold AUC sd is 0.05-0.08, so the
  per-pitcher order is rough.
- **Day effects also make the detector's job noisier** (fewer independent samples when pitches
  cluster by game), so part of the drop from 0.69 to 0.58 may be lost power rather than more
  realism. The outing detector, which looks at days directly, is the fairer score there: 0.71 is
  far better than 0.98 and not yet 0.5.
- **What the outing detector still uses:** how *consistent* he is varies by day (spin axis and
  extension spread), and location has a small day effect. Sim has neither.
- **"Day" includes ballpark camera calibration**, which public data cannot separate from the pitcher.
- Location is still drawn separately from release and movement, and the previous-pitch group is the
  most useful single group now (0.59). Sim always plays the first time through the order.
- About 20-30 games per pitcher (14 for Ohtani), so day covariances are rough.
- The yardstick uses half the data per class, so it is somewhat noisier than the real test.
