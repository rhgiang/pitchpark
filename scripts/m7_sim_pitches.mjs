// Throw Sim pitches from face JSONs with the SHIPPED engine, for scripts/m7_realism.py.
//   node scripts/m7_sim_pitches.mjs jobs.json out.json
// jobs: [{face: path, seed, abs: [{game_pk, at_bat, stand, tto}]}] -> rows, one array per pitch
// (COLS order). A game_pk is one outing.
import { readFileSync, writeFileSync } from "node:fs";
import { rng, newAtBat, newOuting, throwPitch } from "../web/src/face/engine.js";

export const COLS = ["job", "game_pk", "at_bat", "pitch_number", "balls", "strikes", "stand", "pitch_type",
  "release_speed", "release_spin_rate", "spin_axis", "release_extension", "release_pos_x", "release_pos_z",
  "x_ft", "z_ft", "result", "v0x", "v0y", "v0z", "v1x", "v1y", "v1z", "T"];
const [jobsPath, outPath] = process.argv.slice(2);
const rows = [];
JSON.parse(readFileSync(jobsPath)).forEach((job, j) => {
  const face = JSON.parse(readFileSync(job.face)), r = rng(job.seed), days = {};
  for (const a of job.abs) {
    let ab = newAtBat(face, { stand: a.stand, batter: "avg", tto: a.tto, day: (days[a.game_pk] ??= newOuting(face, r)) });
    while (!ab.event) {
      const { ab: next, pitch: p } = throwPitch(face, ab, r);
      const s0 = p.sim.s[0], s1 = p.sim.s.at(-1);
      rows.push([j, a.game_pk, a.at_bat, p.pitch_number, p.balls, p.strikes, a.stand, p.pitch_type,
        p.speed_mph, p.spin_rpm, p.spin_axis_deg, p.extension_ft, p.release[0], p.release[2],
        p.plate_sim[0], p.plate_sim[1], p.outcome, ...s0.slice(3), ...s1.slice(3), p.sim.T]);
      ab = next;
    }
  }
});
writeFileSync(outPath, JSON.stringify({ cols: COLS, rows }));
