// Pitch flight in the browser: gravity + drag + Magnus + a constant push, RK4. A port of
// src/pitchsim/physics.py `simulate` and face.py `aim_velocities` (parity-tested against both).
// Feet, seconds; x toward the catcher's right, y toward the pitcher, z up.
const G = 32.174, MASS_LB = 5.125 / 16, R_FT = 9.125 / (2 * Math.PI) / 12, AREA = Math.PI * R_FT ** 2;
const PLATE_Y = 17 / 12;
const DT = 0.005; // Python uses 1 ms; RK4 at 5 ms differs by < 0.01 in and divides the 50 ms knots

/** p: {release [x,y,z], speed_fps, spin_rpm, spin_axis_deg, push [x,z], cd, eff, rho}. Returns {s, T}: knots every knot_s. */
export function fly(p, v0, knot_s = 0.05) {
  const th = p.spin_axis_deg * Math.PI / 180, wx = Math.cos(th), wz = Math.sin(th); // spin_unit_vector
  const k = p.rho * AREA / (2 * MASS_LB), rw = R_FT * p.spin_rpm * p.eff * 2 * Math.PI / 60;
  const acc = ([x, y, z]) => {
    const v = Math.hypot(x, y, z), S = rw / v, m = k * (S / (0.4 + 2.32 * S)) * v, d = k * p.cd * v;
    // Magnus = m * (w x v), with w = (wx, 0, wz)
    return [-d * x - m * wz * y + p.push[0], -d * y + m * (wz * x - wx * z), -d * z + m * wx * y - G + p.push[1]];
  };
  const add = (a, b, h) => [a[0] + h * b[0], a[1] + h * b[1], a[2] + h * b[2]];
  const every = Math.round(knot_s / DT);
  let pos = p.release, v = v0;
  const s = [[...pos, ...v]];
  for (let n = 1; n < 400; n++) { // 2 s: a pitch takes about 0.4
    const a1 = acc(v), v2 = add(v, a1, DT / 2), a2 = acc(v2), v3 = add(v, a2, DT / 2), a3 = acc(v3), v4 = add(v, a3, DT), a4 = acc(v4);
    const mix = (a, b, c, d) => [0, 1, 2].map((i) => (a[i] + 2 * b[i] + 2 * c[i] + d[i]) / 6);
    const np = add(pos, mix(v, v2, v3, v4), DT), nv = add(v, mix(a1, a2, a3, a4), DT);
    if (np[1] <= PLATE_Y) {
      const f = (pos[1] - PLATE_Y) / (pos[1] - np[1]), lerp = (a, b) => a.map((q, i) => q + f * (b[i] - q));
      s.push([...lerp(pos, np), ...lerp(v, nv)]);
      return { s, T: (n - 1 + f) * DT };
    }
    pos = np; v = nv;
    if (n % every === 0) s.push([...pos, ...v]);
  }
  throw new Error("pitch did not reach the plate");
}

/** The flight that crosses the plate at target [x, z]: aim, see the miss, move the aim by it, repeat. */
export function flyTo(p, target) {
  const [rx, ry, rz] = p.release, run = ry - PLATE_Y, aim = [...target];
  for (let i = 0; i < 12; i++) {
    const d = [(aim[0] - rx) / run, -1, (aim[1] - rz) / run], q = p.speed_fps / Math.hypot(...d);
    const sim = fly(p, d.map((c) => c * q)), e = sim.s.at(-1), mx = e[0] - target[0], mz = e[2] - target[1];
    if (Math.hypot(mx, mz) < 1e-5) return sim;
    aim[0] -= mx; aim[1] -= mz;
  }
  throw new Error("pitch could not be aimed");
}
