// Driving-network input v1. ONLY the public observation enters this file.
// No route nodes, target identities, world coordinates or teacher debug state.
export const SPEC = Object.freeze({ version: 1, grid: 32, channels: 5, context: 8, frame: 22,
  outputs: 48, scales: [20, 40, 20], dt: 0.2 });
export const GRID_FEATURES = SPEC.grid ** 2 * SPEC.channels;
export const INPUTS = GRID_FEATURES + SPEC.context * SPEC.frame;
const COMMANDS = ["straight", "left", "right", "uturn", "arrive"];
const CONTROLS = ["signal", "stop", "roundabout"];
const CLASSES = ["masked", "free", "vehicle", "motorcycle", "pedestrian", "lane_dashed", "lane_solid", "traffic_light", "structure", "vegetation"];
const clip = (x, scale) => Math.max(-1, Math.min(1, Number.isFinite(x) ? x / scale : 0));

export class PolicyEncoder {
  reset() { this.context = []; }
  constructor() { this.reset(); }
  encode(obs) {
    const bev = obs.sensors.lidar_bev, light = obs.sensors.traffic_light, ego = obs.ego, nav = obs.nav;
    if (bev && (bev.grid.n !== 256 || bev.grid.cell_m !== 0.25 || bev.grid.half_m !== 32 ||
      bev.semantic.length !== 65536 || bev.occupancy.length !== 65536 || JSON.stringify(bev.classes) !== JSON.stringify(CLASSES)))
      throw new Error("policy input: incompatible BEV grid/classes");
    const x = new Float32Array(INPUTS), g = SPEC.grid ** 2;
    if (bev) {
      for (let y = 0; y < 256; y++) for (let col = 0; col < 256; col++) {
        const i = y * 256 + col, k = (y >> 3) * 32 + (col >> 3), occ = bev.occupancy[i], sem = bev.semantic[i];
        if (occ === 2) x[k] = 1;              // max pool preserves thin obstacle faces
        if (occ === 0) x[g + k] += 1 / 64;    // fraction without sensor evidence
        if (sem === 5) x[2 * g + k] = 1;
        if (sem === 6) x[3 * g + k] = 1;
        if (sem >= 2 && sem <= 4) x[4 * g + k] = 1;
      }
    } else x.fill(1, g, 2 * g);               // missing perception is unknown, never free
    const freshLight = light && light.age_s >= 0 && light.age_s <= 0.3 &&
      light.target_key === nav.next_control_key && light.confidence >= 0.985;
    const frame = [clip(ego.speed_mps, 20), clip(ego.accel_mps2, 8), clip(ego.steering, 1),
      clip(nav.distance_to_maneuver_m, 80), clip(nav.remaining_m, 500), clip(nav.speed_limit_mps, 25),
      clip(bev?.age_s ?? 1, 1), bev ? 1 : 0,
      ...COMMANDS.map((c) => +(nav.command === c)), ...CONTROLS.map((c) => +(nav.next_control === c)),
      ...["red", "amber", "green"].map((c) => +(freshLight && light.color === c)),
      +!freshLight, clip(ego.footprint_m[0], 3), clip(ego.footprint_m[1], 8)];
    this.context.push(frame);
    if (this.context.length > SPEC.context) this.context.shift();
    this.context.forEach((row, i) => x.set(row, GRID_FEATURES + (SPEC.context - this.context.length + i) * SPEC.frame));
    return x;
  }
}

export function actionTarget(action) {
  const y = new Float32Array(SPEC.outputs), n = action.trajectory.length;
  if (!n || action.speed_profile_mps?.length !== n) throw new Error("teacher target requires trajectory and speed");
  for (let i = 0; i < 16; i++) {
    const k = Math.min(i, n - 1), p = action.trajectory[k];
    y[3 * i] = p[0] / 20; y[3 * i + 1] = p[1] / 40;
    y[3 * i + 2] = action.speed_profile_mps[k] / 20;
  }
  if (![...y].every(Number.isFinite)) throw new Error("non-finite teacher target");
  return y;
}
