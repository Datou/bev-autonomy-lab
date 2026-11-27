import { INPUTS, SPEC, PolicyEncoder } from "./encode.js";

// Plain dense layers exported by train.py. CPU inference frees the 4090 for
// rendering and fusion; Python is needed only for training, not online driving.
export function forward(model, input) {
  if (JSON.stringify(model.spec) !== JSON.stringify(SPEC) || input.length !== INPUTS)
    throw new Error("policy checkpoint/input version mismatch");
  let x = input;
  for (let k = 0; k < model.layers.length; k++) {
    const { weight, bias } = model.layers[k], y = new Float32Array(bias.length);
    if (weight.length !== x.length * y.length) throw new Error("policy layer dimensions");
    for (let j = 0; j < y.length; j++) {
      let sum = bias[j], offset = j * x.length;
      for (let i = 0; i < x.length; i++) sum += x[i] * weight[offset + i];
      y[j] = k < model.layers.length - 1 ? Math.max(0, sum) : sum;
    }
    x = y;
  }
  if (x.length !== SPEC.outputs || ![...x].every(Number.isFinite)) throw new Error("invalid policy output");
  return x;
}

export function decodeAction(output) {
  if (output.length !== SPEC.outputs || ![...output].every(Number.isFinite)) throw new Error("invalid policy output");
  const trajectory = [], speeds = [];
  for (let i = 0; i < 16; i++) {
    trajectory.push([Math.max(-20, Math.min(20, output[3 * i] * 20)),
      Math.max(i ? trajectory[i - 1][1] : 0, Math.min(100, output[3 * i + 1] * 40))]);
    speeds.push(Math.max(0, Math.min(25, output[3 * i + 2] * 20)));
  }
  return { protocol_version: 1, trajectory, speed_profile_mps: speeds };
}

export class NeuralPolicy {
  constructor(model) { this.model = model; this.encoder = new PolicyEncoder(); }
  reset() { this.encoder.reset(); }
  act(obs) { return decodeAction(forward(this.model, this.encoder.encode(obs))); }
}
