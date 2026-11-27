import assert from "node:assert/strict";
import { readFileSync, writeFileSync } from "node:fs";
import { forward, decodeAction } from "./network.js";
import { validateAction } from "../src/action.js";
const [modelPath, fixturePath, reportPath] = process.argv.slice(2);
const model = JSON.parse(readFileSync(modelPath, "utf8")), fixture = JSON.parse(readFileSync(fixturePath, "utf8"));
const input = Float32Array.from(fixture.input), prediction = forward(model, input);
const maxError = Math.max(...prediction.map((n, i) => Math.abs(n - fixture.output[i])));
assert(maxError < 1e-5, `PyTorch/JS mismatch: ${maxError}`);
assert.equal(validateAction(decodeAction(prediction)).status, "accepted");
const times = [];
for (let i = 0; i < 30; i++) { const t0 = performance.now(); forward(model, input); times.push(performance.now() - t0); }
times.sort((a, b) => a - b);
const report = { params: model.params, maxNormalizedError: maxError, jsP50Ms: times[15], jsP95Ms: times[28],
  deployment: model.acceptedForDeployment, actionValid: true };
if (reportPath) writeFileSync(reportPath, JSON.stringify(report, null, 2));
console.log(JSON.stringify(report));
