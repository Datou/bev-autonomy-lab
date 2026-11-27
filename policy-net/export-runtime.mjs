import { readFileSync, mkdirSync, writeFileSync } from "node:fs";
import { resolve, join } from "node:path";
import { createHash } from "node:crypto";
const source = resolve(process.argv[2]), out = resolve(process.argv[3]);
const bytes = readFileSync(source), model = JSON.parse(bytes);
const layers = model.layers.map(({ weight, bias }) => ({ weights: weight.length, biases: bias.length }));
const values = model.layers.flatMap(({ weight, bias }) => [...weight, ...bias]);
if (!values.every(Number.isFinite)) throw new Error("Non-finite checkpoint");
const weights = Buffer.alloc(values.length * 4);
values.forEach((v, i) => weights.writeFloatLE(v, i * 4));
mkdirSync(out, { recursive: true });
writeFileSync(join(out, "weights.bin"), weights);
writeFileSync(join(out, "manifest.json"), JSON.stringify({ spec: model.spec, layers, trainingSeeds: model.trainingSeeds,
  actor: "constrained-neural-v1", experimental: true, rawStudentAccepted: false,
  sourceSha256: createHash("sha256").update(bytes).digest("hex"),
  weightsSha256: createHash("sha256").update(weights).digest("hex"), floats: values.length }, null, 2) + "\n");
console.log(JSON.stringify({ out, parameters: values.length, bytes: weights.length }));
