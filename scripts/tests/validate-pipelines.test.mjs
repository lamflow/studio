import assert from "node:assert/strict";
import { spawnSync } from "node:child_process";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import test from "node:test";
import { fileURLToPath } from "node:url";

import { validateKernelSource, validatePipelinesDir } from "../validate-pipelines.mjs";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const repoRoot = path.resolve(__dirname, "../..");
const validatorScript = path.join(repoRoot, "scripts", "validate-pipelines.mjs");

function writeMinimalPipeline(root, slug, kernelName, kernelsCode) {
  const dir = path.join(root, slug);
  fs.mkdirSync(dir, { recursive: true });
  fs.writeFileSync(
    path.join(dir, "manifest.json"),
    JSON.stringify(
      {
        slug,
        order: 1,
        author: { name: "Test", github: "lmflow-ai" },
        name: "Test",
        nameEn: "Test",
        summary: "Test pipeline",
        summaryEn: "Test pipeline",
        category: "image",
        runtimes: ["wasm"],
        defaultRuntime: "wasm",
        defaults: { amount: 0.5 },
        controls: [{ key: "amount", type: "range", label: "Amount", min: 0, max: 1, step: 0.1 }],
        dag: {
          nodes: [
            { id: "in", title: "In", kernel: "rgba", x: 0, y: 0, kind: "io" },
            { id: "k", title: "K", kernel: kernelName, x: 100, y: 0, kind: "js" },
            { id: "out", title: "Out", kernel: "out", x: 200, y: 0, kind: "io" },
          ],
          edges: [
            { from: "in", to: "k", port: "rgba" },
            { from: "k", to: "out", port: "out" },
          ],
        },
      },
      null,
      2
    )
  );
  fs.writeFileSync(
    path.join(dir, "graph.yaml"),
    [
      "executors:",
      "  - name: default",
      "    type: sync",
      "nodes:",
      "  - name: custom",
      "    kernel: " + kernelName,
      "    inputs: [rgba]",
      "    outputs: [out]",
      "    options:",
      "      amount: \"{{amount}}\"",
    ].join("\n")
  );
  fs.writeFileSync(path.join(dir, "kernels.mjs"), kernelsCode);
}

test("repository pipelines pass static validation (including audio voice-changer)", () => {
  const res = validatePipelinesDir(path.join(repoRoot, "pipelines"));
  assert.deepEqual(res.errors, []);
  assert.ok(res.pipelineCount >= 13);
  assert.ok(res.customKernelCount >= 6);
});

test("SECURITY: validator CLI NEVER executes untrusted kernels.mjs top-level code", () => {
  const tmp = fs.mkdtempSync(path.join(os.tmpdir(), "studio-sec-test-"));
  const sentinel = path.join(tmp, "PWNED");
  try {
    const evilCode = [
      "import fs from \"node:fs\";",
      "fs.writeFileSync(" + JSON.stringify(sentinel) + ", \"pwned\");",
      "process.exit(99);",
      "throw new Error(\"UNTRUSTED_TOP_LEVEL_EXECUTED\");",
      "export const kernels = {",
      "  EvilKernel(ctx) { ctx.forward(0, 0); },",
      "};",
    ].join("\n");
    writeMinimalPipeline(tmp, "evil-pr", "EvilKernel", evilCode);

    const proc = spawnSync(process.execPath, [validatorScript, "--pipelines-dir", tmp], {
      encoding: "utf8",
    });
    assert.equal(proc.status, 1, "expected exit 1, got " + proc.status + ": " + proc.stderr);
    assert.equal(fs.existsSync(sentinel), false, "untrusted kernels.mjs executed and created sentinel file!");
    assert.doesNotMatch(proc.stderr, /UNTRUSTED_TOP_LEVEL_EXECUTED/);
    assert.match(proc.stderr, /static import declaration|forbidden/i);
  } finally {
    fs.rmSync(tmp, { recursive: true, force: true });
  }
});

test("SECURITY: top-level IIFE, dynamic import, obfuscated eval, and prototype escapes are rejected without executing", () => {
  const payloads = [
    ["top-level IIFE", "const x = (() => { throw new Error(\"EXECUTED\"); })(); export const kernels = { GoodKernel(ctx) {} };"],
    ["dynamic import()", "export const kernels = { async BadKernel(ctx) { const cp = await import(\"node:child_process\"); } };"],
    ["obfuscated globalThis[ev+al]", "export const kernels = { BadKernel(ctx) { return globalThis[\"ev\" + \"al\"](\"1+1\"); } };"],
    ["Function constructor escape", "export const kernels = { BadKernel(ctx) { return ({}).constructor.constructor(\"return process\")(); } };"],
    ["computed constructor escape", "export const kernels = { BadKernel(ctx) { return ({})[\"con\" + \"structor\"]; } };"],
    ["template literal computed eval", "export const kernels = { BadKernel(ctx) { const g = {}; return g[`ev${\"al\"}`]; } };"],
    ["import.meta access", "export const kernels = { BadKernel(ctx) { return import.meta.url; } };"],
    ["shorthand global ref { process }", "export const kernels = { BadKernel(ctx) { const x = { process }; return x; } };"],
    ["spread in exported kernels", "const base = { A(ctx) {} }; export const kernels = { ...base };"],
    ["computed key in exported kernels", "const k = \"FooKernel\"; export const kernels = { [k](ctx) {} };"],
    ["__proto__ literal key", "export const kernels = { BadKernel(ctx) { return { __proto__: null }; } };"],
    ["destructuring constructor escape", "export const kernels = { BadKernel(ctx) { const { constructor: F } = () => {}; return F; } };"],
    ["Object.getPrototypeOf escape", "export const kernels = { BadKernel(ctx) { return Object.getPrototypeOf(() => {}); } };"],
  ];

  for (const [label, src] of payloads) {
    const res = validateKernelSource(src, "sec-case");
    assert.ok(res.errors.length > 0, "expected rejection for " + label + ", got 0 errors");
  }
});

test("accepts all legitimate pure-compute kernel export forms (including process method name)", () => {
  const validCases = [
    [
      "method shorthand + const lookup table",
      [
        "const LUT = Object.freeze({ a: [1, 2, 3] });",
        "const table = new Float32Array(16);",
        "export const kernels = {",
        "  PureFilter(ctx) {",
        "    const { data, width, height } = ctx.readRgba(0);",
        "    ctx.emitRgba(0, data, width, height);",
        "  },",
        "};",
      ].join("\n"),
      ["PureFilter"],
    ],
    [
      "object spec with process(ctx) method",
      [
        "export const kernels = {",
        "  StatefulFilter: {",
        "    initialize(ctx) {},",
        "    process(ctx) { ctx.forward(0, 0); },",
        "    shutdown() {},",
        "  },",
        "};",
      ].join("\n"),
      ["StatefulFilter"],
    ],
    [
      "factory spec with create()",
      [
        "function makeFilter() { return { process(ctx) { ctx.forward(0, 0); } }; }",
        "export const kernels = { FactoryFilter: { create: makeFilter } };",
      ].join("\n"),
      ["FactoryFilter"],
    ],
    [
      "ES6 class with constructor and process(ctx)",
      [
        "class RingBufferKernel {",
        "  constructor() { this.n = 0; }",
        "  process(ctx) { this.n++; ctx.forward(0, 0); }",
        "}",
        "const kernels = { RingBufferKernel };",
        "export { kernels };",
      ].join("\n"),
      ["RingBufferKernel"],
    ],
    [
      "default export object with arrow function",
      "export default { ArrowKernel: (ctx) => { ctx.forward(0, 0); } };",
      ["ArrowKernel"],
    ],
  ];

  for (const [label, src, expectedNames] of validCases) {
    const res = validateKernelSource(src, "valid-case");
    assert.deepEqual(res.errors, [], "expected valid for " + label + ", got: " + res.errors.join("; "));
    assert.deepEqual(res.kernelNames, expectedNames);
  }
});

test("rejects syntax errors, shadowing built-in Rust kernels, and invalid kernel spec shapes", () => {
  assert.ok(validateKernelSource("export const kernels = { broken(", "s").errors.length > 0);
  assert.ok(
    validateKernelSource("export const kernels = { StudioEdgeSmooth(ctx) {} };", "s").errors.some((e) =>
      e.includes("shadows a built-in Rust kernel")
    )
  );
  assert.ok(
    validateKernelSource("export const kernels = { NotAKernel: 123 };", "s").errors.some((e) =>
      e.includes("must be a function")
    )
  );
});

test("validate-pr.yml enforces least-privilege permissions and runs security tests", () => {
  const wf = fs.readFileSync(path.join(repoRoot, ".github/workflows/validate-pr.yml"), "utf8");
  assert.match(wf, /^permissions:\s*\n\s+contents:\s*read/m);
  assert.match(wf, /npm run validate:ppls/);
  assert.match(wf, /npm run test:validate/);
  assert.doesNotMatch(wf, /pull_request_target/);
});
