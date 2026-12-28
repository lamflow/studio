import { copyFile, mkdir } from "node:fs/promises";
import { dirname, resolve } from "node:path";
import { fileURLToPath } from "node:url";

const root = resolve(dirname(fileURLToPath(import.meta.url)), "..");
const source = resolve(root, "node_modules/onnxruntime-web/dist");
const target = resolve(root, "web/public/ort");

const files = [
  "ort-wasm-simd-threaded.jsep.mjs",
  "ort-wasm-simd-threaded.jsep.wasm",
  "ort-wasm-simd-threaded.asyncify.mjs",
  "ort-wasm-simd-threaded.asyncify.wasm",
];

await mkdir(target, { recursive: true });
await Promise.all(
  files.map((name) => copyFile(resolve(source, name), resolve(target, name)))
);
console.log("[studio] Synced " + files.length + " single-threaded ORT assets -> web/public/ort/");
