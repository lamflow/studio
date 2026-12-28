import test from "node:test";
import assert from "node:assert/strict";

import { unpackPreparedModelInput } from "../../web/src/model-input.js";

test("unpackPreparedModelInput maps CPU tensor data and shape", () => {
  const data = new Float32Array([0.25, -0.5, 0.75]);
  const shape = [1, 3, 1, 1];
  const unpacked = unpackPreparedModelInput({
    data,
    shape,
    ms: 1.25,
    gpuInput: null,
    backend: "cpu",
  });

  assert.equal(unpacked.preMs, 1.25);
  assert.equal(unpacked.inputTensorData, data);
  assert.equal(unpacked.inputShape, shape);
  assert.equal(unpacked.inputGpu, null);
  assert.equal(unpacked.preBackend, "cpu");
});

test("unpackPreparedModelInput preserves GPU buffer ownership metadata", () => {
  const gpuInput = { buffer: {}, shape: [1, 3, 2, 2], destroy() {} };
  const shape = gpuInput.shape;
  const unpacked = unpackPreparedModelInput({
    data: null,
    shape,
    ms: 0.5,
    gpuInput,
    backend: "webgpu",
  });

  assert.equal(unpacked.inputTensorData, null);
  assert.equal(unpacked.inputShape, shape);
  assert.equal(unpacked.inputGpu, gpuInput);
  assert.equal(unpacked.preBackend, "webgpu");
});
