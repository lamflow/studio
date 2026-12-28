/**
 * Normalize the result of CPU/GPU model preprocessing for inference call sites.
 *
 * Keeping this mapping in one tested helper prevents CPU sessions from receiving
 * undefined tensor data when the prepared payload uses the canonical `data` key.
 */
export function unpackPreparedModelInput(prepared) {
  return {
    preMs: prepared.ms,
    inputTensorData: prepared.data,
    inputShape: prepared.shape,
    inputGpu: prepared.gpuInput,
    preBackend: prepared.backend,
  };
}
