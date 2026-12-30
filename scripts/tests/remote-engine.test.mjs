import test from "node:test";
import assert from "node:assert/strict";
import http from "node:http";

import {
  STUDIO_CLIENT_PROTOCOL_MAJOR,
  STUDIO_CLIENT_PROTOCOL_SEMVER,
  negotiateProtocol,
  extractYamlKernelNames,
  formatKernelContractSummary,
  buildNativeKernelSnippet,
  checkPipelineRuntimeReadiness,
  extractNodeTimingsFromTrace,
  connectRemoteEngine,
  disconnectRemoteEngine,
  getRemoteEngineState,
  hasRemoteFeature,
  fetchRemoteKernels,
  fetchRemotePlugins,
  fetchRemoteJobs,
  checkRemoteConfig,
  fetchRemoteJobMetrics,
  fetchRemoteJobYaml,
  deleteRemoteUpload,
} from "../../web/src/remote-engine.js";

test("negotiateProtocol: accepts v1.1 runtime and extracts ABI, features, sandbox", () => {
  const res = negotiateProtocol(
    {
      ok: true,
      service: "lamflow-studio",
      protocol_version: 1,
      min_protocol_version: 1,
      max_protocol_version: 1,
      protocol_semver: "1.1.0",
      core_abi_version: 6,
      plugin_abi_version: 3,
      protocol_features: ["check_config", "check_config_dot", "kernel_contracts", "plugins", "job_metrics"],
    },
    {
      protocol_version: 1,
      min_protocol_version: 1,
      max_protocol_version: 1,
      protocol_semver: "1.1.0",
      core_abi_version: 6,
      plugin_abi_version: 3,
      host_features: ["kernel_hooks", "streaming_continue"],
      protocol_features: ["check_config", "check_config_dot", "kernel_contracts", "plugins", "job_metrics"],
      sandbox: { allow_host_paths: false },
    },
    "en"
  );
  assert.equal(res.ok, true);
  assert.equal(res.protocolMajor, STUDIO_CLIENT_PROTOCOL_MAJOR);
  assert.equal(res.clientProtocol, STUDIO_CLIENT_PROTOCOL_SEMVER);
  assert.equal(res.protocolSemver, "1.1.0");
  assert.equal(res.legacyV1, false);
  assert.equal(res.coreAbiVersion, 6);
  assert.equal(res.pluginAbiVersion, 3);
  assert.deepEqual(res.hostFeatures, ["kernel_hooks", "streaming_continue"]);
  assert.ok(res.protocolFeatures.includes("job_metrics"));
  assert.equal(res.sandbox.allow_host_paths, false);
});

test("negotiateProtocol: backward compatible with legacy v1.0 runtime", () => {
  const res = negotiateProtocol(
    { ok: true, service: "lamflow-studio", protocol_version: 1, version: "0.10.0" },
    { protocol_version: 1, version: "0.10.0", kernels: [{ name: "FileSource", language: "rust" }] },
    "en"
  );
  assert.equal(res.ok, true);
  assert.equal(res.legacyV1, true);
  assert.equal(res.protocolSemver, "1.0.0");
  assert.ok(res.protocolFeatures.includes("check_config"));
  assert.ok(!res.protocolFeatures.includes("job_metrics"));
});

test("negotiateProtocol: rejects incompatible major version and invalid service", () => {
  const badMajor = negotiateProtocol(
    {
      ok: true,
      service: "lamflow-studio",
      protocol_version: 2,
      min_protocol_version: 2,
      max_protocol_version: 2,
      protocol_semver: "2.0.0",
    },
    null,
    "en"
  );
  assert.equal(badMajor.ok, false);
  assert.match(badMajor.error, /v2\.\.v2/);

  const badService = negotiateProtocol({ ok: true, service: "other-http-server" }, null, "en");
  assert.equal(badService.ok, false);
});

test("extractYamlKernelNames & checkPipelineRuntimeReadiness detect missing kernels and incompatible plugins", () => {
  const yaml = [
    "# comment with kernel: IgnoredKernel",
    "nodes:",
    "  - name: src",
    "    kernel: VideoDecode",
    "  - name: fx",
    "    kernel: OnnxRun # inline comment",
    "  - name: sink",
    "    kernel: VideoEncode",
  ].join("\n");
  assert.deepEqual(extractYamlKernelNames(yaml), ["VideoDecode", "OnnxRun", "VideoEncode"]);

  const caps = {
    kernels: [
      { name: "VideoDecode", language: "cpp" },
      { name: "VideoEncode", language: "cpp" },
    ],
    plugins: [
      { name: "lamflow-onnx", version: "0.2.0", compatible: false, compatibility_error: "requires >= 9.0.0" },
    ],
  };
  const readiness = checkPipelineRuntimeReadiness(yaml, caps);
  assert.equal(readiness.ready, false);
  assert.equal(readiness.totalRequired, 3);
  assert.deepEqual(readiness.available, ["VideoDecode", "VideoEncode"]);
  assert.deepEqual(readiness.missing, ["OnnxRun"]);
  assert.equal(readiness.incompatiblePlugins.length, 1);
});

test("formatKernelContractSummary & buildNativeKernelSnippet use static contract ports", () => {
  const kernel = {
    name: "FileSource",
    language: "rust",
    contract: {
      status: "declared",
      inputs: [],
      outputs: [{ name: "values", type_name: "f64" }],
    },
  };
  assert.equal(formatKernelContractSummary(kernel), "in[∅] → out[values:f64]");
  const snippet = buildNativeKernelSnippet(kernel);
  assert.match(snippet, /name: file_source/);
  assert.match(snippet, /kernel: FileSource/);
  assert.match(snippet, /output_ports: \[values\]/);
});

test("extractNodeTimingsFromTrace aggregates per-node durations and wall time", () => {
  const trace = {
    traceEvents: [
      { ph: "X", name: "decode", ts: 1000, dur: 4500, args: { node: "decode" } },
      { ph: "X", name: "decode", ts: 6000, dur: 2500, args: { node: "decode" } },
      { ph: "X", name: "encode", ts: 9000, dur: 3000, args: { node: "encode" } },
      { ph: "M", name: "thread_name", args: { name: "worker-0" } },
    ],
  };
  const { timings, spanCount, wallMs } = extractNodeTimingsFromTrace(trace);
  assert.equal(spanCount, 3);
  assert.equal(timings.decode, 7);
  assert.equal(timings.encode, 3);
  assert.equal(wallMs, 11);
});

test("end-to-end protocol v1.1 HTTP client handshake, check-config DOT, plugins, metrics, yaml & upload delete", async () => {
  const seenHeaders = {};
  const server = http.createServer((req, res) => {
    const url = new URL(req.url, "http://127.0.0.1");
    seenHeaders[url.pathname] = req.headers;

    if (url.pathname === "/v1/health") {
      // Must NOT send custom client-protocol header on /v1/health (CORS simple request)
      assert.equal(req.headers["x-lamflow-client-protocol"], undefined);
      res.writeHead(200, { "Content-Type": "application/json" });
      res.end(
        JSON.stringify({
          ok: true,
          service: "lamflow-studio",
          protocol_version: 1,
          min_protocol_version: 1,
          max_protocol_version: 1,
          protocol_semver: "1.1.0",
          core_abi_version: 6,
          plugin_abi_version: 3,
          auth_required: true,
          protocol_features: [
            "check_config",
            "check_config_dot",
            "kernel_contracts",
            "plugins",
            "sse_last_event_id",
            "job_metrics",
            "job_yaml",
            "upload_delete",
          ],
        })
      );
      return;
    }

    if (req.headers.authorization !== "Bearer secret-tok") {
      res.writeHead(401, { "Content-Type": "application/json" });
      res.end(JSON.stringify({ ok: false, error: "unauthorized" }));
      return;
    }

    if (url.pathname === "/v1/capabilities") {
      res.writeHead(200, { "Content-Type": "application/json" });
      res.end(
        JSON.stringify({
          ok: true,
          version: "0.14.0",
          protocol_version: 1,
          min_protocol_version: 1,
          max_protocol_version: 1,
          protocol_semver: "1.1.0",
          core_abi_version: 6,
          plugin_abi_version: 3,
          host_features: ["kernel_hooks"],
          protocol_features: [
            "check_config",
            "check_config_dot",
            "kernel_contracts",
            "plugins",
            "sse_last_event_id",
            "job_metrics",
            "job_yaml",
            "upload_delete",
          ],
          sandbox: { allow_host_paths: false },
          os: "linux",
          arch: "x86_64",
          kernels: [
            {
              name: "FileSource",
              language: "rust",
              contract: { status: "declared", inputs: [], outputs: [{ name: "values" }] },
            },
          ],
          plugins: [{ name: "lamflow-onnx", version: "0.3.0", compatible: true, present: true, kernels: ["OnnxRun"] }],
          tools: { ffmpeg: true },
        })
      );
      return;
    }

    if (url.pathname === "/v1/kernels") {
      res.writeHead(200, { "Content-Type": "application/json" });
      res.end(JSON.stringify({ ok: true, contracts_included: url.searchParams.get("contracts") !== "0", kernels: [] }));
      return;
    }

    if (url.pathname === "/v1/plugins") {
      res.writeHead(200, { "Content-Type": "application/json" });
      res.end(JSON.stringify({ ok: true, plugins: [{ name: "lamflow-onnx", compatible: true }] }));
      return;
    }

    if (url.pathname === "/v1/jobs") {
      res.writeHead(200, { "Content-Type": "application/json" });
      res.end(JSON.stringify({ ok: true, jobs: [{ job_id: "job-1", status: "completed" }] }));
      return;
    }

    if (url.pathname === "/v1/check-config" && req.method === "POST") {
      let body = "";
      req.on("data", (c) => (body += c));
      req.on("end", () => {
        const parsed = JSON.parse(body);
        if (parsed.yaml === "INVALID") {
          res.writeHead(422, { "Content-Type": "application/json" });
          res.end(
            JSON.stringify({
              ok: false,
              diagnostics: [{ severity: "error", message: "unknown kernel Foo" }],
              sandbox: { allow_host_paths: false, ok: true, error: null },
            })
          );
          return;
        }
        assert.equal(parsed.include_dot, true);
        res.writeHead(200, { "Content-Type": "application/json" });
        res.end(
          JSON.stringify({
            ok: true,
            nodes: [{ name: "src", kernel: "FileSource" }],
            dot: "digraph lamflow { src; }",
            sandbox: { allow_host_paths: false, ok: true, error: null },
          })
        );
      });
      return;
    }

    if (url.pathname === "/v1/jobs/job-1/metrics") {
      res.writeHead(200, { "Content-Type": "text/plain; version=0.0.4" });
      res.end("lamflow_graph_steps_total 4\n");
      return;
    }

    if (url.pathname === "/v1/jobs/job-1/yaml") {
      res.writeHead(200, { "Content-Type": "application/x-yaml" });
      res.end("nodes: []\n");
      return;
    }

    if (url.pathname === "/v1/uploads/up-1" && req.method === "DELETE") {
      res.writeHead(200, { "Content-Type": "application/json" });
      res.end(JSON.stringify({ ok: true, upload_id: "up-1", deleted: true }));
      return;
    }

    res.writeHead(404);
    res.end();
  });

  await new Promise((resolve) => server.listen(0, "127.0.0.1", resolve));
  const { port } = server.address();
  const baseUrl = `http://127.0.0.1:${port}`;

  try {
    const caps = await connectRemoteEngine(baseUrl, "secret-tok");
    assert.equal(caps.version, "0.14.0");
    assert.equal(seenHeaders["/v1/capabilities"]["x-lamflow-client-protocol"], STUDIO_CLIENT_PROTOCOL_SEMVER);
    assert.equal(hasRemoteFeature("check_config_dot"), true);
    assert.equal(getRemoteEngineState().plugins.length, 1);

    const kernelsLight = await fetchRemoteKernels({ contracts: false });
    assert.equal(kernelsLight.contracts_included, false);

    const plugins = await fetchRemotePlugins();
    assert.equal(plugins.plugins.length, 1);

    const jobs = await fetchRemoteJobs();
    assert.equal(jobs.jobs[0].job_id, "job-1");

    const checked = await checkRemoteConfig("nodes: []", {}, { includeDot: true });
    assert.equal(checked.ok, true);
    assert.match(checked.dot, /digraph/);

    const checkedErr = await checkRemoteConfig("INVALID", {}, { includeDot: true });
    assert.equal(checkedErr.ok, false);
    assert.equal(checkedErr.diagnostics[0].message, "unknown kernel Foo");

    const metrics = await fetchRemoteJobMetrics("job-1");
    assert.match(metrics, /lamflow_graph_steps_total/);

    const yaml = await fetchRemoteJobYaml("job-1");
    assert.equal(yaml, "nodes: []\n");

    const deleted = await deleteRemoteUpload("up-1");
    assert.equal(deleted.deleted, true);
  } finally {
    disconnectRemoteEngine();
    server.close();
  }
});
