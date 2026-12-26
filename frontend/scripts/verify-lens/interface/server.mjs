/** The server of the whole app: what Vite has built, the files of known content, and behind them
 * the project's mock server for everything that is not Lens. */
import { spawn } from "node:child_process";
import { randomBytes } from "node:crypto";
import fs from "node:fs/promises";
import http from "node:http";
import path from "node:path";
import { json } from "node:stream/consumers";
import { setTimeout as pause } from "node:timers/promises";

import { APP, FRONTEND, RECORDS_FILE } from "../places.mjs";
import { FILES, RECORDS } from "./files.mjs";

/** Where the mock server listens. */
let mock = "";

const freePort = async () => {
  const server = http.createServer();
  await new Promise((resolve) => server.listen(0, "127.0.0.1", resolve));
  const { port } = server.address();
  await new Promise((resolve) => server.close(resolve));
  return port;
};

/** Starts the mock server, and lets it know our files. */
export const startMock = async () => {
  await fs.writeFile(RECORDS_FILE, JSON.stringify(RECORDS));
  const nonce = randomBytes(32).toString("hex");
  const port = await freePort();
  const child = spawn(process.execPath, [path.join(FRONTEND, "scripts/mock-api.mjs")], {
    env: {
      ...process.env,
      MOCK_API_PORT: String(port),
      MOCK_RESOURCES: RECORDS_FILE,
      SMOKE_RUN_NONCE: nonce,
    },
    stdio: ["ignore", "ignore", "inherit"],
  });
  process.prependListener("exit", () => child.kill());
  mock = `http://127.0.0.1:${port}`;
  const end = performance.now() + 30_000;
  while (performance.now() < end && child.exitCode === null) {
    // Somebody else may have taken the port meanwhile. Only ours knows this word.
    const identity = await fetch(`${mock}/v1/smoke/identity`).then(
      (response) => response.json(),
      () => null,
    );
    if (identity?.nonce === nonce) return;
    await pause(50);
  }
  throw new Error("the mock server did not start");
};

const TYPES = {
  ".css": "text/css",
  ".html": "text/html",
  ".js": "text/javascript",
  ".svg": "image/svg+xml",
  ".wasm": "application/wasm",
  ".woff2": "font/woff2",
};

const askMock = (request, response) => {
  const { method, url, headers } = request;
  const onward = http.request(new URL(url, mock), { method, headers }, (answer) => {
    response.writeHead(answer.statusCode, answer.headers);
    answer.pipe(response);
  });
  onward.on("error", () => response.destroy());
  request.pipe(onward);
};

const send = (response, type, body, cache = "no-store") =>
  response.writeHead(200, { "Content-Type": type, "Cache-Control": cache }).end(body);

/** Answers for a file as the real server does. `part` is `viewer`, `lens`, `display` or a path in the store,
 * and `metadata` when somebody changes that. `changes` are for the answer about viewers. */
const answerFor = async ({ file, part, request, response }, changes) => {
  if (part === "viewer") {
    const info = await fetch(new URL(request.url, mock)).then((answer) => answer.json());
    const lens = { supported: true, format: file.format ?? "ome-zarr" };
    send(response, "application/json", JSON.stringify({ ...info, lens, ...changes }));
  } else if (part === "lens") {
    const { searchParams } = new URL(request.url, "http://localhost");
    const document = await file.document(searchParams.get("semantics"), searchParams.get("image"));
    send(response, "application/json", document);
  } else if (part === "metadata") {
    askMock(request, response);
  } else if (part === "display") {
    // Only a video is played as it is.
    if (file.whole) send(response, file.contentType, file.whole);
    else askMock(request, response);
  } else {
    const kept = "private, max-age=604800, immutable";
    const chunk = await file.chunk(part);
    if (chunk) send(response, "application/octet-stream", chunk, kept);
    else response.writeHead(404, { "X-Ultra-Lens": "absent", "Cache-Control": kept }).end();
  }
};

const PARTS = /^\/v2\/uploads\/([^/]+)\/(?:(viewer|lens|display)|lens\/store\/[^/]+\/(.+))$/;
const RESOURCE = /^\/v2\/resources\/([^/]+)$/;

/** An answer for one: that of a server that has this status instead of the samples of some channels. */
export const loseChannels =
  (channels, status) =>
  ({ part, response, give }) => {
    const [, samples = ""] = part.split("/c/");
    const isLost = channels.includes(Number(samples.split("/")[1]));
    return isLost ? response.writeHead(status).end() : give();
  };

/** The answers of a server that keeps thresholds with the files: `engine/docs/wire.md`, section 6.
 * Whoever asks may save them. */
export const keepMasks = () => {
  const kept = {};
  const key = "ultra_viewer_calibration_v1";
  const digest = "ab".repeat(32);
  return async ({ file, part, request, response, give }) => {
    const saved = (kept[file.id] ??= {});
    const answer = (status, body) =>
      response.writeHead(status, { "Content-Type": "application/json" }).end(JSON.stringify(body));
    if (part === "lens") {
      const { searchParams } = new URL(request.url, "http://localhost");
      const asked = ["semantics", "image"].map((name) => searchParams.get(name));
      const document = JSON.parse(file.document(...asked));
      document.ultra.masks = {
        source_sha256: digest,
        may_save: true,
        // Those of the first picture of a file, or of a whole plate. Others have a name.
        saved: Object.values(saved).filter(({ image }) => image === undefined),
      };
      return answer(200, document);
    }
    if (part !== "metadata") return give();
    const { selections } = (await json(request)).metadata[key];
    const entries = Object.entries(selections);
    const isLate = ([name, { expected_revision: seen }]) => seen !== (saved[name]?.revision ?? 0);
    if (entries.some(isLate)) return answer(409, { error: "somebody else was faster" });
    for (const [name, { expected_revision: seen, ...entry }] of entries) {
      saved[name] = { ...entry, revision: seen + 1 };
    }
    const metadata = { [key]: { version: 1, source_sha256: digest, selections: saved } };
    return answer(200, { resource: { file_id: file.id, metadata } });
  };
};

/** A server for one check. `answer({ file, part, request, response, give })` decides what becomes
 * of a request for a file of ours. */
export const serveApp = async (answer) => {
  const server = http.createServer(async (request, response) => {
    const { pathname } = new URL(request.url, "http://localhost");
    const [, id, what, inStore] = PARTS.exec(pathname) ?? [];
    const [, changed] = (request.method === "PATCH" && RESOURCE.exec(pathname)) || [];
    const file = FILES.find((one) => one.id === (id ?? changed));
    const part = what ?? inStore ?? (changed && "metadata");
    if (file && part) {
      const asked = { file, part, request, response };
      await answer({ ...asked, give: (changes) => answerFor(asked, changes) });
      return;
    }
    if (/^\/v\d\//.test(pathname)) {
      askMock(request, response);
      return;
    }
    const asset = pathname === "/" ? "/index.html" : pathname;
    const body = await fs.readFile(path.join(APP, asset)).catch(() => null);
    if (body) send(response, TYPES[path.extname(asset)] ?? "application/octet-stream", body);
    else response.writeHead(404).end();
  });
  await new Promise((resolve) => server.listen(0, "127.0.0.1", resolve));
  return server;
};
