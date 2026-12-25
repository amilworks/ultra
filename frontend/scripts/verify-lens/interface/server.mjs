/** The server of the whole app: what Vite has built, the files of known content, and behind them
 * the project's mock server for everything that is not Lens. */
import { spawn } from "node:child_process";
import { randomBytes } from "node:crypto";
import fs from "node:fs/promises";
import http from "node:http";
import path from "node:path";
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

/** Answers for a file as the real server does. `part` is `viewer`, `lens` or a path in the store.
 * `changes` are for the answer about viewers. */
const answerFor = async ({ file, part, request, response }, changes) => {
  if (part === "viewer") {
    const info = await fetch(new URL(request.url, mock)).then((answer) => answer.json());
    const lens = { supported: true, format: "ome-zarr" };
    send(response, "application/json", JSON.stringify({ ...info, lens, ...changes }));
  } else if (part === "lens") {
    const { searchParams } = new URL(request.url, "http://localhost");
    send(response, "application/json", file.document(searchParams.get("semantics")));
  } else {
    const kept = "private, max-age=604800, immutable";
    send(response, "application/octet-stream", file.chunk(part), kept);
  }
};

const PARTS = /^\/v2\/uploads\/([^/]+)\/(?:(viewer|lens)|lens\/store\/[^/]+\/(.+))$/;

/** An answer for one: that of a server that has this status instead of the samples of some channels. */
export const loseChannels =
  (channels, status) =>
  ({ part, response, give }) => {
    const [, samples = ""] = part.split("/c/");
    const isLost = channels.includes(Number(samples.split("/")[1]));
    return isLost ? response.writeHead(status).end() : give();
  };

/** A server for one check. `answer({ file, part, request, response, give })` decides what becomes
 * of a request for a file of ours. */
export const serveApp = async (answer) => {
  const server = http.createServer(async (request, response) => {
    const { pathname } = new URL(request.url, "http://localhost");
    const [, id, what, inStore] = PARTS.exec(pathname) ?? [];
    const file = FILES.find((one) => one.id === id);
    const part = what ?? inStore;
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
