/** The server of the page with the engine alone, and of the files that it opens. */
import fs from "node:fs/promises";
import http from "node:http";
import path from "node:path";

import { PAGE } from "./places.mjs";

/** What browsers can open, by address: a `document` and the chunks of its store. With `answer`
 * a file decides itself what becomes of a request. */
const files = new Map();

/** Puts a file on the server and returns its address. */
export const publish = (file) => {
  const address = `/files/${files.size}/lens`;
  files.set(address, file);
  return address;
};

const TYPES = { ".html": "text/html", ".js": "text/javascript", ".wasm": "application/wasm" };

export const server = http.createServer(async ({ url }, response) => {
  const send = (body, type = "application/octet-stream") => {
    const headers = { "Content-Type": type, "Content-Length": body.length };
    response.writeHead(200, { ...headers, "Cache-Control": "no-store" }).end(body);
  };
  const [, address, inStore] = /^(\/files\/\d+\/lens)(?:\/store\/[^/]+\/(.+))?$/.exec(url) ?? [];
  const file = files.get(address);
  if (!file) {
    const { pathname } = new URL(url, "http://localhost");
    const asset = pathname === "/" ? "/lens-harness.html" : pathname;
    const body = await fs.readFile(path.join(PAGE, asset)).catch(() => null);
    if (body) send(body, TYPES[path.extname(asset)]);
    else response.writeHead(404).end();
    return;
  }
  const give = async () => {
    const chunk = await file.chunk(inStore);
    if (chunk) send(chunk);
    else response.writeHead(404, { "X-Ultra-Lens": "absent" }).end();
  };
  if (!inStore) send(await file.document(), "application/json");
  else if (file.answer) await file.answer({ path: inStore, response, give });
  else await give();
});
