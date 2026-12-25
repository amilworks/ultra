/** The folders that the checks read and write. */
import { randomUUID } from "node:crypto";
import { mkdtempSync, rmSync } from "node:fs";
import os from "node:os";
import path from "node:path";

export const FRONTEND = path.resolve(import.meta.dirname, "../..");
export const ENGINE = path.resolve(FRONTEND, "../engine");
export const OUT = path.resolve(FRONTEND, "../.tmp/lens");
/** What is built for this run. Another one may go on at the same time. */
const BUILT = mkdtempSync(path.join(os.tmpdir(), "verify-lens-"));
process.on("exit", () => rmSync(BUILT, { recursive: true, maxRetries: 9 }));
export const SCENES = path.join(BUILT, "scenes");
/** The engine alone on a page. */
export const PAGE = path.join(BUILT, "page");
/** The whole app. */
export const APP = path.join(BUILT, "app");
/** The program with a window of Safari's engine. */
export const SAFARI = path.join(BUILT, "lens-safari");
/** The files that the mock server has to know. */
export const RECORDS_FILE = path.join(BUILT, "records.json");
/** A new file for what a browser says itself. */
export const newLog = () => path.join(BUILT, `browser-${randomUUID()}.txt`);
