/** Builds what the checks need, except for the modules of the engine. */
import { spawn } from "node:child_process";
import path from "node:path";

import { build } from "vite";

import { APP, ENGINE, FRONTEND, PAGE, SAFARI, SCENES } from "./places.mjs";

/** Shows what the command has said if it fails. `isLoud` shows all of it at once. */
const run = (command, args, cwd, { isLoud = true } = {}) =>
  new Promise((resolve, reject) => {
    const [out, err] = isLoud ? ["ignore", "inherit"] : ["pipe", "pipe"];
    const child = spawn(command, args, { cwd, stdio: ["ignore", out, err] });
    // Before the folder that it writes to is removed.
    process.prependListener("exit", () => child.kill());
    const said = [];
    for (const stream of [child.stdout, child.stderr]) {
      stream?.on("data", (part) => said.push(part));
    }
    child.on("error", ({ code, message }) => {
      const isMissing = code === "ENOENT";
      reject(new Error(isMissing ? `${command} is not installed, or not in PATH` : message));
    });
    child.on("close", (code) => {
      const words = Buffer.concat(said).toString();
      if (code === 0) resolve();
      else reject(new Error(`${command} ${args[0]} ended with ${code}\n${words}`));
    });
  });

/** The page with the engine alone, and the scenes with their reference pictures. */
const buildPage = () => {
  process.env.HARNESS = "lens";
  process.env.HARNESS_OUT_DIR = PAGE;
  const configFile = path.join(FRONTEND, "vite.harness.config.ts");
  const example = ["run", "--quiet", "--release", "-p", "lens-testkit", "--example", "export"];
  return [
    build({ configFile, logLevel: "error" }),
    run("cargo", [...example, "--", SCENES], ENGINE),
  ];
};

/** The whole app, as `pnpm build` makes it. */
const buildApp = () => {
  const vite = path.join(FRONTEND, "node_modules/vite/bin/vite.js");
  const args = [vite, "build", "--outDir", APP, "--emptyOutDir"];
  return run(process.execPath, args, FRONTEND, { isLoud: false });
};

const buildSafari = () => {
  const source = path.join(import.meta.dirname, "safari.swift");
  return run("swiftc", ["-swift-version", "5", "-o", SAFARI, source], FRONTEND);
};

/** `parts` are those of the checks that will run, and `gpus` where. */
export const buildFor = (parts, gpus) =>
  Promise.all([
    ...(gpus.includes("safari") ? [buildSafari()] : []),
    run("cargo", ["xtask", "verify-wasm"], ENGINE).catch(() =>
      console.log("The checks go on with the modules as they are.\n"),
    ),
    ...(parts.includes("interface") ? [buildApp()] : []),
    ...(parts.some((part) => part !== "interface") ? buildPage() : []),
  ]);
