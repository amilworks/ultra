// Puts a .br and a .gz beside each file of the built page that gets smaller by it, so that web servers send
// them as they are. Usage: node scripts/compress-dist.mjs <directory>
import { readdir, readFile, writeFile } from "node:fs/promises";
import { join } from "node:path";
import { promisify } from "node:util";
import { brotliCompress, constants, gzip } from "node:zlib";

/** Pictures and fonts are packed already. */
const PACKS = /\.(js|css|html|svg|json|txt|map|webmanifest|wasm)$/;
/** Of so few bytes nobody notices half. */
const LEAST = 1024;

const ways = {
  br: (bytes) =>
    promisify(brotliCompress)(bytes, {
      params: {
        [constants.BROTLI_PARAM_QUALITY]: constants.BROTLI_MAX_QUALITY,
        [constants.BROTLI_PARAM_SIZE_HINT]: bytes.length,
      },
    }),
  gz: (bytes) => promisify(gzip)(bytes, { level: constants.Z_BEST_COMPRESSION }),
};

const compress = async (path, ending) => {
  const bytes = await readFile(path);
  if (bytes.length < LEAST) return false;
  const packed = await ways[ending](bytes);
  if (packed.length >= bytes.length) return false;
  await writeFile(`${path}.${ending}`, packed);
  return true;
};

const [, , directory] = process.argv;
if (!directory) throw new Error("Which directory?");
const entries = await readdir(directory, { recursive: true, withFileTypes: true });
const paths = entries
  .filter((entry) => entry.isFile() && PACKS.test(entry.name))
  .map((entry) => join(entry.parentPath, entry.name));
const written = await Promise.all(
  paths.flatMap((path) => Object.keys(ways).map((ending) => compress(path, ending))),
);
const count = written.filter(Boolean).length;
if (count === 0) throw new Error(`Nothing to compress in ${directory}.`);
console.log(`${count} compressed files in ${directory}`);
