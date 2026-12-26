/* Types for licenses.mjs, so vite.config.ts and the tests import it under `strict`.
   Keep in step with licenses.mjs. */
import type { Plugin } from "vite";

export declare const FILE: string;
export declare const OTHERS: Record<string, string[]>;
export declare const folderOf: (id: string, root: string) => string | null;
export declare const styles: (css: string) => string[];
export declare const notices: (folders: Iterable<string>, root: string) => string;
export declare const licenses: () => { worker: Plugin; page: Plugin };
