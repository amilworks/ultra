import js from "@eslint/js";
import globals from "globals";
import reactHooks from "eslint-plugin-react-hooks";
import tseslint from "typescript-eslint";

export default tseslint.config(
  {
    ignores: [
      "dist/**",
      "node_modules/**",
      "*.d.ts",
      // Written by `cargo xtask build-wasm`.
      "src/lens/engine/wasm/**",
      "*.tsbuildinfo",
      "vite.config.js",
      "vite.config.d.ts",
    ],
  },
  js.configs.recommended,
  ...tseslint.configs.recommended,
  {
    files: ["src/**/*.{ts,tsx}", "scripts/**/*.mjs", "design-system/**/*.mjs", "*.config.{js,ts}"],
    languageOptions: {
      globals: {
        ...globals.browser,
        ...globals.node,
      },
    },
  },
  {
    files: ["src/**/*.{ts,tsx}"],
    plugins: {
      "react-hooks": reactHooks,
    },
    rules: {
      ...reactHooks.configs.recommended.rules,
      "react-hooks/set-state-in-effect": "warn",
      "react-hooks/preserve-manual-memoization": "warn",
      "react-hooks/refs": "warn",
      "react-hooks/purity": "warn",
      "@typescript-eslint/consistent-type-imports": [
        "error",
        {
          prefer: "type-imports",
        },
      ],
      "@typescript-eslint/no-explicit-any": "off",
      "no-console": "off",
      // Guard the icon bundle: a namespace/dynamic lucide import defeats
      // tree-shaking and would balloon vendor-ui by hundreds of kB. Use named
      // imports only (`import { Foo } from "lucide-react"`).
      "no-restricted-syntax": [
        "error",
        {
          selector:
            "ImportDeclaration[source.value='lucide-react'] ImportNamespaceSpecifier",
          message:
            "Import lucide icons by name (import { Foo } from 'lucide-react'); a namespace import defeats tree-shaking.",
        },
      ],
      "no-restricted-imports": [
        "error",
        {
          paths: [
            {
              name: "lucide-react/dynamicIconImports",
              message: "Do not use lucide dynamicIconImports — it bundles the full icon set.",
            },
          ],
        },
      ],
    },
  }
);
