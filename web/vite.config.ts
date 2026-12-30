import { readFileSync, writeFileSync } from "node:fs";
import { join, resolve } from "node:path";

import react from "@vitejs/plugin-react";
import { defineConfig, type Plugin } from "vite";
import { viteSingleFile } from "vite-plugin-singlefile";

// Two build modes:
//   * default — a normal deployable static app that fetches the report at runtime from
//     the FastAPI app (`/api/report`); `/api` is proxied to uvicorn in dev.
//   * BUILD_HTML=1 — a SELF-CONTAINED single `report.html` (JS + CSS inlined via
//     vite-plugin-singlefile) with the report inlined as `window.__BENCH__` from the
//     `BENCH_JSON` file, so it opens offline / deploys as one file (poe report_html).
const buildHtml = process.env.BUILD_HTML === "1";
const benchJson = process.env.BENCH_JSON;

/** Inject the benchmark results.json as `window.__BENCH__` into <head>. */
function inlineBench(jsonPath: string): Plugin {
  return {
    name: "inline-bench-report",
    transformIndexHtml(html) {
      // Read the file as text and escape `<` so a stray `</script>` in the
      // data can never close the tag.  We deliberately skip JSON.parse →
      // JSON.stringify: that round-trip (a) doubles peak heap on a ~44 MB
      // file and (b) crashes on non-RFC-8259 tokens like `Infinity` / `NaN`
      // that Python's json module can emit for float("inf") values.  The raw
      // file is already compact-enough JSON for the browser; no minification
      // is required here.
      const json = readFileSync(jsonPath, "utf-8").replace(/</g, "\\u003c");
      return html.replace(
        "</head>",
        `<script>window.__BENCH__=${json}</script>\n</head>`,
      );
    },
  };
}

/** Written by Vite (`build.license`) next to the page: every package in the bundle with its licence. */
const LICENSES = "licenses.json";
/** The build tools add a few helpers of their own to the page, which Vite does not list. */
const TOOL_LICENSES = { vite: "LICENSE.md", rolldown: "LICENSE" };
const FONT_LICENSES = ["OFL-ibm-plex-sans.txt", "OFL-jetbrains-mono.txt"];

/**
 * Put the licences of the bundled packages and fonts into the single-file report as a
 * `<script type="text/plain">`: minifying drops them, and the file is passed on alone.
 */
function inlineLicenses(): Plugin {
  let outDir = "";
  return {
    name: "inline-licenses",
    configResolved(config) {
      outDir = resolve(config.root, config.build.outDir);
    },
    closeBundle() {
      const packages: { name: string; version: string; identifier: string | null; text: string | null }[] =
        JSON.parse(readFileSync(join(outDir, LICENSES), "utf-8"));
      const missing = packages.filter((p) => !p.text).map((p) => p.name);
      if (packages.length === 0 || missing.length > 0) {
        throw new Error(`no licence text for: ${missing.join(", ") || "any bundled package"}`);
      }
      const texts = [
        ...packages.map((p) => `${p.name} ${p.version} (${p.identifier})\n\n${p.text}`),
        ...Object.entries(TOOL_LICENSES).map(([name, file]) => {
          const read = (path: string) => readFileSync(join("node_modules", name, path), "utf-8");
          // Vite's file goes on with the packages that only the tool itself holds.
          const own = read(file).split("# Licenses of bundled dependencies")[0].trim();
          return `${name} ${JSON.parse(read("package.json")).version} (MIT)\n\n${own}`;
        }),
        ...FONT_LICENSES.map((f) => readFileSync(join("src/style/fonts", f), "utf-8")),
      ];
      const notices = texts.join(`\n\n${"=".repeat(78)}\n\n`).replace(/<(?=[/!]|script)/gi, "< ");
      const page = join(outDir, "index.html");
      const html = readFileSync(page, "utf-8");
      const end = html.lastIndexOf("</body>");
      if (end < 0) throw new Error("index.html has no </body>");
      const block = `<script type="text/plain" id="third-party-licenses">\n${notices}\n</script>\n`;
      writeFileSync(page, html.slice(0, end) + block + html.slice(end));
    },
  };
}

export default defineConfig({
  plugins: [
    react(),
    ...(buildHtml ? [viteSingleFile()] : []),
    ...(buildHtml && benchJson ? [inlineBench(benchJson)] : []),
    ...(buildHtml ? [inlineLicenses()] : []),
  ],
  server: {
    proxy: {
      "/api": "http://localhost:8000",
    },
  },
  build: {
    target: "es2022",
    chunkSizeWarningLimit: 100_000,
    license: { fileName: LICENSES },
    ...(buildHtml ? { outDir: "dist-html" } : {}),
  },
});
