/**
 * reportLicenses.test.ts
 *
 * Builds the single-file report and looks for the licences of what is inside it. The expected
 * texts are read from the installed packages and the font folder, not from the list of the build.
 */

import { execFileSync } from "node:child_process";
import { existsSync, mkdtempSync, readdirSync, readFileSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";

import { afterAll, beforeAll, describe, expect, it } from "vitest";

const WEB_ROOT = join(import.meta.dirname, "..", "..");
const FONTS = join(WEB_ROOT, "src", "style", "fonts");
const read = (...path: string[]) => readFileSync(join(WEB_ROOT, ...path), "utf-8");
const packages = Object.keys(JSON.parse(read("package.json")).dependencies);

const words = (text: string) => text.replace(/\s+/g, " ").trim();

let outDir = "";
let notices = "";

beforeAll(() => {
  outDir = mkdtempSync(join(tmpdir(), "report-licenses-"));
  execFileSync(process.execPath, ["node_modules/vite/bin/vite.js", "build", "--outDir", outDir, "--emptyOutDir"], {
    cwd: WEB_ROOT,
    env: {
      ...process.env,
      NODE_ENV: "production",
      BUILD_HTML: "1",
      BENCH_JSON: join(WEB_ROOT, "tests/e2e/fixtures/synth-bench-report.json"),
    },
    stdio: "pipe",
  });
  const page = readFileSync(join(outDir, "index.html"), "utf-8");
  const block = page.split('<script type="text/plain" id="third-party-licenses">')[1] ?? "";
  notices = words(block.split("</script>")[0]);
}, 120_000);

afterAll(() => rmSync(outDir, { recursive: true, force: true }));

describe("the built report carries the licences of what is inside it", () => {
  it.each(packages)("%s", (name) => {
    const { version } = JSON.parse(read("node_modules", name, "package.json"));
    const file = readdirSync(join(WEB_ROOT, "node_modules", name)).find((f) => /^licen[cs]e/i.test(f));
    expect(file).toBeDefined();
    expect(notices).toContain(`${name} ${version} (`);
    expect(notices).toContain(words(read("node_modules", name, file ?? "")));
  });

  it.each(["vite", "rolldown"])("the code that %s adds", (name) => {
    const { version } = JSON.parse(read("node_modules", name, "package.json"));
    expect(notices).toContain(`${name} ${version} (MIT)`);
    const file = readdirSync(join(WEB_ROOT, "node_modules", name)).find((f) => /^licen[cs]e/i.test(f));
    const holder = /Copyright \(c\) [^\n]+/.exec(read("node_modules", name, file ?? ""))?.[0];
    expect(holder).toBeDefined();
    expect(notices).toContain(words(holder ?? ""));
  });

  it("every font", () => {
    const families = new Set(
      readdirSync(FONTS)
        .filter((f) => f.endsWith(".woff2"))
        .map((f) => f.replace(/-\d+(-italic)?\.woff2$/, "")),
    );
    expect(families.size).toBeGreaterThan(0);
    for (const family of families) {
      const file = join(FONTS, `OFL-${family}.txt`);
      expect(existsSync(file), family).toBe(true);
      expect(notices).toContain(words(readFileSync(file, "utf-8")));
    }
  });
});
