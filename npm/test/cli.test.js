"use strict";
const test = require("node:test");
const assert = require("node:assert");
const { spawnSync } = require("node:child_process");
const path = require("node:path");
const { route, findPython } = require("../bin/yt-ingest.js");

const BIN = path.join(__dirname, "..", "bin", "yt-ingest.js");

test("no arguments installs the skill; install passes flags on", () => {
  assert.deepStrictEqual(route([]), { action: "install", flags: [] });
  assert.deepStrictEqual(route(["install", "-g", "-y"]), { action: "install", flags: ["-g", "-y"] });
});

test("anything else runs the tool", () => {
  assert.deepStrictEqual(route(["https://youtu.be/x", "--find", "auth"]), {
    action: "run",
    args: ["https://youtu.be/x", "--find", "auth"],
  });
  assert.deepStrictEqual(route(["--check"]), { action: "run", args: ["--check"] });
  assert.deepStrictEqual(route(["--help"]), { action: "help" });
});

test("finds the first Python that is 3.9 or newer", () => {
  const seen = [];
  const fake = (cmd) => {
    seen.push(cmd);
    if (cmd === "python3") return { status: 0, stdout: "False\n" }; // too old
    if (cmd === "python") return { status: 0, stdout: "True\n" };
    return { status: 1, stdout: "" };
  };
  assert.deepStrictEqual(findPython(fake), ["python"]);
  assert.deepStrictEqual(seen, ["python3", "python"]);
  assert.strictEqual(findPython(() => ({ status: 1, stdout: "" })), null);
});

test("runs the bundled script", () => {
  const bundle = spawnSync(process.execPath, [path.join(__dirname, "..", "scripts", "bundle.js")], { encoding: "utf8" });
  assert.strictEqual(bundle.status, 0, bundle.stderr);
  const version = require("../package.json").version;
  const res = spawnSync(process.execPath, [BIN, "--version"], { encoding: "utf8" });
  assert.strictEqual(res.status, 0, res.stderr);
  assert.strictEqual(res.stdout.trim(), `yt-ingest ${version}`);
});
