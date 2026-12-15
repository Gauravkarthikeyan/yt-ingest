#!/usr/bin/env node
// `npx yt-ingest` installs the skill into your coding agents (through the skills CLI).
// `npx yt-ingest <video> [options]` runs yt-ingest itself, which is one Python file.
"use strict";

const { spawnSync } = require("node:child_process");
const path = require("node:path");
const fs = require("node:fs");

const REPO = "Gauravkarthikeyan/yt-ingest";
const SKILLS_CLI = "skills@1"; // the Agent Skills installer (vercel-labs/skills), major version pinned
const SCRIPT = path.join(__dirname, "..", "py", "yt_ingest.py");

// What to do with these arguments: install the skill, or run the tool.
function route(args) {
  if (args.length === 0) return { action: "install", flags: [] };
  if (args[0] === "install") return { action: "install", flags: args.slice(1) };
  if (args[0] === "help" || args[0] === "-h" || args[0] === "--help") return { action: "help" };
  return { action: "run", args };
}

// A Python 3.9+ to run the script with: python3, then python, then the Windows launcher.
function findPython(spawn = spawnSync) {
  const candidates = [["python3"], ["python"], ["py", "-3"]];
  for (const [cmd, ...pre] of candidates) {
    const probe = spawn(cmd, [...pre, "-c", "import sys; print(sys.version_info >= (3, 9))"], { encoding: "utf8" });
    if (probe.status === 0 && probe.stdout.trim() === "True") return [cmd, ...pre];
  }
  return null;
}

function runPython(python, args) {
  const [cmd, ...pre] = python;
  const res = spawnSync(cmd, [...pre, SCRIPT, ...args], { stdio: "inherit" });
  return res.status ?? 1;
}

function install(flags) {
  const npx = process.platform === "win32" ? "npx.cmd" : "npx";
  console.log(`Installing the yt-ingest skill from github.com/${REPO} ...\n`);
  // Under `npx yt-ingest`, npm hands its own --package setting down to child processes;
  // drop it and name the installer package explicitly, or the inner npx runs the wrong thing.
  const env = { ...process.env };
  for (const key of Object.keys(env)) if (key.toLowerCase() === "npm_config_package") delete env[key];
  const res = spawnSync(npx, ["-y", `--package=${SKILLS_CLI}`, "--", "skills", "add", REPO, ...flags], {
    stdio: "inherit",
    env,
    shell: process.platform === "win32",
  });
  if (res.status !== 0) return res.status ?? 1;
  const python = findPython();
  console.log("");
  if (!python) {
    console.log("The skill needs Python 3.9 or newer, and none was found. Install it, then run `npx yt-ingest --check`.");
    return 0;
  }
  console.log("What's installed on this machine:\n");
  runPython(python, ["--check"]);
  return 0; // the skill is installed either way; --check already says what is missing
}

const HELP = `yt-ingest: let your coding agent watch a video

  npx yt-ingest                     install the skill into your coding agents
  npx yt-ingest install -g -y       same, global and without prompts (flags go to the skills CLI)
  npx yt-ingest <url|file> [opts]   watch a video now (needs python3 and ffmpeg)
  npx yt-ingest --check             what's installed and what each part turns on
  npx yt-ingest --help-tool         every option of the tool itself

https://github.com/${REPO}`;

function main(argv) {
  const r = route(argv);
  if (r.action === "help") {
    console.log(HELP);
    return 0;
  }
  if (r.action === "install") return install(r.flags);
  const python = findPython();
  if (!python) {
    console.error("yt-ingest needs Python 3.9 or newer: https://www.python.org/downloads/");
    return 1;
  }
  if (!fs.existsSync(SCRIPT)) {
    console.error(`yt-ingest: ${SCRIPT} is missing from this package. Reinstall it.`);
    return 1;
  }
  const args = r.args.map((a) => (a === "--help-tool" ? "--help" : a));
  return runPython(python, args);
}

if (require.main === module) process.exitCode = main(process.argv.slice(2));

module.exports = { route, findPython };
