// Copies the one Python file into the package before `npm pack` / `npm publish`,
// and refuses to pack if the npm and Python versions disagree.
"use strict";
const fs = require("node:fs");
const path = require("node:path");

const root = path.join(__dirname, "..");
const source = path.join(root, "..", "skills", "yt-ingest", "scripts", "yt_ingest.py");
const text = fs.readFileSync(source, "utf8");
const pyVersion = /^VERSION = "([^"]+)"/m.exec(text)[1];
const npmVersion = require(path.join(root, "package.json")).version;
if (pyVersion !== npmVersion) {
  console.error(`version mismatch: package.json ${npmVersion}, yt_ingest.py ${pyVersion}`);
  process.exit(1);
}
fs.mkdirSync(path.join(root, "py"), { recursive: true });
fs.writeFileSync(path.join(root, "py", "yt_ingest.py"), text);
console.log(`bundled yt_ingest.py ${pyVersion}`);
