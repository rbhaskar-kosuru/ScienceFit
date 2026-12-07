// Fails if any of the given strings (e.g. a fake API_SHARED_SECRET used for the build) appears in the
// browser bundle (.next/static). Usage: node scripts/check-bundle.mjs <string> [<string> ...]
import { readdirSync, readFileSync, statSync } from "node:fs";
import { join } from "node:path";

const needles = process.argv.slice(2).filter(Boolean);
const root = new URL("../.next/static", import.meta.url).pathname;

function files(dir) {
  return readdirSync(dir).flatMap((name) => {
    const path = join(dir, name);
    return statSync(path).isDirectory() ? files(path) : [path];
  });
}

if (needles.length === 0) {
  console.error("check-bundle: give at least one string to look for");
  process.exit(2);
}
const all = files(root);
const hits = all.filter((path) => needles.some((needle) => readFileSync(path, "latin1").includes(needle)));
if (hits.length > 0) {
  console.error(`check-bundle: found a server-only value in ${hits.length} browser file(s):\n${hits.join("\n")}`);
  process.exit(1);
}
console.log(`check-bundle: ${all.length} browser files checked, none holds the given values`);
