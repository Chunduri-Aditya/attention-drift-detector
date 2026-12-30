// Runs the live page's own script with a stand-in page and prints what a reader would see.
// Arguments: the page, the answer of /api/live, the sessions that are stored (newest first).
import { readFileSync } from "node:fs";

const [page, live, stored] = [process.argv[2], JSON.parse(process.argv[3]), JSON.parse(process.argv[4])];
const elements = {};
globalThis.document = {
  getElementById: id => (elements[id] ??= {
    innerHTML: "", textContent: "", className: "",
    classList: { add(name) { elements[id].className = `${elements[id].className} ${name}`.trim(); } },
  }),
};
globalThis.setInterval = () => 0;
globalThis.fetch = async url => ({
  json: async () => url === "/api/live" ? live : stored.slice(0, new URLSearchParams(url.split("?")[1]).get("limit") ?? 50),
});

(0, eval)(readFileSync(page, "utf8").match(/<script>([\s\S]*)<\/script>/)[1]);
await new Promise(done => setTimeout(done, 50));

const text = id => elements[id].textContent;
console.log(JSON.stringify({
  status: text("status-label"), state: text("state-pill"), stateClass: elements["state-pill"].className,
  note: text("conf-label"), focus: text("focus-val"), focusClass: elements["focus-val"].className,
  trend: [...elements["trend-chart"].innerHTML.matchAll(/<title>(.*?)<\/title>/g)].map(found => found[1]),
}));
