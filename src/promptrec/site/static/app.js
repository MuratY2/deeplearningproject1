// The demo page as four steps: write candidate prompts, render each once, race the best, result. One panel is shown
// at a time under the steps bar. Events come from one of two sources, drawn by the same code (handle): the live
// server (an EventSource on api/events/<job>) or a recorded run (api/recording, or the JSON inlined in a bundle
// file), replayed on timers at a chosen speed.
// Every address is relative to this page, so it works the same behind the public link. No outside requests.
"use strict";

const PROMPTS_DWELL_MS = 2500;      // the prompts stay on screen at least this long once they appear (any replay speed)
const JUST_RENDERED_MS = 1500;      // how long a tile is marked after it got a render
const DOTS_MAX = 8;                 // a tile draws one dot per render up to this many, then "x12"
const STRIP_MAX = 240;              // px: the pictures at the top of the race panel, at most
const STRIP_MIN = 150;              // px: and at least (the page scrolls rather than shrink them further)
const TILE_MIN = 104;               // px: a candidate's tile, at least
const BIG_MAX = 440;                // px: the before / after pictures of the result, at most
const BIG_MIN = 300;                // px: and at least; the prompt card goes under them when it does not fit beside
const CARD_MIN = 560;               // px: the narrowest prompt card next to the before / after pictures
const APIC_MIN = 240;               // px: the original next to the list of prompts, at least
const PROMPT_ROW = 70;              // px: one prompt of the list (three lines and the gap)

const $ = (id) => document.getElementById(id);
const BUNDLE = $("recording-data") !== null;            // the self-contained copy: no server at all
const FILES = BUNDLE ? JSON.parse($("recording-files").textContent) : null;
const MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"];
const PANEL_OF = { 1: "panel-a", 2: "panel-b", 3: "panel-b", 4: "panel-c" };

const page = {
  info: null,          // api/info (or the recording's info in a bundle)
  rec: null,           // the recording, or null
  run: null,           // what is drawn: see newRun
  replay: null,        // the Replay that feeds the run, if any
  source: null,        // the EventSource of a live run
  file: null,          // the chosen image
  ticker: null,        // the interval that updates the elapsed seconds
  newSeeds: 0,         // recorded renders on a new seed already played
  follow: true,        // the shown panel follows the running step
  shown: 1,            // the step whose panel is shown
  selected: null,      // the candidate whose renders are listed under the tiles
  selKey: "",
  dwellTimer: null,
  compareList: [],
  compareAt: -1,
};

// ---------------------------------------------------------------------------
// small helpers

const promptName = (c) => (c === null || c === undefined ? "a search prompt" : `prompt ${c + 1}`);
const f3 = (x) => (typeof x === "number" ? x.toFixed(3) : "…");
const picture = (u) => (FILES && Object.prototype.hasOwnProperty.call(FILES, u) ? FILES[u] : u);
const sleep = (ms) => new Promise((done) => setTimeout(done, ms));
const plural = (n, one, many) => `${n} ${n === 1 ? one : many}`;

function el(tag, cls, text) {
  const e = document.createElement(tag);
  if (cls) e.className = cls;
  if (text !== undefined) e.textContent = text;
  return e;
}

function setSrc(img, url) {
  const u = picture(url);
  if (img.getAttribute("src") !== u) img.src = u;
}

function dateText(iso) {
  const d = new Date(iso);
  return Number.isNaN(d.getTime()) ? iso : `${d.getUTCDate()} ${MONTHS[d.getUTCMonth()]} ${d.getUTCFullYear()}`;
}

function say(text, error = false) {
  $("status").textContent = text;
  $("status").classList.toggle("error", error);
  $("status").hidden = !text;
}

function runInfo() {
  return (page.run && page.run.info) || page.info || {};
}

function fitPrompt() {                          // the whole prompt, no inner scroll bar
  const box = $("prompt");
  box.style.height = "auto";
  box.style.height = `${box.scrollHeight + 2}px`;
}

// ---------------------------------------------------------------------------
// the run: state built from the events

function newRun(kind, info) {
  return {
    kind, info, renders: 0, k: 0, candidates: [], frames: [], byNumber: new Map(), extras: [], best: null,
    meanPick: null, final: null, result: null, finished: false, error: null, inputUrl: null, lanes: [], tiles: [],
    queued: null, begun: false, startedAt: null, promptsAt: null, promptsSecs: null, instant: false,
    clock: () => 0,
  };
}

function clearView() {
  for (const id of ["sheet", "lanes", "extras-frames", "tiles", "a-list", "sel-renders"]) $(id).replaceChildren();
  $("extras").hidden = true;
  for (const id of ["input", "best", "a-input", "b-input", "b-best"]) $(id).removeAttribute("src");
  $("prompt").value = "";
  $("prompt").readOnly = true;
  $("new-dl").hidden = true;
  $("details").open = false;
  page.selected = null; page.selKey = "";
  say("");
}

function handle(e) {
  const run = page.run;
  switch (e.type) {
    case "queued":
      run.begun = true; run.queued = e.position;
      break;
    case "started":
      run.begun = true; run.renders = e.renders; run.queued = null; run.startedAt = run.clock();
      break;
    case "waiting":
      run.waitingOther = true;
      break;
    case "candidates":
      run.candidates = e.candidates; run.k = e.k; run.renders = e.renders; run.waitingOther = false;
      run.promptsAt = performance.now();
      run.promptsSecs = run.startedAt === null ? null : run.clock() - run.startedAt;
      buildCandidates();
      break;
    case "render":
      addFrame(e);
      break;
    case "scores":
      e.numbers.forEach((n, i) => { const f = run.byNumber.get(n); if (f) f.score = e.scores[i]; });
      break;
    case "search_end":
      run.best = e.best; run.meanPick = e.mean_pick;
      break;
    case "final":
      run.final = e;
      break;
    case "result":
      run.result = e;
      if (e.input && e.input.url) run.inputUrl = e.input.url;
      run.extras = run.extras.filter((x) => x.kind !== "fresh");
      run.extras.unshift({ kind: "fresh", id: "extra-fresh", mark: "Fresh seed", prompt: e.fresh.prompt, seed: e.fresh.seed,
        score: e.fresh.score, url: e.fresh.url, title: "The returned prompt on a fresh seed" });
      $("prompt").value = e.prompt;
      $("prompt").readOnly = run.kind !== "live";
      say(run.kind === "live" ? `Done: ${e.renders} renders in ${Math.round(e.seconds)} s.` : "");
      finishRun();
      break;
    case "error":
      run.error = e.message;
      finishRun();
      break;
    default:
      break;
  }
  redraw();
  if (run.error) say(run.error, true);
}

function finishRun() {
  page.run.finished = true;
  if (page.source) { page.source.close(); page.source = null; }
  stopTicker();
  if (!BUNDLE) $("start").disabled = false;
  if (page.run.kind === "live") refreshInfo();
}

// ---------------------------------------------------------------------------
// the steps

function firstRound(run) {
  const n = run.candidates.length;
  return n ? Math.min(run.renders || n, n) : 0;
}

function stepStates() {
  const run = page.run;
  const idle = { state: "idle", status: "" };
  if (!run || !run.begun) return [idle, idle, idle, idle];
  const n = run.candidates.length, made = run.frames.length, first = firstRound(run);
  const extra = (run.renders || 0) - first;
  const out = [];
  // 1: candidate prompts
  if (n) out.push({ state: "done", status: plural(n, "prompt", "prompts") });
  else if (run.queued !== null && run.startedAt === null) {
    out.push({ state: "running", status: run.queued === 0 ? "Starting" : `Waiting in line: ${run.queued} before yours` });
  } else if (run.waitingOther) out.push({ state: "running", status: "Waiting for the demo's other page" });
  else out.push({ state: "running", status: `Writing… ${Math.floor(run.clock() - (run.startedAt || 0))} s` });
  // 2: one render per candidate
  if (!n) out.push(idle);
  else if (made >= first) out.push({ state: "done", status: plural(first, "picture", "pictures") });
  else out.push({ state: "running", status: made ? `Render ${made} of ${first}` : "Starting the renders" });
  // 3: the race
  if (!n) out.push(idle);
  else if (extra <= 0) out.push({ state: "skipped", status: `Not used with ${run.renders} renders` });
  else if (made >= run.renders || run.best) out.push({ state: "done", status: `${extra} more renders` });
  else if (made >= first) out.push({ state: "running", status: `Render ${made} of ${run.renders}` });
  else out.push(idle);
  // 4: the result
  if (run.result) out.push({ state: "done", status: `Closest picture ${f3(run.result.best.score)}` });
  else if (run.best || (n && made >= run.renders && run.renders)) out.push({ state: "running", status: "Rendering the result" });
  else out.push(idle);
  if (run.error) {
    const i = out.findIndex((s) => s.state === "running");
    if (i >= 0) out[i] = { state: "error", status: "Stopped" };
  }
  return out;
}

function runningStep(states) {
  const i = states.findIndex((s) => s.state === "running");
  return i >= 0 ? i + 1 : null;
}

function targetStep(states) {
  const run = page.run;
  if (!run || !run.begun) return 1;
  if (run.result) return 4;
  const r = runningStep(states);
  if (r === null) return run.frames.length ? 3 : 1;
  return r === 4 ? 3 : r;                               // the result panel only once there is a result
}

function choosePanel(states) {
  clearTimeout(page.dwellTimer);
  if (!page.follow) return;
  let step = targetStep(states);
  const run = page.run;
  if (PANEL_OF[step] !== "panel-a" && run && run.promptsAt !== null && !run.instant) {
    const left = PROMPTS_DWELL_MS - (performance.now() - run.promptsAt);
    if (left > 0) {
      step = 1;
      page.dwellTimer = setTimeout(redraw, left + 20);
    }
  }
  page.shown = step;
}

function clickStep(step) {
  const states = stepStates();
  const run = page.run;
  const live = run && run.begun && !run.finished;
  if (live && PANEL_OF[step] === PANEL_OF[targetStep(states)]) { page.follow = true; redraw(); return; }
  page.follow = false;
  page.shown = step;
  redraw();
}

function drawSteps(states) {
  const run = page.run;
  states.forEach((s, i) => {
    const b = $(`step-${i + 1}`);
    b.dataset.state = s.state;
    b.setAttribute("aria-selected", String(page.shown === i + 1));
    b.tabIndex = page.shown === i + 1 ? 0 : -1;
    $(`step-${i + 1}-status`).textContent = s.status || (s.state === "idle" ? "Not yet" : "");
  });
  const shownDesc = $(`step-${page.shown}`).querySelector(".step-desc").textContent;
  $("step-desc-line").textContent = `Step ${page.shown}: ${shownDesc}`;
  if (run && !run.finished && run.candidates.length === 0) {
    const secs = run.startedAt === null ? null : Math.floor(run.clock() - run.startedAt);
    $("a-elapsed").textContent = secs === null ? "" : `${secs} s so far.`;
  }
}

function showPanels() {
  const run = page.run;
  const empty = !run || (!run.begun && !page.rec);
  $("empty").hidden = !empty;
  for (const id of ["panel-a", "panel-b", "panel-c"]) $(id).hidden = empty || PANEL_OF[page.shown] !== id;
}

// ---------------------------------------------------------------------------
// panel A: candidate prompts

function buildCandidates() {
  const run = page.run;
  const list = $("a-list");
  list.replaceChildren();
  run.candidates.forEach((text, c) => {
    const li = el("li", "prompt-item");
    li.id = `prompt-${c + 1}`;
    const num = el("span", "prompt-num num", String(c + 1));
    const body = el("span", "prompt-text", text);
    const more = el("button", "expand");                // under the number: opens the whole prompt
    more.type = "button"; more.id = `prompt-${c + 1}-more`;
    more.hidden = true;
    more.setAttribute("aria-expanded", "false");
    more.setAttribute("aria-label", `Show the whole of prompt ${c + 1}`);
    more.title = "Show the whole prompt";
    more.innerHTML = '<svg viewBox="0 0 16 16" aria-hidden="true"><path d="M3 6l5 5 5-5" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"/></svg>';
    more.addEventListener("click", () => {
      const open = li.classList.toggle("expanded");
      more.setAttribute("aria-expanded", String(open));
      more.setAttribute("aria-label", `${open ? "Shorten" : "Show the whole of"} prompt ${c + 1}`);
      more.title = open ? "Show less" : "Show the whole prompt";
    });
    const side = el("span", "prompt-side");
    side.append(num, more);
    li.append(side, body);
    list.append(li);
  });
  buildTiles();
  buildLanes();
  requestAnimationFrame(markLongPrompts);
}

function markLongPrompts() {
  for (const li of $("a-list").children) {
    const t = li.querySelector(".prompt-text"), more = li.querySelector(".expand");
    if (!li.classList.contains("expanded")) more.hidden = t.scrollHeight <= t.clientHeight + 1;
  }
}

function drawPanelA() {
  const run = page.run;
  if (run.inputUrl) setSrc($("a-input"), run.inputUrl);
  $("a-wait").hidden = run.candidates.length > 0;
  if (!run.begun) $("a-wait").firstChild.textContent = "Nothing has run yet. ";
  else if (run.error && !run.candidates.length) $("a-wait").firstChild.textContent = "The run stopped before the prompts were written. ";
  else $("a-wait").firstChild.textContent = "The models are reading the image and writing prompts. ";
}

// ---------------------------------------------------------------------------
// panel B: the race

function addFrame(e) {
  const run = page.run;
  const f = { ...e, kind: "render", id: `frame-${e.number}`, dot: null };
  const b = el("button", "frame");
  b.type = "button"; b.id = f.id;
  const img = el("img");
  img.alt = `Render ${e.number}`;
  setSrc(img, e.thumb);
  f.cap = el("span", "frame-cap", "");
  b.append(img, f.cap);
  b.addEventListener("click", () => openCompare(f));
  f.el = b;
  $("sheet").append(b);
  run.frames.push(f);
  run.byNumber.set(e.number, f);
  const tile = e.candidate !== null && run.tiles[e.candidate];
  for (const t of run.tiles) t.el.classList.remove("just");     // only the latest render is marked
  if (tile && !run.instant) {
    tile.el.classList.add("just");
    clearTimeout(tile.justTimer);
    tile.justTimer = setTimeout(() => tile.el.classList.remove("just"), JUST_RENDERED_MS);
  }
}

function buildTiles() {
  const run = page.run;
  $("tiles").replaceChildren();
  run.tiles = run.candidates.map((text, c) => {
    const b = el("button", "tile");
    b.type = "button"; b.id = `tile-${c + 1}`;
    b.setAttribute("aria-pressed", "false");
    const pic = el("span", "tile-pic");
    const img = el("img");
    img.alt = `Best render of prompt ${c + 1}`;
    img.hidden = true;
    const wait = el("span", "tile-wait");
    wait.append(el("strong", "", String(c + 1)), el("span", "", text.split(/\s+/).slice(0, 6).join(" ") + "…"));
    const lead = el("span", "tile-lead", "Leading");
    lead.hidden = true;
    pic.append(img, wait, lead);
    const row = el("span", "tile-row");
    const num = el("span", "tile-num", `#${c + 1}`);
    const mean = el("span", "tile-mean num", "");
    const dots = el("span", "tile-dots");
    row.append(num, mean, dots);
    b.append(pic, row);
    b.addEventListener("click", () => { page.selected = page.selected === c ? null : c; page.selKey = ""; redraw(); });
    $("tiles").append(b);
    return { el: b, img, wait, lead, mean, dots, justTimer: null };
  });
}

function laneStats() {
  const run = page.run;
  const stats = run.candidates.map(() => ({ n: 0, scored: [], frames: [], mean: null, best: null }));
  for (const f of run.frames) {
    if (f.candidate === null || !stats[f.candidate]) continue;
    const s = stats[f.candidate];
    s.n += 1; s.frames.push(f);
    if (typeof f.score === "number") {
      s.scored.push(f);
      if (!s.best || f.score > s.best.score) s.best = f;
    }
  }
  for (const s of stats) {
    if (s.scored.length) s.mean = s.scored.reduce((a, f) => a + f.score, 0) / s.scored.length;
  }
  return stats;
}

function leaderOf(stats) {
  const run = page.run;
  if (run.meanPick) return run.meanPick.candidate;                     // the server names it at the end
  if (run.best && run.best.candidate !== null) return run.best.candidate;
  const min = (runInfo().method || {}).mean_pick_min_renders || 2;
  let lead = null, top = -Infinity;
  stats.forEach((s, c) => { if (s.scored.length >= min && s.mean > top) { top = s.mean; lead = c; } });
  if (lead !== null) return lead;
  stats.forEach((s, c) => { for (const f of s.scored) if (f.score > top) { top = f.score; lead = c; } });
  return lead;
}

function closestFrame() {
  const run = page.run;
  if (run.best) {
    const hit = run.frames.find((f) => f.prompt === run.best.prompt && f.seed === run.best.seed);
    if (hit) return hit;
  }
  let best = null;
  for (const f of run.frames) if (typeof f.score === "number" && (!best || f.score > best.score)) best = f;
  return best;
}

function drawPanelB(stats, lead, closest) {
  const run = page.run;
  if (run.inputUrl) setSrc($("b-input"), run.inputUrl);
  const end = run.result || run.final;
  let url = null, label = "Closest so far", score = "…";
  if (end) { url = end.best.url; label = "Closest picture"; score = f3(end.best.score); }
  else if (closest) { url = closest.thumb; score = f3(closest.score); }
  else if (run.frames.length) { url = run.frames[run.frames.length - 1].thumb; label = "First renders, not scored yet"; }
  $("b-label").textContent = label;
  $("b-score").textContent = score;
  $("b-best").hidden = url === null;
  $("b-best-empty").hidden = url !== null;
  if (url !== null) setSrc($("b-best"), url);
  const c = end ? (run.best ? run.best.candidate : null) : closest ? closest.candidate : null;
  $("b-best-cap").textContent = c === null || c === undefined ? label : `${label}: ${promptName(c)}`;
  $("b-note").textContent = run.candidates.length ? "" : "The renders start once the prompts are written.";
  $("b-note").hidden = Boolean(run.candidates.length);
  const done = run.finished || run.best;
  run.tiles.forEach((t, i) => {
    const s = stats[i];
    const shown = s.best || s.frames[s.frames.length - 1];
    t.img.hidden = !shown;
    t.wait.hidden = Boolean(shown);
    if (shown) setSrc(t.img, shown.thumb);
    if (!shown && done) t.wait.lastChild.textContent = "not rendered";
    t.el.classList.toggle("lead", i === lead);
    t.el.classList.toggle("none", !shown && Boolean(done));
    t.lead.hidden = i !== lead;
    t.el.setAttribute("aria-pressed", String(page.selected === i));
    t.mean.textContent = s.mean === null ? (s.n ? "…" : "") : s.mean.toFixed(3);
    const dots = s.n > DOTS_MAX ? [el("span", "dots-x", `x${s.n}`)] : Array.from({ length: s.n }, () => el("span", "dot-s"));
    if (t.dots.childElementCount !== dots.length || s.n > DOTS_MAX) t.dots.replaceChildren(...dots);
    t.el.setAttribute("aria-label", `Prompt ${i + 1}${i === lead ? ", leading" : ""}: ${plural(s.n, "render", "renders")}` +
      (s.mean === null ? "" : `, mean ${s.mean.toFixed(3)}`));
    t.el.title = run.candidates[i];
  });
  drawSelected(stats);
}

function drawSelected(stats) {
  const run = page.run, c = page.selected;
  const has = c !== null && c < run.candidates.length;
  $("sel-hint").hidden = has;
  $("sel-body").hidden = !has;
  if (!has) return;
  const s = stats[c];
  const key = `${c}:${s.n}:${s.scored.length}`;
  if (key === page.selKey) return;
  page.selKey = key;
  $("sel-title").textContent = `Prompt ${c + 1}: ${plural(s.n, "render", "renders")}` + (s.mean === null ? "" : `, mean ${s.mean.toFixed(3)}`);
  $("sel-prompt").textContent = run.candidates[c];
  const box = $("sel-renders");
  box.replaceChildren(...s.frames.map((f) => {
    const b = el("button", "thumb");
    b.type = "button"; b.id = `sel-${f.number}`;
    const img = el("img");
    img.alt = `Render ${f.number}`;
    setSrc(img, f.thumb);
    b.append(img, el("span", "thumb-cap", `Render ${f.number}: ${f3(f.score)}`));
    b.addEventListener("click", () => openCompare(f));
    return b;
  }));
  if (!s.frames.length) box.append(el("p", "note", "This prompt has no render yet."));
}

// the details: score chart and contact sheet

function buildLanes() {
  const run = page.run;
  $("lanes").replaceChildren();
  run.lanes = run.candidates.map((text, c) => {
    const li = el("li", "lane");
    li.id = `lane-${c + 1}`;
    const prompt = el("span", "lane-prompt", text);
    prompt.title = text;
    const track = el("span", "lane-track");
    const n = el("span", "lane-n num", "0");
    const mean = el("span", "lane-mean num", "");
    li.append(el("span", "lane-num num", String(c + 1)), prompt, track, n, mean);
    $("lanes").append(li);
    return { li, track, n, mean };
  });
}

function scale(frames) {
  const scores = frames.filter((f) => typeof f.score === "number").map((f) => f.score);
  if (!scores.length) return null;
  const lo = Math.floor((Math.min(...scores) - 0.005) * 100) / 100;
  let hi = Math.ceil((Math.max(...scores) + 0.005) * 100) / 100;
  if (Math.max(...scores) <= 1) hi = Math.min(hi, 1);       // a similarity is at most 1
  return { lo: hi - lo < 0.02 ? lo - 0.02 : lo, hi };
}

function drawDetails(stats, lead, closest) {
  const run = page.run;
  const sc = scale(run.frames);
  $("scale-lo").textContent = sc ? sc.lo.toFixed(2) : "";
  $("scale-hi").textContent = sc ? sc.hi.toFixed(2) : "";
  const min = (runInfo().method || {}).mean_pick_min_renders || 2;
  $("race-meta").textContent = run.candidates.length
    ? `One row per prompt, one dot per render at its score. The leading prompt (green) has the best mean of ${min} or more renders.`
    : "Nothing rendered yet.";
  run.lanes.forEach((lane, c) => {
    const s = stats[c];
    lane.li.classList.toggle("lead", c === lead);
    lane.n.textContent = String(s.n);
    lane.mean.textContent = s.mean === null ? "" : s.mean.toFixed(3);
  });
  for (const f of run.frames) {
    f.cap.textContent = `${f.number}. #${f.candidate === null ? "-" : f.candidate + 1}  ${f3(f.score)}`;
    f.el.classList.toggle("closest", f === closest);
    f.el.setAttribute("aria-label", `Render ${f.number}, ${promptName(f.candidate)}, seed index ${f.seed_index}, similarity ${f3(f.score)}`);
    if (typeof f.score !== "number" || f.candidate === null || !run.lanes[f.candidate]) continue;
    if (!f.dot) {
      const d = el("button", "dot");
      d.type = "button"; d.id = `dot-${f.number}`;
      const tip = `render ${f.number}, seed index ${f.seed_index}, ${f3(f.score)}`;
      d.dataset.tip = tip;
      d.setAttribute("aria-label", tip);
      d.addEventListener("click", () => openCompare(f));
      run.lanes[f.candidate].track.append(d);
      f.dot = d;
    }
    f.dot.style.setProperty("--x", String((f.score - sc.lo) / (sc.hi - sc.lo)));
  }
}

// ---------------------------------------------------------------------------
// panel C: the result

function drawPanelC(stats) {
  const run = page.run, r = run.result, info = runInfo();
  const live = run.kind === "live";
  $("c-wait").hidden = Boolean(r);
  $("c-left").hidden = !r;
  $("result").hidden = !r;
  if (run.inputUrl) setSrc($("input"), run.inputUrl);
  if (!r) {
    $("c-wait").textContent = run.error ? "The run stopped before the result." : "The result appears here when the race ends.";
    $("again").disabled = true; $("copy").disabled = true;
    return;
  }
  setSrc($("best"), r.best.url);
  $("c-score").textContent = f3(r.best.score);
  $("fig-hardware").textContent = info.hardware || "";
  $("fig-best").textContent = f3(r.best.score);
  $("fig-best-sub").textContent = `${promptName(run.best ? run.best.candidate : null)}, seed index ${r.best.seed_index}`;
  $("fig-fresh").textContent = f3(r.fresh.score);
  $("fig-fresh-sub").textContent = r.pick === "mean_pick" ? "best mean prompt" : "closest picture's prompt";
  $("fig-renders").textContent = String(r.renders);
  $("fig-renders-sub").textContent = plural(run.candidates.length, "prompt", "prompts");
  $("fig-seconds").textContent = String(Math.round(r.seconds));
  $("prompt-note").textContent = pickNote(r);
  $("message").textContent = live ? r.message : "";
  $("again").disabled = run.kind === "replay" && page.newSeeds >= (page.rec ? page.rec.new_seeds.length : 0);
  $("copy").disabled = false;
  $("downloads").hidden = !live;
  if (live) {
    $("best-dl").href = r.best.download;
    $("fresh-dl").href = r.fresh.download;
  }
  const box = $("extras-frames");
  for (const x of run.extras) {
    if (x.el || x.kind === "fresh") continue;           // the fresh seed: "See that picture" under its figure
    const b = el("button", "thumb");
    b.type = "button"; b.id = x.id;
    const img = el("img");
    img.alt = x.title;
    setSrc(img, x.url);
    b.append(img, el("span", "thumb-cap", `${x.mark}: ${f3(x.score)}`));
    b.addEventListener("click", () => openCompare(x));
    x.el = b;
    box.append(b);
  }
  $("extras").hidden = !run.extras.some((x) => x.kind === "new");
}

function pickNote(r) {
  const run = page.run;
  const bestCand = run.best ? run.best.candidate : null;
  if (r.pick === "mean_pick" && run.meanPick) {
    const c = run.meanPick.candidate, n = run.meanPick.renders;
    const over = n === 1 ? "its only render" : `its ${n} renders`;
    if (r.best.prompt !== r.prompt) {
      return `This is the prompt with the best mean: ${promptName(c)}, over ${over}. The closest picture came from ` +
        `${promptName(bestCand)} on seed index ${r.best.seed_index}; open the race to read that prompt.`;
    }
    return `${promptName(c).replace(/^p/, "P")} has the best mean over ${over} and also made the closest picture (seed index ${r.best.seed_index}).`;
  }
  return `With the first renders only, the prompt returned is the one of the closest picture (${promptName(bestCand)}).`;
}

// ---------------------------------------------------------------------------
// sizes: the shown panel fits under the steps bar

function layout() {
  const panels = $("panels");
  const top = panels.getBoundingClientRect().top + window.scrollY;
  const avail = Math.max(300, window.innerHeight - top - 12);
  const width = panels.clientWidth;
  const root = document.documentElement.style;
  const phone = window.matchMedia("(max-width: 760px)").matches;
  // panel B: strip S + two rows of tiles T (row under a tile: 40 px; panel padding and gaps: 80 px)
  const n = page.run ? Math.max(page.run.candidates.length, 1) : 16;
  const rows = Math.ceil(n / 8);
  const rest = avail - 80 - rows * 44;
  const strip = Math.round(Math.max(STRIP_MIN, Math.min(STRIP_MAX, rest * 0.4)));
  const byHeight = (rest - strip) / rows;
  const byWidth = (width - 40 - 7 * 12) / 8;
  root.setProperty("--strip", `${phone ? 140 : strip}px`);
  root.setProperty("--tile", `${Math.round(Math.max(72, Math.min(byWidth, Math.max(TILE_MIN, byHeight))))}px`);
  // panel C: the two pictures stay large (BIG_MIN to BIG_MAX); the prompt card sits beside them only when it fits
  // there at CARD_MIN, else under them (class "stacked") and the page scrolls
  const mid = 150;
  const tall = Math.max(BIG_MIN, avail - 48 - 150);   // by height: caption, figures and padding go under the pictures
  const room = (width - 48 - 24 - CARD_MIN - mid - 32) / 2;   // the picture size that leaves CARD_MIN beside the pair
  const beside = room >= BIG_MIN;
  const big = Math.min(BIG_MAX, tall, beside ? room : (width - 48 - mid - 32) / 2);
  $("panel-c").classList.toggle("stacked", !beside && !phone);
  root.setProperty("--mid", `${mid}px`);
  root.setProperty("--big", `${Math.round(Math.max(phone ? 120 : 160, big))}px`);
  // panel A: the original at the left, the prompts in two columns (three when two do not fit the height)
  const fit = Math.max(1, Math.floor((avail - 84) / PROMPT_ROW));
  const cols = phone ? 1 : Math.min(4, Math.max(2, Math.ceil(n / fit)));
  root.setProperty("--apic", `${Math.round(Math.max(phone ? 160 : APIC_MIN, Math.min(BIG_MAX, avail - 80, width * (cols >= 4 ? 0.22 : 0.3))))}px`);
  root.setProperty("--acols", String(cols));
}

// ---------------------------------------------------------------------------
// the whole page

function redraw() {
  const run = page.run;
  const states = stepStates();
  choosePanel(states);
  drawSteps(states);
  showPanels();
  if (run) {
    const stats = laneStats();
    const lead = leaderOf(stats);
    const closest = closestFrame();
    drawPanelA();
    drawPanelB(stats, lead, closest);
    drawDetails(stats, lead, closest);
    drawPanelC(stats);
  }
  layout();
  fitPrompt();
  drawStatic(runInfo());                                // the score the shown run was measured with
  $("rec-group").hidden = !page.rec;
  $("skip").disabled = !(page.replay && (page.replay.running || page.replay.i === 0));
}

// ---------------------------------------------------------------------------
// elapsed seconds

function startTicker() {
  stopTicker();
  page.ticker = setInterval(() => drawSteps(stepStates()), 250);
}

function stopTicker() {
  if (page.ticker !== null) clearInterval(page.ticker);
  page.ticker = null;
}

// ---------------------------------------------------------------------------
// a recorded run, replayed

class Replay {
  constructor(rec) {
    this.rec = rec;
    this.speed = rec.replay.default;
    this.i = 0; this.base = 0; this.wall = 0; this.timer = null; this.running = false;
    this.end = rec.events.length ? rec.events[rec.events.length - 1].t : 0;
  }

  now() {
    if (!this.running) return this.base;
    return Math.min(this.end, this.base + ((performance.now() - this.wall) / 1000) * this.speed);
  }

  begin() {
    stopAll();
    page.newSeeds = 0;
    page.follow = true;
    page.run = newRun("replay", this.rec.info);
    page.run.clock = () => this.now();
    page.replay = this;
    clearView();
    page.run.inputUrl = this.rec.accepted.input.url;
  }

  play() {
    this.begin();
    this.running = true;
    this.base = 0; this.wall = performance.now();
    startTicker();
    redraw();
    this.schedule();
  }

  schedule() {
    clearTimeout(this.timer);
    if (this.i >= this.rec.events.length) { this.stopped(); return; }
    const next = this.rec.events[this.i];
    const wait = Math.max(0, ((next.t - this.now()) / this.speed) * 1000);
    this.timer = setTimeout(() => {
      this.i += 1;
      handle(next.event);
      this.schedule();
    }, wait);
  }

  setSpeed(s) {
    this.base = this.now(); this.wall = performance.now(); this.speed = s;
    if (this.running) this.schedule();
  }

  skip() {
    if (this.i === 0 && !this.running) this.begin();
    clearTimeout(this.timer);
    page.run.instant = true;
    document.body.classList.add("instant");          // no transitions while the rest is drawn at once
    page.follow = true;
    while (this.i < this.rec.events.length) handle(this.rec.events[this.i++].event);
    this.base = this.end;
    this.stopped();
    requestAnimationFrame(() => requestAnimationFrame(() => document.body.classList.remove("instant")));
  }

  stopped() {
    this.running = false;
    clearTimeout(this.timer);
    stopTicker();
    redraw();
  }

  stop() {
    this.running = false;
    clearTimeout(this.timer);
  }
}

function stopAll() {
  if (page.replay) { page.replay.stop(); page.replay = null; }
  if (page.source) { page.source.close(); page.source = null; }
  clearTimeout(page.dwellTimer);
  stopTicker();
}

function showRecording(play) {
  const r = new Replay(page.rec);
  if (page.replay) r.speed = page.replay.speed;
  if (play) r.play(); else r.skip();
  drawSpeeds();
}

function drawSpeeds() {
  const box = $("speeds");
  if (!page.rec) return;
  if (!box.children.length) {
    for (const s of page.rec.replay.speeds) {
      const b = el("button", "", `${s}x`);
      b.type = "button"; b.id = `speed-${s}`;
      b.setAttribute("aria-label", `Replay at ${s} times the recorded speed`);
      b.addEventListener("click", () => {
        if (page.replay) page.replay.setSpeed(s);
        drawSpeeds();
      });
      box.append(b);
    }
  }
  const now = page.replay ? page.replay.speed : page.rec.replay.default;
  for (const b of box.children) b.setAttribute("aria-pressed", String(b.id === `speed-${now}`));
}

// ---------------------------------------------------------------------------
// a live run

async function start(event) {
  event.preventDefault();
  const info = page.info;
  const file = page.file || $("file").files[0];
  if (!file) { say("Choose an image first: use Choose an image, or drop a file on the page.", true); return; }
  if (info && file.size > info.upload.max_bytes) {
    say(`This image is too large (at most ${info.upload.max_size}). Choose a smaller one.`, true); return;
  }
  const choice = document.querySelector('input[name="renders"]:checked');
  $("start").disabled = true;
  say("Uploading the image…");
  const body = new FormData();
  body.append("image", file);
  body.append("renders", choice ? choice.value : String(info.renders.default));
  try {
    const r = await fetch("api/recover", { method: "POST", body });
    const data = await r.json();
    if (!r.ok) { say(data.message, true); $("start").disabled = false; return; }
    location.hash = data.job;
    listen(data.job, data.input.url);
  } catch (e) {
    say("The upload failed. Check your connection and press Recover the prompt again.", true);
    $("start").disabled = false;
  }
}

function listen(job, inputUrl) {
  stopAll();
  page.follow = true;
  page.run = newRun("live", page.info);
  page.run.job = job;
  page.run.begun = true;
  const t0 = performance.now();
  page.run.clock = () => (performance.now() - t0) / 1000;
  page.run.startedAt = 0;
  clearView();
  page.run.inputUrl = inputUrl || `api/image/${encodeURIComponent(job)}/input_view`;
  $("start").disabled = true;
  redraw();
  startTicker();
  const source = new EventSource(`api/events/${encodeURIComponent(job)}`);
  page.source = source;
  source.onmessage = (m) => { if (page.source === source) handle(JSON.parse(m.data)); };
  source.onerror = () => {
    if (source.readyState === EventSource.CLOSED && page.source === source) {
      page.source = null;
      stopTicker();
      say("The connection to the demo was lost, or this request is too old. Press Recover the prompt to start again.", true);
      $("start").disabled = false;
    }
  };
}

async function renderAgain() {
  const run = page.run;
  if (!run || !run.result) return;
  if (run.kind === "replay") { playNewSeed(); return; }
  $("again").disabled = true;
  say("Asking for a render on a new seed…");
  try {
    const r = await fetch("api/render", {
      method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ job: run.job, prompt: $("prompt").value }),
    });
    let data = await r.json();
    if (!r.ok) { say(data.message, true); return; }
    while (data.status === "queued" || data.status === "running") {        // ask again until it is made
      showRenderState(data);
      await sleep(page.info.render.poll_ms);
      const s = await fetch(data.poll);
      data = await s.json();
      if (!s.ok) { say(data.message, true); return; }
    }
    if (data.status === "error") { say(data.message, true); return; }
    if (page.run !== run) return;
    addNewSeed(data);
    $("new-dl").href = data.download;
    $("new-dl").hidden = false;
    say(data.message);
  } catch (e) {
    say("The request failed. Check your connection and press Render on a new seed again.", true);
  } finally {
    if (page.run === run) $("again").disabled = false;
  }
}

function showRenderState(s) {
  if (s.status === "queued") say(`The new render is waiting: place ${s.position + 1} in line.`);
  else if (s.status === "running") say("Rendering on a new seed…");
}

function addNewSeed(d) {
  const run = page.run;
  const n = run.extras.filter((x) => x.kind === "new").length + 1;
  run.extras.push({ kind: "new", id: `extra-new-${n}`, mark: `New seed ${n}`, prompt: d.prompt, seed: d.seed,
    score: d.score, url: d.url, seedIndex: d.index, title: `New seed render ${n}` });
  redraw();
}

function playNewSeed() {
  const list = page.rec.new_seeds;
  const run = page.run;
  if (page.newSeeds >= list.length) { say("This recording has no more renders on a new seed."); return; }
  const item = list[page.newSeeds];
  page.newSeeds += 1;
  $("again").disabled = true;
  const speed = page.replay ? page.replay.speed : page.rec.replay.default;
  item.states.forEach((s) => {
    setTimeout(() => {
      if (page.run !== run) return;
      if (s.state.status === "done") {
        addNewSeed(s.state);
        say(`New seed render: similarity ${f3(s.state.score)}.`);
      } else {
        showRenderState(s.state);
      }
    }, ((s.t - item.asked) / speed) * 1000);
  });
}

async function copyPrompt() {
  const box = $("prompt");
  const text = box.value;
  try {
    await navigator.clipboard.writeText(text);
    $("copy").textContent = "Copied";
    setTimeout(() => { $("copy").textContent = "Copy prompt"; }, 1500);
  } catch (e) {
    box.focus();
    box.select();
    say("The browser did not allow copying here; the prompt is selected, press Ctrl+C (or Cmd+C) to copy it.");
  }
}

// ---------------------------------------------------------------------------
// the comparison dialog

function openCompare(item) {
  const run = page.run;
  page.compareList = run ? [...run.frames, ...run.extras] : [];
  page.compareAt = page.compareList.indexOf(item);
  drawCompare();
  const d = $("compare");
  if (!d.open) d.showModal();
}

function drawCompare() {
  const run = page.run, x = page.compareList[page.compareAt];
  if (!x) return;
  setSrc($("compare-input"), run.inputUrl);
  const closest = closestFrame();
  const end = run.result || run.final;
  const useFull = x.kind !== "render" || (end && x === closest);
  setSrc($("compare-img"), x.kind === "render" ? (useFull ? end.best.url : x.thumb) : x.url);
  if (x.kind === "render") {
    $("compare-title").textContent = `Render ${x.number} of ${run.renders || run.frames.length}`;
    $("compare-label").textContent = `Render ${x.number}, ${promptName(x.candidate)}`;
    $("compare-img").alt = `Render ${x.number}`;
  } else {
    $("compare-title").textContent = x.title;
    $("compare-label").textContent = x.mark;
    $("compare-img").alt = x.title;
  }
  $("compare-prompt").textContent = x.prompt;
  const facts = [["Similarity", f3(x.score)], ["Seed", x.seed]];
  if (x.kind === "render") {
    facts.push(["Prompt", String(x.candidate === null ? "-" : x.candidate + 1)], ["Seed index", String(x.seed_index)]);
    if (x === closest && end) facts.push(["Note", "The closest picture of the run"]);
    if (!useFull) facts.push(["Picture", "Small copy of the render"]);
  }
  $("compare-facts").replaceChildren(...facts.map(([k, v]) => {
    const wrap = el("div");
    wrap.append(el("dt", "", k), el("dd", "num", v));
    return wrap;
  }));
  $("compare-prev").disabled = page.compareAt <= 0;
  $("compare-next").disabled = page.compareAt >= page.compareList.length - 1;
}

function moveCompare(step) {
  const at = page.compareAt + step;
  if (at < 0 || at >= page.compareList.length) return;
  page.compareAt = at;
  drawCompare();
}

// ---------------------------------------------------------------------------
// controls

function drawRenderChoices(info) {
  const box = $("renders-options");
  box.replaceChildren();
  for (const n of info.renders.choices) {
    const id = `renders-${n}`;
    const input = el("input");
    input.type = "radio"; input.name = "renders"; input.id = id; input.value = String(n);
    input.checked = n === info.renders.default;
    input.addEventListener("change", hint);
    const label = el("label", "", String(n));
    label.htmlFor = id;
    if (n === info.method.k) label.title = "The first renders only, no race";
    box.append(input, label);
  }
}

function hint() {
  const info = page.info;
  if (!info || BUNDLE) { $("hint").textContent = ""; $("hint").hidden = true; return; }
  const choice = document.querySelector('input[name="renders"]:checked');
  const n = choice ? choice.value : String(info.renders.default);
  const secs = info.hints.seconds[n];
  const first = Number(n) === info.method.k ? " (first renders only, no race)" : "";
  $("hint").textContent = (secs ? `About ${secs} s once it starts${first}. ` : first ? `${first.trim()}. ` : "") +
    `Largest image ${info.upload.max_size}. Uploads and results are kept by the person running this demo.`;
  $("hint").title = secs ? `Measured on ${info.hints.measured_on}` : "";
  $("foot-hint").textContent = $("hint").textContent;           // short screens show it here
}

function chooseFile(file) {
  if (!file) return;
  page.file = file;
  $("file-name").textContent = file.name;
  $("file-name").hidden = false;
  say(`${file.name} is ready. Press Recover the prompt.`);
}

function drawPill() {
  const pill = $("server-pill");
  if (BUNDLE) { pill.textContent = "Recorded run"; pill.dataset.state = "recorded"; return; }
  const info = page.info;
  if (!info) { pill.textContent = "Server not reachable"; pill.dataset.state = "bad"; return; }
  const q = info.queue, waiting = q.waiting + q.renders_waiting;
  if (!q.running && waiting === 0) { pill.textContent = "Ready"; pill.dataset.state = "ready"; }
  else { pill.textContent = waiting ? `Busy, ${waiting} waiting` : "Busy"; pill.dataset.state = "busy"; }
}

async function refreshInfo() {
  if (BUNDLE) return;
  try {
    const r = await fetch("api/info");
    if (r.ok) { page.info = await r.json(); drawPill(); }
  } catch (e) { /* the pill keeps its last state */ }
}

function drawStatic(info) {
  if (info && info.score && info.score.name) {
    $("score-line").textContent = `Score: the ${info.score.name} between the original image and a render; higher is closer.`;
  }
}

function drawRecordingLabel() {
  const rec = page.rec;
  $("rec-label").textContent = `Recorded run, ${dateText(rec.recorded_at)}, ${rec.info.hardware || "hardware not recorded"}`;
}

function bindDrop() {
  const body = document.body;
  let depth = 0;
  const hasFiles = (e) => e.dataTransfer && Array.from(e.dataTransfer.types || []).includes("Files");
  body.addEventListener("dragenter", (e) => { if (!hasFiles(e)) return; depth += 1; body.classList.add("dragging"); });
  body.addEventListener("dragleave", () => { depth = Math.max(0, depth - 1); if (!depth) body.classList.remove("dragging"); });
  body.addEventListener("dragover", (e) => { if (hasFiles(e)) e.preventDefault(); });
  body.addEventListener("drop", (e) => {
    if (!hasFiles(e)) return;
    e.preventDefault();
    depth = 0; body.classList.remove("dragging");
    chooseFile(e.dataTransfer.files[0]);
  });
}

function bindSteps() {
  const steps = [1, 2, 3, 4].map((i) => $(`step-${i}`));
  steps.forEach((b, i) => {
    b.addEventListener("click", () => clickStep(i + 1));
    b.addEventListener("keydown", (e) => {
      const move = { ArrowRight: 1, ArrowDown: 1, ArrowLeft: -1, ArrowUp: -1 }[e.key];
      if (!move) return;
      e.preventDefault();
      const j = (i + move + steps.length) % steps.length;
      steps[j].focus();
      clickStep(j + 1);
    });
  });
}

function bind() {
  bindSteps();
  $("form").addEventListener("submit", start);
  $("file").addEventListener("change", () => chooseFile($("file").files[0]));
  $("copy").addEventListener("click", copyPrompt);
  $("again").addEventListener("click", renderAgain);
  $("replay").addEventListener("click", () => showRecording(true));
  $("skip").addEventListener("click", () => { if (page.replay) page.replay.skip(); });
  $("compare-close").addEventListener("click", () => $("compare").close());
  $("fresh-view").addEventListener("click", () => {
    const x = page.run && page.run.extras.find((e) => e.kind === "fresh");
    if (x) openCompare(x);
  });
  $("compare-prev").addEventListener("click", () => moveCompare(-1));
  $("compare-next").addEventListener("click", () => moveCompare(1));
  $("compare").addEventListener("keydown", (e) => {
    if (e.key === "ArrowLeft") { e.preventDefault(); moveCompare(-1); }
    if (e.key === "ArrowRight") { e.preventDefault(); moveCompare(1); }
  });
  $("compare").addEventListener("click", (e) => { if (e.target === $("compare")) $("compare").close(); });
  $("details").addEventListener("toggle", () => layout());
  window.addEventListener("resize", () => { layout(); fitPrompt(); requestAnimationFrame(markLongPrompts); });
  if (!BUNDLE) bindDrop();
}

async function boot() {
  bind();
  say("");
  if (BUNDLE) {
    page.rec = JSON.parse($("recording-data").textContent);
    page.info = page.rec.info;
    $("form").hidden = true;
    $("hint").hidden = true;
    $("bundle-note").hidden = false;
    $("replay").classList.replace("secondary", "primary");
    drawPill();
    drawStatic(page.info);
    drawRecordingLabel();
    showRecording(false);
    return;
  }
  try {
    const r = await fetch("api/info");
    if (!r.ok) throw new Error(String(r.status));
    page.info = await r.json();
  } catch (e) {
    drawPill();
    redraw();
    say("The demo server did not answer. Check that it is running, then reload the page.", true);
    $("start").disabled = true;
    return;
  }
  drawPill();
  drawStatic(page.info);
  drawRenderChoices(page.info);
  hint();
  page.rec = null;
  if (page.info.recording) {
    try {
      const r = await fetch("api/recording");
      page.rec = r.ok ? await r.json() : null;
    } catch (e) {
      page.rec = null;
    }
  }
  const job = location.hash.slice(1);           // a reloaded page follows its request again
  if (page.rec) drawRecordingLabel();
  if (job) listen(job);
  else if (page.rec) showRecording(false);
  else { page.run = newRun("live", page.info); redraw(); }
}

boot();
