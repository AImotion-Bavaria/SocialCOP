const test = require("node:test");
const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const vm = require("node:vm");

function workspace(feasible = true) {
  class Element {
    constructor() { this.children = []; this.value = ""; this.checked = false; this.classList = { add() {}, remove() {}, toggle() {}, contains() { return true; } }; }
    append(...items) { this.children.push(...items); }
    set innerHTML(value) { this.html = value; this.children = []; }
    get innerHTML() { return this.html || ""; }
    querySelector() { return this; }
    querySelectorAll() { return []; }
    setAttribute() {}
    scrollIntoView() {}
    focus() {}
  }
  const nodes = new Map();
  const node = selector => { if (!nodes.has(selector)) nodes.set(selector, new Element()); return nodes.get(selector); };
  node("[name=objective]:checked").value = "utilitarian";
  node("#minimum").value = "0";
  const calls = [];
  const context = vm.createContext({ structuredClone, console, setTimeout,
    document: { querySelector: node, querySelectorAll: () => [], createElement: () => new Element() },
    fetch: async (url, options) => {
      calls.push({ url, body: JSON.parse(options.body) });
      return { ok: true, json: async () => ({ can_apply: feasible, same_population: true,
        changes: [{ label: "Mindesteignung" }], metric_deltas: {}, reassignments: [],
        before: { status: "optimal" }, after: { status: feasible ? "optimal" : "infeasible" } }) };
    }
  });
  const source = fs.readFileSync(path.join(__dirname, "../../src/socialcop_web/static/app.js"), "utf8").replace(/render\(\);\s*$/, "");
  vm.runInContext(source, context);
  vm.runInContext("recordModelRevision(buildPayload('utilitarian', true));", context);
  return { node, context, calls, run: code => vm.runInContext(code, context) };
}

test("daily payload uses consecutive ISO dates, capacities and separate day locks", () => {
  const ui = workspace();
  ui.run("state.planningMode = 'daily'; state.planningStart = '2027-05-12'; state.planningWeeks = 2; state.resources[0].capacity = 3; state.dailyLocks = [{participant: state.participants[0].name, resourceIndex: 0, slotIndex: 0}, {participant: state.participants[0].name, resourceIndex: 1, slotIndex: 1}];");
  const payload = ui.run("buildPayload('utilitarian', false)");
  assert.equal(payload.planning.mode, "daily");
  assert.deepEqual(Array.from(payload.planning.days), ["2027-05-12", "2027-05-13"]);
  assert.equal(payload.resources[0].capacity, 3);
  assert.equal(payload.resources[1].day, "2027-05-13");
  assert.equal(payload.locks.length, 2);
  assert.equal(payload.locks[1].resource, 3);
  assert.ok(payload.participants[0].preferences[1] > 0);
});

test("new platforms and projects never acquire assumed technical suitability", () => {
  const ui = workspace();
  assert.equal(ui.run("state.participants.find(p => p.name === 'ADAS Integration').preferences.slice(1).every(v => v === 0)"), true);
  ui.run("render = () => {}; setPlanNotice = () => {}; document.querySelector('#addResource').onclick();");
  assert.equal(ui.run("state.participants.every(p => p.preferences.at(-1) === 0)"), true);
  ui.run("document.querySelector('#addPerson').onclick();");
  assert.equal(ui.run("state.participants.at(-1).preferences.every(v => v === 0)"), true);
});

test("counterfactual request includes the displayed assignments as reference", async () => {
  const ui = workspace();
  ui.run("state.lastPayload = buildPayload('utilitarian', true); state.lastResult = {status: 'optimal', assignments: [{participant: 'DigitalCar', resource: state.lastPayload.resources[0].name}]}; bindLlmPanel();");
  ui.node("#explainProject").value = "DigitalCar";
  ui.node("#explainSlot").value = ui.run("state.lastPayload.resources[1].name");
  await ui.node("#explainAlternative").onclick();
  assert.equal(ui.calls[0].url, "/api/explain");
  assert.equal(ui.calls[0].body.reference_assignments[0].participant, "DigitalCar");
  assert.equal(ui.calls[0].body.reference_assignments[0].resource, ui.run("state.lastResult.assignments[0].resource"));
  assert.notEqual(ui.calls[0].body.reference_assignments[0].resource, ui.calls[0].body.intent.resource);
});

test("daily planning mode and independent locks survive revision restoration", async () => {
  const ui = workspace();
  ui.run("state.planningMode = 'daily'; state.planningWeeks = 2; state.dailyLocks = [{participant: state.participants[0].name, resourceIndex: 0, slotIndex: 1}]; recordModelRevision(buildPayload('utilitarian', true)); state.planningMode = 'once'; state.dailyLocks = []; render = () => {}; renderCustomRules = () => {}; solveScenario = async () => { globalThis.restored = buildPayload('utilitarian', false); };");
  ui.node("#modelRevision").value = "2";
  await ui.run("restoreModelRevision()");
  assert.equal(ui.context.restored.planning.mode, "daily");
  assert.equal(ui.context.restored.locks.length, 1);
  assert.equal(ui.context.restored.locks[0].resource, 1);
});

for (const mode of ["apply", "stale", "conflict"]) test(`model adaptation: ${mode}`, async () => {
  const ui = workspace(mode !== "conflict");
  ui.node("#minimum").value = "6";
  await ui.run("previewModelAdaptation()");
  assert.equal(ui.calls[0].body.baseline.minimum_utility, 0);
  assert.equal(ui.calls[0].body.candidate.minimum_utility, 6);
  assert.equal(ui.run("state.revisions.length"), 1, "preview must not commit");
  const apply = ui.node("#adaptationAnswer").children.find(item => item.onclick);
  if (mode === "conflict") { assert.equal(apply, undefined); return; }
  assert.ok(apply);
  ui.run("solveScenario = async () => { state.lastPayload = buildPayload('utilitarian', true); state.lastResult = { status: 'optimal' }; recordModelRevision(state.lastPayload); };");
  if (mode === "stale") ui.node("#minimum").value = "7";
  await apply.onclick();
  assert.equal(ui.run("state.revisions.length"), mode === "apply" ? 2 : 1);
  if (mode === "stale") assert.match(ui.node("#adaptationAnswer").textContent, /erneut/);
});

test("restoring a revision recovers preferences, fairness and rules without aliasing", async () => {
  const ui = workspace();
  const initialRules = ui.run("JSON.stringify(state.customConstraints)");
  ui.run("state.participants[0].preferences[0] = 1; state.customConstraints.push({ type: 'minimum_utility', participant: 'DigitalCar', resources: [], minimum: 5 });");
  ui.node("#minimum").value = "6";
  ui.node("#envyFree").checked = true;
  ui.run("recordModelRevision(buildPayload('utilitarian', true)); render = () => {}; renderCustomRules = () => {}; solveScenario = async () => { globalThis.restored = buildPayload('utilitarian', true); };");
  ui.node("#modelRevision").value = "1";
  await ui.run("restoreModelRevision()");
  assert.equal(ui.context.restored.minimum_utility, 0);
  assert.equal(ui.context.restored.envy_free, false);
  assert.equal(JSON.stringify(ui.context.restored.custom_constraints), initialRules);
  assert.equal(ui.run("state.participants[0].preferences[0]"), 10);
  ui.run("state.participants[0].preferences[0] = 2;");
  assert.equal(ui.run("state.revisions[0].editor.participants[0].preferences[0]"), 10);
});
