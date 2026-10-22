const test = require("node:test");
const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const vm = require("node:vm");

for (const mode of ["direct", "clarification", "stale", "timeout"]) test(`constraint workflow: ${mode}`, async () => {
  class Element {
    constructor() { this.children = []; this.value = ""; this.checked = false; this.classList = { add() {}, remove() {}, toggle() {}, contains() { return true; } }; }
    append(...values) { this.children.push(...values); }
    set innerHTML(value) { this.html = value; this.children = []; }
    get innerHTML() { return this.html || ""; }
    querySelector() { return this; }
    querySelectorAll() { return []; }
    insertAdjacentHTML() {}
    setAttribute() {}
    scrollIntoView() {}
    focus() {}
  }
  const nodes = new Map();
  const node = selector => { if (!nodes.has(selector)) nodes.set(selector, new Element()); return nodes.get(selector); };
  node("[name=objective]:checked").value = "utilitarian";
  node("#minimum").value = "0";
  node("#constraintQuestion").value = "DigitalCar vor Battery Validation";
  const rule = { type: "expression", expression: { op: "lt", left: { op: "week", project: "DigitalCar" }, right: { op: "week", project: "Battery Validation" } } };
  const calls = [];
  const context = vm.createContext({
    structuredClone, console, setTimeout,
    document: { querySelector: node, querySelectorAll: () => [], createElement: () => new Element() },
    fetch: async (url, options) => {
      const payload = JSON.parse(options.body);
      calls.push({ url, payload });
      if (mode === "timeout") return { ok: true, json: async () => ({ status: "validation_incomplete", feasible: false, answer: "Prüfung nicht abgeschlossen", evidence: { status: "unknown" } }) };
      if (mode !== "direct" && calls.length === 1) return { ok: true, json: async () => ({ status: "needs_clarification", question: "Welche Reihenfolge?", options: ["DigitalCar zuerst"], scope_evidence: { status: "distinguishable", message: "CPMpy-Vergleich", witness: [{ project: "<script>Projekt</script>", slot: "Labor KW 12" }] } }) };
      return { ok: true, json: async () => url === "/api/constraints/propose"
        ? { feasible: true, rule, description: "DigitalCar vor Battery Validation", answer: "Regel ist vereinbar." }
        : { status: "optimal", assignments: [], applied_constraints: [{ id: "custom:0", description: "DigitalCar vor Battery Validation" }] } };
    },
  });
  let source = fs.readFileSync(path.join(__dirname, "../src/socialcop_web/static/app.js"), "utf8");
  source = source.replace(/render\(\);\s*$/, "");
  vm.runInContext(source, context);
  vm.runInContext("show = (result) => { globalThis.displayedResult = result; };", context);
  await node("#checkConstraint").onclick();
  assert.equal(calls.length, 1);
  assert.equal(calls[0].payload.scenario.custom_constraints.length, 0);
  assert.equal(calls[0].payload.scenario.resources[0].week_index, 0);
  if (mode === "timeout") {
    assert.equal(node("#constraintAnswer").children.some(child => child.onclick), false);
    assert.equal(calls.some(call => call.url === "/api/solve"), false);
    assert.match(node("#constraintAnswer").innerHTML, /nicht abgeschlossen/);
    return;
  }
  if (mode !== "direct") {
    assert.equal(calls.filter(c => c.url === "/api/solve").length, 0);
    const evidence = node("#constraintAnswer").children.find(child => child.textContent === "CPMpy-Vergleich");
    assert.ok(evidence, "solver explanation must be visible");
    const witnessList = node("#constraintAnswer").children.find(child => child.children.length === 1);
    assert.equal(witnessList.children[0].textContent, "<script>Projekt</script>: Labor KW 12");
    assert.equal(witnessList.children[0].innerHTML, "", "names are rendered as text, not HTML");
    const choice = node("#constraintAnswer").children.find(child => child.textContent === "DigitalCar zuerst");
    assert.ok(choice);
    if (mode === "stale") {
      vm.runInContext("state.planningWeeks += 1", context);
      await choice.onclick();
      assert.equal(calls.length, 1);
      assert.match(node("#constraintAnswer").textContent, /geaendert/);
      return;
    }
    await choice.onclick();
    assert.equal(calls[1].payload.question, calls[0].payload.question);
    assert.deepEqual(calls[1].payload.scenario, calls[0].payload.scenario);
    assert.deepEqual(calls[1].payload.clarifications, [{ question: "Welche Reihenfolge?", answer: "DigitalCar zuerst" }]);
  }
  const apply = node("#constraintAnswer").children.find(child => child.onclick);
  assert.ok(apply, "the proposal must have an apply button");
  await apply.onclick();
  assert.equal(calls.filter(c => c.url === "/api/solve").length, 5);
  for (const call of calls.filter(c => c.url === "/api/solve")) {
    assert.deepEqual(call.payload.custom_constraints, [rule]);
  }
  assert.equal(context.displayedResult.applied_constraints[0].id, "custom:0");
  assert.match(node("#customRules").innerHTML, /DigitalCar vor Battery Validation/);
});
