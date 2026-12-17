const test = require("node:test");
const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const vm = require("node:vm");

for (const mode of ["direct", "clarification", "stale", "timeout", "conflict"]) test(`constraint workflow: ${mode}`, async () => {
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
      if (mode === "conflict") return { ok: true, json: async () => ({
        feasible: false, answer: "Die Regel wurde nicht uebernommen.",
        evidence: { status: "infeasible", conflict: [{ description: "Neue Regel" }, { description: "Bestehende Fixierung" }] }
      }) };
      if (mode === "timeout") return { ok: true, json: async () => ({ status: "validation_incomplete", feasible: false, answer: "Prüfung nicht abgeschlossen", evidence: { status: "unknown" } }) };
      if (mode !== "direct" && calls.length === 1) return { ok: true, json: async () => ({
        status: "needs_clarification", question: "Welche Reihenfolge?", options: ["DigitalCar zuerst"],
        scope_evidence: { status: "distinguishable", message: "CPMpy-Vergleich",
          interpretations: [{ scope: "Pro Kalenderwoche", allows_witness: true },
            { scope: "Insgesamt im Planungshorizont", allows_witness: false }],
          witness: [{ project: "<script>Projekt</script>", slot: "Labor KW 12" }] }
      }) };
      return { ok: true, json: async () => url === "/api/constraints/propose"
        ? { feasible: true, rule, description: "DigitalCar vor Battery Validation", answer: "Regel ist vereinbar.",
          constraint_scope: {projects: ["DigitalCar", "Battery Validation"], scope: "week_comparison"},
          evidence: {effect: {status: "restricts", witness: [{project: "DigitalCar", slot: "Labor KW 12"}]}},
          documentation: [{title: "Testplanung", filename: "planung.md", excerpt: "Freigabe < Testbeginn"}] }
        : { status: "optimal", assignments: [], applied_constraints: [{ id: "custom:0", description: "DigitalCar vor Battery Validation" }] } };
    },
  });
  let source = fs.readFileSync(path.join(__dirname, "../../src/socialcop_web/static/app.js"), "utf8");
  source = source.replace(/render\(\);\s*$/, "");
  vm.runInContext(source, context);
  vm.runInContext("show = (result) => { globalThis.displayedResult = result; };", context);
  const initialRules = JSON.parse(vm.runInContext("JSON.stringify(state.customConstraints)", context));
  if (mode === "clarification") {
    const example = new Element();
    example.dataset = { ruleExample: "0" };
    node("#constraintExamples").querySelectorAll = () => [example];
    vm.runInContext("renderRuleExamples()", context);
    assert.match(node("#constraintExamples").innerHTML, /Höchstens 1 Projekt auf Versuchsträger A/);
    example.onclick();
    assert.equal(node("#constraintQuestion").value, "Höchstens 1 Projekt auf Versuchsträger A");
    node("#constraintQuestion").value = "DigitalCar vor Battery Validation";
  }
  await node("#checkConstraint").onclick();
  assert.equal(calls.length, 1);
  assert.deepEqual(calls[0].payload.scenario.custom_constraints, initialRules);
  assert.equal(calls[0].payload.scenario.resources[0].week_index, 0);
  if (mode === "timeout" || mode === "conflict") {
    assert.equal(node("#constraintAnswer").children.some(child => child.onclick), false);
    assert.equal(calls.some(call => call.url === "/api/solve"), false);
    if (mode === "timeout") assert.match(node("#constraintAnswer").innerHTML, /nicht abgeschlossen/);
    else {
      assert.match(node("#constraintAnswer").innerHTML, /Konfliktmenge \(MUS\)/);
      assert.match(node("#constraintAnswer").innerHTML, /Neue Regel.*Bestehende Fixierung/);
    }
    return;
  }
  if (mode !== "direct") {
    assert.equal(calls.filter(c => c.url === "/api/solve").length, 0);
    const evidence = node("#constraintAnswer").children.find(child => child.textContent === "CPMpy-Vergleich");
    assert.ok(evidence, "solver explanation must be visible");
    const comparison = node("#constraintAnswer").children.find(child => child.children.length === 2);
    assert.deepEqual(comparison.children.map(row => row.textContent), [
      "Pro Kalenderwoche: Beispielplan erlaubt",
      "Insgesamt im Planungshorizont: Beispielplan unzulässig",
    ]);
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
  assert.match(node("#constraintAnswer").innerHTML, /Vergleich von Kalenderwochen/);
  assert.match(node("#constraintAnswer").innerHTML, /Beispiel für einen ausgeschlossenen Plan/);
  assert.match(node("#constraintAnswer").innerHTML, /Freigabe &lt; Testbeginn/);
  await apply.onclick();
  assert.equal(vm.runInContext("state.graphRuleToReveal === state.customConstraints.at(-1)", context), true);
  assert.equal(calls.filter(c => c.url === "/api/solve").length, 5);
  for (const call of calls.filter(c => c.url === "/api/solve")) {
    assert.deepEqual(call.payload.custom_constraints, [...initialRules, rule]);
  }
  assert.equal(context.displayedResult.applied_constraints[0].id, "custom:0");
  assert.match(node("#customRules").innerHTML, /DigitalCar vor Battery Validation/);
});
