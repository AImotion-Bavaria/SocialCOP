const test = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const vm = require('node:vm');

function workspace({ daily = false, delayed = false } = {}) {
  class Element {
    constructor() { this.children = []; this.dataset = {}; this.listeners = {}; this.nodes = {}; this.open = false; }
    set textContent(text) { this.text = text; this.children = []; this.html = ''; }
    get textContent() { return this.text || ''; }
    set innerHTML(html) { this.html = html; this.children = []; this.text = ''; }
    get innerHTML() { return this.html || ''; }
    append(...nodes) { this.children.push(...nodes); }
    addEventListener(event, handler) { this.listeners[event] = handler; }
    querySelector(selector) { return this.nodes[selector] ||= new Element(); }
    querySelectorAll() { return []; }
    toggle() { this.listeners.toggle(); }
    remove() {}
  }
  const nodes = new Map();
  const node = selector => { if (!nodes.has(selector)) nodes.set(selector, new Element()); return nodes.get(selector); };
  node('[name=objective]:checked').value = 'utilitarian';
  node('#minimum').value = '0';
  node('#envyFree').checked = false;
  const alternatives = new Element();
  alternatives.dataset.assignmentAlternatives = '0';
  const utility = new Element();
  utility.dataset.assignmentUtility = '0';
  let bound = false;
  const calls = [], pending = [];
  const context = vm.createContext({ structuredClone, console,
    document: { querySelector: node, addEventListener() {}, createElement: () => new Element(),
      querySelectorAll: selector => !bound ? [] : selector === '[data-assignment-alternatives]' ? [alternatives] : selector === '[data-assignment-utility]' ? [utility] : [] },
    fetch: async (url, options) => {
      const body = JSON.parse(options.body);
      calls.push({ url, body });
      const index = calls.length;
      if (delayed) await new Promise(resolve => pending.push(resolve));
      return { ok: true, json: async () => ({ intent: body.intent, answer: 'Solver evidence',
        evidence: index === 1 && body.intent.action === 'counterfactual'
          ? { status: 'infeasible', conflict: [{ description: 'Kapazität < 2' }], correction_set: [] }
          : { status: 'optimal', analysis_type: body.intent.action === 'utility_explanation' ? 'utility' : undefined,
            reassignments: [{ participant: 'A', from: 'X', to: 'Y' }] } }) };
    }
  });
  const source = fs.readFileSync(path.join(__dirname, '../../src/socialcop_web/static/app.js'), 'utf8').replace(/render\(\);\s*$/, '');
  const run = code => vm.runInContext(code, context);
  vm.runInContext(source, context);
  run(`state.planningMode = ${JSON.stringify(daily ? 'daily' : 'once')}; state.planningWeeks = 2;
    state.lastPayload = buildPayload('utilitarian', true);
    state.lastResult = {status:'optimal', assignments: [{participant:state.participants[0].name,
      resource:state.lastPayload.resources[0].name, ...(state.lastPayload.resources[0].day ? {day:state.lastPayload.resources[0].day} : {})}]};`);
  bound = true;
  run('bindAssignmentExplanations()');
  return { alternatives, utility, calls, pending, run };
}

async function flush() { for (let i = 0; i < 8; i++) await new Promise(resolve => setImmediate(resolve)); }

test('knowledge graph shows the selected rule and its linked platform', () => {
  const { run } = workspace();
  const view = run(`
    renderKnowledgeGraph({nodes: [
      {key: ['platform', 'Labor'], label: 'Labor'},
      {key: ['rule', 'custom:0'], label: 'Regel 1', description: 'Pro Kalenderwoche höchstens 1 Projekt'}
    ], edges: [[['rule', 'custom:0'], ['platform', 'Labor']]]});
    $('#knowledgeGraph').innerHTML;
  `);
  assert.match(view, /Pro Kalenderwoche höchstens 1 Projekt/);
  assert.match(view, /Plattform · Labor/);
  const overview = run("$('#graphOverview').innerHTML");
  assert.match(overview, /--graph-columns:2/);
  assert.match(overview, /Präferenzen/);
  assert.match(overview, /graph-preference-description">Pro Kalenderwoche höchstens 1 Projekt/);
  assert.match(overview, /data-overview-node="1"[^>]*>Regel 1/);
  assert.match(overview, /data-overview-node="0"[^>]*>Labor/);
  const reverse = run(`
    $('#graphNode').value = '0';
    $('#graphNode').onchange();
    $('#knowledgeGraph').innerHTML;
  `);
  assert.match(reverse, /incoming[\s\S]*data-graph-node="1">Regel 1/);
});

test('opening the graph uses the fairness settings entered in the planning UI', async () => {
  const { run } = workspace();
  const body = await run(`(async () => {
    $('#envyFree').checked = true;
    $('#minimum').value = '8';
    $('#graphNode').selectedOptions = [];
    $('#brainPage').classList = {contains: () => false};
    $('#knowledgeGraph').replaceChildren = () => {};
    $('#graphOverview').replaceChildren = () => {};
    renderKnowledgeGraph = () => {};
    let requestBody;
    fetch = async (_url, options) => {
      requestBody = options.body;
      return {ok: true, json: async () => ({nodes: []})};
    };
    await loadKnowledgeGraph();
    return requestBody;
  })()`);
  assert.equal(JSON.parse(body).minimum_utility, 8);
  assert.equal(JSON.parse(body).envy_free, true);
});

test('knowledge graph opens planning guidance and labels the prerequisite relationship', () => {
  const { run } = workspace();
  const view = run(`
    renderKnowledgeGraph({nodes: [
      {key: ['guidance', 'Freigabe'], label: 'SIL-Freigabe vor dem Fahrzeugtest'},
      {key: ['activity', 'Fahrzeugtest'], label: 'Fahrzeugtest'},
      {key: ['activity', 'SIL-Freigabe'], label: 'SIL-Freigabe'}
    ], edges: [
      [['guidance', 'Freigabe'], ['activity', 'Fahrzeugtest'], 'Betrifft'],
      [['activity', 'Fahrzeugtest'], ['activity', 'SIL-Freigabe'], 'Setzt voraus']
    ]});
    $('#graphNode').value = '1';
    $('#graphNode').onchange();
    $('#knowledgeGraph').innerHTML;
  `);
  assert.match(view, /Setzt voraus<\/small>Aktivität · SIL-Freigabe/);
});

test('active fairness rules are graph nodes connected to affected projects', () => {
  const { run } = workspace();
  const view = run(`
    renderKnowledgeGraph({nodes: [
      {key: ['fair', 'minimum-utility'], label: 'Mindesteignung'},
      {key: ['project', 'A'], label: 'A'}
    ], edges: [[['fair', 'minimum-utility'], ['project', 'A'], 'Gilt für']],
    constraints: {fair: [{id: 'minimum-utility', description: 'Mindesteignung 8/10'}]}});
    $('#graphOverview').innerHTML + $('#knowledgeGraph').innerHTML;
  `);
  assert.match(view, /Fairnessregeln<\/h3><button[^>]+>Mindesteignung/);
  assert.match(view, /Mindesteignung 8\/10/);
  assert.match(view, /Gilt für<\/small>Projekt · A/);
});

test('long highlighted graph edges route around intermediate columns', () => {
  const { run } = workspace();
  const points = run(`JSON.stringify(graphConnectionPoints(
    {left: 20, right: 160, width: 140, top: 80, height: 30},
    {left: 364, right: 504, width: 140, top: 160, height: 30},
    28
  ))`);
  assert.deepEqual(JSON.parse(points), [
    [160, 95], [172, 95], [172, 28], [352, 28], [352, 175], [364, 175]
  ]);
});

test('calendar drop compares the solved move with the previously displayed plan', async () => {
  const { run } = workspace({ daily: true });
  const html = await run(`
    state.lastResult = {status: 'optimal', metrics: {utilitarian: 16}, assignments: [
      {participant: 'A', day: '2026-12-03', resource: 'X'},
      {participant: 'A', day: '2026-12-04', resource: 'Y'},
      {participant: 'B', day: '2026-12-03', resource: 'Y'}
    ]};
    var cell = {dataset: {dropSlot: '0', dropResource: '1'}, classList: {remove() {}},
      addEventListener(event, handler) { this[event] = handler; }};
    document.querySelectorAll = selector => selector.startsWith(".calendar-cell") ? [cell] : [];
    var explanation;
    solveScenario = async (_scroll, move) => {
      explanation = manualMoveExplanation(move, {status: 'optimal', metrics: {utilitarian: 14}, assignments: [
        {participant: 'A', day: '2026-12-03', resource: 'Y'},
        {participant: 'A', day: '2026-12-04', resource: 'Y'},
        {participant: 'B', day: '2026-12-03', resource: 'X'}
      ]}, 'utilitarian');
    };
    bindCalendar();
    cell.drop({preventDefault() {}, dataTransfer: {
      getData: type => type === 'text/plain' ? 'A' : '{"slot":0}'
    }}).then(() => explanation);
  `);
  assert.match(html, /16 → 14/);
  assert.match(html, /A \(2026-12-03\): X → Y/);
  assert.match(html, /B \(2026-12-03\): Y → X/);
  assert.doesNotMatch(html, /2026-12-04/);
});

test('expansion loads MUS/CFE inside the assignment and reuses completed results', async () => {
  const ui = workspace();
  const initialRules = ui.run('JSON.stringify(state.customConstraints)');
  assert.equal(ui.calls.length, 0);
  ui.alternatives.open = true;
  ui.alternatives.toggle();
  await flush();
  const cards = ui.alternatives.querySelector('.assignment-alternatives').children;
  assert.equal(ui.calls.length, ui.run('state.lastPayload.resources.length - 1'));
  assert.ok(ui.calls.every(call => call.url === '/api/explain' && call.body.reference_assignments.length === 1));
  assert.match(cards[0].children[0].children[1].textContent, /Nicht möglich · MUS/);
  assert.match(cards[0].children[1].innerHTML, /Kapazität &lt; 2/);
  assert.match(cards[1].children[0].children[1].textContent, /Möglich · CFE/);
  assert.match(cards[1].children[1].innerHTML, /Kontrafaktische Erklärung \(CFE\)/);
  const count = ui.calls.length;
  ui.alternatives.open = false; ui.alternatives.toggle();
  ui.alternatives.open = true; ui.alternatives.toggle();
  await flush();
  assert.equal(ui.calls.length, count);
  assert.equal(ui.run('JSON.stringify(state.customConstraints)'), initialRules);
});

test('daily assignment alternatives are restricted to the same day', async () => {
  const ui = workspace({ daily: true });
  ui.alternatives.open = true; ui.alternatives.toggle();
  await flush();
  assert.equal(ui.calls.length, ui.run('state.resources.length - 1'));
  const firstDay = ui.run('state.lastPayload.resources[0].day');
  for (const call of ui.calls) {
    assert.equal(call.body.scenario.resources.find(r => r.name === call.body.intent.resource).day, firstDay);
  }
});

test('only two checks run concurrently and stale responses never become explanations', async () => {
  const ui = workspace({ delayed: true });
  ui.alternatives.open = true; ui.alternatives.toggle();
  await flush();
  assert.equal(ui.calls.length, 2);
  ui.run('state.participants[0].preferences[0] = 1');
  ui.pending.splice(0).forEach(resolve => resolve());
  await flush();
  assert.equal(ui.calls.length, 2);
  const cards = ui.alternatives.querySelector('.assignment-alternatives').children;
  assert.match(cards[0].children[1].textContent, /Plan wurde geändert/);
  assert.doesNotMatch(cards[0].children[1].innerHTML, /Solver evidence/);
});

test('rating explanation also opens inline without a navigation jump', async () => {
  const ui = workspace();
  ui.utility.open = true; ui.utility.toggle();
  await flush();
  assert.equal(ui.calls.length, 1);
  assert.equal(ui.calls[0].body.intent.action, 'utility_explanation');
  assert.match(ui.utility.querySelector('.assignment-utility-answer').innerHTML, /Warum diese Bewertung/);
});
