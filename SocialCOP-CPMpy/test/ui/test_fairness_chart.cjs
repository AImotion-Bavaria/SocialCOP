const test = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const vm = require('node:vm');

function chart(results, { daily = false } = {}) {
  const context = vm.createContext({ structuredClone, console,
    document: { addEventListener() {}, querySelector: () => ({ addEventListener() {} }), querySelectorAll: () => [] } });
  const source = fs.readFileSync(path.join(__dirname, '../../src/socialcop_web/static/app.js'), 'utf8')
    .replace(/render\(\);\s*$/, '');
  vm.runInContext(source, context);
  context.results = results;
  vm.runInContext(`state.participants = [{name: 'A'}, {name: 'B'}]; state.planningMode = ${JSON.stringify(daily ? 'daily' : 'once')}; state.planningWeeks = 2;`, context);
  return vm.runInContext('comparison(results, "utilitarian")', context);
}

function result(objective, total, minimum, count = 2) {
  return { objective, status: 'optimal', assignments: Array.from({ length: count }, () => ({})),
    metrics: { utilitarian: total, rawls: minimum, envy_pairs: 0, gini: 0 } };
}

test('identical coordinates are grouped and explicitly explained', () => {
  const html = chart(['utilitarian', 'rawls', 'leximin', 'nash'].map(key => result(key, 16, 8)));
  assert.equal((html.match(/<g class="fairness-point /g) || []).length, 1);
  assert.match(html, /1 · 2 · 3 · 4/);
  assert.match(html, /Alle berechneten Strategien liegen auf demselben Punkt/);
  assert.match(html, /können sich trotzdem unterscheiden/);
  assert.match(html, /fairness-point is-selected/);
});

test('weekly scale uses exact zero and maximum coordinates without clamping', () => {
  const html = chart([result('utilitarian', 20, 10), result('rawls', 0, 0)]);
  assert.match(html, /<circle cx="728" cy="40"/);
  assert.match(html, /<circle cx="88" cy="300"/);
  assert.match(html, /bis 20 Punkte \(2 × 10\)/);
});

test('daily scale counts all project-day assignments rather than only projects', () => {
  const html = chart([result('utilitarian', 40, 10, 4)], { daily: true });
  assert.match(html, /<circle cx="728" cy="40"/);
  assert.match(html, /4 Bewertungen \(eine je Projekt und Tag\)/);
  assert.match(html, /bis 40 Punkte \(4 × 10\)/);
  assert.match(html, /je Tag gezählt/);
});

test('unavailable results stay visible in the table without fabricated points', () => {
  const html = chart([result('utilitarian', 18, 8), { objective: 'rawls', status: 'unknown' }]);
  assert.equal((html.match(/<g class="fairness-point /g) || []).length, 1);
  assert.match(html, /Kein optimales Ergebnis verfügbar; nicht eingezeichnet/);
  assert.match(html, /<caption>Exakte Ergebnisse/);
  assert.doesNotMatch(html, /NaN|undefined|zoom-button/);
});

test('empty comparison explains missing results without drawing a misleading scale', () => {
  const html = chart([]);
  assert.doesNotMatch(html, /<svg/);
  assert.match(html, /noch keine optimalen Ergebnisse/);
});

test('Gini retains the three decimal places supplied by the solver', () => {
  const data = result('utilitarian', 18, 8);
  data.metrics.gini = 0.027;
  assert.match(chart([data]), /<td>0,027<\/td>/);
});
