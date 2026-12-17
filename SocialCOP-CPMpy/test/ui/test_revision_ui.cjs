const test = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const vm = require('node:vm');

test('source review form submits a candidate and rechecks the current scenario', async () => {
  class Element {
    constructor() { this.value = ''; this.children = []; this.classList = {add(){}, remove(){}, toggle(){}, contains(){return true;}}; }
    set innerHTML(v) { this.html = v; } get innerHTML() { return this.html || ''; }
    append(...v) { this.children.push(...v); } querySelector() { return this; } querySelectorAll() { return []; }
    setAttribute() {} focus() {} insertAdjacentHTML() {} scrollIntoView() {}
  }
  const nodes = new Map(), node = s => {if (!nodes.has(s)) nodes.set(s, new Element()); return nodes.get(s);};
  node('[name=objective]:checked').value = 'utilitarian'; node('#minimum').value = '0';
  node('#revisionRule').value = '1'; node('#revisionOldSource').value = 'old'; node('#revisionNewSource').value = 'new';
  node('#revisionOldExcerpt').value = 'old excerpt'; node('#revisionNewExcerpt').value = 'new excerpt';
  node('#revisionCandidate').value = JSON.stringify({op:'assigned', project:'DigitalCar', resources:['X']});
  const calls = [];
  const context = vm.createContext({structuredClone, console, setTimeout,
    document:{querySelector:node, querySelectorAll:()=>[], createElement:()=>new Element()},
    fetch: async (url, options) => { calls.push({url, body:JSON.parse(options.body)}); return {ok:true, json:async()=>({id:'abc', status:'pending', last_check:{result:{status:'distinguishable'}}})}; }
  });
  const code = fs.readFileSync(path.join(__dirname, '../../src/socialcop_web/static/app.js'), 'utf8').replace(/render\(\);\s*$/, '');
  vm.runInContext(code, context);
  await vm.runInContext("revisionAction('create')", context);
  assert.equal(calls[0].url, '/api/brain/reviews/create');
  assert.equal(calls[0].body.rule_index, 0);
  assert.equal(calls[0].body.new_source.excerpt, 'new excerpt');
  assert.equal(node('#revisionId').value, 'abc');
  await vm.runInContext("revisionAction('check')", context);
  assert.equal(calls[1].url, '/api/brain/reviews/check');
  assert.equal(calls[1].body.id, 'abc');
  assert.match(node('#revisionOutput').textContent, /distinguishable/);
});
