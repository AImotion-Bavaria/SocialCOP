const test = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const vm = require('node:vm');
const path = require('node:path');
const source = fs.readFileSync(path.join(__dirname, '../../src/socialcop_web/static/app.js'), 'utf8');
function setup() {
  const state = {participants: [{name:'A',preferences:[8,7]}, {name:'B',preferences:[6,9]}],
    resources:[{name:'X'},{name:'Y'}], projectGroups:[{name:'Team',projects:['A']}],
    locks:{A:{resourceIndex:1,slotIndex:0}}, dailyLocks:[], customConstraints:[], constraintDescriptions:{}};
  const context = vm.createContext({state, console, render(){}, renderCustomRules(){}, setPlanNotice(){},
    buildPayload(){return {resources:state.resources.map(r => ({name:r.name+' KW 1',platform:r.name}))};}});
  vm.runInContext(source.slice(source.indexOf('function mapRuleNames'),source.indexOf('function renderProjectGroups')),context);
  return {state,run:code => vm.runInContext(code,context)};
}
test('renames preserve nested rules, membership and locks', () => {
  const {state,run} = setup();
  state.customConstraints = [{type:'expression',expression:{op:'assigned',project:'A',resources:['Y KW 1']}}];
  assert.equal(run('renameEntity("project",0,"New A")'),true);
  assert.equal(state.projectGroups[0].projects[0],'New A');
  assert.equal(state.customConstraints[0].expression.project,'New A');
  assert.ok(state.locks['New A']);
  run('renameEntity("platform",1,"New Y")');
  assert.equal(state.customConstraints[0].expression.resources[0],'New Y KW 1');
  assert.equal(run('renameEntity("project",0,"B")'),false);
});
test('referenced deletions blocked; unreferenced deletions remap locks and ratings', () => {
  const {state,run} = setup();
  state.customConstraints = [{type:'expression',expression:{op:'week',project:'A'}}];
  assert.equal(run('removeEntity("project",0)'),false);
  assert.equal(state.participants.length,2);
  assert.equal(run('removeEntity("platform",0)'),true);
  assert.equal(state.locks.A.resourceIndex,0);
  assert.deepEqual(state.participants[0].preferences,[7]);
  state.customConstraints=[];
  assert.equal(run('removeEntity("project",0)'),true);
  assert.equal(state.projectGroups[0].projects.length,0);
  assert.equal(state.locks.A,undefined);
});
