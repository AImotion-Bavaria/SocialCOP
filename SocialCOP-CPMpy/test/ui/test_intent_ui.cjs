const test = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const vm = require('node:vm');

function workspace() {
  class Element {
    constructor(){this.children=[];this.value='';this.classList={add(){},remove(){},toggle(){}};}
    set innerHTML(value){this.html=value;this.children=[];}
    get innerHTML(){return this.html || '';}
    append(...items){this.children.push(...items);}
    querySelector(){return this;}
    querySelectorAll(){return [];}
    setAttribute(){}
    scrollIntoView(){}
  }
  const nodes = new Map();
  const node = selector => {if(!nodes.has(selector))nodes.set(selector,new Element());return nodes.get(selector);};
  node('[name=objective]:checked').value='utilitarian';
  node('#minimum').value='0';
  const calls=[];
  const context=vm.createContext({structuredClone,console,setTimeout,
    document:{querySelector:node,querySelectorAll:()=>[],createElement:()=>new Element()},
    fetch:async (url, options)=>{
      const payload=JSON.parse(options.body);calls.push({url,payload});
      const rule=payload.custom_constraints[0];
      if(rule.scope==='unresolved')return {ok:true,json:async()=>({status:'needs_clarification',message:'Klärung nötig',intent_reviews:[{index:0,rule,status:'distinguishable',question:'Zeitumfang?',message:'Unterschied gefunden',witness:[{project:'<img src=x>',slot:'Labor KW 12'}]}]})};
      return {ok:true,json:async()=>({status:'optimal',assignments:[],metrics:{},applied_constraints:[]})};
    }});
  let source=fs.readFileSync(path.join(__dirname,'../../src/socialcop_web/static/app.js'),'utf8').replace(/render\(\);\s*$/,'');
  vm.runInContext(source,context);
  vm.runInContext('state.customConstraints=[{type:"intent",kind:"platform_count",platform:"Labor",limit:2,scope:"unresolved"}]; show = result => { state.lastResult = result; };',context);
  return {context,node,calls,run:code=>vm.runInContext(code,context)};
}

test('unresolved scope blocks a plan and explicit choice resumes solving',async()=>{
  const {run,node,calls}=workspace();
  await run('solveScenario(false)');
  assert.equal(calls.length,1);
  assert.equal(run('state.revisions.length'),0);
  assert.equal(run('state.lastPayload'),null);
  const host=node('#result');
  const witness=host.children.find(child=>child.textContent==='<img src=x>: Labor KW 12');
  assert.ok(witness);
  assert.equal(witness.innerHTML,'');
  const choice=host.children.find(child=>child.textContent==='Insgesamt im Planungshorizont');
  await choice.onclick();
  assert.equal(run('state.customConstraints[0].scope'),'total');
  assert.equal(run('state.revisions.length'),1);
  assert.equal(calls[1].payload.custom_constraints[0].scope,'total');
});

test('a stale clarification cannot change confirmed intent',async()=>{
  const {run,node,calls}=workspace();
  await run('solveScenario(false)');
  const choice=node('#result').children.find(child=>child.textContent==='Pro Kalenderwoche');
  run('state.planningWeeks += 1');
  await choice.onclick();
  assert.equal(calls.length,1);
  assert.equal(run('state.customConstraints[0].scope'),'unresolved');
  assert.match(node('#result').textContent,/erneut/);
});
