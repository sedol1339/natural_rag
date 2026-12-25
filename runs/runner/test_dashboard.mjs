import assert from "node:assert/strict";
import {readFileSync} from "node:fs";
import {createRequire} from "node:module";
import test from "node:test";

// Reuse the results dashboard's test dependency. The runner itself needs no Node packages.
const require = createRequire(new URL("../../natural_rag/dashboard/frontend/package.json", import.meta.url));
const {JSDOM} = require("jsdom");
const source = name => readFileSync(new URL("static/" + name, import.meta.url), "utf8");

function dashboard(t){
  const {window} = new JSDOM(source("index.html"), {url:"http://localhost/", runScripts:"outside-only"});
  t.after(()=>window.close());
  window.setTimeout = ()=>{};
  window.eval(source("app.js") + "\nwindow.paint = data => { state = data; render(); };");
  return (config, jobs=[], hosts={})=>{
    const sample = {engine:"shared", dependents:[], flags:[false,false,false], missing_inputs:[],
                    build_base:"plain,roc", ...config};
    window.paint({configs:{sample}, jobs, hosts, stages:["index","copy_index","infer"]});
    const doc = window.document;
    const cell = doc.querySelector("#configs td:nth-child(2)");
    const button = doc.querySelector("#configs button");
    return {index:[cell.className, cell.textContent], action:[button.textContent, button.disabled],
            title:cell.title, history:doc.getElementById("history").textContent};
  };
}

test("build inputs gate indexing while saved indexes remain usable", t=>{
  const show = dashboard(t);
  const missing = {missing_inputs:["roc"]};
  const blocked = show(missing);
  assert.deepEqual(blocked.index, ["shared-index","●"]);
  assert.match(blocked.title, /roc/);
  assert.deepEqual(blocked.action, ["Missing inputs",true]);
  assert.deepEqual(show({...missing,resume:"index"}).action, ["Missing inputs",true]);
  assert.deepEqual(show({}).index, ["wait","—"]);
  assert.deepEqual(show({}).action, ["Start",false]);
  for(const resume of ["infer","evaluate"]){
    const saved = show({...missing, flags:[true,resume==="evaluate",false], resume});
    assert.deepEqual(saved.index, ["done","✔"]);
    assert.deepEqual(saved.action, ["Resume",false]);
  }
  const complete = {flags:[true,true,true]};
  assert.deepEqual(show(complete).action, ["Rerun",false]);
  assert.deepEqual(show({...complete,...missing}).index, ["done","✔"]);
  assert.deepEqual(show({...complete,...missing}).action, ["Missing inputs",true]);
  assert.deepEqual(show({build_base:null,base:"plain"}).index, ["shared-index","✔"]);
});

test("show required input transfer before the build", t=>{
  const show = dashboard(t);
  const job = {id:1,config:"sample",dataset:"bl",status:"queued",inputs:"plain,roc",manifest:"a,b"};
  const first = {ready:{"bl/plain":"a"}}, second = {ready:{"bl/roc":"b"}};
  assert.match(show({},[job],{first,second}).history, /requires a copy from the VPS/);
  first.ready["bl/roc"] = "b";
  assert.doesNotMatch(show({},[job],{first}).history, /requires a copy from the VPS/);
  assert.doesNotMatch(show({},[{...job,stage:"copy_index",inputs:null}]).history, /requires a copy from the VPS/);
});

test("switch presets and submit the selected pair", async t=>{
  const {window} = new JSDOM(source("index.html"), {url:"http://localhost/", runScripts:"outside-only"});
  t.after(()=>window.close());
  window.setTimeout = ()=>{};
  const presets = ["Qwen3.6_35B_preset", "Astra6.3_preset"];
  const posts = [];
  window.fetch = async (url, init)=>{
    if(init.body) posts.push(JSON.parse(init.body));
    const preset = new URL(url,window.location).searchParams.get("preset") || presets[0];
    const sample = {engine:"shared",dependents:[],flags:[false,false,false],missing_inputs:[]};
    return {ok:true,json:async()=>({preset,presets,dataset:"bl",datasets:["bl"],configs:{sample},
      hosts:{},jobs:[],stages:[],id:1,offset:0})};
  };
  window.eval(source("app.js") + '\nkey="test"; window.refreshRuns=refresh;');
  await window.refreshRuns();
  const select = window.document.getElementById("preset");
  assert.equal(select.value,presets[0]);
  select.value=presets[1];
  select.dispatchEvent(new window.Event("change"));
  await new Promise(resolve=>setImmediate(resolve));
  await window.document.getElementById("configs").onclick({target:window.document.querySelector("#configs button")});
  assert.equal(posts[0].config,"sample");
  assert.equal(posts[0].preset,presets[1]);
});
