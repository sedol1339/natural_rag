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
