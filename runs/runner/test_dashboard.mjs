import assert from "node:assert/strict";
import {readFileSync} from "node:fs";
import {createRequire} from "node:module";
import test from "node:test";

// Reuse the results dashboard's test dependency. The runner itself needs no Node packages.
const require = createRequire(new URL("../../natural_rag/dashboard/frontend/package.json", import.meta.url));
const {JSDOM} = require("jsdom");
const source = name => readFileSync(new URL("static/" + name, import.meta.url), "utf8");

test("open a long log at its tail and hold the viewport when Follow is off", async t=>{
  const {window} = new JSDOM(source("index.html"), {url:"http://localhost/", runScripts:"outside-only"});
  t.after(()=>window.close());
  window.setTimeout = ()=>{};
  const urls = [];
  let latest = {text:"recent line\n",offset:1200000};
  window.fetch = async url=>{
    urls.push(url);
    const chunk = url.endsWith("tail=1") ? latest : {text:"appended line\n",offset:1200014};
    return {ok:true,json:async()=>chunk};
  };
  window.eval(source("app.js") + "\nwindow.selectRun = select; window.readRunLog = readLog;");
  const log = window.document.getElementById("log");
  const follow = window.document.getElementById("follow");
  window.selectRun(333);
  await window.readRunLog();
  assert.equal(log.textContent, "recent line\n");
  window.selectRun(333);
  await window.readRunLog();
  assert.equal(log.textContent, "recent line\nappended line\n");
  follow.checked = false;
  await window.readRunLog();
  assert.deepEqual(urls, ["/api/jobs/333/log?tail=1", "/api/jobs/333/log?offset=1200000"]);
  assert.equal(log.textContent, "recent line\nappended line\n");
  latest = {text:"latest line\n",offset:1320000};
  follow.checked = true;
  follow.dispatchEvent(new window.Event("change"));
  await new Promise(resolve=>setImmediate(resolve));
  assert.equal(urls.at(-1), "/api/jobs/333/log?tail=1");
  assert.equal(log.textContent, "latest line\n");
});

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
  const presets = ["Qwen 3.6 35B", "Astra 6.3"];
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
