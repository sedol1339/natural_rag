"use strict";
const $ = id => document.getElementById(id);
const labels = {idle:"Свободна", busy:"Занята", offline:"Нет связи", queued:"В очереди",
  running:"В работе", done:"Готово", failed:"Ошибка", cancelled:"Снято",
  deploy:"Коммит", build:"Сборка", clean:"Очистка", index:"Индекс", infer:"Инференс",
  evaluate:"Оценка", copy:"Копирование"};
let key = sessionStorage.keyValue || "", dataset = "bl_medium", state, selected, offset = 0;
const escapeText = text => String(text).replaceAll("&","&amp;").replaceAll("<","&lt;").replaceAll(">","&gt;").replaceAll('"',"&quot;");
const active = job => ["queued","running"].includes(job.status);
const stamp = date => new Date(date).toLocaleString("ru-RU");
const badge = status => `<b class="${status}">${labels[status]}</b>`;

function logout(){
  sessionStorage.clear();
  location.reload();
}
async function api(url, body){
  const init = {headers:{Authorization:"Bearer "+key}};
  if(body){
    init.method = "POST";
    init.headers["Content-Type"] = "application/json";
    init.body = JSON.stringify(body);
  }
  const resp = await fetch("/api/"+url,init);
  if(resp.status===401){
    sessionStorage.clear();
    key = "";
    document.querySelector("main").hidden = $("logout").hidden = true;
    $("login").hidden = false;
    throw Error("Неверный ключ доступа");
  }
  const result = await resp.json();
  if(!resp.ok) throw Error(result.error || resp.statusText);
  return result;
}
function renderConfigs(){
  const entries = Object.entries(state.configs);
  const ready = name => state.configs[name]?.flags.every(Boolean);
  $("counts").textContent = `На VPS готовы ${entries.filter(([name])=>ready(name)).length} из ${entries.length}`;
  $("configs").innerHTML = entries.filter(([name,c]) =>
    (name+" "+c.engine).toLowerCase().includes($("filter").value.trim().toLowerCase())
  ).map(([name,c])=>{
    const busy = state.jobs.find(j=>j.config===name && j.dataset===dataset && active(j));
    const missing = c.base && !ready(c.base);
    const remote = Object.values(state.hosts).some(h=>h.ready?.[dataset+"/"+name]!=null);
    const action = busy ? labels[busy.status] : missing ? "Нет базы" : ready(name)||remote ? "Повторить" : "Запустить";
    return `<tr><td><b>${name}</b><small>${c.engine}${c.base?" · индекс "+c.base:""}${remote&&!ready(name)?" · есть на A100":""}</small></td>
      ${c.flags.map(f=>f?'<td class="done" title="Готово">✔</td>':'<td class="wait">—</td>').join("")}
      <td><button data-name="${name}" data-repeat="${ready(name)||remote}" ${busy||missing?"disabled":""}>${action}</button></td></tr>`;
  }).join("");
}
function render(){
  const jobs = state.jobs;
  $("hosts").innerHTML = Object.entries(state.hosts).sort().map(([ip,h])=>{
    const job=jobs.find(j=>j.host===ip && j.status==="running");
    return `<div><b>A100 · ${ip}</b>　${badge(h.state)} <small>${job?"#"+job.id+" "+job.config+" · "+labels[job.stage]+" "+escapeText(job.progress||""):""} ${escapeText(h.error||"")}</small></div>`;
  }).join("") || "Ожидание серверов A100";
  renderConfigs();
  const running=jobs.filter(j=>j.status==="running");
  const pending=jobs.filter(j=>j.status==="queued").reverse();
  $("pending").textContent = `${running.length} в работе · ${pending.length} в очереди`;
  const order=[...running,...pending,...jobs.filter(j=>!active(j))];
  const job=jobs.find(j=>j.id===selected)||order[0];
  if(job) selected=job.id;
  $("history").innerHTML=order.map(j=>{
    const button=j.status==="queued"?'<button data-op="cancel">Снять</button>':
      j.status==="failed" && j.stage==="copy"?'<button data-op="copy">Повторить копию</button>':"";
    const waiting=j.status==="queued" && j.base && !Object.values(state.hosts).some(
      h=>h.ready?.[j.dataset+"/"+j.base]===j.manifest);
    return `<div class="row ${selected===j.id?"selected":""}" data-id="${j.id}" tabindex="0">
      <div><b>#${j.id}　${j.config}</b><small>${j.dataset} · ${j.host||stamp(j.created)}${waiting?" · ждёт A100 с индексом "+j.base:""}</small></div>
      ${badge(j.status)}${button}</div>`;
  }).join("")||"Пока нет запусков";
  $("details").hidden=!job;
  if(!job) return;
  $("job").textContent=`#${job.id} · ${job.config}`;
  $("meta").textContent=[job.dataset,job.host,job.progress,job.revision?.slice(0,10),stamp(job.started||job.created),
    job.finished && "→ "+stamp(job.finished),job.error].filter(Boolean).join(" · ");
  const current=state.stages.indexOf(job.stage);
  $("pipeline").innerHTML=state.stages.map((s,i)=>{
    const style=job.status==="done"||i<current?"done":i===current?job.status:"wait";
    return `<span class="${style}">${labels[s]}</span>`;
  }).join("");
}
async function readLog(){
  if(!selected) return;
  const id=selected, start=offset;
  const chunk=await api(`jobs/${id}/log?offset=${start}`);
  if(selected!==id || start!==offset) return;
  offset=chunk.offset;
  if(chunk.text){
    $("log").textContent=($("log").textContent+chunk.text).slice(-300000);
    if($("follow").checked) $("log").scrollTop=$("log").scrollHeight;
  }
}
function select(id){
  selected=id;
  offset=0;
  $("log").textContent="";
}
function report(err){$("error").textContent=err.message}
async function refresh(){
  if(!key) return;
  const current=dataset;
  const result=await api("state?dataset="+current);
  if(current!==dataset) return;
  state=result;
  sessionStorage.keyValue=key;
  $("login").hidden=true;
  document.querySelector("main").hidden=$("logout").hidden=false;
  if(!$("dataset").options.length){
    $("dataset").replaceChildren(...state.datasets.map(d=>new Option(d,d,false,d===dataset)));
  }
  $("sync").textContent="Обновлено "+new Date().toLocaleTimeString("ru-RU");
  render();
  await readLog();
}
$("configs").onclick=async e=>{
  const btn=e.target.closest("button");
  if(!btn) return;
  const config=btn.dataset.name, confirmed=btn.dataset.repeat==="true";
  const links=Object.entries(state.configs).filter(([,c])=>c.base===config && c.flags[0]).map(([n])=>n);
  const warning=links.length?"\nОбщий индекс изменится и для "+links.join(", ")+". Старые ответы могут устареть.":"";
  if(confirmed && !confirm(`Удалить результаты ${dataset}/${config} на VPS и выбранной A100 и запустить заново?${warning}`)) return;
  btn.disabled=true;
  try{
    $("error").textContent="";
    select((await api("jobs",{config,dataset,confirmed})).id);
    await refresh();
  }catch(err){report(err);btn.disabled=false}
};
$("history").onclick=async e=>{
  const row=e.target.closest("[data-id]");
  if(!row) return;
  select(Number(row.dataset.id));
  const op=e.target.dataset.op;
  try{
    $("error").textContent="";
    if(op) await api(`jobs/${selected}/${op}`,{});
    render();
    await refresh();
  }catch(err){report(err)}
};
$("history").onkeydown=e=>{if(e.key==="Enter" && e.target.matches(".row")) e.target.click()};
$("login").onsubmit=e=>{
  e.preventDefault();
  key=$("key").value.trim();
  $("key").value="";
  $("error").textContent="";
  refresh().catch(report);
};
$("filter").oninput=renderConfigs;
$("dataset").onchange=e=>{dataset=e.target.value;refresh().catch(report)};
$("logout").onclick=logout;
async function poll(){
  try{await refresh()}catch(err){report(err)}
  setTimeout(poll,4000);
}
poll();
