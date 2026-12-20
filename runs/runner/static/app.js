"use strict";
const $ = id => document.getElementById(id);
const labels = {idle:"Свободна", busy:"Занята", offline:"Нет связи", queued:"В очереди",
  running:"В работе", done:"Готово", failed:"Ошибка", cancelled:"Отменено", cancelling:"Отмена…",
  deploy:"Коммит", build:"Сборка", clean:"Очистка", index:"Индекс", infer:"Инференс",
  evaluate:"Оценка · VPS", copy_index:"Копия индекса", copy:"Копия ответов"};
let key = sessionStorage.keyValue || "", dataset = "bl", state, selected, offset = 0;
const escapeText = text => String(text).replaceAll("&","&amp;").replaceAll("<","&lt;").replaceAll(">","&gt;").replaceAll('"',"&quot;");
const active = job => ["queued","running"].includes(job.status);
const stamp = date => new Date(date).toLocaleString("ru-RU");
const statusOf = job => job.status==="running" && job.cancel_requested ? "cancelling" : job.status;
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
    $("dashboardsDialog").close();
    document.querySelector("main").hidden = $("logout").hidden = $("openDashboards").hidden = true;
    $("login").hidden = false;
    throw Error("Неверный ключ доступа");
  }
  const result = await resp.json();
  if(!resp.ok) throw Error(result.error || resp.statusText);
  return result;
}
function renderConfigs(){
  const entries = Object.entries(state.configs);
  const ready = name => state.configs[name]?.index_only ? state.configs[name].flags[0] : state.configs[name]?.flags.every(Boolean);
  $("counts").textContent = `На VPS готовы ${entries.filter(([name])=>ready(name)).length} из ${entries.length}`;
  $("configs").innerHTML = entries.filter(([name,c]) =>
    (name+" "+c.engine).toLowerCase().includes($("filter").value.trim().toLowerCase())
  ).map(([name,c])=>{
    const busy = state.jobs.find(j=>j.config===name && j.dataset===dataset && active(j));
    const needsInputs = c.build_base ? !c.resume || c.resume==="index" : c.resume!=="evaluate";
    const missing = needsInputs && c.missing_inputs.length>0;
    const why = "На VPS нет готовых индексов " + c.missing_inputs.join(", ");
    const sources = c.build_base ? " · для сборки "+c.build_base.split(",").join(", ") : c.base ? " · индекс "+c.base : "";
    const remote = Object.values(state.hosts).some(h=>h.ready?.[dataset+"/"+name]!=null);
    const repeat = (!c.resume && (ready(name)||remote)) ||
      ((!c.resume || c.resume==="index") && c.dependents.length>0);
    const action = busy ? labels[statusOf(busy)] : missing ? "Нет базы" : c.resume ? "Продолжить" : repeat ? "Повторить" : "Запустить";
    const remove = c.exists && !busy ? `<button data-name="${name}" class="delete" title="Удалить результаты" aria-label="Удалить результаты ${name}">×</button>` : "";
    const hint = busy ? "" : c.resume ? " · далее "+labels[c.resume] : remote&&!ready(name) ? " · есть на A100" : "";
    return `<tr><td><b>${name}</b><small>${c.engine}${sources}${hint}</small></td>
      ${c.flags.map((f,i)=>{
        if(i>0 && c.index_only) return "<td></td>";
        if(i===0 && c.missing_inputs.length && (c.base || !f)) return `<td class="shared-index" title="${why}">●</td>`;
        if(i===0 && c.base) return '<td class="shared-index" title="Все общие индексы готовы на VPS">✔</td>';
        return f?'<td class="done" title="Готово">✔</td>':'<td class="wait">—</td>';
      }).join("")}
      <td><button data-name="${name}" data-repeat="${repeat}" ${busy||missing?"disabled":""} ${missing&&!busy?`title="${why}"`:""}>${action}</button>${remove}</td></tr>`;
  }).join("");
}
function render(){
  const jobs = state.jobs;
  $("hosts").innerHTML = Object.entries(state.hosts).sort().map(([ip,h])=>{
    const job=jobs.find(j=>j.host===ip && j.status==="running");
    return `<div><b>A100 · ${ip}</b>　${badge(h.state)} <small>${job?"#"+job.id+" "+job.config+" · "+labels[job.stage]+" "+escapeText(job.progress||""):""} ${escapeText(h.error||"")}</small></div>`;
  }).join("") || "Ожидание серверов A100";
  const judging=jobs.find(j=>j.host==="VPS" && j.status==="running");
  const waitingJudge=jobs.filter(j=>j.host==="VPS" && j.status==="queued").length;
  $("hosts").insertAdjacentHTML("beforeend",`<div><b>VPS · Оценка</b>　${badge(judging?"busy":"idle")} <small>${judging?"#"+judging.id+" "+judging.config+" "+(judging.progress||""):""} · в очереди ${waitingJudge}</small></div>`);
  renderConfigs();
  const running=jobs.filter(j=>j.status==="running");
  const pending=jobs.filter(j=>j.status==="queued").reverse();
  $("pending").textContent = `${running.length} в работе · ${pending.length} в очереди`;
  const order=[...running,...pending,...jobs.filter(j=>!active(j))];
  const job=jobs.find(j=>j.id===selected)||order[0];
  if(job) selected=job.id;
  $("history").innerHTML=order.map(j=>{
    const cancel=active(j) && !j.cancel_requested?'<button data-op="cancel">Отменить</button>':"";
    const button=j.can_force?'<button class="danger" data-op="force-fail">Принудительно завершить</button>':
      j.status==="failed" && !j.copy_invalidated && ["copy_index","copy"].includes(j.stage)?'<button data-op="copy">Повторить копию</button>':"";
    const waiting=j.status==="queued" && j.host!=="VPS" && j.inputs && !Object.values(state.hosts).some(
      h=>j.inputs.split(",").every((b,i)=>h.ready?.[j.dataset+"/"+b]===j.manifest.split(",")[i]));
    return `<div class="row ${selected===j.id?"selected":""}" data-id="${j.id}" tabindex="0">
      <div><b>#${j.id}　${j.config}</b><small>${j.dataset} · ${j.host||stamp(j.created)}${waiting?" · ждёт A100 с "+j.inputs.split(",").join(", "):""}</small></div>
      ${badge(statusOf(j))}${cancel}${button}</div>`;
  }).join("")||"Пока нет запусков";
  $("details").hidden=!job;
  if(!job) return;
  $("job").textContent=`#${job.id} · ${job.config}`;
  $("meta").textContent=[job.dataset,job.gpu_host,job.host,job.progress,job.revision?.slice(0,10),stamp(job.started||job.created),
    job.finished && "→ "+stamp(job.finished),job.error].filter(Boolean).join(" · ");
  const current=state.stages.indexOf(job.stage);
  $("pipeline").innerHTML=state.stages.map((s,i)=>{
    const skipped=job.start_at==="evaluate" && s!=="evaluate" || job.start_at==="infer" && ["index","copy_index"].includes(s);
    if(skipped) return `<span class="skipped" title="Этап пропущен">${labels[s]}</span>`;
    const style=job.status==="done"||i<current?"done":job.status==="cancelled"?"cancelled":i===current?statusOf(job):"wait";
    return `<span class="${style}" title="${labels[style]||""}">${labels[s]}</span>`;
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
  $("openDashboards").hidden=!state.dashboards_available;
  if(!$("dataset").options.length){
    $("dataset").replaceChildren(...state.datasets.map(d=>new Option(d,d,false,d===dataset)));
  }
  $("sync").textContent="Обновлено "+new Date().toLocaleTimeString("ru-RU");
  render();
  await readLog();
}
const pendingDashboards = new Set();
let dashboardsRequest = 0;
function showDashboardStatus(row, running){
  const {name} = row.dataset;
  const open = row.querySelector("a");
  const start = row.querySelector("button");
  const status = row.querySelector("[data-status]");
  const pending = pendingDashboards.has(name);
  if(running && !pending){
    open.href = "/dashboards/"+encodeURIComponent(name)+"/";
    open.removeAttribute("aria-disabled");
  }else{
    open.removeAttribute("href");
    open.setAttribute("aria-disabled","true");
  }
  start.disabled = pending;
  start.textContent = running ? "Перезапустить" : "Запустить";
  status.textContent = pending ? "Запускается…" : running ? "Работает" : "Остановлен";
  status.classList.toggle("done",running && !pending);
}
async function refreshDashboards(){
  const request = ++dashboardsRequest;
  try{
    const {dashboards} = await api("dashboards");
    if(request!==dashboardsRequest) return;
    for(const row of $("dashboards").children){
      if(!pendingDashboards.has(row.dataset.name)) showDashboardStatus(row,dashboards[row.dataset.name]);
    }
    $("dashboardsError").textContent="";
  }catch(err){
    if(request===dashboardsRequest) $("dashboardsError").textContent=err.message;
  }
}
$("openDashboards").onclick=()=>{
  if(!$("dashboards").children.length){
    $("dashboards").innerHTML=state.datasets.map(name=>`
      <li data-name="${escapeText(name)}">
        <div><b>${escapeText(name)}</b><small data-status aria-live="polite">Проверка…</small></div>
        <div class="dashboard-actions">
          <a class="button" aria-disabled="true" target="_blank" rel="noopener">Открыть дашборд</a>
          <button type="button" disabled>Запустить</button>
        </div>
        <small class="failed" data-error role="alert"></small>
      </li>`).join("");
  }
  $("dashboardsDialog").showModal();
  refreshDashboards();
};
$("dashboards").onclick=async e=>{
  const button=e.target.closest("button");
  if(!button) return;
  const row=button.closest("li"), {name}=row.dataset;
  const error=row.querySelector("[data-error]");
  pendingDashboards.add(name);
  showDashboardStatus(row,row.querySelector("a").hasAttribute("href"));
  error.textContent="";
  try{
    await api("dashboards/"+encodeURIComponent(name),{});
    pendingDashboards.delete(name);
    dashboardsRequest++;
    showDashboardStatus(row,true);
  }catch(err){
    error.textContent=err.message;
    pendingDashboards.delete(name);
    await refreshDashboards();
  }
};
let deleting;
function sharedWarning(dependents){
  return dependents.length?"Для "+dependents.join(", ")+" на VPS также удалятся ответы, оценки и логи этих этапов.":"";
}
function changeScope(){
  $("deleteWarning").textContent=$("deleteForm").elements.scope.value==="all"?sharedWarning(deleting.dependents):"";
}
$("deleteForm").onchange=changeScope;
$("cancelDelete").onclick=()=>$("deleteDialog").close();
$("deleteForm").onsubmit=async e=>{
  e.preventDefault();
  const scope=e.target.elements.scope.value;
  $("confirmDelete").disabled=true;
  try{
    $("error").textContent="";
    await api("results/delete",{...deleting,scope,confirmed:true});
    $("deleteDialog").close();
    await refresh();
  }catch(err){$("deleteDialog").close();report(err)}
  finally{$("confirmDelete").disabled=false}
};
$("configs").onclick=async e=>{
  const btn=e.target.closest("button");
  if(!btn) return;
  const config=btn.dataset.name, c=state.configs[config];
  if(btn.classList.contains("delete")){
    deleting={config,dataset,dependents:c.dependents};
    $("deleteName").textContent=dataset+" / "+config;
    const options=$("deleteForm").elements.scope;
    options[0].disabled=!c.flags[1];
    options[1].disabled=c.index_only||!c.flags[0];
    options.value=c.index_only?"all":c.flags[1]?"evaluate":c.flags[0]?"infer":"all";
    changeScope();
    $("deleteDialog").showModal();
    return;
  }
  const replace=btn.dataset.repeat==="true";
  const overwriteRemote=c.resume==="infer" && !c.reset &&
    Object.values(state.hosts).some(h=>h.ready?.[dataset+"/"+config]!=null);
  const confirmed=replace||overwriteRemote;
  if(overwriteRemote && !confirm("Передать сохранённый индекс с VPS и заменить прежний результат на выбранной A100?")) return;
  if(replace && !confirm(`Удалить результаты ${dataset}/${config} на VPS и выбранной A100 и запустить заново?\n${sharedWarning(c.dependents)}`)) return;
  btn.disabled=true;
  try{
    $("error").textContent="";
    select((await api("jobs",{config,dataset,confirmed,resume:Boolean(c.resume),dependents:replace?c.dependents:[]})).id);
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
    if(op==="cancel"){
      const job=state.jobs.find(j=>j.id===selected);
      if(!confirm(`Отменить запуск #${job.id} · ${job.dataset}/${job.config}? Готовые результаты на VPS сохранятся.`)) return;
      await api(`jobs/${job.id}/cancel`,{});
    }else if(op==="force-fail"){
      const job=state.jobs.find(j=>j.id===selected);
      if(!confirm(`Принудительно завершить #${job.id} · ${job.dataset}/${job.config} на ${job.host}?\n\nЗадание получит статус «Ошибка». Данные на VPS сохранятся. Очередь больше не примет результаты этого запуска с A100.\n\nПроцесс на A100 может продолжать работу и расходовать ресурсы.`)) return;
      await api(`jobs/${job.id}/force-fail`,{confirmed:true});
    }else if(op) await api(`jobs/${selected}/${op}`,{});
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
  if($("dashboardsDialog").open) await refreshDashboards();
  setTimeout(poll,4000);
}
poll();
