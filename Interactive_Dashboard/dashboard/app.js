/* ACDC Option 4 · no external services or run-time model fitting. */
(() => {
"use strict";
const D = window.ACDC_DATA;
const $ = id => document.getElementById(id);
if (!D || D.schema !== 1 || D.rows.length !== 15153) {
  document.body.innerHTML = "<main><h1>Dashboard data unavailable</h1><p>Keep data.js beside index.html and reopen the dashboard.</p></main>";
  return;
}
const fmt = new Intl.NumberFormat("en-GB");
const format = (n, digits=0) => n == null || !Number.isFinite(n) ? "Not available" : n.toLocaleString("en-GB",{minimumFractionDigits:digits,maximumFractionDigits:digits});
const money = x => x == null ? "Not available" : "€"+format(x,2);
const pct = x => x == null ? "Not available" : format(x*100,1)+"%";
const decimal = (x, unit="") => x==null?"Not available":format(x,1)+unit;
const esc = v => String(v ?? "").replaceAll("&","&amp;").replaceAll("<","&lt;").replaceAll(">","&gt;").replaceAll('"',"&quot;").replaceAll("'","&#39;");
const rows = D.rows.map(values => Object.fromEntries(D.fields.map((k,i)=>[k,values[i]])));
const colors = {final:["#657d88","#218fbb","#237c56","#8862bb","#d28536","#c24e73"],value:["#657d88","#218fbb","#d28536","#237c56"],behavior:["#d28536","#218fbb","#8862bb","#237c56"]};
const viewNames = {final:"Final segmentation",value:"Value perspective (B)",behavior:"Behavioral perspective"};
const labelKey = {final:"final_cluster",value:"value_kmeans_addons",behavior:"behavioral_cluster"};
const titles = {final:"Final customer segments",value:"Value-based customer segments",behavior:"Behavioral customer segments"};
const map = Object.fromEntries(Object.entries(D.views).map(([v,d])=>[v,new Map(d.groups.map((g,i)=>[g.id,{...g,color:colors[v][i]}]))]));
const state = {view:"final",groups:new Set(map.final.keys()),status:"all",search:"",page:0,yaw:-.58,pitch:.42,zoom:1,visible:[],projected:[]};
const canvas=$("plot"),ctx=canvas.getContext("2d");
const perPage=8;
let pending=false,toastTimer,drag=null;
const median=(items,key)=>{
  const numbers=items.map(x=>x[key]).filter(Number.isFinite).sort((a,b)=>a-b);
  if(!numbers.length)return null;
  const i=Math.floor(numbers.length/2);
  return numbers.length%2?numbers[i]:(numbers[i-1]+numbers[i])/2;
};
const groupFor=(r,v=state.view)=>map[v].get(r[labelKey[v]]);
const displayName=g=>g.name;
const displaySegment=(g,v)=>v==="behavior"?"H"+g.id:v==="value"?"B"+g.id:String(g.id);
function toast(message){$("toast").textContent=message;$("toast").hidden=false;clearTimeout(toastTimer);toastTimer=setTimeout(()=>$("toast").hidden=true,2400);}
function filters(){
  const q=state.search.trim().toUpperCase();
  state.visible=rows.filter(r=>state.groups.has(r[labelKey[state.view]]) &&
    (state.status==="all"||(state.status==="active"&&r.is_active)||(state.status==="ended"&&!r.is_active)) &&
    (!q||r.member_id.toUpperCase().includes(q)));
  state.page=0;
  render();
}
function renderGroupFilters(){
  const counts=new Map();
  for(const r of state.visible) counts.set(r[labelKey[state.view]],(counts.get(r[labelKey[state.view]])||0)+1);
  $("groupFilters").innerHTML=[...map[state.view].values()].map(g=>`<label class="group-filter"><input type="checkbox" data-group="${g.id}" ${state.groups.has(g.id)?"checked":""}><span class="dot" style="background:${g.color}"></span><span class="label-name">${esc(displaySegment(g,state.view))} · ${esc(displayName(g))}</span><span class="count">${fmt.format(counts.get(g.id)||0)}</span></label>`).join("");
  for(const c of $("groupFilters").querySelectorAll("input")) c.addEventListener("change",()=>{const id=Number(c.dataset.group);c.checked?state.groups.add(id):state.groups.delete(id);filters();$("groupFilters").querySelector(`[data-group="${id}"]`)?.focus();});
}
function render(){
  const count=state.visible.length,active=state.visible.filter(r=>r.is_active).length,meta=D.views[state.view];
  $("metricN").textContent=fmt.format(count);$("metricNSub").textContent=pct(count/rows.length)+" of 15,153 retained IDs";
  $("metricActive").textContent=fmt.format(active);$("metricActiveSub").textContent=count?pct(active/count)+" of visible memberships":"No visible memberships";
  $("metricValue").textContent=money(median(state.visible,"monthly_value"));
  $("metricUsage").textContent=pct(median(state.visible,"usage_rate"));
  $("chartTitle").textContent=titles[state.view];$("chartNote").textContent=meta.note;
  $("axisNote").textContent=state.view==="final"?"3 principal components · equal axis scale":"Standard scores (z) · equal axis scale";
  $("plotCount").textContent=fmt.format(count)+" of "+fmt.format(rows.length)+" memberships · no sampling";
  $("filterMessage").textContent=fmt.format(count)+" matching memberships";
  $("emptyPlot").hidden=count!==0;
  $("exportMembers").disabled=count===0;$("exportProfiles").disabled=false;
  $("tooltip").hidden=true;
  renderGroupFilters();renderProfiles();renderCustomers();scheduleDraw();
}
function renderProfiles(){
  const countBy=new Map();
  for(const r of state.visible) countBy.set(r[labelKey[state.view]],(countBy.get(r[labelKey[state.view]])||0)+1);
  $("profilesBody").innerHTML=[...map[state.view].values()].map(g=>`<tr><td><button class="profile-action" data-profile="${g.id}" title="Open segment details"><span class="segment-cell"><i class="dot" style="background:${g.color}"></i><span>${esc(displaySegment(g,state.view))} · ${esc(displayName(g))}</span></span></button></td><td>${fmt.format(countBy.get(g.id)||0)} / ${fmt.format(g.n)}</td><td>${money(g.monthly)}</td><td>${pct(g.usage)}</td><td>${decimal(g.tenure," mo")}</td><td>${format(g.addons,2)}</td><td>${fmt.format(g.active)}</td></tr>`).join("");
  for(const b of $("profilesBody").querySelectorAll("button")) b.onclick=()=>openProfile(Number(b.dataset.profile));
}
function renderCustomers(){
  const total=state.visible.length,nPages=Math.max(1,Math.ceil(total/perPage));state.page=Math.min(state.page,nPages-1);
  const start=state.page*perPage,subset=state.visible.slice(start,start+perPage);
  $("resultRange").textContent=total?`${fmt.format(start+1)}–${fmt.format(start+subset.length)} of ${fmt.format(total)}`:"0 results";
  $("customerBody").innerHTML=subset.length?subset.map(r=>{const g=groupFor(r);return `<tr><td><button class="detail-link" data-member="${esc(r.member_id)}">${esc(r.member_id)}</button></td><td><span class="segment-cell"><i class="dot" style="background:${g.color}"></i>${esc(displaySegment(g,state.view))} · ${esc(displayName(g))}</span></td><td><span class="tag ${r.is_active?"":"ended"}">${r.is_active?"Active":"Ended"}</span></td><td>${money(r.monthly_value)}</td><td>${pct(r.usage_rate)}</td><td>${decimal(r.tenure_months," mo")}</td><td><button class="detail-link" data-member="${esc(r.member_id)}">Open details</button></td></tr>`}).join(""):'<tr><td colspan="7">No memberships match your filters.</td></tr>';
  const byID=new Map(subset.map(r=>[r.member_id,r]));
  for(const b of $("customerBody").querySelectorAll("button")) b.onclick=()=>openMember(byID.get(b.dataset.member));
  $("pageLabel").textContent=`Page ${state.page+1} of ${nPages}`;
  $("prev").disabled=state.page===0;$("next").disabled=state.page>=nPages-1;
}
function benchmark(g){return `<div class="detail-bench"><h3>Full segment benchmarks · ${esc(g.name)}</h3><p><strong>${fmt.format(g.n)}</strong> memberships · <strong>${fmt.format(g.active)}</strong> active at extraction</p><p>Median monthly value ${money(g.monthly)} · Value per visit ${money(g.value_per_visit)} · Utilization ${pct(g.usage)} · Tenure ${decimal(g.tenure," months")} · Mean add-ons ${format(g.addons,2)}</p><p>Active dormant: ${fmt.format(g.dormant)} of ${fmt.format(g.valid_gap)} active memberships with valid gaps</p>${g.renewed_pct!=null?`<p>Renewed: ${format(g.renewed_pct,2)}% · Early churn: ${format(g.early_churn_pct,2)}% (observed records)</p>`:""}</div>`;}
function recommend(g){return g.recommendation?`<div class="detail-recommendation"><strong>Proposed action · ${esc(g.name)}</strong><p>${esc(g.recommendation)}</p><p><strong>Leading KPI:</strong> ${esc(g.kpi_lead)}</p><p><strong>Lagging KPI:</strong> ${esc(g.kpi_lag)}</p></div>`:"";}
function openMember(r){
  if(!r)return;
  const g=groupFor(r),final=groupFor(r,"final");
  $("detailID").textContent=r.member_id;
  $("detailDialog").querySelector(".eyebrow").textContent="MEMBERSHIP DETAIL";
  const dormant=r.active_dormant==null?"Not applicable / unknown":r.active_dormant===1?"Yes":"No";
  const stats=[["Monthly value",money(r.monthly_value)],["Value per visit",money(r.value_per_visit)],["Utilization",pct(r.usage_rate)],["Tenure",decimal(r.tenure_months," mo")],["Add-ons",format(r.n_add_ons)],["Days since last visit",r.days_since_last_visit==null?"Not available":format(r.days_since_last_visit)]];
  $("detailContent").innerHTML=`<span class="tag ${r.is_active?"":"ended"}">${r.is_active?"Active at extraction":"Ended at extraction"}</span> <span class="muted"> · ${esc(r.plan_tier)}</span>
    <div class="modal-assignments">${Object.keys(map).map(v=>{const a=groupFor(r,v);return `<article class="${v===state.view?"current":""}"><small>${esc(viewNames[v])}</small><strong>${esc(displaySegment(a,v))} · ${esc(a.name)}</strong></article>`}).join("")}</div>
    <h3>Observed member characteristics</h3><div class="detail-stats">${stats.map(([k,v])=>`<div><small>${esc(k)}</small><strong>${esc(v)}</strong></div>`).join("")}</div>
    <p class="muted">Dormant: ${esc(dormant)} · Financial review flag: ${r.financial_review?"Yes":"No"}</p><br>
    ${benchmark(g)}${recommend(final)}<p class="muted" style="margin-top:10px">Blank observations were not imputed for this profile display. The fitted model used notebook preprocessing.</p>`;
  $("detailDialog").showModal();
}
function openProfile(id){
  const g=map[state.view].get(id);
  $("detailDialog").querySelector(".eyebrow").textContent="SEGMENT DETAIL";
  $("detailID").textContent=displaySegment(g,state.view)+" · "+displayName(g);
  $("detailContent").innerHTML=benchmark(g)+recommend(g)+`<p class="muted" style="margin-top:10px">Full selected-perspective cohort, independent of dashboard filters.</p>`;
  $("detailDialog").showModal();
}
$("closeDetail").onclick=()=>$("detailDialog").close();
$("detailDialog").addEventListener("click",event=>{if(event.target===$("detailDialog"))$("detailDialog").close();});
function resetCamera(){state.yaw=-.58;state.pitch=.42;state.zoom=1;scheduleDraw();}
function setView(v){
  if(!map[v]||state.view===v)return;
  state.view=v;state.groups=new Set(map[v].keys());
  document.querySelectorAll("[data-view]").forEach(b=>{b.classList.toggle("selected",b.dataset.view===v);b.setAttribute("aria-pressed",String(b.dataset.view===v));});
  resetCamera();filters();
}
document.querySelectorAll("[data-view]").forEach(b=>b.onclick=()=>setView(b.dataset.view));
$("status").onchange=e=>{state.status=e.target.value;filters();};
$("search").oninput=e=>{state.search=e.target.value;filters();};
$("allGroups").onclick=()=>{state.groups=new Set(map[state.view].keys());filters();};
$("noGroups").onclick=()=>{state.groups.clear();filters();};
$("resetAll").onclick=()=>{state.status="all";state.search="";$("status").value="all";$("search").value="";state.groups=new Set(map[state.view].keys());resetCamera();filters();};
$("prev").onclick=()=>{state.page--;renderCustomers();};$("next").onclick=()=>{state.page++;renderCustomers();};
/* Orthographic 3D projection of actual coordinates. Rotation is around Y and X;
   identical scaling for all three dimensions. Depth sorting controls painter order. */
function project(x,y,z,w,h,range){
  const cy=Math.cos(state.yaw),sy=Math.sin(state.yaw),cp=Math.cos(state.pitch),sp=Math.sin(state.pitch);
  const x1=cy*x+sy*z,z1=-sy*x+cy*z, y1=cp*y-sp*z1,z2=sp*y+cp*z1;
  const scale=Math.min(w,h)*.35/range*state.zoom;
  return {x:w*.50+x1*scale,y:h*.49-y1*scale,z:z2};
}
function scheduleDraw(){if(pending)return;pending=true;requestAnimationFrame(()=>{pending=false;draw();});}
function draw(){
  const rect=canvas.getBoundingClientRect(),w=rect.width,h=rect.height,dpr=Math.min(window.devicePixelRatio||1,2);
  if(!w||!h)return;
  if(canvas.width!==Math.round(w*dpr)||canvas.height!==Math.round(h*dpr)){canvas.width=Math.round(w*dpr);canvas.height=Math.round(h*dpr);}
  ctx.setTransform(dpr,0,0,dpr,0,0);ctx.fillStyle="#f8fbf9";ctx.fillRect(0,0,w,h);
  const meta=D.views[state.view],range=meta.range;
  const pr=(x,y,z)=>project(x,y,z,w,h,range);
  const line=(a,b,color,width=1)=>{ctx.beginPath();ctx.strokeStyle=color;ctx.lineWidth=width;ctx.moveTo(a.x,a.y);ctx.lineTo(b.x,b.y);ctx.stroke();};
  // Subtle 3D reference grid on the negative-Y plane, and bounded box.
  for(let i=0;i<=4;i++){const t=-range+2*range*i/4;line(pr(-range,-range,t),pr(range,-range,t),"#dce8e1");line(pr(t,-range,-range),pr(t,-range,range),"#dce8e1");}
  const vertices=[];for(const x of [-range,range])for(const y of [-range,range])for(const z of [-range,range])vertices.push([x,y,z]);
  for(let i=0;i<8;i++)for(let j=i+1;j<8;j++){const a=vertices[i],b=vertices[j];if(a.filter((v,k)=>v!==b[k]).length===1)line(pr(...a),pr(...b),"#d7e4dc",.7);}
  const axes=[["#344f69",range,0,0],["#2b765a",0,range,0],["#98713d",0,0,range]];
  axes.forEach(([color,x,y,z],i)=>{
    const a=pr(-x,-y,-z),b=pr(x,y,z);line(a,b,color,1.3);
    const origin=pr(0,0,0);ctx.beginPath();ctx.fillStyle=color;ctx.arc(b.x,b.y,3,0,Math.PI*2);ctx.fill();
    const label=meta.axes[i];ctx.font="600 11px Segoe UI, Arial";ctx.fillStyle=color;ctx.textBaseline="middle";
    const tw=ctx.measureText(label).width;const dx=b.x>=origin.x?7:-tw-7;
    const tx=Math.max(5,Math.min(w-tw-5,b.x+dx)),ty=Math.max(13,Math.min(h-22,b.y+(b.y<origin.y?-8:8)));
    ctx.fillText(label,tx,ty);
  });
  const prefix=state.view;
  const points=state.visible.map(r=>({...pr(r[prefix+"_x"],r[prefix+"_y"],r[prefix+"_z"]),r,g:groupFor(r)})).sort((a,b)=>a.z-b.z);
  const radius=state.visible.length<25?5:state.visible.length<500?3.5:2.5;
  ctx.globalAlpha=state.visible.length>1000?.53:.83;
  for(const p of points){ctx.fillStyle=p.g.color;ctx.beginPath();ctx.arc(p.x,p.y,radius,0,Math.PI*2);ctx.fill();}
  ctx.globalAlpha=1;
  state.projected=points;
  // Legend is included on image export to remain understandable outside the app.
  let lx=13,ly=15;ctx.font="600 11px Segoe UI, Arial";ctx.textBaseline="middle";
  const legend=[...map[state.view].values()].filter(g=>state.groups.has(g.id));
  for(const g of legend){const label=displaySegment(g,state.view)+" · "+displayName(g),tw=ctx.measureText(label).width+29;if(lx+tw>w-50){lx=13;ly+=19;}ctx.fillStyle="#f8fbf9e8";ctx.fillRect(lx-4,ly-8,tw,17);ctx.fillStyle=g.color;ctx.beginPath();ctx.arc(lx+4,ly,4,0,Math.PI*2);ctx.fill();ctx.fillStyle="#243e34";ctx.fillText(label,lx+12,ly);lx+=tw;}
}
function pick(x,y){
  let target=null,best=9**2;
  for(let i=state.projected.length-1;i>=0;i--){const p=state.projected[i],d=(p.x-x)**2+(p.y-y)**2;if(d<best){best=d;target=p;}}
  return target;
}
function local(e){const rect=canvas.getBoundingClientRect();return [e.clientX-rect.left,e.clientY-rect.top];}
function zoom(f){state.zoom=Math.max(.55,Math.min(5,state.zoom*f));$("tooltip").hidden=true;scheduleDraw();}
canvas.addEventListener("pointerdown",e=>{drag={x:e.clientX,y:e.clientY,moved:false};canvas.setPointerCapture(e.pointerId);$("tooltip").hidden=true;});
canvas.addEventListener("pointermove",e=>{
  if(drag){const dx=e.clientX-drag.x,dy=e.clientY-drag.y;if(Math.abs(dx)+Math.abs(dy)>0){drag.moved=true;state.yaw+=dx*.009;state.pitch=Math.max(-1.5,Math.min(1.5,state.pitch+dy*.009));drag.x=e.clientX;drag.y=e.clientY;scheduleDraw();}return;}
  const [x,y]=local(e),p=pick(x,y);const tt=$("tooltip");
  if(!p){tt.hidden=true;return;}
  tt.innerHTML=`<strong>${esc(p.r.member_id)}</strong><br>${esc(displaySegment(p.g,state.view))} · ${esc(p.g.name)}<br>Click for details`;
  tt.hidden=false;tt.style.left=Math.max(5,Math.min(canvas.clientWidth-tt.offsetWidth-5,x+12))+"px";tt.style.top=Math.max(5,Math.min(canvas.clientHeight-tt.offsetHeight-5,y+12))+"px";
});
canvas.addEventListener("pointerup",e=>{if(drag&&!drag.moved){const p=pick(...local(e));if(p)openMember(p.r);}drag=null;});
canvas.addEventListener("pointercancel",()=>{drag=null;});canvas.addEventListener("pointerleave",()=>{$("tooltip").hidden=true;});
canvas.addEventListener("wheel",e=>{e.preventDefault();zoom(e.deltaY<0?1.13:1/1.13);},{passive:false});
canvas.addEventListener("keydown",e=>{const actions={ArrowLeft:()=>state.yaw-=.15,ArrowRight:()=>state.yaw+=.15,ArrowUp:()=>state.pitch=Math.min(1.5,state.pitch+.15),ArrowDown:()=>state.pitch=Math.max(-1.5,state.pitch-.15),"+":()=>zoom(1.15),"-":()=>zoom(1/1.15),"0":resetCamera};if(actions[e.key]){e.preventDefault();actions[e.key]();scheduleDraw();}});
$("zoomIn").onclick=()=>zoom(1.25);$("zoomOut").onclick=()=>zoom(.8);$("resetCamera").onclick=resetCamera;
new ResizeObserver(scheduleDraw).observe(canvas);
/* Downloads use current filtered rows and exact final notebook labels. */
function csvCell(value){const s=value==null?"":String(value);return '"'+s.replaceAll('"','""')+'"';}
function csv(header,records){return "\uFEFF"+[header,...records].map(row=>row.map(csvCell).join(",")).join("\r\n")+"\r\n";}
function download(blob,name){const url=URL.createObjectURL(blob),a=document.createElement("a");a.href=url;a.download=name;document.body.appendChild(a);a.click();a.remove();setTimeout(()=>URL.revokeObjectURL(url),2000);}
$("exportMembers").onclick=()=>{
  const header=["member_id","final_cluster","final_segment","value_kmeans_addons","value_segment","behavioral_cluster","behavioral_segment","selected_perspective","selected_cluster","selected_segment","is_active","active_dormant","financial_review","plan_tier_profile","monthly_value","value_per_visit","usage_rate","tenure_months","n_add_ons","recency_vs_usual_gap","days_since_last_visit"];
  const records=state.visible.map(r=>[r.member_id,r.final_cluster,groupFor(r,"final").name,r.value_kmeans_addons,groupFor(r,"value").name,r.behavioral_cluster,groupFor(r,"behavior").name,state.view,r[labelKey[state.view]],groupFor(r).name,r.is_active,r.active_dormant,r.financial_review,r.plan_tier,r.monthly_value,r.value_per_visit,r.usage_rate,r.tenure_months,r.n_add_ons,r.recency_vs_usual_gap,r.days_since_last_visit]);
  download(new Blob([csv(header,records)],{type:"text/csv;charset=utf-8"}),`ACDC_${state.view}_members.csv`);toast(fmt.format(records.length)+" memberships exported.");
};
$("exportProfiles").onclick=()=>{
  const counts=new Map();for(const r of state.visible)counts.set(r[labelKey[state.view]],(counts.get(r[labelKey[state.view]])||0)+1);
  const header=["perspective","cluster_id","segment","visible_count","full_segment_count","median_monthly_value","median_value_per_visit","median_usage_rate","median_tenure_months","mean_n_add_ons","active_members","dormant_active_members","active_with_valid_gap","renewed_pct","early_churn_pct","proposed_action","leading_kpi","lagging_kpi"];
  const result=[...map[state.view].values()].map(g=>[state.view,g.id,g.name,counts.get(g.id)||0,g.n,g.monthly,g.value_per_visit,g.usage,g.tenure,g.addons,g.active,g.dormant,g.valid_gap,g.renewed_pct,g.early_churn_pct,g.recommendation,g.kpi_lead,g.kpi_lag]);
  download(new Blob([csv(header,result)],{type:"text/csv;charset=utf-8"}),`ACDC_${state.view}_profiles.csv`);toast("Segment profiles exported.");
};
$("exportPNG").onclick=()=>{
  draw();const exportCanvas=document.createElement("canvas"),ratio=canvas.width/canvas.clientWidth;
  exportCanvas.width=canvas.width;exportCanvas.height=canvas.height+Math.round(68*ratio);
  const c=exportCanvas.getContext("2d");c.scale(ratio,ratio);c.fillStyle="#fff";c.fillRect(0,0,exportCanvas.width/ratio,exportCanvas.height/ratio);
  c.fillStyle="#173c31";c.font="700 18px Segoe UI, Arial";c.fillText("ACDC · "+titles[state.view],15,24);
  c.font="12px Segoe UI, Arial";c.fillText(fmt.format(state.visible.length)+" memberships · snapshot 1 Jan 2024",15,43);
  c.drawImage(canvas,0,57,canvas.width/ratio,canvas.height/ratio);
  exportCanvas.toBlob(blob=>{if(blob){download(blob,`ACDC_${state.view}_3D.png`);toast("Current 3D view exported.");}},"image/png");
};
$("sourceNote").textContent="Aligned with "+D.aligned_to.notebook+" and the final report. Existing assignments and coordinates retained; saved notebook counts, member examples and profile statistics verified without re-running the notebook.";
filters();
})();
