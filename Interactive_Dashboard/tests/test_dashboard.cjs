/* Headless interaction/actual Canvas rendering harness, not a browser DOM test.
   Run: npm install --no-save @napi-rs/canvas && node tests/test_dashboard.cjs
   Use browser_smoke.py as the final real browser check.
*/
const assert=require("node:assert/strict"),fs=require("node:fs"),path=require("node:path"),vm=require("node:vm");
const {createCanvas}=require("@napi-rs/canvas");
const ROOT=path.join(__dirname,".."),APP=path.join(ROOT,"dashboard");
const screenshotDir=process.env.DEMO_FRAMES;
if(screenshotDir)fs.mkdirSync(screenshotDir,{recursive:true});
class MockElement {
  constructor(id){this.id=id;this.textContent="";this._html="";this.hidden=false;this.disabled=false;this.dataset={};this.events={};this.style={};this.value="";this.classList={toggle(){}};this.clientWidth=880;this.clientHeight=460;this.offsetWidth=150;this.offsetHeight=50;this.open=false;}
  set innerHTML(v){this._html=v;this.children=[];for(const m of v.matchAll(/data-(group|profile|member)="([^"]+)"/g)){const c=new MockElement(m[2]);c.dataset[m[1]]=m[2];this.children.push(c);}}
  get innerHTML(){return this._html;}
  querySelectorAll(){return this.children||[];}
  querySelector(sel){if(sel===".eyebrow")return this.eyebrow??=new MockElement("eyebrow");const m=sel.match(/data-(group|profile|member)="([^"]+)"/);return m?(this.children||[]).find(c=>c.dataset[m[1]]===m[2]):null;}
  addEventListener(name,fn){this.events[name]=fn;}
  fire(name,event={}){return this.events[name]?.({...event,target:event.target||this,preventDefault(){}});}
  click(){this.onclick?.({target:this});}
  focus(){} setAttribute(){} showModal(){this.open=true;} close(){this.open=false;} remove(){} appendChild(){}
}
function canvasMock(w=880,h=460) {
  const cv=createCanvas(w,h),el=new MockElement("canvas");
  el.clientWidth=w;el.clientHeight=h;
  Object.defineProperties(el,{width:{get:()=>cv.width,set:v=>cv.width=v},height:{get:()=>cv.height,set:v=>cv.height=v}});
  el.getContext=type=>cv.getContext(type);el.getBoundingClientRect=()=>({width:w,height:h,left:0,top:0});
  el.setPointerCapture=()=>{};el.toBlob=(callback)=>callback(new Blob([cv.toBuffer("image/png")],{type:"image/png"}));
  el.realCanvas=cv;
  return el;
}
const html=fs.readFileSync(path.join(APP,"index.html"),"utf8");
const ids=[...html.matchAll(/\bid="([^"]+)"/g)].map(m=>m[1]);
const nodes=Object.fromEntries(ids.map(id=>[id,new MockElement(id)]));nodes.plot=canvasMock();
const tabs=["final","value","behavior"].map(view=>{const el=new MockElement(view);el.dataset.view=view;return el;});
let downloads=[];const blobs=new Map();let seq=0,raf=[];
const sandbox={console,Intl,Math,Number,String,Object,Array,Map,Set,Blob,window:{devicePixelRatio:1},document:{
  body:new MockElement("body"),getElementById:id=>{assert(nodes[id],"Missing element #"+id);return nodes[id];},
  querySelectorAll:()=>tabs,createElement:name=>{if(name==="canvas"){const el=canvasMock();const get=el.getContext;el.getContext=t=>{const c=get(t);const draw=c.drawImage.bind(c);c.drawImage=(img,...args)=>draw(img.realCanvas||img,...args);return c;};return el;}const a=new MockElement(name);a.click=()=>downloads.push({name:a.download,blob:blobs.get(a.href)});return a;}
},URL:{createObjectURL:blob=>{const url="blob:"+seq++;blobs.set(url,blob);return url;},revokeObjectURL:()=>{}},
  ResizeObserver:class{observe(){}},requestAnimationFrame:cb=>raf.push(cb),setTimeout:()=>0,clearTimeout(){}};
vm.createContext(sandbox);
vm.runInContext(fs.readFileSync(path.join(APP,"data.js"),"utf8"),sandbox);
vm.runInContext(fs.readFileSync(path.join(APP,"app.js"),"utf8"),sandbox);
function flush(){while(raf.length){const callbacks=raf;raf=[];for(const cb of callbacks)cb();}}
function click(id){nodes[id].click();flush();}
function tab(v){tabs.find(t=>t.dataset.view===v).click();flush();}
function input(id,v,event){nodes[id].value=v;nodes[id]["on"+event]({target:nodes[id]});flush();}
function n(v){assert.equal(nodes.metricN.textContent,v);}
function frame(file){flush();if(screenshotDir)fs.writeFileSync(path.join(screenshotDir,file+".png"),nodes.plot.realCanvas.toBuffer("image/png"));}
const status=[];
function ok(s){status.push(s);console.log("PASS",s);}
(async()=>{
flush();n("15,153");assert.equal(nodes.groupFilters.children.length,6);
assert.equal(nodes.metricActive.textContent,"3,884");
for(const name of ["Free2Play","RageQuitters","Grinders","Battlepass Buyers","AFK Whales","Tryhards"])assert(nodes.groupFilters.innerHTML.includes(name)); // exact full-cohort active at extraction
ok("Initial final view shows all 15,153 IDs, 6 groups, 3,884 active");frame("01_final");
const before=nodes.plot.realCanvas.toBuffer("image/png");
nodes.plot.fire("pointerdown",{clientX:440,clientY:230,pointerId:1});
for(let i=1;i<=24;i++){nodes.plot.fire("pointermove",{clientX:440+i*5,clientY:230-i*2});frame("rotate_"+String(i).padStart(2,"0"));}
nodes.plot.fire("pointerup",{clientX:560,clientY:182,pointerId:1});flush();
assert(!before.equals(nodes.plot.realCanvas.toBuffer("image/png")));ok("3D rotation changes actual projected canvas");
const rotated=nodes.plot.realCanvas.toBuffer("image/png");click("zoomIn");assert(!rotated.equals(nodes.plot.realCanvas.toBuffer("image/png")));frame("02_zoom");ok("Zoom changes rendered canvas");click("resetCamera");assert(before.equals(nodes.plot.realCanvas.toBuffer("image/png")));ok("Reset restores initial camera image");
tab("value");n("15,153");assert.equal(nodes.groupFilters.children.length,4);assert.match(nodes.chartNote.textContent,/version B/);frame("03_value");ok("Value B perspective shows all IDs and 4 groups");
tab("behavior");n("15,153");assert.equal(nodes.groupFilters.children.length,4);frame("04_behavior");ok("Behavioral perspective shows all IDs and 4 groups");
tab("final");click("noGroups");n("0");assert.equal(nodes.exportMembers.disabled,true);ok("Empty selection handled and member export disabled");
const check=nodes.groupFilters.children.find(c=>c.dataset.group==="5");check.checked=true;check.fire("change",{target:check});flush();n("1,673");frame("05_afks");ok("Final group 5 yields exactly 1,673 IDs");
input("status","active","change");n("1,369");frame("06_active");ok("Group 5 + active yields exactly 1,369 members");
click("exportMembers");let exported=downloads.at(-1),csv=await exported.blob.text();assert.equal(exported.name,"ACDC_final_members.csv");assert.equal(csv.trim().split(/\r?\n/).length,1370);assert.match(csv,/CW000003/);assert.match(csv,/"AFK Whales"/);assert(!csv.includes("final_nickname"));ok("Filtered CSV has 1,369 data rows and notebook assignments");
if(screenshotDir)fs.writeFileSync(path.join(screenshotDir,"exported_members.csv"),csv);
click("exportProfiles");exported=downloads.at(-1);csv=await exported.blob.text();assert.equal(csv.trim().split(/\r?\n/).length,7);assert.match(csv,/"1369","1673"/);assert.match(csv,/"AFK Whales"/);assert.match(csv,/"Add-on uptake","Renewals and revenue kept after discounts"/);
if(screenshotDir)fs.writeFileSync(path.join(screenshotDir,"exported_profiles.csv"),csv);ok("Profile CSV has six rows and distinct visible / full counts");
click("exportPNG");exported=downloads.at(-1);assert.equal(exported.name,"ACDC_final_3D.png");assert.equal(exported.blob.type,"image/png");const png=Buffer.from(await exported.blob.arrayBuffer());assert.equal(png.subarray(1,4).toString(),"PNG");if(screenshotDir)fs.writeFileSync(path.join(screenshotDir,"exported_chart.png"),png);ok("PNG export produces valid native-canvas image");
input("search","CW000003","input");n("1");assert.match(nodes.customerBody.innerHTML,/CW000003/);frame("07_member");nodes.customerBody.children[0].click();assert(nodes.detailDialog.open);assert.equal(nodes.detailID.textContent,"CW000003");assert.match(nodes.detailContent.innerHTML,/AFK Whales/);assert.match(nodes.detailContent.innerHTML,/Paying but absent/);assert.match(nodes.detailContent.innerHTML,/Long tenure, low usage/);assert.match(nodes.detailContent.innerHTML,/Dormant: Yes/);assert.match(nodes.detailContent.innerHTML,/Leading KPI:/);assert.match(nodes.detailContent.innerHTML,/Lagging KPI:/);ok("Customer row opens modal with all three exact notebook labels, flags and benchmarks");
if(screenshotDir)fs.writeFileSync(path.join(screenshotDir,"detail.html"),nodes.detailContent.innerHTML);
click("closeDetail");assert.equal(nodes.detailDialog.open,false);
const data=sandbox.window.ACDC_DATA,one=data.rows.find(r=>r[0]==="CW000003"),ix=data.fields.indexOf("final_x"),range=data.views.final.range;
let [x,y,z]=one.slice(ix,ix+3),yaw=-.58,pitch=.42,cy=Math.cos(yaw),sy=Math.sin(yaw),cp=Math.cos(pitch),sp=Math.sin(pitch),x1=cy*x+sy*z,z1=-sy*x+cy*z,y1=cp*y-sp*z1,scale=460*.35/range,px=440+x1*scale,py=460*.49-y1*scale;
nodes.plot.fire("pointerdown",{clientX:px,clientY:py,pointerId:2});nodes.plot.fire("pointerup",{clientX:px,clientY:py,pointerId:2});assert(nodes.detailDialog.open);assert.equal(nodes.detailID.textContent,"CW000003");ok("Clicking a projected member point opens the corresponding detail popup");click("closeDetail");
click("resetAll");n("15,153");assert.equal(nodes.search.value,"");assert.equal(nodes.status.value,"all");click("next");assert.match(nodes.pageLabel.textContent,/Page 2 of/);click("prev");assert.match(nodes.pageLabel.textContent,/Page 1 of/);ok("Reset and pagination work");
console.log("Completed",status.length,"interaction checks.");
if(screenshotDir)fs.writeFileSync(path.join(screenshotDir,"interaction_checks.json"),JSON.stringify(status,null,2));
})().catch(err=>{console.error(err);process.exitCode=1;});
