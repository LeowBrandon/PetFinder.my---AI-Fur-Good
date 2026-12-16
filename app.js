"use strict";
const $=s=>document.querySelector(s), main=$("#main"), dialog=$("#dialog");
const esc=s=>String(s).replace(/[&<>"']/g,c=>"&#"+c.charCodeAt(0)+";");
const pct=x=>(100*x).toFixed(1)+"%";
const line=(a,b)=>'<div class="row line"><span>'+a+'</span><b>'+b+'</b></div>';
const defaults={type:1,age:12,sex:1,size:2,fur:1,vax:1,worm:1,fixed:1,health:1,qty:1,fee:0,
  photos:3,videos:0,mixed:1,state:41326,second:0,black:0,colors:2};
const cases=[
  {name:"Kopi",age:48,need:"Daily meals",org:"Sunrise Rescue",goal:600,gap:216,
   story:"Kopi is looking for a home. A gentle boy who loves walks in the park. He enjoys playing fetch and will be your best friend."},
  {name:"Oyen",type:2,age:8,sex:2,need:"Vet check",org:"Paws KL",goal:400,gap:188,state:41401,
   story:"Playful kitten looking for a loving family. She is healthy, litter trained and very friendly. She likes to play with her toys and nap in sunny corners. Please contact me for more details."},
  {name:"Shadow",age:72,sex:2,black:1,colors:1,need:"Foster care",org:"Kind Tails",goal:800,gap:456,
   story:"Rescued dog needs a new family.",photos:1,fixed:2}
];
let model,report,pets,pool,receipts,amount=60,even=false,version=0;
function reset(){
  pool=300;receipts=[];version++;
  pets=cases.map((c,id)=>{
    let p={...defaults,...c,id,selected:true,image:c.name.toLowerCase()+".webp"};
    p.risk=score(model,features(p));return p;
  });
}
function modal(title,body){
  dialog.innerHTML='<div class="row"><h2 id="title">'+title+'</h2><button class="outline" id="close" aria-label="Close">×</button></div>'+body;
  $("#close").onclick=()=>dialog.close();
  if(!dialog.open)dialog.showModal();
  dialog.scrollTop=0;
}
function allocation(r){
  return r.shares.map(s=>line(esc(pets[s.id].name)+' · '+esc(pets[s.id].org),'RM '+s.amount)).join("")+
    '<hr>'+line("Your gift","RM "+r.gift)+line("Sponsor match","RM "+r.match)+line("Total care","RM "+r.total);
}
function historyView(){
  modal("Session receipts",'<p>Simulated gifts in this tab. Refreshing clears this demo.</p>'+
    (receipts.length?receipts.slice().reverse().map((r,i)=>'<h3>Gift #'+(receipts.length-i)+'</h3>'+allocation(r)).join('<hr>'):'<p>No gifts yet.</p>')+
    '<button id="reset" class="outline">Reset sandbox</button>');
  $("#reset").onclick=()=>{reset();amount=60;even=false;dialog.close();render()};
}
function review(){
  const r=plan(pets,amount,pool,even), expected=version;
  if(r.error)return;
  modal("Review your gift",'<p>Simulated settlement to the rescues below. No payment information is needed.</p>'+
    allocation(r)+'<button class="primary" id="confirm">Confirm simulated gift →</button>');
  $("#confirm").onclick=()=>{
    if(expected!==version)return;
    version++;
    pool-=r.match;
    for(const s of r.shares)pets[s.id].gap-=s.amount;
    receipts.push(r);render();
    modal("Gift recorded",'<p>Sandbox receipt #'+receipts.length+' · No money moved.</p>'+allocation(r)+
      '<p>RM '+pool+' remains in the simulated sponsor fund.</p><button class="primary" id="done">Back to rescues</button>');
    $("#done").onclick=()=>dialog.close();
  };
}
function update(){
  const r=plan(pets,amount,pool,even);
  $("#fund").textContent="RM "+pool+" left in the demo fund";
  $("#review").disabled=!!r.error;
  $("#guided").setAttribute("aria-pressed",!even);
  $("#even").setAttribute("aria-pressed",even);
  document.querySelectorAll(".presets button").forEach(b=>b.setAttribute("aria-pressed",+b.textContent===amount));
  for(const p of pets){
    const share=r.shares?.find(s=>s.id===p.id)?.amount||0;
    $("#share"+p.id).textContent="+ RM "+share;
    $("#extra"+p.id).style.width=pct(share/p.goal);
    $("#pet"+p.id).classList.toggle("off",!p.selected||!p.gap);
  }
  $("#summary").innerHTML=r.error?'<p role="alert">'+r.error+'</p>':
    line("Your gift","RM "+r.gift)+line("Sponsor match","+ RM "+r.match)+'<hr>'+line("Total care","RM "+r.total);
}
function give(){
  main.replaceChildren($("#giving").content.cloneNode(true));
  $("#amount").value=amount||"";
  $("#amount").oninput=e=>{amount=e.target.valueAsNumber;update()};
  document.querySelectorAll(".presets button").forEach(b=>b.onclick=()=>{$("#amount").value=amount=+b.textContent;update()});
  $("#guided").onclick=()=>{even=false;update()};
  $("#even").onclick=()=>{even=true;update()};
  $("#cards").innerHTML=pets.slice().reverse().map(p=>
    '<article id="pet'+p.id+'"><div class="photo">'+(p.image?'<img src="'+p.image+'" alt="'+p.name+'">':'<img class="placeholder" alt="" src="mark.svg">')+
    '<label class="select"><input type="checkbox" id="pick'+p.id+'" aria-label="Include '+esc(p.name)+'" '+(!p.gap?'disabled':p.selected?'checked':'')+'></label>'+
    '<span class="chip">'+(p.type===1?"Dog":"Cat")+' · '+(p.age>=12&&p.age%12===0?p.age/12+" yr":p.age+" mo")+'</span></div>'+
    '<div class="inside"><div class="row"><h3>'+esc(p.name)+'</h3><b id="share'+p.id+'"></b></div>'+
    '<p>'+esc(p.org)+'</p><div class="row need"><b>'+esc(p.need)+'</b><span>'+(!p.gap?"Funded":"RM "+p.gap+" left")+'</span></div>'+
    '<div class="bar"><i style="width:'+pct(1-p.gap/p.goal)+'"></i><i id="extra'+p.id+'"></i></div>'+
    '<button class="link risk" id="risk'+p.id+'">30+ day stay · '+pct(p.risk)+' <span>ⓘ</span></button></div></article>').join("");
  for(const p of pets){
    $("#pick"+p.id).onchange=e=>{p.selected=e.target.checked;update()};
    $("#risk"+p.id).onclick=()=>modal(esc(p.name)+"’s estimate",
      '<p>'+pct(p.risk)+' estimated probability of waiting longer than 30 days. This is a historical pattern, not a diagnosis.</p>'+
      line("Class confidence",pct(Math.max(p.risk,1-p.risk)))+line("Care goal","RM "+p.goal)+line("Already covered","RM "+(p.goal-p.gap))+
      '<p>Confidence is the probability of the more likely class. Scores near 50% are uncertain. Choose Equal to ignore predictions.</p><a href="#lab">See validation →</a>');
  }
  $("#why").onclick=()=>modal("How we split gifts",'<p>The simulated sponsor adds up to RM 1 per RM 1 you give, limited by its remaining pool and care gaps.</p><p>Each selected rescue starts with a weight of 1. Care weighting adds its estimated probability of waiting over 30 days. Even a high estimate can never double another pet’s weight.</p><p>We assign each ringgit to the lowest funded share relative to weight, skipping filled goals. Ties follow intake order. Small gifts may skip some pets. Check each amount before confirming.</p>');
  $("#review").onclick=review;update();
}
function intake(){
  const field=(key,label,html)=>'<label>'+label+html.replace("NAME",'name="'+key+'"')+'</label>';
  const num=(key,label,max,min=0,val=defaults[key])=>field(key,label,'<input NAME required type="number" min="'+min+'" max="'+max+'" value="'+val+'">');
  const select=(key,label,options,offset=1)=>field(key,label,'<select NAME>'+options.map((v,i)=>'<option value="'+(i+offset)+'" '+(defaults[key]===i+offset?"selected":"")+'>'+v+'</option>').join("")+'</select>');
  const text=(key,label)=>field(key,label,'<input NAME maxlength="25" required pattern=".*\\S.*">');
  const health=["Yes","No","Unknown"],binary=["No","Yes"];
  main.innerHTML='<div class="intro"><h1>Add a rescue</h1><p>Use a fictional listing. Your inputs stay in this tab until you refresh.</p></div><form class="box"><div class="grid">'+
    text("name","Pet name")+text("org","Rescue group")+text("need","Care expense")+num("goal","Unfunded goal (RM)",5000,1,250)+
    select("type","Species",["Dog","Cat"])+num("age","Age in months",255)+select("sex","Sex",["Male","Female","Mixed"])+
    field("state","Location",'<select NAME><option value="41326">Selangor</option><option value="41401">Kuala Lumpur</option><option value="41327">Penang</option><option value="41336">Johor</option><option value="0">Other</option></select>')+
    '</div><label>Listing story<textarea name="story" rows="3" maxlength="4000" placeholder="What is this pet like? Do not enter contact details."></textarea></label>'+
    '<details><summary>Listing details · review the defaults</summary><div class="grid">'+
    select("size","Adult size",["Small","Medium","Large","Extra large"])+select("fur","Coat",["Short","Medium","Long"])+
    select("vax","Vaccinated",health)+select("worm","Dewormed",health)+select("fixed","Sterilized",health)+
    select("health","Health",["Healthy","Minor injury","Serious injury"])+num("qty","Animals",20,1)+num("fee","Adoption fee (RM)",3000)+
    num("photos","Photo count",30)+num("videos","Video count",8)+select("mixed","Mixed dog / domestic cat",binary,0)+
    select("second","Second breed listed",binary,0)+select("black","Primary coat black",binary,0)+num("colors","Coat colors",3,1)+
    '</div></details><button class="primary">Estimate &amp; add to gift →</button><p role="alert"></p></form>';
  $("form").onsubmit=e=>{
    e.preventDefault();
    const p={};
    for(const [k,v] of new FormData(e.target))p[k]=["name","org","story","need"].includes(k)?v:+v;
    if(pets.length>=12||pets.some(x=>x.name.trim().toLowerCase()===p.name.trim().toLowerCase())){
      $('[role="alert"]').textContent="Use a unique pet name. This sandbox accepts up to 12 cases.";return;
    }
    pets.push({...p,id:pets.length,selected:true,gap:p.goal,risk:score(model,features(p))});
    version++;location.hash="give";
  };
}
function lab(){
  const r=report,m=r.scores["Care Relay"];
  const stat=(name,val)=>'<section class="box"><span>'+name+'</span><h2>'+val+'</h2></section>';
  main.innerHTML='<div class="intro"><h1>Impact lab</h1><p>Longer than 30 days · '+r.n.toLocaleString()+' held-out profiles from '+r.test_groups.toLocaleString()+' unseen rescuers</p></div>'+
    '<div class="grid stats">'+stat("ROC AUC",m.auc.toFixed(3))+stat("Accuracy",pct(m.accuracy))+stat("Mean confidence",pct(m.confidence))+stat("Model · gzip",(r.gzip/1024).toFixed(1)+" KiB")+'</div>'+
    '<div class="pair"><section class="box"><h2>What changed?</h2><table><thead><tr><th>Model</th><th>AUC ↑</th><th>Acc. ↑</th><th>Brier ↓</th></tr></thead><tbody>'+
    ["PawPulse","Logistic","PawFund GBM","Care Relay"].map(name=>{const a=r.scores[name];return '<tr><td>'+name+'</td><td>'+a.auc.toFixed(3)+'</td><td>'+pct(a.accuracy)+'</td><td>'+a.brier.toFixed(3)+'</td></tr>'}).join("")+
    '</tbody></table><p>95% rescuer bootstrap interval for AUC '+r.ci.map(x=>x.toFixed(3)).join(" – ")+'. Accuracy rises to '+pct(m.selective)+' for the most confident half. Recall is '+pct(m.recall)+' overall.</p><a href="report.json">View benchmark data ↗</a></section>'+
    '<section class="box"><h2>Who gets a care grant?</h2><p>Long stays among 100 simulated RM 20 grants, capped at two per rescuer.</p>'+
    [["Lottery","lottery"],["Oldest first","age"],["PawPulse","PawPulse"],["Logistic","linear"],["Care Relay","score"]].map(([label,key])=>{
      const n=r.grants[key].long_stays;return line(label,Math.round(n*10)/10)+'<div class="bar"><i style="width:'+n+'%"></i></div>'}).join("")+
    '<p>Historical targeting only. The lottery averages 100 draws. No evidence of donation lift.</p></section></div>'+
    '<section class="box"><h2>Monthly scenario · 1,000 users</h2><p>RM 50 average gift, 3% processing, RM 20 hosting reserve, local inference, no sponsor match. Illustrative assumptions.</p><label>Donor conversion <output id="rate"></output><input type="range" min="0" max="10" value="3" step=".5"></label><div id="economics"></div></section>';
  const slider=$('input[type="range"]');
  slider.oninput=()=>{const gross=500*slider.value;$("#rate").textContent=slider.value+"%";
    $("#economics").innerHTML=line("Gross","RM "+gross)+line("After fees and hosting","RM "+(gross*.97-20).toFixed(2))};
  slider.oninput();
}
function render(){
  dialog.close();
  const page=location.hash==="#lab"?"lab":location.hash==="#intake"?"intake":"give";
  document.querySelectorAll("nav a").forEach(a=>a.classList.toggle("current",a.hash==="#"+page));
  ({give,intake,lab})[page]();
}
Promise.all(["model","report"].map(async f=>{
  const r=await fetch(f+".json");if(!r.ok)throw Error();return r.json();
})).then(result=>{
  [model,report]=result;
  reset();render();$("#history").onclick=historyView;
  window.onhashchange=()=>{render();window.scrollTo(0,0)};
}).catch(()=>{main.textContent="Could not load the model. Please reload over HTTP."});
