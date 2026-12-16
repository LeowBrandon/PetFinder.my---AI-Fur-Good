"use strict";
// Shared by the browser, parity test and benchmark.
function features(p) {
  const s = p.story, name = p.name.trim();
  return [p.type,p.age,p.sex,p.size,p.fur,p.vax,p.worm,p.fixed,p.health,
    p.qty,p.fee,p.photos,p.videos,p.mixed,+!!name,Array.from(s).length,
    ...[41326,41401,41327,41336].map(id=>+(p.state===id)),
    (s.match(/\S+/gu)||[]).length,...[/[0-9]/g,/[A-Z]/g,/[!?.]/g,/[\u4e00-\u9fff]/g].map(re=>(s.match(re)||[]).length),
    +/http/i.test(s),Array.from(name).length,p.second,p.black,p.colors];
}
function score(model,x) {
  if(x.length!==model.fields.length||!x.every(Number.isFinite)) throw Error("Invalid input");
  let sum=model.bias;
  for(const tree of model.trees) {
    let n=tree[0];
    while(n.length>1) n=tree[x[n[0]]<=n[1]?n[2]:n[3]];
    sum+=n[0];
  }
  return 1/(1+Math.exp(-(sum*model.scale+model.offset)));
}
// Allocate whole RM by the largest remaining proportional claim, redistributing
// when a goal fills. Start with one RM per case when the budget permits.
function plan(pets,gift,pool,even) {
  const active=pets.filter(p=>p.selected && p.gap>0);
  const capacity=active.reduce((n,p)=>n+p.gap,0);
  if(!Number.isInteger(gift)||gift<1||gift>500) return {error:"Enter a whole amount from RM 1 to RM 500."};
  if(!active.length) return {error:"Select at least one unfunded rescue."};
  if(gift>capacity) return {error:"Selected needs total RM "+capacity+". Reduce the gift or select more pets."};
  const match=Math.min(gift,pool,capacity-gift);
  const shares=active.map(p=>({id:p.id,amount:0,limit:p.gap,weight:even?1:1+p.risk}));
  for(let i=0;i<gift+match;i++) {
    let best=null;
    for(const s of shares) {
      if(s.amount===s.limit) continue;
      if(!best || s.amount/s.weight < best.amount/best.weight) best=s;
    }
    best.amount++;
  }
  return {gift,match,total:gift+match,shares:shares.filter(s=>s.amount)};
}
if(typeof module!=="undefined") module.exports={score,features,plan};
