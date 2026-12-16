"use strict";
const {plan,score,features}=require("./site/engine");
const assert=require("node:assert/strict"), fs=require("node:fs");
const model=require("./site/model.json");
const {rows,expected}=require("./run/parity.json");
const error=Math.max(...rows.map((x,i)=>Math.abs(score(model,x)-expected[i])));
assert(error<1e-12);
assert.throws(()=>score(model,[]));
const sample=features({type:1,age:9,sex:2,size:2,fur:1,vax:1,worm:2,fixed:2,health:1,qty:1,fee:25,
  photos:4,videos:1,mixed:1,state:41326,second:0,black:0,colors:2,name:"🐾",story:"Hi 猫 2!"});
assert.deepEqual(sample,[1,9,2,2,1,1,2,2,1,1,25,4,1,1,1,7,1,0,0,0,3,1,1,1,1,0,1,0,0,2]);
let tests=0;
for(let gap of [0,1,30,800])for(let gift of [NaN,-1,0,.5,1,5,100,500,501])
for(let pool of [0,2,300])for(let even of [true,false])for(let mask=0;mask<8;mask++){
  const pets=[gap,5,15].map((gap,id)=>({gap,id,risk:id/2,selected:!!(mask&(1<<id))}));
  const r=plan(pets,gift,pool,even);
  const cap=pets.reduce((a,p)=>a+(p.selected?p.gap:0),0);
  if(!Number.isInteger(gift)||gift<1||gift>Math.min(cap,500))assert(r.error);
  else {
    assert.equal(r.match,Math.min(gift,pool,cap-gift));
    assert.equal(r.shares.reduce((a,s)=>a+s.amount,0),gift+r.match);
    for(let s of r.shares)assert(pets[s.id].selected&&s.amount>0&&s.amount<=pets[s.id].gap);
  }
  tests++;
}
const ms=[];
let sum=0;
for(let i=0;i<35;i++) {
  const start=performance.now();
  for(let x of rows)sum+=score(model,x);
  if(i>=5)ms.push((performance.now()-start)/rows.length);
}
assert(Number.isFinite(sum));
ms.sort((a,b)=>a-b);
const result={runtime:process.version,platform:process.platform,cpu:require("node:os").cpus()[0].model,
  parity_rows:rows.length,max_error:error,allocation_tests:tests,batches:ms.length,
  p50_ms_per_row:ms[14],p95_ms_per_row:ms[28],profiles_per_second:1000/ms[14]};
console.log(result);
fs.writeFileSync("relay/evidence/runtime.json",JSON.stringify(result,null,2)+"\n");
