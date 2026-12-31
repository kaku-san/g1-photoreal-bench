const fs=require('node:fs'), path=require('node:path'), assert=require('node:assert/strict');
const {Store,items}=require('./engine.js');
const out=path.resolve(__dirname,'../../results/kirana');
const policies=['fixed','frequency','pairs','light'];
let data=[];
for(let s=1100;s<1200;s++){
 for(const rush of [false,true]){
  let orders,initial;
  for(const p of policies){
   const sim=new Store(s,p,rush);
   assert.deepEqual(sim.list,orders??=sim.list);
   assert.deepEqual(sim.original,initial??=sim.original);
   assert.equal(new Set(sim.slots).size,500);
   assert(sim.slots.every((id,i)=>(items[id].cat===4)===(i>=400)));
   const expected=new Int32Array(500);
   for(const b of sim.list)for(const u of b.ids)expected[u]++;
   const r=sim.run(true);
   assert.deepEqual(sim.sales,Array.from(expected));
   assert.equal(r.orders,320);
   data.push(r);
  }
 }
 if(!(s%10))console.log(s,data.length);
}
const fields=Object.keys(data[0]);
fs.mkdirSync(out,{recursive:true});
fs.writeFileSync(path.join(out,'shifts.csv'),[fields.join(','),...data.map(r=>fields.map(k=>r[k]).join(','))].join('\n')+'\n');
