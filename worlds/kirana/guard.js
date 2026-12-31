const path=require('node:path'),fs=require('node:fs'),assert=require('node:assert/strict');
const {Store}=require('./engine.js'),Dispatch=require('./dispatch.js'),{Guarded}=Dispatch;
const out=path.resolve(__dirname,'../../results/kirana');
const {weight}=require('../../results/kirana/choice.json');
const rows=[];
for(let i=4100;i<4200;i++)for(const rush of [false,true]){
 const a=new Store(i,'pairs',rush);
 for(const sim of [a,new Dispatch(i,rush,weight),new Guarded(i,rush,weight)]){
  assert.deepEqual(a.slots,sim.slots);assert.deepEqual(a.list,sim.list);
  const r=sim.run(true);assert.equal(r.orders,320);
  assert.deepEqual(a.sales,sim.sales);
  rows.push({...r,maxDelay:Math.max(...sim.delivered.map(o=>o.delay)),over5min:sim.delivered.filter(o=>o.delay>300).length});
 }
}
const keys=Object.keys(rows[0]);
fs.writeFileSync(path.join(out,'guard.csv'),[keys.join(','),...rows.map(r=>keys.map(k=>r[k]).join(','))].join('\n')+'\n');
