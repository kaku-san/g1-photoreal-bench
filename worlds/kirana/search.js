const fs=require('node:fs'),path=require('node:path'),assert=require('node:assert/strict');
const {Store}=require('./engine.js'), Dispatch=require('./dispatch.js');
const out=path.resolve(__dirname,'../../results/kirana');
const trials=[];
const csv=(name,data)=>{
 const keys=Object.keys(data[0]);
 fs.writeFileSync(path.join(out,name+'.csv'),[keys.join(','),...data.map(r=>keys.map(k=>r[k]).join(','))].join('\n')+'\n');
};
if(process.argv[2]==='test'){
 const {weight}=require('../../results/kirana/choice.json');
 for(let i=2100;i<2200;i++){
  for(const rush of [false,true]){
   const a=new Store(i,'pairs',rush),b=new Dispatch(i,rush,weight);
   assert.deepEqual(a.slots,b.slots);assert.deepEqual(a.list,b.list);
   for(const sim of [a,b]){
    const r=sim.run(true);assert.equal(r.orders,320);trials.push({...r,maxDelay:Math.max(...sim.delivered.map(o=>o.delay)),over5min:sim.delivered.filter(o=>o.delay>300).length});
   }
   assert.deepEqual(a.sales,b.sales);
  }
 }
 csv('dispatch',trials);
}else{
 for(const weight of [0,2,5,10,20,40]){
  const rows=[];
  for(let i=3100;i<3110;i++)for(const rush of [false,true])rows.push(new Dispatch(i,rush,weight).run(true));
  const mean=key=>rows.reduce((s,r)=>s+r[key],0)/rows.length;
  trials.push({weight,onTime:mean('onTime'),p90:mean('p90'),walk:mean('walk')});
 }
 csv('search',trials);
 const valid=trials.filter(r=>r.p90<=trials[0].p90).sort((a,b)=>b.onTime-a.onTime||a.weight-b.weight);
 console.table(trials);
 fs.writeFileSync(path.join(out,'choice.json'),JSON.stringify({weight:valid[0].weight})+'\n');
}
