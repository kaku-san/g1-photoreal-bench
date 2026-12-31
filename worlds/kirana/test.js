// Run a small sample of the archived shifts against the current engine.
const fs=require('node:fs'), path=require('node:path'), assert=require('node:assert/strict');
const {Store,items}=require('./engine.js'), Dispatch=require('./dispatch.js');
const dir=path.resolve(__dirname,'../../results/kirana');
const {weight}=require('../../results/kirana/choice.json');
let n=0;
for(const [file,first,count] of [['shifts',1100,800],['dispatch',2100,400],['guard',4100,600]]){
 const [header,...rows]=fs.readFileSync(path.join(dir,file+'.csv'),'utf8').trim().split('\n');
 assert.equal(rows.length,count);
 const seen=new Set();
 for(const line of rows){
  const fields=line.split(','),r=Object.fromEntries(header.split(',').map((key,i)=>[key,fields[i]]));
  const key=fields.slice(0,3).join(',');
  assert(!seen.has(key));seen.add(key);
  assert.equal(+r.orders,320);
  if(+r.seed!==first && +r.seed!==first+99)continue;
  const rush=r.rush==='true',Policy={dispatch:Dispatch,guarded:Dispatch.Guarded}[r.policy];
  const s=Policy?new Policy(+r.seed,rush,weight):new Store(+r.seed,r.policy,rush);
  assert.equal(new Set(s.slots).size,500);
  assert(s.slots.every((u,i)=>(items[u].cat===4)===(i>=400)));
  const result=s.run(true);
  result.maxDelay=Math.max(...s.delivered.map(o=>o.delay));
  result.over5min=s.delivered.filter(o=>o.delay>300).length;
  for(const k in r)assert.equal(String(result[k]),r[k],key+' '+k);
  n++;
 }
}
console.log(n,'complete replay checks passed');
