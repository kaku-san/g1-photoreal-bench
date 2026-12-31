/* One engine for the store, benchmark and replay. No network or wall clock. */
const Kirana=(()=>{
"use strict";
const W=19,H=12, SIZE=W*H, T=3600, MAXSWAPS=20;
const X=t=>t%W,Y=t=>Math.floor(t/W),at=(x,y)=>y*W+x;
const aisles=[3,6,9,12,15], rows=[2,3,4,6,7];
const docks=aisles.map(x=>at(x,11)),inlet=at(9,0);
const bays=aisles.flatMap(x=>rows.map(y=>at(x,y)));
const entries=bays.map(t=>[t-1,t+1]);
const cat=['Staples','Chai & drinks','Namkeen','Breakfast','Household'];
const items=[
'Atta|Basmati rice|Toor dal|Moong dal|Poha|Chana dal|Besan|Salt|Cumin|Mustard oil|Turmeric|Jeera rice|Ragi|Ghee|Rajma|Suji|Jaggery|Chilli powder|Urad dal|Maida',
'Assam tea|Filter coffee|UHT milk|Sugar|Cardamom|Ginger tea|Rose syrup|Lime soda|Coconut water|Mango juice|Green tea|Instant coffee|Drinking water|Masala tea|Iced tea|Cocoa|Almond milk|Saffron|Badam mix|Jaljeera',
'Glucose biscuits|Aloo bhujia|Peanuts|Khakhra|Banana chips|Mathri|Makhana|Sev|Masala chips|Cream crackers|Chikki|Melon seeds|Rusk|Bhel mix|Moong snack|Roasted gram|Jeera cookies|Papad|Chakli|Cashews',
'Bread|Peanut butter|Cornflakes|Jam|Oats|Instant noodles|Dosa mix|Idli mix|Coconut chutney|Vermicelli|Muesli|Upma mix|Pav|Honey|Tomato ketchup|Pasta|Sambar mix|Raisins|Puffed rice|Dry dates',
'Soap|Detergent|Dish bar|Toothpaste|Shampoo|Scrub pad|Tissues|Floor cleaner|Toothbrush|Hair oil|Laundry bar|Cotton|Handwash|Trash bags|Dish gel|Bath sponge|Notebook|Pen|Candles|Matchbox'
].flatMap((s,c)=>s.split('|').flatMap((name,j)=>['Mini','Regular','Family','Value','Bulk'].map((size,v)=>({name,size,cat:c,heavy:v===4||[0,1,9].includes(j)&&c===0,fragile:c===2&&[0,3,9,16].includes(j)||name==='Jam'}))));
const sku=i=>items[i].name+' · '+items[i].size;
// Standard pack IDs. Every synthetic basket has one anchor occasion.
const sets=[
[101,111,116,201,121,261],[21,211,46,36,106],[301,306,316,111,156],
[1,6,11,36,46,66],[331,336,341,381,106],[401,406,411,416,426],
[221,241,201,146,166,211],[66,16,81,36,96],[326,371,141,221,156],
[86,191,111,116,296,366],[126,101,201,121,116],[301,361,106,326,201]
];
const labels=['Chai break','Poha','Breakfast','Dal & roti','Dosa','Home care','Snacks','Lunch','Late shift','Mithai','Rainy chai','Quick bite'];
function random(seed){
 let z=seed>>>0;
 return ()=>{z=(z+0x6D2B79F5)|0;let v=Math.imul(z^z>>>15,1|z);v^=v+Math.imul(v^v>>>7,61|v);return ((v^v>>>14)>>>0)/4294967296};
}
function orders(seed,rush=false){
 const r=random(seed),list=[];
 for(let i=0;i<320;i++){
  let t=Math.floor(T*(i+r())/320);
  if(i%4===0)t=(i%8===0?570:1980)+Math.floor(r()*420);
  const k=rush&&r()<.56?[8,9,10,11][Math.floor(r()*4)]:Math.floor(r()*9);
  const a=new Set(), n=2+Math.floor(r()*4);
  while(a.size<n){
   const b=sets[k],u=b[Math.floor(r()*b.length)],p=r();
   a.add(p<.60?u:p<.78?u-1+Math.floor(r()*5):Math.floor(r()*500));
  }
  list.push({t,k,ids:[...a]});
 }
 return list.sort((a,b)=>a.t-b.t).map((r,i)=>({...r,id:i+1}));
}
const walls=new Set(bays), base=new Set(docks);
const adj=Array.from({length:SIZE},(_,p)=>[p+1,p-1,p-W,p+W].filter(q=>q>=0&&q<SIZE&&Math.abs(X(p)-X(q))<=1&&!walls.has(q)&&Y(q)<11));
const dist=Array.from({length:SIZE},(_,p)=>{
 const d=new Int16Array(SIZE).fill(1000), q=[p];d[p]=0;
 for(let i=0;i<q.length;i++)for(const v of adj[q[i]])if(d[v]===1000){d[v]=d[q[i]]+1;q.push(v)}
 for(const v of docks)if(v!==p)d[v]=d[v-W]+1;
 return d;
});
const near=bays.map((_,i)=>docks.reduce((s,p)=>s+Math.min(...entries[i].map(q=>dist[p][q])),0)/5);
const across=entries.map(a=>entries.map(b=>Math.min(...a.flatMap(p=>b.map(q=>dist[p][q])))));
function initial(seed){
 const r=random(seed),s=[];
 for(let c=0;c<5;c++){
  let arr=Array.from({length:100},(_,i)=>100*c+i);
  for(let i=arr.length-1;i>0;i--){let j=Math.floor(r()*(i+1));[arr[i],arr[j]]=[arr[j],arr[i]]}
  s.push(...arr);
 }
 return s;
}
function layout(original,history,policy){
 const slots=original.slice(),swaps=[];
 const budget=policy==='light'?4:MAXSWAPS;
 if(policy==='light')policy='pairs';
 if(policy==='fixed')return {slots,swaps};
 const freq=new Int32Array(500), links=items.map(()=>new Map());
 for(const order of history)for(const a of order.ids){
  freq[a]++;
  for(const b of order.ids)if(b!==a)links[a].set(b,(links[a].get(b)||0)+1);
 }
 const bin=new Int32Array(500);
 slots.forEach((u,i)=>bin[u]=Math.floor(i/20));
 const hot=items.map((_,i)=>i).sort((a,b)=>freq[b]-freq[a]).slice(0,40);
 const moved=new Set();
 for(let round=0;round<budget;round++){
  const cost=new Float64Array(500*25);
  for(let u=0;u<500;u++)for(let k=0;k<25;k++){
   let sum=freq[u]*near[k];
   if(policy==='pairs')for(const [v,n] of links[u])sum+=.52*n*across[k][bin[v]];
   cost[25*u+k]=sum;
  }
  let best=0,pair;
  for(const u of hot)if(!moved.has(u))for(let v=0;v<500;v++){
   let a=bin[u],b=bin[v];
   if(a===b||moved.has(v)||(items[u].cat===4)!==(items[v].cat===4))continue;
   let gain=cost[25*u+a]+cost[25*v+b]-cost[25*u+b]-cost[25*v+a];
   if(policy==='pairs')gain-=1.04*(links[u].get(v)||0)*across[a][b];
   if(gain>best){best=gain;pair=[u,v,a,b]}
  }
  if(!pair)break;
  const [u,v,a,b]=pair,i=slots.indexOf(u),j=slots.indexOf(v);
  [slots[i],slots[j]]=[v,u]; bin[u]=b;bin[v]=a;moved.add(u);moved.add(v);
  swaps.push({u,v,a,b});
 }
 return {slots,swaps};
}
// A* over time and position. Occupancy is reserved through each dwell.
// Distinct home pads are inaccessible to other robots.
function path(from,targets,start,dwell,book){
 const h=p=>targets.length===1?dist[p][targets[0]]:Math.min(dist[p][targets[0]],dist[p][targets[1]]);
 const seen=new Set(),heap=[];
 function push(p,t,parent){
  let key=t*SIZE+p;
  if(seen.has(key))return;
  seen.add(key);
  const node={p,t,parent,f:(t+h(p))*1000-t};
  let i=heap.length;heap.push(node);
  while(i>0){const j=(i-1)>>1;if(heap[j].f<=node.f)break;heap[i]=heap[j];i=j}heap[i]=node;
 }
 push(from,start,null);
 while(heap.length){
  const node=heap[0],end=heap.pop();
  if(heap.length){let i=0;while(i*2+1<heap.length){
    let j=i*2+1;if(j+1<heap.length&&heap[j+1].f<heap[j].f)j++;
    if(heap[j].f>=end.f)break;heap[i]=heap[j];i=j;
  }heap[i]=end}
  let {p,t}=node;
  if(targets.includes(p)){
    let ok=true;for(let j=1;j<=dwell;j++)if(book[t+j]?.has(p)){ok=false;break}
    if(ok){let a=[];for(let q=node;q.parent;q=q.parent)a.push(q.p);return a.reverse().concat(Array(dwell).fill(p))}
  }
  if(t>start+180)continue;
  let next=adj[p].concat(p);
  if(base.has(targets[0])&&p===targets[0]-W)next.unshift(targets[0]);
  for(const q of next){
   if(book[t+1]?.has(q)||book[t+1]?.get(p)===q)continue;
   push(q,t+1,node);
  }
 }
 return null;
}
class Store{
 constructor(seed=1,policy='pairs',rush=false){
   this.seed=seed;this.policy=policy;this.rush=rush;
   this.list=orders(seed+100000,rush);this.next=0;this.time=0;this.pending=[];
   this.original=initial(seed+70000);
   const trained=layout(this.original,[...orders(seed+40000),...orders(seed+50000)],policy);
   this.slots=trained.slots;this.swaps=trained.swaps;
   this.bin=new Int16Array(500);this.slots.forEach((u,i)=>this.bin[u]=Math.floor(i/20));
   this.stock=items.map(()=>10);this.onWay=new Set();this.sales=items.map(()=>0);this.incoming=items.map(()=>0);
   this.bots=docks.map((home,i)=>({i,home,p:home,job:null,busy:0,walk:0,done:0}));
   this.walk=0;this.delivered=[];this.refills=0;this.book=[];this.events=[];this.swapDone=0;this.seq=320;this.moves=0;this.wait=0;
   this.open=0;this.deferred=0;
   for(const s of this.swaps){
    const bot=this.bots.reduce((a,b)=>(a.job?.end||0)<=(b.job?.end||0)?a:b);
    const start=bot.job?.end||0;
    const swap={kind:'swap',s,stops:[{bay:s.a,d:5},{bay:s.b,d:8},{bay:s.a,d:5}]};
    const job=this.plan(bot,swap,start);
    if(!job)throw Error('swap route blocked');
    // Chain before opening. Keep the earliest job in view.
    bot.chain??=[];bot.chain.push(job);bot.job=job;this.open=Math.max(job.end,this.open);
   }
   for(const b of this.bots)b.job=b.chain?.shift()||null;
 }
 log(line){this.events.unshift({t:this.time,line});this.events.length=Math.min(this.events.length,10)}
 plan(bot,job,start=this.time){
   const itinerary=[],stages=[];
   let p=bot.home,t=start;
   for(const stop of job.stops.concat({dock:true,d:job.kind==='order'?4:1})){
    let target=stop.dock?[bot.home]:stop.load?[inlet]:entries[stop.bay];
    const leg=path(p,target,t,stop.d,this.book);
    if(!leg)return null;
    itinerary.push(...leg);t+=leg.length;p=leg.at(-1);
    stages.push({...stop,t,arrive:t-stop.d,p});
   }
   let prev=bot.home;
   for(let j=0;j<itinerary.length;j++){
    const tick=start+j+1,q=itinerary[j];
    (this.book[tick]??=new Map()).set(q,prev);prev=q;
   }
   return {...job,start,end:t,itinerary,stages};
 }
 serve(bot){
   const needs=new Set(),available=[];
   for(const order of this.pending){
     const missing=order.ids.filter(u=>!this.stock[u]);
     if(!missing.length){available.push(order);break}
     for(const u of missing)if(!this.onWay.has(u))needs.add(u);
   }
   if(needs.size){
     const u=[...needs][0],bay=this.bin[u];
     const refill=this.plan(bot,{kind:'refill',u,stops:[{load:true,d:5},{bay,d:5}]});
     if(refill){bot.job=refill;this.onWay.add(u);return}
   }
   if(!available.length)return;
   const order=available[0],groups=new Map();
   for(const u of order.ids){
    const k=this.bin[u];if(!groups.has(k))groups.set(k,[]);groups.get(k).push(u);
   }
   const stops=[];let p=bot.home;
   while(groups.size){
     let k=-1,min=Infinity,next;
     for(const [bay,ids] of groups)for(const q of entries[bay]){
       const cost=dist[p][q]+(ids.some(u=>items[u].fragile)?7:0)-(ids.some(u=>items[u].heavy)?3:0);
       if(cost<min){min=cost;k=bay;next=q}
     }
     const ids=groups.get(k);stops.push({bay:k,d:1+ids.length*2,ids});groups.delete(k);p=next;
   }
   const job=this.plan(bot,{kind:'order',order,stops});
   if(!job){this.deferred++;return}
   this.pending.splice(this.pending.indexOf(order),1);bot.job=job;
   for(const u of order.ids){this.stock[u]--;this.sales[u]++}
 }
 add(k){
   const ids=sets[k].slice(0,4);
   this.pending.push({id:++this.seq,k,t:this.time,ids});
   this.log('Added '+labels[k]+' · '+ids.length+' items');
 }
 tick(){
   let t=++this.time;
   while(this.next<this.list.length&&this.list[this.next].t<=t)this.pending.push(this.list[this.next++]);
   for(const b of this.bots){
     const j=b.job;
     if(!j)continue;
     const q=j.itinerary[t-j.start-1];
     if(q===undefined)throw Error('bad clock');
     if(b.p!==q){b.walk++;this.walk++;if(j.kind==='swap')this.moves++}
     else if(!j.stages.some(s=>s.arrive<t&&t<=s.t))this.wait++;
     b.p=q;b.busy++;
     if(j.end===t){
       if(j.kind==='order'){this.delivered.push({...j.order,at:t,delay:t-j.order.t});b.done++;this.log('R'+(b.i+1)+' delivered #'+j.order.id+' · '+(t-j.order.t)+'s')}
       else if(j.kind==='refill'){this.stock[j.u]+=10;this.incoming[j.u]+=10;this.onWay.delete(j.u);this.refills++;this.log('Restocked '+items[j.u].name)}
       else{this.swapDone++;this.log('Moved '+items[j.s.u].name+' ↔ '+items[j.s.v].name)}
       b.job=b.chain?.shift()||null;
     }
   }
   if(t>=this.open&&this.pending.length)for(const b of this.bots)if(!b.job)this.serve(b);
   delete this.book[t];
 }
 finished(){return this.next===this.list.length&&!this.pending.length&&!this.bots.some(b=>b.job)}
 run(check=false){
   const last=docks.slice();
   while(!this.finished()){
     this.tick();
     if(this.time>12000)throw Error('deadline');
     if(check){
       for(const b of this.bots){
        if(walls.has(b.p)||Math.abs(X(b.p)-X(last[b.i]))+Math.abs(Y(b.p)-Y(last[b.i]))>1)throw Error('invalid motion');
        for(const c of this.bots)if(c.i<b.i&&(b.p===c.p||(b.p===last[c.i]&&c.p===last[b.i])))throw Error('collision');
       }
       for(const b of this.bots)last[b.i]=b.p;
     }
   }
   if(this.stock.some((n,i)=>n<0||10+this.incoming[i]-this.sales[i]!==n))throw Error('stock mismatch');
   const served=new Set(this.delivered.map(o=>o.id));
   if(served.size!==this.seq||this.delivered.length!==this.seq)throw Error('order mismatch');
   return this.score();
 }
 score(){
   let d=this.delivered.map(o=>o.delay).sort((a,b)=>a-b);
   return {seed:this.seed,policy:this.policy,rush:this.rush,orders:this.delivered.length,byClose:this.delivered.filter(o=>o.at<=T).length,onTime:d.filter(x=>x<=120).length,median:d[Math.floor(d.length/2)]||0,p90:d[Math.ceil(.9*d.length)-1]||0,walk:this.walk,swapWalk:this.moves,setup:this.open,refills:this.refills,wait:this.wait,elapsed:this.time,deferred:this.deferred};
 }
}
return {Store,items,cat,sku,sets,labels,at,X,Y,W,H,aisles,rows,bays,docks,inlet,entries,initial,layout,orders,MAXSWAPS,T};
})();
if(typeof module!=='undefined')module.exports=Kirana;
