const el=id=>document.getElementById(id);
const put=(id,text)=>el(id).textContent=text;
const pct=n=>n.toFixed(1)+'%',clock=n=>String(Math.floor(n/60)).padStart(2,'0')+':'+String(n%60).padStart(2,'0');
const names={fixed:'Original shelves',frequency:'Popularity',light:'Four swaps',pairs:'Bought together',dispatch:'Bought together + routing',guarded:'Routing + wait priority'};
const pausedFilm=location.search.includes('film');
let tracked=0,sim,seed=2100,focusBot=0,alpha=0,marker=-1,playing=!pausedFilm&&!matchMedia('(prefers-reduced-motion: reduce)').matches,last=performance.now();
const products=Kirana.items.map((p,i)=>Kirana.sku(i));
el('catalog').innerHTML=products.slice().sort().map(s=>'<option value="'+s+'"></option>').join('');
function selected(){
 const q=el('finder').value.trim().toLowerCase();
 if(!q)return -1;
 const exact=products.findIndex(p=>p.toLowerCase()===q);
 if(exact>=0)return exact;
 const match=Kirana.items.findIndex(p=>p.name.toLowerCase().includes(q)&&p.size==='Regular');
 return match;
}
function locate(){
 const u=selected();
 marker=-1;
 if(u<0){put('loc',el('finder').value?'Choose a product from the list.':'Search all 500 packs.');return}
 if(sim.time<sim.open){put('loc','Moving stock · ready at '+clock(sim.open));return}
 marker=sim.bin[u];
 put('loc',bayName(marker)+' · '+products[u]+' · '+sim.stock[u]+' left')
}
function tables(){
 const r=sim.rush;
 for(const [id,stats] of [['table1',summary[r]],['table2',follow[r]],['table3',guard[r]]]){
  const first=id==='table1';
  let s='<table><thead><tr><th>Strategy</th><th>≤ 2 min</th><th>Median (s)</th><th>90th (s)</th><th>Steps</th><th>'+(first?'Setup (s)':'Longest (s)')+'</th></tr></thead><tbody>';
  for(const [key,m] of Object.entries(stats)){
   s+='<tr><td>'+names[key]+'</td><td><span class="bar"><i style="width:'+m.pct+'%"></i></span>'+pct(m.pct)+'</td>';
   for(const k of ['median','p90','walk',first?'setup':'maxDelay'])s+='<td>'+Math.round(m[k]).toLocaleString('en-US')+'</td>';
   s+='</tr>'
  }
  el(id).innerHTML=s+'</tbody></table>'
 }
 const g=guard[r].guarded,h=guard[r].dispatch;
 put('fair','Adding wait priority changes the longest wait from '+Math.round(h.maxDelay)+' to '+Math.round(g.maxDelay)+' seconds on average. The two-minute delivery rate changes from '+pct(h.pct)+' to '+pct(g.pct)+'.');
 const a=summary[r].pairs,b=follow[r].dispatch,t=follow[r].pairs;
 put('answer','Grouping items bought together beats the original layout in '+a.wins+' of 100 stores. The average gain is '+a.gain.toFixed(1)+' percentage points, including '+Math.round(a.setup)+' seconds of setup.');
 put('trade','The routing rule saves '+Math.round(t.median-b.median)+' seconds on the median order. The average longest wait rises by '+Math.round(b.maxDelay-t.maxDelay)+' seconds. Orders waiting over five minutes average '+t.over5min.toFixed(1)+' vs '+b.over5min.toFixed(1)+' per shift.')
}
function advance(t){
 while(sim.time<t&&!sim.finished()){
  if(sim.time>20000)throw Error('Shift did not finish');
  sim.tick();
 }
 if(sim.finished())playing=false;
}
function reset(t=0){
 const p=el('policy').value,r=el('mix').value==='1';
 sim=p==='guarded'?new Guarded(seed,r,weight):p==='dispatch'?new Dispatch(seed,r,weight):new Kirana.Store(seed,p,r);
 tracked=0;alpha=0;advance(t);tables();put('seed','Store '+seed+' →');
 put('notice',t?'Replay starts during the first rush.':'A new shift · 320 incoming orders');
 refresh();
}
function refresh(){
 put('play',pausedFilm?'Replay':sim.finished()?'Replay':playing?'Pause':'Play');
 put('timer',clock(sim.time));put('mode',sim.seq===320?'Seeded replay':'Custom orders');
 const d=sim.delivered.length;
 put('done',d);put('queue',sim.pending.length);put('due',d?Math.round(sim.score().onTime*100/d)+'%':'—');
 put('phase',sim.finished()?'Shift complete':sim.time<sim.open?'Swaps '+sim.swapDone+'/'+sim.swaps.length:sim.time>=3600?'Last orders':(sim.time>=570&&sim.time<990||sim.time>=1980&&sim.time<2400)?'Rush hour':'Open');
 put('restock',sim.refills+' refills');el('progress').style.width=Math.min(sim.time/36,100)+'%';
 if(tracked){
  const bot=sim.bots.find(b=>b.job?.order?.id===tracked),done=sim.delivered.find(o=>o.id===tracked);
  if(bot){focusBot=bot.i;put('notice','Robot '+(bot.i+1)+' is collecting your order #'+tracked+'.')}
  if(done){put('notice','Order #'+tracked+' delivered in '+done.delay+' seconds.');tracked=0}
 }
 for(const b of sim.bots){
  const j=b.job,s=j?.stages.find(v=>v.t>sim.time);
  const name=!j?'At counter':j.kind==='swap'?'Swap stock':j.kind==='refill'?'Refill':('#'+j.order.id+' '+(Kirana.labels[j.order.k]||'Custom'));
  const where=s?.dock?'Counter':s?.load?'Stockroom':s?'Bay '+bayName(s.bay):b.done+' done';
  const row=el('b'+b.i);row.classList.toggle('on',b.i===focusBot);
  row.setAttribute('aria-pressed',String(b.i===focusBot));row.children[1].textContent=name;row.children[2].textContent=where;
  if(b.i===focusBot){
   const items=!j?'Waiting at the counter.':j.kind==='swap'?[j.s.u,j.s.v].map(Kirana.sku).join(' ↔ '):j.kind==='refill'?'10 × '+Kirana.sku(j.u):j.order.ids.map(u=>Kirana.items[u].name).join(' · ');
   el('detail').innerHTML='<small>R'+(b.i+1)+' / '+b.walk+' steps · '+b.done+' delivered</small>'+items;
  }
 }
 locate();paint(sim,alpha,focusBot,marker)
}
for(let i=0;i<5;i++){
 const b=document.createElement('button');b.className='bot';b.id='b'+i;
 b.innerHTML='<b style="background:'+colors[i]+'">'+(i+1)+'</b><strong></strong><span></span>';
 b.onclick=()=>{tracked=0;focusBot=i;refresh()};el('fleet').appendChild(b);
}
el('play').onclick=()=>{if(sim.finished()){reset();playing=true}else playing=!playing;refresh()};
el('start').onclick=()=>{playing=true;reset()};
el('skip').onclick=()=>{if(sim.time>=1980)reset();advance(sim.time<570?570:1980);refresh()};
el('end').onclick=()=>{advance(Infinity);refresh()};
el('seed').onclick=()=>{seed=2100+(seed-2099)%100;reset(685)};
for(const id of ['mix','policy'])el(id).onchange=()=>{reset();playing=true;refresh()};
el('finder').oninput=()=>refresh();
function added(n){
 tracked=n===1?sim.seq:0;
 put('notice',n===1?'Order #'+sim.seq+' added to the queue.':'Added '+n+' baskets to this shift.');
 refresh();
}
el('send').onclick=()=>{
 const u=selected();if(u<0){el('finder').focus();return}
 sim.pending.push({id:++sim.seq,k:-1,t:sim.time,ids:[u]});added(1)
};
el('finder').onkeydown=e=>{if(e.key==='Enter')el('send').click()};
for(const btn of document.querySelectorAll('[data-k]'))btn.onclick=()=>{sim.add(+btn.dataset.k);added(1)};
el('burst').onclick=()=>{for(let i=0;i<10;i++)sim.add(i);added(10)};
function frame(now){
 const elapsed=Math.min(100,now-last);last=now;
 if(playing&&!pausedFilm){
  alpha+=elapsed*Number(el('speed').value)/1000;
  const n=Math.floor(alpha);alpha-=n;
  if(n){advance(sim.time+n);refresh()}else paint(sim,alpha,focusBot,marker)
 }
 requestAnimationFrame(frame)
}
window.replay={get shop(){return sim},seek(t){if(t<sim.time)reset();advance(Math.floor(t));alpha=t%1;refresh()}};
reset(685);requestAnimationFrame(frame);
