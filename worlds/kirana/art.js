// Original canvas artwork. The floor, bays, routes and robots share one projection.
const view=document.getElementById('view'), ctx=view.getContext('2d');
const mural=document.createElement('canvas');
mural.width=view.width;mural.height=view.height;
let c=mural.getContext('2d');c.scale(2,2);ctx.scale(2,2);
const ink='#321f34', cream='#fff2bd', gold='#ffbf34', red='#c92f26', teal='#006457';
const colors=['#13dfd7','#ff865e','#b59aff','#a9eb48','#ffcd3d'];
const pack=['#f84527','#fdb72a','#11997d','#fff0b0','#ff5871','#3675b5','#a54dab','#57ae36'];
const zone=['#a33221','#16604b','#b84c18','#234f86','#6e3462'];
const hindi=['अनाज','चाय पानी','नमकीन','नाश्ता','घर का सामान'];
function box(x,y,w,h,fill,r=0){c.fillStyle=fill;c.beginPath();c.roundRect(x,y,w,h,r);c.fill()}
function dot(x,y,r,fill){c.fillStyle=fill;c.beginPath();c.arc(x,y,r,0,Math.PI*2);c.fill()}
function shape(points,f){c.fillStyle=f;c.beginPath();for(const [x,y] of points)c.lineTo(x,y);c.closePath();c.fill()}
function line(points,f,w=2){c.strokeStyle=f;c.lineWidth=w;c.beginPath();for(const [x,y] of points)c.lineTo(x,y);c.stroke()}
function txt(s,x,y,n,f=cream,font='Arial',bold=800){c.font=bold+' '+n+'px '+font;c.textAlign='center';c.textBaseline='middle';c.fillStyle=f;c.fillText(s,x,y)}
function light(x,y,r,f){const g=c.createRadialGradient(x,y,0,x,y,r);g.addColorStop(0,f);g.addColorStop(1,'#ffb13100');box(x-r,y-r,2*r,2*r,g)}
function project(p){const y=Kirana.Y(p);return [540+(Kirana.X(p)-9)*(42+y*.57),198+36*y]}
const bayName=i=>'ABCDE'[Math.floor(i/5)]+(i%5+1);
function bag(x,y,w,h,i){
 const f=pack[i%8];box(x+1,y+1,w,h,'#240f1a8a',1);box(x,y,w,h,f,1);
 box(x,y+1,w,1,'#ffffff80');box(x+.5,y+h-2,w-1,1,'#51230d55');
 dot(x+w/2,y+h*.52,w*.32,i%8===3?red:cream);
 box(x+1,y+h*.52,w-2,1,i%8===3?cream:red);box(x+w-2,y+1,1,h-2,'#36221f33')
}
function rack(x,y,i){
 const z=Math.floor(i/5);
 c.save();c.translate(x,y);
 shape([[-23,-15],[23,-15],[32,13],[25,17],[-16,17]],'#6d301459');
 box(-24,-27,48,39,'#46201d',3);box(-22,-26,44,34,'#814126',2);
 for(let j=0;j<2;j++){
  for(let k=0;k<10;k++)bag(-21+k*4.25,-24+14*j,3.9,11,(i*13+Math.floor(k/3)+j*4)%8);
  box(-23,-13+j*14,46,2,'#ffbe6b');
 }
 box(-24,3,48,10,zone[z],2);txt(bayName(i),0,8,9);
 box(-23,-27,46,2,'#ffe49b');
 c.restore()
}
function sacks(x,y){
 for(let i=0;i<3;i++){
  const a=x+(i-1)*24,b=y+(i%2)*14;
  box(a-14,b-10,28,34,'#7e4324',7);box(a-13,b-11,25,32,'#cea05a',7);
  box(a-12,b+6,24,7,i===1?teal:red);txt(['दाल','चावल','गेहूँ'][i],a,b+10,7);
  dot(a,b-8,12,'#97662a');
  for(let k=0;k<32;k++)dot(a+Math.cos(k*2.4)*Math.sqrt(k)*1.92,b-8+Math.sin(k*2.4)*Math.sqrt(k)*1.55,1.9,[gold,cream,'#d68832'][i]);
 }
}
function crate(x,y,fruit){
 box(x,y,70,31,'#43281a',4);box(x+2,y+1,66,24,'#99552c',3);
 for(let j=0;j<2;j++)for(let i=0;i<7;i++){
  const a=x+7+i*9+j*3,b=y+4+j*10;
  dot(a,b,5.5,fruit);dot(a-2,b-2,1.8,'#fff8ac8c');dot(a+1,b-4,1.7,'#30480c');
 }
 box(x+1,y+21,68,7,'#d69340');box(x+27,y+22,16,4,'#47250f')
}
function hanging(x,y,n){
 line([[x+5,y-6],[x+5,y+n*15]],ink);
 for(let k=0;k<n;k++)bag(x+Math.sin(k)*1.7,y+k*15,11,14,Math.floor(x/12)+Math.floor(k/4))
}
function garland(x,y,n,h){
 for(let j=0;j<=n;j+=7){
  const v=y+Math.sin(j/n*Math.PI)*h;
  dot(x+j,v,5.4,j%5===0?'#337247':'#ed7612');dot(x+j-1,v-1,3.7,j%5===0?'#83bb47':'#ffd431')
 }
}
function awning(x,y,w,n){
 box(x,y+2,w,36,'#51261f99',3);
 for(let i=0;i<n;i++){
  const a=x+i*w/n,b=w/n,col=i%2?cream:'#ef4a27';
  box(a,y,b+.3,22,col);box(a,y+16,b,14,col,6);
  box(a,y+17,b,4,'#662b1a44');
 }
}
function drawBase(){
 box(0,0,1080,710,'#542b23');
 for(let x=0;x<1080;x+=9)box(x,0,4,710,'#723824');
 box(50,0,980,190,'#dd8333');box(66,0,948,188,'#7b261a');
 for(let x=6;x<1080;x+=61)box(x,0,3,186,'#612720');
 for(let i=0;i<14;i++){
  const x=4+i*83;
  box(x,91,80,92,'#49251f',2);
  for(let j=0;j<3;j++){
   for(let k=0;k<8;k++)bag(x+2+k*9.6,97+j*26,8,21,(i*3+j*5+Math.floor(k/4))%8);
   box(x,118+j*26,80,4,'#c67b43')
  }
 }
 // Hand-painted enamel sign, striped awnings, strings of marigolds and fairy lights.
 box(165,6,750,100,ink,8);box(169,10,742,92,gold,7);box(173,14,734,84,'#a61617',6);
 box(180,20,720,72,'#d8391f',4);box(183,23,714,66,'#ac1d19',4);
 txt('नुक्कड़ किराना स्टोर',541,49,42,ink);txt('नुक्कड़ किराना स्टोर',539,46,42,'#fff5b2');
 txt('★   N U K K A D    K I R A N A    •    G E N E R A L    S T O R E S   ★',540,78,12,gold);
 for(const x of [239,841]){
  dot(x,55,31,gold);dot(x,55,27,teal);txt(x===239?'शुभ':'लाभ',x,54,21);txt('★',x,74,8,gold)
 }
 for(const x of [14,928]){
  box(x,12,138,79,cream,6);box(x+4,16,130,71,teal,4);
  txt(x===14?'ताज़ा':'UPI',x+69,43,28,gold);txt(x===14?'दूध • दही':'स्वीकार है',x+69,69,17)
 }
 awning(3,100,429,19);awning(648,100,429,19);
 box(443,105,194,74,'#442730',4);for(let i=0;i<7;i++)box(447,109+i*9,186,5,'#725447');
 box(456,120,168,30,teal,4);txt('गोदाम   /   STOCK',540,135,15);
 for(const x of [3,647])garland(x,126,429,28);
 for(let j=0;j<3;j++)garland(179+240*j,3,240,12);
 for(let x=8;x<1080;x+=35){
  if(x>427&&x<657)continue;
  dot(x,161,4,'#fffcc9');light(x,161,23,'#ffcf48aa')
 }
 // Tile floor in perspective.
 for(let row=0;row<12;row++)for(let col=0;col<19;col++){
  let a=198+36*row-18,dx=col-9;
  let X=(d,j)=>540+(dx+d)*(42+(row+j)*.57);
  shape([[X(-.51,-.5),a],[X(.51,-.5),a],[X(.51,.5),a+37],[X(-.51,.5),a+37]],(col+row)%2?'#e8b477':'#f4cf95');
  dot(X(-.5,-.5),a,1.6,'#b6784d')
 }
 box(491,174,98,38,'#93533c',4);
 for(let x=497;x<585;x+=12)box(x,178,6,30,gold);
 txt('↓',540,193,27,ink);
 for(let i=0;i<5;i++){
  const [x,y]=project(Kirana.at(Kirana.aisles[i],1));
  box(x-53,y-19,106,20,zone[i],6);txt(hindi[i],x,y-9,14);
  const [a,b]=project(Kirana.docks[i]);
  box(a-33,b-16,66,31,'#874829',7);box(a-30,b-13,60,25,colors[i],4);txt('R'+(i+1),a,b,15,ink)
 }
 for(const [i,p] of Kirana.bays.entries())rack(...project(p),i);
 for(let side=0;side<2;side++){
  c.save();if(side){c.translate(1080,0);c.scale(-1,1)}
  shape([[0,176],[141,176],[80,616],[0,616]],'#754023');
  for(let i=0;i<11;i++)box(6,177+i*38,125-i*5,34,'#98502a',3);
  c.restore();
  const x=side?1024:56;
  for(let i=-3;i<=3;i++)hanging(x+i*13-5,173,5+(i*i+2*side)%4);
  box(x-41,300,82,45,cream,4);txt(side?'मसाले':'चाय पत्ती',x,313,15,red);
  txt(side?'₹10':'₹5',x,334,20,teal);
  sacks(x,370);sacks(x,416);
  for(let i=0;i<3;i++)crate((side?1002:8),463+i*40,['#dd421b','#a1b735','#ffa51f'][(i+side)%3])
 }
 // Customer counter with paper labels, scale, ledger and digital payment placard.
 box(0,614,1080,96,'#3a2523');box(0,619,1080,54,'#ae6036');
 for(let i=0;i<1080;i+=44)box(i,620,2,52,'#8b4023');
 for(let i=0;i<5;i++){
  const [x]=project(Kirana.docks[i]);box(x-46,621,92,30,ink,4);
  box(x-44,621,88,26,teal,4);txt('PICKUP  0'+(i+1),x,635,13);
  for(let k=0;k<4;k++)bag(x-40+k*20,656,15,22,i+k);
 }
 for(let x of [321,756]){
  box(x-28,603,56,42,'#28615b',6);box(x-20,617,40,20,ink,3);txt('0.00',x,627,12,'#afff8f','monospace');
  shape([[x-35,595],[x+35,595],[x+24,609],[x-24,609]],'#ced9ce');box(x-34,595,68,4,'#ffffdb')
 }
 box(586,614,54,53,cream,3);txt('UPI',613,623,12,teal);
 for(let i=0;i<13;i++)for(let j=0;j<13;j++)if(Math.sin(i*42+j*39)>.1)box(597+i*2.5,631+j*2.5,2.5,2.5,ink);
 for(let i=0;i<5;i++){
  const x=895+i*31;box(x,607,26,46,'#ffecc4',6);box(x+2,615,22,33,pack[i],4);box(x+1,603,24,6,red,2);txt('₹'+(i+1)*5,x+13,632,10,ink)
 }
 box(0,678,1080,32,'#0b4b46');
 txt('★     आज नकद, कल उधार     ★      N U K K A D     •     5 0 0    P R O D U C T S      ★     फिर आइए     ★',540,694,16,cream);
 // Black-and-yellow auto at the curb.
 box(10,588,178,75,ink,17);box(15,603,168,54,gold,12);box(32,592,141,34,ink,9);
 for(let i=0;i<3;i++)box(39+i*45,597,38,25,'#5a978d',5);
 box(16,636,165,19,'#243330',6);box(74,644,44,11,gold,3);txt('MH 02',96,650,9,ink);
 for(const x of [43,150]){dot(x,659,14,ink);dot(x,659,6,'#adb6aa')}
 for(const x of [22,176])dot(x,637,5,cream)
}
drawBase();c=ctx;
function paint(sim,alpha,focus,marker){
 c.drawImage(mural,0,0,1080,710);
 const robots=[];
 for(const b of sim.bots){
  const j=b.job,leg=j?.itinerary.slice(sim.time-j.start)||[];
  const [x,y]=project(b.p),[dx,dy]=project(leg[0]??b.p);
  const a=x+alpha*(dx-x),v=y+alpha*(dy-y);
  robots.push({a,v,i:b.i,j});
  const path=[[a,v],...leg.slice(0,b.i===focus?100:9).map(project)];
  c.save();c.lineJoin='round';c.lineCap='round';c.globalAlpha=b.i===focus?.94:.68;
  line(path,'#47251e',b.i===focus?7:5);c.setLineDash([6,7]);line(path,colors[b.i],b.i===focus?4:3);c.restore()
 }
 if(marker>=0){
  const [x,y]=project(Kirana.bays[marker]);
  c.strokeStyle=ink;c.lineWidth=6;c.strokeRect(x-25,y-29,50,44);c.strokeStyle='#ffef30';c.lineWidth=3;c.strokeRect(x-25,y-29,50,44);
 }
 for(const {a:x,v:y,i,j} of robots.sort((a,b)=>a.v-b.v)){
  const col=colors[i];
  if(i===focus){dot(x,y,23,'#ffffffbc');dot(x,y,21,'#71462873')}
  box(x-15,y-5,33,20,'#69371678',8);box(x-16,y-10,32,22,'#172639',6);
  box(x-13,y-17,26,26,col,7);box(x-10,y-14,20,14,'#132539',4);
  txt(i+1,x,y-6,12,'#fff');box(x-7,y+3,14,3,'#fff9da',2);
  if(j?.kind==='refill'){box(x+9,y-20,12,13,red,3);txt('+',x+15,y-13,12)}
 }
}
