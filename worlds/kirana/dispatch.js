// Shared scheduling baseline and experiment. A robot only sees arrived orders.
// The score approximates horizontal travel to the furthest stops plus delay.
function priority(order, x, bin, t, weight) {
  let lo=x, hi=x;
  for (const id of order.ids) {
    const aisle=3+3*Math.floor(bin[id]/5);
    lo=Math.min(lo,aisle);
    hi=Math.max(hi,aisle);
  }
  return weight*(hi-lo)-(t-order.t);
}
const ShopEngine=typeof module==='undefined'?Kirana:require('./engine.js');
class Dispatch extends ShopEngine.Store {
  constructor(seed,rush,weight){
    super(seed,'pairs',rush);
    this.policy='dispatch';
    this.weight=weight;
  }
  serve(bot){
    const score=o=>priority(o,ShopEngine.X(bot.home),this.bin,this.time,this.weight);
    this.pending.sort((a,b)=>score(a)-score(b)||a.t-b.t||a.id-b.id);
    super.serve(bot);
  }
}
if(typeof module!=='undefined')module.exports=Dispatch;
