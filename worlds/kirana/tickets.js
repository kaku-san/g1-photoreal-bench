// Freeze the same five in-progress orders visible in the interactive shop.
const Dispatch=require('./dispatch.js'),K=require('./engine.js');
const shop=new Dispatch(2100,false,require('../../results/kirana/choice.json').weight);
while(shop.time<685)shop.tick();
console.log(JSON.stringify(shop.bots.map(b=>{
  const {id,ids,k}=b.job.order;
  return {station:b.i+1,order:id,items:ids.map(K.sku),label:K.labels[k]};
})));
