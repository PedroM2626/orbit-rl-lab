// Geometry helpers preserve existing topology and unrecognized source fields.
export function waterBox(body) {
  if (!body.vertices?.length || body.vertices.some(p => p.length !== 3 || p.some(v => !Number.isFinite(v)))) throw new Error('Water needs finite vertices');
  const low = [Infinity, Infinity, Infinity], high = [-Infinity, -Infinity, -Infinity];
  for (const p of body.vertices) for (let i=0;i<3;i++) { low[i]=Math.min(low[i],p[i]); high[i]=Math.max(high[i],p[i]); }
  return { center:low.map((v,i)=>(v+high[i])/2), size:low.map((v,i)=>high[i]-v) };
}
export function moveWater(body, center, size) {
  const old=waterBox(body);
  if (center.length!==3 || center.some(v=>!Number.isFinite(v)) || size.length!==3 || size.some(v=>!Number.isFinite(v)) || size[0]<=0 || size[2]<=0) throw new Error('Water width and length must be positive');
  if (old.size[0]<=0 || old.size[2]<=0) throw new Error('Cannot resize a water surface with zero extent');
  body.vertices=body.vertices.map(p=>p.map((v,i)=>center[i]+(v-old.center[i])*(i===1?1:size[i]/old.size[i])));
  return body;
}
export function waterRectangle(id, center, width=8, length=8, depth=4) {
  if (![width,length,depth].every(v=>Number.isFinite(v)&&v>0) || center.length!==3 || center.some(v=>!Number.isFinite(v))) throw new Error('Invalid water dimensions');
  const vertices=[[-width/2,0,-length/2],[width/2,0,-length/2],[width/2,0,length/2],[-width/2,0,length/2]].map(p=>p.map((v,i)=>v+center[i]));
  return {id,vertices,triangles:[[0,2,1],[0,3,2]],depth,variants:[]};
}
