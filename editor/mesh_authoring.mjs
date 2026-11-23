// Local collision geometry. Actor transforms, motion and provenance are retained.
const point = p => Array.isArray(p) && p.length === 3 && p.every(v => typeof v === 'number' && Number.isFinite(Math.fround(v)));
function index(i, length, title) {
  if (!Number.isSafeInteger(i) || i < 0 || i >= length) throw new Error(`${title} index is out of range`);
}
function normal(vertices, face) {
  if (!Array.isArray(face) || face.length !== 3) throw new Error('A face needs three vertex indices');
  for (const i of face) index(i, vertices.length, 'Vertex');
  const [a, b, c] = face.map(i => vertices[i]);
  if (![a,b,c].every(point)) throw new Error('Vertices must have three finite coordinates');
  const u=b.map((v,i)=>v-a[i]), v=c.map((v,i)=>v-a[i]);
  const n=[u[1]*v[2]-u[2]*v[1],u[2]*v[0]-u[0]*v[2],u[0]*v[1]-u[1]*v[0]];
  const length=Math.hypot(...n);
  if (!Number.isFinite(Math.fround(n.reduce((sum,v)=>sum+v*v,0))) || length < 1e-8) throw new Error('A face must have nonzero area within the native numeric range');
  return n.map(v=>v/length);
}
function surfaces(mesh) {
  if (mesh.surfaces !== undefined && (!Array.isArray(mesh.surfaces) || (mesh.surfaces.length && mesh.surfaces.length !== mesh.triangles.length))) throw new Error('Surface labels must match the face count');
}
export function meshPrimitive(kind, id, position=[0,0,0], size=[4,2,4]) {
  if (!point(position) || !point(size) || size.some(v=>v<=0)) throw new Error('Use finite positions and positive dimensions');
  const [x,y,z]=size.map(v=>v/2);
  let vertices, triangles;
  if (kind === 'box') {
    vertices=[[-x,-y,-z],[x,-y,-z],[x,y,-z],[-x,y,-z],[-x,-y,z],[x,-y,z],[x,y,z],[-x,y,z]];
    triangles=[[0,3,2],[0,2,1],[4,5,6],[4,6,7],[0,4,7],[0,7,3],[1,2,6],[1,6,5],[0,1,5],[0,5,4],[3,7,6],[3,6,2]];
  } else if (kind === 'plane') {
    vertices=[[-x,0,-z],[x,0,-z],[x,0,z],[-x,0,z]];
    triangles=[[0,2,1],[0,3,2]];
  } else throw new Error('Choose a box or plane mesh');
  for (const face of triangles) normal(vertices, face);
  return {id, position:[...position], rotation:[0,0,0], vertices, triangles, variants:[]};
}
export function meshSetVertex(mesh, i, value) {
  index(i,mesh.vertices.length,'Vertex');
  if (!point(value)) throw new Error('A vertex needs three finite coordinates');
  const vertices=mesh.vertices.slice(); vertices[i]=[...value];
  for (const face of mesh.triangles) if (face.includes(i)) normal(vertices,face);
  mesh.vertices=vertices;
}
export function meshAddVertex(mesh, value) {
  if (!point(value)) throw new Error('A vertex needs three finite coordinates');
  mesh.vertices=[...mesh.vertices,[...value]];
  return mesh.vertices.length-1;
}
export function meshRemoveVertex(mesh, i) {
  index(i,mesh.vertices.length,'Vertex');
  if (mesh.triangles.some(face=>face.includes(i))) throw new Error('Remove the faces using this vertex first');
  mesh.vertices=mesh.vertices.filter((_,j)=>j!==i);
  mesh.triangles=mesh.triangles.map(face=>face.map(j=>j>i?j-1:j));
}
export function meshSetFace(mesh, i, value) {
  index(i,mesh.triangles.length,'Face'); normal(mesh.vertices,value);
  mesh.triangles=mesh.triangles.map((face,j)=>j===i?[...value]:face);
}
export function meshAddFace(mesh, value) {
  surfaces(mesh); normal(mesh.vertices,value);
  mesh.triangles=[...mesh.triangles,[...value]];
  if (mesh.surfaces?.length) mesh.surfaces=[...mesh.surfaces,mesh.surfaces[0]];
  return mesh.triangles.length-1;
}
export function meshRemoveFace(mesh, i) {
  index(i,mesh.triangles.length,'Face'); surfaces(mesh);
  if (mesh.triangles.length < 2) throw new Error('Keep at least one face in a mesh');
  mesh.triangles=mesh.triangles.filter((_,j)=>j!==i);
  if (mesh.surfaces?.length) mesh.surfaces=mesh.surfaces.filter((_,j)=>j!==i);
}
export function meshScale(mesh, scale) {
  if (!point(scale) || scale.some(v=>v<=0)) throw new Error('Scale factors must be positive and finite');
  const vertices=mesh.vertices.map(p=>p.map((v,i)=>v*scale[i]));
  if (!vertices.every(point)) throw new Error('Scaled coordinates exceed the native range');
  for (const face of mesh.triangles) normal(vertices,face);
  mesh.vertices=vertices;
}
export function meshExtrude(mesh, i, distance) {
  index(i,mesh.triangles.length,'Face'); surfaces(mesh);
  if (typeof distance !== 'number' || !Number.isFinite(distance) || Math.abs(distance)<1e-6) throw new Error('Use a finite nonzero extrusion distance');
  const face=mesh.triangles[i], n=normal(mesh.vertices,face), offset=mesh.vertices.length;
  const vertices=[...mesh.vertices,...face.map(j=>mesh.vertices[j].map((v,k)=>v+n[k]*distance))];
  const cap=[offset,offset+1,offset+2], walls=[];
  for (let k=0;k<3;k++) {
    const next=(k+1)%3;
    walls.push([face[k],face[next],offset+next],[face[k],offset+next,offset+k]);
  }
  for (const f of [cap,...walls]) normal(vertices,f);
  const triangles=mesh.triangles.map((f,j)=>j===i?cap:f).concat(walls);
  const labels=mesh.surfaces?.length ? [...mesh.surfaces,...Array(6).fill(mesh.surfaces[i])] : mesh.surfaces;
  mesh.vertices=vertices; mesh.triangles=triangles;
  if (labels !== undefined) mesh.surfaces=labels;
}
