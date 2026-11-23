import test from 'node:test';
import assert from 'node:assert/strict';
import {meshPrimitive, meshSetVertex, meshAddVertex, meshRemoveVertex, meshSetFace, meshAddFace, meshRemoveFace, meshScale, meshExtrude} from '../editor/mesh_authoring.mjs';

function closedOriented(mesh) {
  const edges=new Map();
  for(const face of mesh.triangles) for(let k=0;k<3;k++) {
    const a=face[k], b=face[(k+1)%3], key=[Math.min(a,b),Math.max(a,b)].join(':');
    const row=edges.get(key)||[];row.push(a<b?1:-1);edges.set(key,row);
  }
  for(const row of edges.values()) {assert.equal(row.length,2);assert.equal(row[0]+row[1],0);}
}

test('box and extruded box have closed, consistently wound topology and aligned surfaces',()=>{
  const mesh=meshPrimitive('box','solid',[10,20,30],[4,2,6]);
  mesh.surfaces=mesh.triangles.map((_,i)=>`face_${i}`);
  mesh.source={offset:42};mesh.motion={kind:'rotate',axis:[0,1,0],speed:1};
  closedOriented(mesh);
  const old=structuredClone(mesh);
  meshExtrude(mesh,10,3);
  closedOriented(mesh);
  assert.equal(mesh.vertices.length,11);assert.equal(mesh.triangles.length,18);
  assert.deepEqual(mesh.surfaces.slice(12),Array(6).fill('face_10'));
  assert.equal(mesh.surfaces.length,mesh.triangles.length);
  assert.deepEqual(mesh.position,old.position);assert.deepEqual(mesh.motion,old.motion);assert.deepEqual(mesh.source,old.source);
  assert.ok(mesh.vertices.slice(8).every(p=>p[1]===4));
  assert.deepEqual(JSON.parse(JSON.stringify(mesh)),mesh);
});

test('vertex edits and face edits preserve per-face metadata and local actor transforms',()=>{
  const mesh=meshPrimitive('plane','ramp',[1,4,2]);
  mesh.surfaces=['ice','stone'];mesh.variants=['main'];
  meshSetVertex(mesh,1,[2,1,-2]);meshSetVertex(mesh,2,[2,1,2]);
  meshSetFace(mesh,0,[2,1,0]);
  assert.deepEqual(mesh.vertices[1],[2,1,-2]);
  assert.deepEqual(mesh.position,[1,4,2]);assert.deepEqual(mesh.variants,['main']);assert.deepEqual(mesh.surfaces,['ice','stone']);
});

test('invalid geometry edits are atomic, including collapsed faces and overflowing coordinates',()=>{
  const mesh=meshPrimitive('box','solid');
  const old=structuredClone(mesh);
  const invalid=[
    ()=>meshSetVertex(mesh,0,mesh.vertices[1]),
    ()=>meshSetVertex(mesh,0,[NaN,0,0]),
    ()=>meshSetVertex(mesh,99,[0,0,0]),
    ()=>meshSetFace(mesh,0,[0,0,1]),
    ()=>meshSetFace(mesh,0,[0,1,99]),
    ()=>meshSetFace(mesh,0,[0,1,1.5]),
    ()=>meshScale(mesh,[1,0,1]),
    ()=>meshScale(mesh,[1e38,1e38,1e38]),
    ()=>meshExtrude(mesh,0,0),
    ()=>meshExtrude(mesh,0,Infinity),
    ()=>meshExtrude(mesh,0,1e100),
    ()=>meshRemoveVertex(mesh,0),
  ];
  for(const action of invalid) {assert.throws(action);assert.deepEqual(mesh,old);}
});

test('adding and removing faces keeps surface labels aligned, and unused vertex removal remaps indices',()=>{
  const mesh=meshPrimitive('plane','patch');mesh.surfaces=['ice','stone'];
  const v=meshAddVertex(mesh,[0,3,0]);assert.equal(v,4);
  const face=meshAddFace(mesh,[0,4,1]);assert.equal(face,2);
  assert.deepEqual(mesh.surfaces,['ice','stone','ice']);
  meshRemoveFace(mesh,face);meshRemoveVertex(mesh,v);
  assert.equal(mesh.vertices.length,4);assert.equal(mesh.triangles.length,2);
  const empty={vertices:[[9,9,9],[0,0,0],[1,0,0],[0,0,1]],triangles:[[1,3,2]]};
  meshRemoveVertex(empty,0);assert.deepEqual(empty.triangles,[[0,2,1]]);
  assert.throws(()=>meshRemoveFace(empty,0));
});

test('scale uses the local origin without changing rails, and negative extrusion preserves closed topology',()=>{
  const mesh=meshPrimitive('box','local',[100,20,30]);
  const old=structuredClone(mesh);meshScale(mesh,[2,3,.5]);
  assert.deepEqual(mesh.vertices[0],[-4,-3,-1]);assert.deepEqual(mesh.position,old.position);
  meshExtrude(mesh,10,-.25);closedOriented(mesh);
  assert.equal(mesh.surfaces,undefined);
  assert.throws(()=>meshPrimitive('box','bad',[0,0,0],[0,2,2]));
  assert.throws(()=>meshPrimitive('sphere','bad'));
});

test('malformed per-face label tables are rejected before topology changes',()=>{
  const mesh=meshPrimitive('box','bad');mesh.surfaces=['one label'];
  const old=structuredClone(mesh);
  for(const action of [()=>meshExtrude(mesh,0,1),()=>meshAddFace(mesh,[0,2,1]),()=>meshRemoveFace(mesh,0)]) {
    assert.throws(action);assert.deepEqual(mesh,old);
  }
});
