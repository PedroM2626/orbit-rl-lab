import test from 'node:test';
import assert from 'node:assert/strict';
import {waterBox,moveWater,waterRectangle} from '../editor/authoring.mjs';

test('water editing preserves triangles, slopes, variants and source metadata',()=>{
  const body={id:'river',vertices:[[0,2,0],[4,3,0],[4,2,6],[0,2,6]],triangles:[[0,2,1],[0,3,2]],depth:5,variants:['main'],source:{file:'owned'}};
  const topology=structuredClone(body.triangles);
  moveWater(body,[10,8,20],[8,0,3]);
  assert.deepEqual(waterBox(body),{center:[10,8,20],size:[8,1,3]});
  assert.deepEqual(body.triangles,topology);
  assert.deepEqual(body.source,{file:'owned'});
  assert.deepEqual(body.variants,['main']);
  assert.equal(body.depth,5);
});
test('new water is a nondegenerate horizontal rectangle at the requested point',()=>{
  const body=waterRectangle('lake',[2,3,4],10,6,8);
  assert.deepEqual(waterBox(body),{center:[2,3,4],size:[10,0,6]});
  assert.equal(body.depth,8);
  const before=structuredClone(body);
  for (const width of [0,-1,NaN,Infinity]) {
    assert.throws(()=>moveWater(body,[0,0,0],[width,0,4]));
    assert.throws(()=>waterRectangle('bad',[0,0,0],width));
  }
  assert.deepEqual(body,before);
});
