import test from 'node:test';
import assert from 'node:assert/strict';
import * as THREE from '../editor/vendor/three.module.min.js';
import { makeRig, contactShadow } from '../editor/rig.mjs';
import { avatarPose } from '../editor/runtime.mjs';

test('skinning weights sum to one, bending is deterministic and the mount can be hidden', () => {
  const player = new THREE.Group();
  const poseRig = makeRig(player, new THREE.MeshStandardMaterial(), new THREE.MeshStandardMaterial());
  const state = {time:.12, velocity:[6,0,0], grounded:true, riding_yoshi:true, yoshi_tongue_reach:2.4};
  function apply() {
    poseRig(state, avatarPose(state), state.time, true, true, false);
    player.updateMatrixWorld(true);
  }
  apply();
  const limbs = player.children.filter(o => o.isSkinnedMesh);
  assert.equal(limbs.length, 4);
  for (const mesh of limbs) {
    const weights = mesh.geometry.getAttribute('skinWeight');
    for (let i = 0; i < weights.count; i++) {
      assert.ok(Math.abs(weights.getX(i) + weights.getY(i) - 1) < 1e-6);
    }
    const point = mesh.getVertexPosition(0, new THREE.Vector3());
    assert.ok(point.toArray().every(Number.isFinite));
  }
  const mount = player.children.find(o => o.isGroup);
  assert.ok(mount.visible);
  const elbow = player.getObjectByName('leftArmElbow');
  const angle = elbow.rotation.x;
  assert.notEqual(angle, 0);
  state.riding_yoshi = false;
  apply();
  assert.equal(mount.visible, false);
  assert.equal(elbow.rotation.x, angle);
  assert.equal(contactShadow().material.depthWrite, false);
});
