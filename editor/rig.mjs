// The same joint hierarchy is shared by all four avatar palettes. Distances
// are metres. The animation clock comes from the simulation, including replays.
import * as THREE from './vendor/three.module.min.js';

function oval(parent, material, center, radii) {
  const mesh = new THREE.Mesh(new THREE.SphereGeometry(1, 14, 10), material);
  mesh.position.fromArray(center);
  mesh.scale.fromArray(radii);
  parent.add(mesh);
  return mesh;
}

function limb(arm, side, cloth, endMaterial) {
  const name = (side < 0 ? 'left' : 'right') + (arm ? 'Arm' : 'Leg');
  const length = arm ? .35 : .29;
  const geometry = new THREE.CylinderGeometry(arm ? .082 : .106, arm ? .072 : .086, length, 12, 12);
  geometry.translate(0, -length / 2, 0);
  const indices = [], weights = [];
  const positions = geometry.getAttribute('position');
  for (let i = 0; i < positions.count; ++i) {
    const t = THREE.MathUtils.smoothstep(-positions.getY(i) / length, .32, .68);
    indices.push(0, 1, 0, 0);
    weights.push(1 - t, t, 0, 0);
  }
  geometry.setAttribute('skinIndex', new THREE.Uint16BufferAttribute(indices, 4));
  geometry.setAttribute('skinWeight', new THREE.Float32BufferAttribute(weights, 4));
  const mesh = new THREE.SkinnedMesh(geometry, cloth);
  mesh.frustumCulled = false;
  const root = new THREE.Bone(), hinge = new THREE.Bone();
  root.name = name;
  hinge.name = name + (arm ? 'Elbow' : 'Knee');
  hinge.position.y = -length * .5;
  root.add(hinge);
  mesh.add(root);
  mesh.bind(new THREE.Skeleton([root, hinge]));
  mesh.position.set(side * (arm ? .30 : .153), arm ? .72 : .365, 0);
  oval(hinge, endMaterial, [0, -length * .5, arm ? 0 : .055],
       arm ? [.095, .11, .1] : [.113, .079, .17]);
  return { mesh, root, hinge };
}

// Retarget a sampled three-joint chain to the mesh's two weighted bones.
function fitChain(limb, joints, start, length) {
  const a = new THREE.Vector3().fromArray(joints[start]);
  const b = new THREE.Vector3().fromArray(joints[start+1]);
  const c = new THREE.Vector3().fromArray(joints[start+2]);
  const upper = b.clone().sub(a), lower = c.clone().sub(b);
  if (Math.min(upper.lengthSq(),lower.lengthSq()) < 1e-8) return;
  const down = new THREE.Vector3(0,-1,0);
  limb.mesh.position.copy(a);
  limb.root.scale.setScalar(upper.length() / length);
  limb.hinge.scale.setScalar(lower.length() / upper.length());
  limb.root.quaternion.setFromUnitVectors(down, upper.normalize());
  lower.applyQuaternion(limb.root.quaternion.clone().invert());
  limb.hinge.quaternion.setFromUnitVectors(down, lower.normalize());
}

export function makeRig(player, body, sleeve) {
  const leather = new THREE.MeshStandardMaterial({ color: 0x663c30, roughness: .55 });
  const glove = new THREE.MeshStandardMaterial({ color: 0xfff8e8 });
  const sides = [-1, 1].map(sign => {
    const arm = limb(true, sign, sleeve, glove);
    const leg = limb(false, sign, body, leather);
    player.add(arm.mesh, leg.mesh);
    return { sign, arm, leg };
  });
  const mount = new THREE.Group();
  player.add(mount);
  const hide = new THREE.MeshStandardMaterial({color: 0x57c88a});
  const saddle = new THREE.MeshStandardMaterial({color:0xe9684f});
  oval(mount, saddle, [0,.54,-.11], [.32,.10,.31]);
  oval(mount, hide, [0,.33,-.43], [.18,.17,.24]);
  const ink = new THREE.MeshStandardMaterial({color: 0x193347});
  oval(mount, hide, [0,.32,-.08], [.34,.29,.49]);
  oval(mount, glove, [0,.28,.11], [.28,.215,.36]);
  const neck = new THREE.Bone();
  neck.position.set(0,.38,.25);
  mount.add(neck);
  oval(neck, hide, [0,.25,.12], [.27,.31,.25]);
  const snout = oval(neck, hide, [0,.21,.39], [.29,.22,.28]);
  const feet = [-1,1].map(sign => {
    oval(neck, glove, [sign*.11,.44,.25], [.097,.15,.105]);
    oval(neck, ink, [sign*.11,.46,.34], [.04,.066,.034]);
    return oval(mount, leather, [sign*.205,.10,0], [.13,.11,.2]);
  });
  const tongue = new THREE.Mesh(new THREE.CylinderGeometry(.038,.047,1,10),
    new THREE.MeshStandardMaterial({color:0xed5977}));
  tongue.rotation.x = Math.PI / 2;
  mount.add(tongue);

  return function poseRig(state, pose, time, enabled, full, ghost) {
    const riding = !!state.riding_yoshi && full;
    const stride = enabled && riding && (!state.grounded || Math.hypot(...(state.velocity || [])) > .2) ? Math.sin(time * (state.grounded ? 15 : 24)) : 0;
    for (const mat of [glove, leather]) {
      mat.transparent = ghost;
      mat.opacity = ghost ? .38 : 1;
    }
    mount.visible = riding;
    const power = state.avatar?.power;
    hide.color.setHex(({dash:0xf65c41, bulb:0xffd33e, blimp:0x68c9ef})[power] ?? 0x57c88a);
    hide.emissive.setHex(power === 'bulb' ? 0x987416 : 0);
    mount.scale.setScalar(power === 'blimp' ? 1.15 : 1);
    mount.position.y = riding ? -.47 : 0;
    neck.rotation.x = stride * .065;
    const reach = state.yoshi_tongue_reach || 0;
    snout.position.y = reach ? .25 : .21;
    tongue.visible = reach > .72;
    tongue.scale.y = Math.max(.01, reach - .72);
    tongue.position.set(0,.48,.72 + tongue.scale.y / 2);
    for (const {sign, arm, leg} of sides) {
      leg.mesh.position.set(sign * .153, .365, 0);
      arm.mesh.position.x = sign * .30;
      for (const bone of [leg.root,leg.hinge,arm.root,arm.hinge]) bone.scale.setScalar(1);
      const swing = sign < 0 ? pose.left : pose.right;
      const bend = enabled ? Math.max(0, swing) * .78 + (state.grounded ? 0 : .24) : 0;
      leg.root.rotation.set(riding ? -.95 : swing - bend * .45, 0, riding ? sign * .68 : 0);
      leg.hinge.rotation.x = riding ? .8 : bend;
      arm.mesh.position.y = .47 + pose.bob + .25 * Math.cos(pose.lean);
      arm.mesh.position.z = .25 * Math.sin(pose.lean);
      arm.root.rotation.set(riding ? -.71 : -swing, 0, sign * (pose.spread || 0));
      arm.hinge.rotation.x = enabled ? -.16 - .52 * Math.abs(swing) : 0;
      if (enabled && !riding && state.pose_joints?.length === 15) {
        const off = sign > 0 ? 0 : 3;
        fitChain(arm, state.pose_joints, 3 + off, .175);
        fitChain(leg, state.pose_joints, 9 + off, .145);
      }
      const foot = feet[sign < 0 ? 0 : 1];
      foot.position.z = sign * stride * .14;
      foot.position.y = .10 + Math.max(0, sign * stride) * .07;
    }
  };
}

export function addEnemyFeet(root, radius) {
  const material = new THREE.MeshStandardMaterial({color:0x593845, roughness:.65});
  for (const sign of [-1,1]) {
    const foot = oval(root, material, [sign*.48*radius,-.76*radius,.21*radius],
      [.43*radius,.25*radius,.54*radius]);
    foot.userData.stride = sign;
  }
}

export function contactShadow() {
  const material = new THREE.ShaderMaterial({
    transparent: true, depthWrite:false, uniforms:{alpha:{value:0}},
    vertexShader: 'varying vec2 p; void main(){p=uv*2.0-1.0; gl_Position=projectionMatrix*modelViewMatrix*vec4(position,1.0);}',
    fragmentShader: 'varying vec2 p; uniform float alpha; void main(){ gl_FragColor=vec4(0.04,0.06,0.11,alpha*(1.0-smoothstep(.05,1.0,dot(p,p)))); }',
  });
  const mesh = new THREE.Mesh(new THREE.PlaneGeometry(2,2), material);
  mesh.visible = false;
  return mesh;
}
