"""Character selection and optional observation contracts through the C ABI."""
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT / "python"))
try:
    from mario_rl import BatchEnv, NativeError, MarioEnv
    from mario_rl.wrappers import AvatarFeatures
    from mario_rl.env import _bind, _find_library
    READY = hasattr(_bind(_find_library(None)),"mrl_avatar_features")
except (ImportError,OSError,FileNotFoundError):
    READY = False

@unittest.skipUnless(READY,"needs the native avatar API")
class AvatarTests(unittest.TestCase):
    def test_selection_rejects_other_games_and_legacy_observation_is_unchanged(self):
        with BatchEnv(ROOT/'levels/ttc_ds_original.json',character='yoshi',num_envs=2) as env:
            self.assertEqual(env.observations.shape,(2,64))
            features=env.avatar_features()
            self.assertEqual(features.shape,(2,32))
            np.testing.assert_array_equal(features[:,:4],[[0,0,0,1]]*2)
            self.assertEqual(env.state()['avatar']['base_character'],'yoshi')
            self.assertEqual(env.state_features().shape,(2,12))
            self.assertIs(env.avatar_features(features),features)
            features.setflags(write=False)
            with self.assertRaises(ValueError): env.avatar_features(features)
        with self.assertRaises(NativeError): BatchEnv(ROOT/'levels/tutorial.json',character='wario')
        with self.assertRaises(ValueError): BatchEnv(ROOT/'levels/tutorial.json',character='peach')

    def test_variant_selection_and_gym_wrapper(self):
        with AvatarFeatures(MarioEnv(ROOT/'levels/twisty_trials_original.json',character='luigi')) as env:
            obs,_=env.reset(seed=1)
            self.assertEqual(obs.shape,(96,))
            self.assertEqual(obs[65],1)
            obs,_,_,_,_=env.step(np.zeros(5,np.float32))
            self.assertTrue(env.observation_space.contains(obs))

    def test_power_state_survives_snapshot_and_expiry_is_native(self):
        document={"schema_version":1,"id":"avatar_abi","name":"Avatar ABI","physics_profile":"galaxy","character":"luigi",
            "spawn":{"position":[0,.45,0]},"bounds":{"min":[-20,-10,-20],"max":[20,40,20]},
            "platforms":[{"id":"floor","position":[0,-.5,0],"size":[20,1,20]}],
            "powerups":{"durations":{"fire":.2}},"collectibles":[{"id":"fire","kind":"fire_flower","position":[0,.45,0]}]}
        with tempfile.TemporaryDirectory() as folder:
            path=Path(folder)/'level.json';path.write_text(json.dumps(document),encoding='utf-8')
            with BatchEnv(path,num_envs=2) as env:
                action=np.zeros((2,5),np.float32);env.step(action)
                self.assertEqual(env.state()['avatar']['power'],'fire')
                with env.snapshot() as snapshot:
                    for _ in range(10):env.step(action)
                    self.assertEqual(env.state()['avatar']['power'],'none')
                    env.restore(snapshot)
                    self.assertEqual(env.state()['avatar']['power'],'fire')
                np.testing.assert_array_equal(env.avatar_features()[:,9],np.ones(2))

    def test_training_task_can_opt_in_without_changing_vector_mode(self):
        from mario_rl.rl_task import RLTask, TaskConfig
        document={"schema_version":1,"id":"avatar_task","name":"Avatar task","physics_profile":"galaxy","character":"luigi",
            "spawn":{"position":[0,.45,0]},"bounds":{"min":[-20,-10,-20],"max":[20,40,20]},
            "platforms":[{"id":"floor","position":[0,-.5,0],"size":[30,1,30]}],
            "default_variant":"main","variants":[{"id":"main","goal_star":"goal"}],
            "collectibles":[{"id":"goal","kind":"star","position":[0,.6,12]}]}
        with tempfile.TemporaryDirectory() as folder:
            path=Path(folder)/'level.json';path.write_text(json.dumps(document),encoding='utf-8')
            for mode,shape in [('avatar',108),('vector',64),('features',76)]:
                with RLTask(path,Path(folder)/mode,TaskConfig(observation=mode,num_envs=2,start_fraction=0)) as task:
                    self.assertEqual(task.observation.shape,(2,shape))
                    if mode=='avatar':np.testing.assert_array_equal(task.observation[:,77],np.ones(2))
                    result=task.step(np.zeros(2,dtype=int))
                    self.assertEqual(result[2].shape,(2,shape))

if __name__=='__main__':unittest.main()
