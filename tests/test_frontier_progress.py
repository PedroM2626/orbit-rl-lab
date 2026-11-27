import contextlib
import hashlib
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'tools'),str(ROOT/'python')]
from mario_rl import BatchEnv
from plan_course import plan


class FrontierProgress(unittest.TestCase):
    def test_repeated_frontier_stops_with_an_honest_replayable_partial_prefix(self):
        document={'schema_version':1,'id':'stalled_frontier','name':'Stalled frontier',
                  'spawn':{'position':[0,.45,0]},'gravity':{'mode':'uniform','vector':[0,-28,0]},
                  'bounds':{'min':[-20,-20,-20],'max':[30,30,20]},
                  'platforms':[{'id':'floor','position':[0,-.5,0],'size':[20,1,10]},
                               {'id':'lift','position':[15,0,0],'size':[2,1,2],
                                'motion':{'kind':'ping_pong','axis':[0,1,0],'speed':1,'amplitude':2}}],
                  'collectibles':[{'id':'goal','kind':'star','position':[8,1,0]}],
                  'variants':[{'id':'main','goal_star':'goal'}]}
        def stalled(graph,level,variant,goal,state,**kwargs):
            return [{'position':state['position'],'jump':False}],{**goal,'_frontier_route':True}
        with tempfile.TemporaryDirectory() as directory,contextlib.redirect_stdout(io.StringIO()):
            root=Path(directory);level=root/'level.json';output=root/'partial.json'
            level.write_text(json.dumps(document))
            with patch('plan_course.mission_route',side_effect=stalled) as sampler:
                with self.assertRaisesRegex(RuntimeError,'same native state without progress'):
                    plan(level,'main',output,frontiers=True,max_hops=50,seed=912)
                self.assertLessEqual(sampler.call_count,2)
            result=json.loads(output.read_text())
            self.assertFalse(result['validated_native_success'])
            self.assertFalse(result['last_state']['success'])
            self.assertIn('without progress',result['failure'])
            self.assertEqual(result['level_sha256'],hashlib.sha256(level.read_bytes()).hexdigest())
            self.assertEqual(result['planner_source_sha256'],hashlib.sha256((ROOT/'tools/plan_course.py').read_bytes()).hexdigest())
            self.assertEqual(result['search_parameters']['max_hops'],50)
            self.assertEqual(result['simulation_seed'],912)
            with BatchEnv(level,variant='main',seed=result['simulation_seed']) as env:
                self.assertEqual(result['native_sha256'],hashlib.sha256(env.library_path.read_bytes()).hexdigest())
                for control in result['controls']:env.step(np.array([control],np.float32))
                state=env.state()
                self.assertEqual(state['steps'],result['steps'])
                self.assertFalse(state['success'] or state['terminated'] or state['truncated'])
            with self.assertRaisesRegex(ValueError, "Prefix simulation seed mismatch"):
                plan(level, "main", root / "rejected.json", prefix=output, seed=913)
