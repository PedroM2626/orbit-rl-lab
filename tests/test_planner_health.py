import json
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'tools'),str(ROOT/'python')]
from mario_rl import BatchEnv
from plan_course import HopSearch


class PlannerHealth(unittest.TestCase):
    def test_health_loss_cannot_be_accepted_as_a_landing_or_terminal_success(self):
        for terminal in (False,True):
            document={'schema_version':1,'id':'health_guard','name':'Health guard','spawn':{'position':[0,.45,0]},
                      'bounds':{'min':[-50,-50,-50],'max':[50,50,50]},
                      'platforms':[{'id':'floor','position':[0,-.5,0],'size':[50,1,50]}],
                      'hazards':[{'id':'body','kind':'lava_prominence','position':[0,.45,0],
                                  'lava_prominence':{'path':[[0,.45,0],[2,.45,0]],'unit_scale':.01,'wait_frames':10000}}]}
            if terminal: document['collectibles']=[{'id':'goal','kind':'star','position':[0,.45,0],'radius':5}]
            with tempfile.TemporaryDirectory() as directory:
                path=Path(directory)/'level.json';path.write_text(json.dumps(document))
                with BatchEnv(path) as env,env.snapshot() as saved:
                    for preserve in (False,True):
                        search=HopSearch(path,'',modes=['walk'],preserve_health=preserve)
                        try:
                            candidate=search.choose(saved,np.array([3,.45,0]),horizon=120,require_grounded=False)
                            if preserve:self.assertIsNone(candidate)
                            else:self.assertIsNotNone(candidate)
                        finally:search.close()

    def test_safe_rollout_remains_available_without_mutating_the_source(self):
        path=ROOT/'levels/tutorial.json'
        with BatchEnv(path,variant='main') as env:
            before=env.state()
            search=HopSearch(path,'main',modes=['walk'],preserve_health=True)
            try:
                with env.snapshot() as saved:
                    candidate=search.choose(saved,np.array(before['position'])+np.array([1,0,0]),horizon=90,require_grounded=False)
                self.assertIsNotNone(candidate)
                self.assertEqual(env.state(),before)
            finally:search.close()
