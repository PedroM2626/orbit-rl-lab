import json
from pathlib import Path
import sys
import unittest

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'tools'))
from lava_prominence_evidence import evidence_errors


class LavaProminenceEvidence(unittest.TestCase):
    def report(self):
        return json.loads((ROOT/'benchmarks/lava_prominence_20261124.json').read_text())

    def test_saved_evidence_passes_and_fabricated_damage_or_phases_fail(self):
        from retail_guard import require_local_asset

        require_local_asset(ROOT / "levels/center_of_the_universe_original.json")
        self.assertEqual(evidence_errors(ROOT,self.report()),[])
        for kind in ('damage','phase','render'):
            broken=self.report()
            row=broken['probe']['results'][0]['after']['samples'][1]
            if kind=='damage': row['health']=8
            elif kind=='phase': row['actor']['visible']=True
            else: row['render_mean_absolute_error']=10
            self.assertTrue(evidence_errors(ROOT,broken))

    def test_missing_phases_wrong_native_and_changed_archive_cannot_pass(self):
        from retail_guard import require_local_asset

        require_local_asset(ROOT / "levels/center_of_the_universe_original.json")
        for kind in ('phase','native','archive','actors','repair'):
            broken=self.report()
            if kind=='phase': broken['probe']['results'][1]['after']['samples'].pop()
            elif kind=='native': broken['native_sha256']='different-native'
            elif kind=='actors': next(r for r in broken['level_updates'] if r['galaxy']=='KoopaBattleVs3Galaxy')['new_actor_count']=0
            elif kind=='repair': broken['center_repair']['synchronization_successes']=15
            else: broken['source_archive_sha256']='different-archive'
            self.assertTrue(evidence_errors(ROOT,broken))
