import contextlib
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"tools"))
import import_roms


class GameDiscoveryTests(unittest.TestCase):
    def test_identifies_game_headers_instead_of_relying_on_filenames(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder)
            for filename,prefix in [("a.iso",b"RMGE01"),("b.iso",b"SB4E01")]:
                (root/filename).write_bytes(prefix+bytes(64-len(prefix)))
            n64=bytearray(64);n64[:4]=bytes.fromhex("80371240");n64[32:45]=b"SUPER MARIO 64"
            (root/"c.z64").write_bytes(n64)
            nds=bytearray(64);nds[12:16]=b"ASME";(root/"d.nds").write_bytes(nds)
            unrelated=bytearray(64);unrelated[:4]=bytes.fromhex("80371240");unrelated[32:37]=b"ZELDA"
            (root/"00_other.z64").write_bytes(unrelated)
            games=import_roms.detect_games(root)
            self.assertEqual(set(games),{"galaxy1","galaxy2","n64","ds"})
            (root/"e.iso").write_bytes(b"GMSP01"+bytes(58))
            self.assertEqual(import_roms.detect_games(root)["sunshine"].name,"e.iso")
            self.assertEqual(games["n64"].name,"c.z64")

    def test_existing_level_files_are_preserved_without_source_or_extractor(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder);roms=root/"roms";levels=root/"levels";roms.mkdir();levels.mkdir()
            (roms/"game.iso").write_bytes(b"SB4E01"+bytes(58))
            target=levels/"twisty_trials_original.json";target.write_bytes(b'{"custom_edit":true}')
            (levels/"luigis_purple_coin_chaos_original.json").write_bytes(b'{"custom_edit":true}')
            output=io.StringIO()
            with patch.object(sys,"argv",["import_roms.py","--roms",str(roms),"--levels",str(levels),"--assets",str(root/"assets"),"--dry-run"]),contextlib.redirect_stdout(output):
                import_roms.main()
            plan=json.loads(output.getvalue())
            self.assertEqual(plan["commands"],[])
            self.assertEqual(target.read_bytes(),b'{"custom_edit":true}')

    def test_ds_rom_plans_both_the_static_and_the_original_level(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder);roms=root/"roms";levels=root/"levels";roms.mkdir();levels.mkdir()
            nds=bytearray(64);nds[12:16]=b"ASME";(roms/"ds.nds").write_bytes(nds)
            output=io.StringIO()
            with patch.object(sys,"argv",["import_roms.py","--roms",str(roms),"--levels",str(levels),"--assets",str(root/"assets"),"--dry-run"]),contextlib.redirect_stdout(output):
                import_roms.main()
            commands=json.loads(output.getvalue())["commands"]
            self.assertEqual(len(commands),3)
            self.assertTrue(all("import_sm64ds" in c[1] for c in commands))
            self.assertTrue(commands[2][1].endswith("import_sm64ds_slides.py"))
            self.assertIn("original",commands[1])
            self.assertTrue(commands[1][commands[1].index("--output")+1].endswith("ttc_ds_original.json"))
            # The recorded DS routes were made on the level with these (docs/IMPORT_DS.md).
            self.assertIn("--random-clock",commands[1])
            self.assertEqual(commands[1][commands[1].index("--source-actors")+1],"approximated")


if __name__=="__main__":
    unittest.main()
