"""Smoke test of the focused job list without loading VTL or rendering a WAV."""
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import build_vtl_calibration as generator


class H4PrimaryPanelTest(unittest.TestCase):
    def test_primary_jobs_only(self):
        protocol = dict(h4_primary_panel=True, final_test_generated=True, tcy_pct=-8,
                        fit_per_category=0, bases_per_category=72, sampling_seed=123,
                        noise_seeds=[7,9])
        flags = {(0,0,0), (0,1,0), (1,1,0)}
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            path = root / "protocol.json"
            path.write_text(json.dumps(protocol), encoding="utf-8")
            argv = ["probe", "--protocol", str(path), "--run", str(root/"run"),
                    "--output", str(root/"audio")]
            with patch.object(sys, "argv", argv), patch.object(generator, "VocalTractLab") as api, \
                    patch.object(generator, "ProcessPoolExecutor") as pool:
                vtl = api.return_value
                vtl.names = ["LP","TCY","JA"]
                vtl.minimum, vtl.maximum = np.full(3,-1.), np.ones(3)
                vtl.shape.return_value = np.zeros(3)
                vtl.tube.return_value = {"areas_cm2":[1.]}
                work = pool.return_value.__enter__.return_value.map
                work.side_effect = InterruptedError("end geometry probe")
                with self.assertRaisesRegex(InterruptedError, "end geometry probe"):
                    generator.main()
                jobs = work.call_args.args[1]
                self.assertEqual(len(jobs), 216)
                self.assertEqual(sum(len(job[2])*len(job[4]) for job in jobs), 1296)
                for _, _, seeds, row, geometry in jobs:
                    self.assertEqual((row["fold"], row["fit_noise"], seeds), ("held_base", [], (7,9)))
                    self.assertEqual(set(geometry), flags)
                vtl.synthesize.assert_not_called()
            cfg = json.loads((root/"run/config.json").read_bytes())
            self.assertIs(cfg["final_test_generated"], True)
            self.assertEqual(cfg["noise_train"], [])
            self.assertEqual(cfg["noise_held"], [7,9])
            self.assertEqual(list((root/"audio").iterdir()), [])
