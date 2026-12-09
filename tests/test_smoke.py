import hashlib
import json
from pathlib import Path
import subprocess
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
from metric import score
from segments import fmt, spans, subs
import numpy as np


class Smoke(unittest.TestCase):
    def test_cli_help(self):
        output = subprocess.check_output(
            [sys.executable, str(ROOT / "transcribe_2b"), "--help"], text=True
        )
        self.assertIn("--profile", output)
        self.assertIn("tuned", output)

    def test_quiet_splits_cover_input(self):
        x = np.zeros(70 * 16000, dtype=np.float32)
        cuts = spans(x)
        self.assertEqual((cuts[0][0], cuts[-1][1]), (0, len(x)))
        self.assertTrue(all(a[1] == b[0] for a, b in zip(cuts, cuts[1:])))
        self.assertTrue(all(0 < b - a <= 35 * 16000 for a, b in cuts))

    def test_subtitles_preserve_native_times(self):
        self.assertEqual(fmt(61501), "00:01:01,501")
        text = subs([{"text": "Hello.", "t0_ms": 120, "t1_ms": 980}])
        self.assertIn("00:00:00,120 --> 00:00:00,980", text)

    def test_words(self):
        self.assertEqual(score("Zażółć, gęślą!", "ZAŻÓŁĆ gęślą")[:2], (0, 2))

    def test_pins(self):
        a = json.loads((ROOT / "recipes_hf.json").read_text())["files"]
        b = json.loads((ROOT / "recipes_fast.json").read_text())
        for item in a + b:
            self.assertRegex(item["sha256"], r"^[a-f0-9]{64}$")
            self.assertTrue(item["url"].startswith("https://"))
            self.assertGreater(item["size"], 0)


if __name__ == "__main__":
    unittest.main()
