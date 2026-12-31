import unittest

from paper.report import report
from revla import weighted95
from revla.metrics import recovery, retention, write_gap


class Results(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.results = report()

    def test_recovery(self):
        table = self.results["recovery"]
        self.assertEqual(sum(2 * x["trials"] for x in table.values()), 1600)
        for suite, expected in {
            "spatial": (-15, 14),
            "object": (40, 71),
            "goal": (7, 59),
            "10": (62, 62),
        }.items():
            self.assertEqual(
                tuple(table[f"libero_{suite}@{level}"]["delta_pp"] for level in (255, 200)),
                expected,
            )
        self.assertEqual(table["libero_object@255"]["pixel_bounds"], (5, 10))
        self.assertEqual(table["libero_object@255"]["representation_only"], 47)
        with self.assertRaises(ValueError):
            recovery([(9, 10, 2)])

    def test_rollout_quantiles(self):
        self.assertEqual((self.results["episodes"], self.results["queries"]), (50, 1040))
        cal = self.results["calibration"]
        self.assertEqual(cal["token"]["threshold"], 0.06134411692619324)
        self.assertEqual(cal["pooled"]["threshold"], 0.034632351249456406)
        self.assertAlmostEqual(cal["token"]["write_rate"], 0.051172784177056806)

    def test_matching(self):
        for source, orig, matched in [
            ("I", 0.329311424, 0.012904012),
            ("II", 0.850814048, 0.046377527),
        ]:
            pair = self.results["feature_gap_pp"][source]
            self.assertAlmostEqual(pair["original_pp"], orig)
            self.assertAlmostEqual(pair["matched_pp"], matched)
        with self.assertRaises(ValueError):
            write_gap([(1, 2, 1), (1, 0, 1)], 1, 1)

    def test_retention(self):
        for arm, kept, gained in [("B", 25, 0), ("W", 24, 3), ("T", 23, 2), ("P", 23, 2)]:
            row = self.results["retention"][arm]
            self.assertEqual((row["reference"], row["kept"], row["gained"]), (25, kept, gained))
            self.assertEqual(row["retention"], kept / 25)
        self.assertIsNone(retention({0: False}, {0: True})["retention"])
        with self.assertRaises(ValueError):
            retention({0: 1}, {1: 1})

    def test_quantile_boundary_and_ties(self):
        self.assertEqual(weighted95([[0] * 19 + [1]])["threshold"], 0)
        self.assertEqual(
            weighted95([[0] * 100, [0], [2]], tasks=[0, 0, 1]),
            dict(threshold=2, write_rate=0.5, ties=0.5),
        )
        for invalid in ([], [[]], [[float("nan")]], [[-1]]):
            with self.assertRaises(ValueError):
                weighted95(invalid)
