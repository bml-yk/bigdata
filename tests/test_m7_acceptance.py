# -*- coding: utf-8 -*-
"""7号产物离线单测，不启动 Spark。"""
import csv
import importlib.util
import json
import sys
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "src"
sys.path.insert(0, str(SRC))

import check_results  # noqa: E402


def load_module(filename, name):
    spec = importlib.util.spec_from_file_location(name, SRC / filename)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


rdd_topn = load_module("06_rdd_topn.py", "m7_rdd_topn")


def read_rows(filename):
    with open(ROOT / "results" / filename, "r", encoding="utf-8-sig", newline="") as handle:
        return [(int(row["node_id"]), int(row["degree"])) for row in csv.DictReader(handle)]


class M7AcceptanceTests(unittest.TestCase):
    def test_parse_edge_skips_comments_and_bad_rows(self):
        self.assertEqual(rdd_topn.parse_edge("1\t2"), (1, 2))
        self.assertEqual(rdd_topn.parse_edge("3 4"), (3, 4))
        self.assertIsNone(rdd_topn.parse_edge("# comment"))
        self.assertIsNone(rdd_topn.parse_edge("not-an-edge"))

    def test_compare_topn_reports_differences(self):
        same = rdd_topn.compare_topn([(1, 5), (2, 3)], [(1, 5), (2, 3)])
        self.assertTrue(same["same_ranked_pairs"])
        changed = rdd_topn.compare_topn([(1, 5), (2, 3)], [(1, 5), (3, 3)])
        self.assertFalse(changed["same_nodes"])
        self.assertEqual(changed["nodes_only_in_rdd"], [2])
        self.assertEqual(changed["nodes_only_in_dataframe"], [3])

    def test_absolute_path_detector(self):
        self.assertTrue(check_results.find_absolute_paths("C:\\data\\edges"))
        self.assertTrue(check_results.find_absolute_paths("/Users/demo/data"))
        self.assertFalse(check_results.find_absolute_paths("data/parquet/facebook/edges"))

    def test_real_topn_outputs_are_identical(self):
        rdd_rows = read_rows("facebook_rdd_top10.csv")
        dataframe_rows = read_rows("facebook_dataframe_top10.csv")
        self.assertEqual(len(rdd_rows), 10)
        self.assertEqual(rdd_rows, dataframe_rows)
        with open(ROOT / "results" / "topn_consistency.json", "r", encoding="utf-8") as handle:
            evidence = json.load(handle)
        self.assertTrue(evidence["same_nodes"])
        self.assertTrue(evidence["same_degrees"])
        self.assertTrue(evidence["same_ranked_pairs"])


if __name__ == "__main__":
    unittest.main()
