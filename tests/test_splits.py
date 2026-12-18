"""Unit tests for patient ID parsing and leakage-free dataset splitting."""

import sys
import unittest
from pathlib import Path

import pandas as pd

SRC_DIR = Path(__file__).resolve().parents[1] / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from cxr_dg.data.splits import (
    create_patient_aware_splits,
    parse_kermany_patient_id,
    summarize_splits,
)


class TestSplits(unittest.TestCase):
    def test_patient_id_parsing(self) -> None:
        self.assertEqual(parse_kermany_patient_id("person123_virus_456.jpeg"), "person123")
        self.assertEqual(parse_kermany_patient_id("IM-0123-0001.jpeg"), "IM-0123")
        self.assertEqual(parse_kermany_patient_id("NORMAL2-IM-0315-0001.jpeg"), "IM-0315")
        self.assertEqual(parse_kermany_patient_id("custom_file.png"), "custom_file.png")

    def test_patient_aware_split_has_no_leakage(self) -> None:
        rows = []
        for pid in range(20):
            for img_idx in range(3):
                label = 0 if pid < 10 else 1
                subtype = "normal" if label == 0 else ("virus" if pid % 2 == 0 else "bacteria")
                rows.append(
                    (
                        f"/tmp/p{pid}_{img_idx}.jpeg",
                        label,
                        "train",
                        f"person{pid}",
                        subtype,
                    )
                )
        for tid in range(6):
            label = 0 if tid < 2 else 1
            subtype = "normal" if label == 0 else ("virus" if tid < 4 else "bacteria")
            rows.append((f"/tmp/test_{tid}.jpeg", label, "test", f"testp{tid}", subtype))

        kermany_df = pd.DataFrame(
            rows, columns=["path", "label", "orig_split", "group", "subtype"]
        )
        external_df = pd.DataFrame(
            [(f"/tmp/ext_{i}.png", i % 2) for i in range(10)], columns=["path", "label"]
        )

        bundle = create_patient_aware_splits(kermany_df, external_df, val_size=0.2, split_seed=0)
        self.assertTrue(set(bundle.train_df.group).isdisjoint(set(bundle.val_df.group)))
        self.assertEqual(len(bundle.train_df) + len(bundle.val_df), 60)
        self.assertEqual(int(bundle.viral_only_mask.sum()), 4)

        summary = summarize_splits(bundle)
        self.assertEqual(list(summary.index), ["NORMAL (0)", "PNEUMONIA (1)"])


if __name__ == "__main__":
    unittest.main()
