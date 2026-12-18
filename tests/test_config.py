"""Unit tests for configuration loading and profile presets."""

import sys
import unittest
from pathlib import Path

SRC_DIR = Path(__file__).resolve().parents[1] / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from cxr_dg.config import ExperimentConfig, load_config


class TestConfig(unittest.TestCase):
    def test_default_profile(self) -> None:
        cfg = load_config(profile="full")
        self.assertIsInstance(cfg, ExperimentConfig)
        self.assertEqual(cfg.profile, "full")
        self.assertEqual(cfg.data.image_size, 224)
        self.assertEqual(cfg.training.models, ["resnet50", "densenet121", "efficientnet_b0"])
        self.assertEqual(cfg.training.seeds, [42, 43, 44])

    def test_cpu_and_quick_profiles(self) -> None:
        cpu_cfg = load_config(profile="cpu")
        self.assertTrue(cpu_cfg.allow_cpu)
        self.assertEqual(cpu_cfg.data.image_size, 128)
        self.assertEqual(cpu_cfg.training.models, ["efficientnet_b0"])

        quick_cfg = load_config(profile="quick")
        self.assertTrue(quick_cfg.quick)
        self.assertTrue(quick_cfg.allow_cpu)
        self.assertEqual(quick_cfg.training.epochs, 1)

    def test_invalid_profile_raises(self) -> None:
        with self.assertRaises(ValueError):
            load_config(profile="nonexistent")


if __name__ == "__main__":
    unittest.main()
