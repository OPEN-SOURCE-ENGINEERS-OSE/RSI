import unittest

from src.common import config as config_module


class ConfigTests(unittest.TestCase):
    def test_acceptance_threshold_is_configurable_and_defaults_to_six(self):
        self.assertEqual(config_module.get_acceptance_threshold({}), 6)
        self.assertEqual(
            config_module.get_acceptance_threshold({"RSI_ACCEPTANCE_THRESHOLD": "8"}),
            8,
        )
        for value in ("invalid", "-1"):
            with self.subTest(value=value), self.assertRaises(ValueError):
                config_module.get_acceptance_threshold({"RSI_ACCEPTANCE_THRESHOLD": value})
