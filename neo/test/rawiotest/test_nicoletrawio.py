import unittest

from neo.rawio.nicoletrawio import NicoletRawIO

from neo.test.rawiotest.common_rawio_test import BaseTestRawIO


class TestNicoletRawIO(
    BaseTestRawIO,
    unittest.TestCase,
):
    rawioclass = NicoletRawIO
    entities_to_download = [
        "nicolet/continuous_signals/four_sampling_rates/four_sampling_rates.e",
        "nicolet/continuous_signals/intracranial_49_channels_1024_hz/intracranial_49_channels_1024_hz.e",
        "nicolet/continuous_signals/polygraphy_channels_500_hz/polygraphy_channels_500_hz.e",
        "nicolet/continuous_signals/scalp_23_channels_125_hz/scalp_23_channels_125_hz.e",
        "nicolet/continuous_signals/scalp_29_channels_256_hz/scalp_29_channels_256_hz.e",
        "nicolet/time_structure/three_paused_segments/three_paused_segments.e",
    ]

    entities_to_test = [
        "nicolet/continuous_signals/four_sampling_rates/four_sampling_rates.e",
        "nicolet/continuous_signals/intracranial_49_channels_1024_hz/intracranial_49_channels_1024_hz.e",
        "nicolet/continuous_signals/polygraphy_channels_500_hz/polygraphy_channels_500_hz.e",
        "nicolet/continuous_signals/scalp_23_channels_125_hz/scalp_23_channels_125_hz.e",
        "nicolet/continuous_signals/scalp_29_channels_256_hz/scalp_29_channels_256_hz.e",
        "nicolet/time_structure/three_paused_segments/three_paused_segments.e",
    ]


if __name__ == "__main__":
    unittest.main()
