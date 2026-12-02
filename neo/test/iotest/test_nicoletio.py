"""
Tests of neo.io.exampleio
"""

import pathlib
import unittest

from neo.io.nicoletio import NicoletIO
from neo.test.iotest.common_io_test import BaseTestIO
from neo.test.iotest.tools import get_test_file_full_path
from neo.io.proxyobjects import AnalogSignalProxy, SpikeTrainProxy, EventProxy, EpochProxy
from neo import AnalogSignal, SpikeTrain

import quantities as pq
import numpy as np


class TestNicoletIO(
    BaseTestIO,
    unittest.TestCase,
):
    ioclass = NicoletIO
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

    def setUp(self):
        super().setUp()

    def tearDown(self) -> None:
        super().tearDown()

    def test_read_segment_lazy(self):
        for entity in self.entities_to_test:
            r = NicoletIO(
                filename=get_test_file_full_path(self.ioclass, filename=entity, directory=self.local_test_dir)
            )
            seg = r.read_segment(lazy=True)
            for ana in seg.analogsignals:
                assert isinstance(ana, AnalogSignalProxy)
                ana = ana.load()
                assert isinstance(ana, AnalogSignal)

            seg = r.read_segment(lazy=False)
            for anasig in seg.analogsignals:
                assert isinstance(anasig, AnalogSignal)
                self.assertNotEqual(anasig.size, 0)

            # annotations
            for anasig in seg.analogsignals:
                assert anasig.name is not None
            for ev in seg.events:
                assert ev.name is not None
            for ep in seg.epochs:
                assert ep.name is not None

    def test_read_block(self):
        for entity in self.entities_to_test:
            r = NicoletIO(
                filename=get_test_file_full_path(self.ioclass, filename=entity, directory=self.local_test_dir)
            )
            bl = r.read_block(lazy=True)

    def test_read_segment_with_time_slice(self):
        for entity in self.entities_to_test:
            r = NicoletIO(
                filename=get_test_file_full_path(self.ioclass, filename=entity, directory=self.local_test_dir)
            )
            seg = r.read_segment(time_slice=None)
            shape_full = seg.analogsignals[0].shape
            event_full = seg.events[0]
            epoch_full = seg.epochs[0]

            t_start, t_stop = 260 * pq.ms, 1.854 * pq.s
            seg = r.read_segment(time_slice=(t_start, t_stop))
            shape_slice = seg.analogsignals[0].shape
            event_slice = seg.events[0]
            epoch_slice = seg.epochs[0]

            assert shape_full[0] > shape_slice[0]

            assert event_full.size >= event_slice.size
            assert np.all(event_slice.times >= t_start)
            assert np.all(event_slice.times <= t_stop)

            assert epoch_full.size >= epoch_slice.size
            assert np.all(epoch_slice.times >= t_start)
            assert np.all(epoch_slice.times <= t_stop)


if __name__ == "__main__":
    unittest.main()
