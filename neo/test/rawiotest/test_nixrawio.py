import sys
import unittest
from types import SimpleNamespace
from unittest import mock

import numpy as np

from neo.rawio.nixrawio import NIXRawIO
from neo.test.rawiotest.common_rawio_test import BaseTestRawIO

testfname = ""


class TestNixRawIO(BaseTestRawIO, unittest.TestCase):
    rawioclass = NIXRawIO
    entities_to_download = ["nix/nixrawio-1.5.nix"]
    entities_to_test = ["nix/nixrawio-1.5.nix"]


class Metadata(dict):
    def inherited_properties(self):
        return []


class Waveforms(list):
    type = "neo.waveforms"
    unit = "mV"
    dimensions = [None, None, SimpleNamespace(sampling_interval=0.001)]
    metadata = None


def spiketrain(name, times, waveforms=None):
    return SimpleNamespace(
        type="neo.spiketrain",
        id=name,
        positions=np.array(times),
        features=[] if waveforms is None else [SimpleNamespace(data=Waveforms(waveforms))],
        metadata=Metadata(neo_name=name, t_start=0.0, t_stop=10.0),
    )


class TestNixRawIOSpikes(unittest.TestCase):
    """Reads an in-memory stand-in for a nixio file, so it needs neither nixio nor data."""

    def test_units_with_and_without_waveforms(self):
        times = np.array([1.0, 2.0, 3.0])
        waveforms = np.arange(6).reshape(3, 1, 2)
        plain = spiketrain("plain", [1.0, 2.0, 3.0, 4.0, 5.0])
        with_waveforms = spiketrain("with_waveforms", times, waveforms)
        limits_and_kept = (
            ({}, slice(None)),
            ({"t_start": 1.5}, slice(1, None)),
            ({"t_stop": 1.5}, slice(None, 1)),
            ({"t_start": 1.5, "t_stop": 2.5}, slice(1, 2)),
        )

        for units in ([plain, with_waveforms], [with_waveforms, plain]):
            segment = SimpleNamespace(type="neo.segment", data_arrays=[], multi_tags=units, metadata=Metadata())
            nixio = mock.MagicMock()
            nixio.File.open.return_value.blocks = [SimpleNamespace(groups=[segment], metadata=Metadata())]
            with mock.patch("neo.rawio.nixrawio.check_nix_version"), mock.patch.dict(sys.modules, nixio=nixio):
                reader = NIXRawIO()
                reader.parse_header()

            for limits, kept in limits_and_kept:
                index = units.index(with_waveforms)
                timestamps = reader.get_spike_timestamps(spike_channel_index=index, **limits)
                np.testing.assert_array_equal(timestamps, times[kept])
                raw_waveforms = reader.get_spike_raw_waveforms(spike_channel_index=index, **limits)
                np.testing.assert_array_equal(raw_waveforms, waveforms[kept])
                self.assertIsNone(reader.get_spike_raw_waveforms(spike_channel_index=units.index(plain), **limits))


if __name__ == "__main__":
    unittest.main()
