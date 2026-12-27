""" """

import shutil
import tempfile
import unittest
from pathlib import Path

import numpy as np

from neo.rawio.brainvisionrawio import BrainVisionRawIO

from neo.test.rawiotest.common_rawio_test import BaseTestRawIO


class TestBrainVisionRawIO(
    BaseTestRawIO,
    unittest.TestCase,
):
    rawioclass = BrainVisionRawIO
    entities_to_test = [
        "brainvision/File_brainvision_1.vhdr",
        "brainvision/File_brainvision_2.vhdr",
        "brainvision/File_brainvision_3_float32.vhdr",
        "brainvision/File_brainvision_3_int16.vhdr",
        "brainvision/File_brainvision_3_int32.vhdr",
        "brainvision/File_brainvision_4_float32.vhdr",
    ]

    entities_to_download = ["brainvision"]

    def test_marker_positions_are_one_based(self):
        # SegmentDataPoints=294 in the .vhdr and a "New Segment" marker on the first sample of each of the 34 segments
        reader = BrainVisionRawIO(self.get_local_path("brainvision/File_brainvision_3_int16.vhdr"))
        reader.parse_header()
        event_names = list(reader.header["event_channels"]["name"])
        timestamps, _, _ = reader.get_event_timestamps(event_channel_index=event_names.index("New Segment"))
        np.testing.assert_array_equal(timestamps, np.arange(34) * 294)

    def test_float_resolution(self):
        # The resolution of all channels is empty, which means 1. Set it to 0.5 for the first channel only.
        original = Path(self.get_local_path("brainvision/File_brainvision_3_float32.vhdr"))
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as folder:
            modified = Path(folder) / original.name
            for suffix in (".vhdr", ".vmrk", ".eeg"):
                shutil.copyfile(original.with_suffix(suffix), modified.with_suffix(suffix))
            header = modified.read_text(encoding="utf-8")
            self.assertIn("Ch1=EOG+,EOG-,,", header)
            modified.write_text(header.replace("Ch1=EOG+,EOG-,,", "Ch1=EOG+,EOG-,0.5,"), encoding="utf-8")

            reader = BrainVisionRawIO(modified)
            reader.parse_header()
            raw = np.array(reader.get_analogsignal_chunk(stream_index=0))
            scaled = reader.rescale_signal_raw_to_float(raw, stream_index=0)
            np.testing.assert_allclose(scaled[:, 0], raw[:, 0] * 0.5)
            np.testing.assert_array_equal(scaled[:, 1:], raw[:, 1:])


if __name__ == "__main__":
    unittest.main()
