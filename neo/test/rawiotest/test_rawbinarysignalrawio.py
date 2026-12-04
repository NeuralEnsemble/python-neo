import unittest

import numpy as np

from neo.rawio.rawbinarysignalrawio import RawBinarySignalRawIO
from neo.test.rawiotest.common_rawio_test import BaseTestRawIO


class TestRawBinarySignalRawIO(
    BaseTestRawIO,
    unittest.TestCase,
):
    rawioclass = RawBinarySignalRawIO
    entities_to_download = ["rawbinarysignal"]
    entities_to_test = ["rawbinarysignal/File_rawbinary_10kHz_2channels_16bit.raw"]


def test_get_analogsignal_chunk_empty(tmp_path):
    filename = tmp_path / "signal.raw"
    np.arange(40, dtype="int16").tofile(filename)
    reader = RawBinarySignalRawIO(filename=str(filename), nb_channel=4, sampling_rate=1000.0, dtype="int16")
    reader.parse_header()
    chunk = reader.get_analogsignal_chunk(i_start=0, i_stop=0, stream_index=0)
    assert chunk.shape == (0, 4)


if __name__ == "__main__":
    unittest.main()
