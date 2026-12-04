import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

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


class TestRawBinarySignalRawIODtypes(unittest.TestCase):
    def test_interleaved_signal_dtypes(self):
        cases = (
            ("int16", [[-32768, 32767], [10, -20]]),
            ("uint16", [[0, 65535], [32768, 42]]),
            ("float32", [[0.5, -1.25], [2.5, -3.75]]),
        )

        with TemporaryDirectory() as directory:
            for dtype, samples in cases:
                with self.subTest(dtype=dtype):
                    expected = np.array(samples, dtype=dtype)
                    filename = Path(directory) / f"{dtype}.raw"
                    expected.tofile(filename)

                    reader = RawBinarySignalRawIO(filename=filename, dtype=dtype, nb_channel=2)
                    reader.parse_header()
                    try:
                        signal = reader.get_analogsignal_chunk().copy()
                    finally:
                        del reader

                    np.testing.assert_array_equal(signal, expected, strict=True)


if __name__ == "__main__":
    unittest.main()
