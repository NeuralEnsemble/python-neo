"""
Tests that IO and RawIO classes can be used as context managers
"""

import unittest

from neo.io.exampleio import ExampleIO
from neo.io.nixio_fr import NixIO as NixIOFr
from neo.io.pickleio import PickleIO
from neo.rawio.baserawio import BaseRawWithBufferApiIO
from neo.rawio.examplerawio import ExampleRawIO


class TestContextManager(unittest.TestCase):
    def _check(self, cls):
        closed = []

        class Tracked(cls):
            def close(self):
                closed.append(True)

        with Tracked(filename="fake.fake") as io:
            self.assertIsInstance(io, Tracked)
        self.assertEqual(closed, [True])

        with self.assertRaises(ValueError), Tracked(filename="fake.fake"):
            raise ValueError
        self.assertEqual(closed, [True, True])

    def test_io(self):
        self._check(ExampleIO)

    def test_rawio(self):
        self._check(ExampleRawIO)

    def test_io_without_rawio(self):
        self._check(PickleIO)

    def test_close_releases_buffers_and_is_idempotent(self):
        class FakeFile:
            closed = 0

            def close(self):
                FakeFile.closed += 1

        with BaseRawWithBufferApiIO() as reader:
            reader._memmap_analogsignal_buffers = {0: {0: {"id": FakeFile()}}}
        self.assertEqual(FakeFile.closed, 1)
        self.assertFalse(hasattr(reader, "_memmap_analogsignal_buffers"))
        reader.close()
        self.assertEqual(FakeFile.closed, 1)

    def test_close_releases_hdf5_buffers(self):
        closed = []

        class FakeH5File:
            def close(self):
                closed.append(True)

        reader = BaseRawWithBufferApiIO()
        reader._hdf5_analogsignal_buffers = {0: {0: {"id": FakeH5File()}}}
        reader.close()
        self.assertEqual(closed, [True])

    def test_nixio_fr_close_releases_file(self):
        closed = []

        class FakeNixFile:
            def close(self):
                closed.append(True)

        # __init__ needs nixio, close() does not
        reader = NixIOFr.__new__(NixIOFr)
        reader.close()  # header never parsed, so there is no file yet

        reader.file = FakeNixFile()
        reader.close()
        reader.close()
        self.assertEqual(closed, [True])

        reader.file = FakeNixFile()
        with reader:
            reader.close()
        self.assertEqual(closed, [True, True])


if __name__ == "__main__":
    unittest.main()
