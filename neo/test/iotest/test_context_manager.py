"""
Tests that IO and RawIO classes can be used as context managers
"""

import unittest

from neo.io.exampleio import ExampleIO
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


if __name__ == "__main__":
    unittest.main()
