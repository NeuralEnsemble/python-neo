from neo.io.basefromrawio import BaseFromRaw
from neo.rawio.med64rawio import Med64RawIO


class Med64IO(Med64RawIO, BaseFromRaw):
    __doc__ = Med64RawIO.__doc__
    _prefered_signal_group_mode = "group-by-same-units"

    def __init__(self, filename):
        Med64RawIO.__init__(self, filename=filename)
        BaseFromRaw.__init__(self, filename)
