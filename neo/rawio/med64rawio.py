"""
Reader for the `.modat` files written by the MED64 multi-electrode array system
(Alpha MED Scientific) with the Mobius acquisition software.

There is no public specification of the format. The layout below follows the
MIT-licensed notebook at https://github.com/junzhanj/read_MED64_modat and was
checked against the recording distributed with it. All values are little-endian
and packed without padding.

File header (123 bytes)
  * int32       number of traces requested
  * int32       number of data blocks per trace requested
  * uint8       format version
  * float64     sampling frequency (Hz)
  * float64     trace duration requested (ms)
  * float64     voltage range
  * float64     factor converting the int16 samples to mV
  * uint8[64]   1 for each channel that was recorded, 0 otherwise
  * int16       start year
  * uint8       start month
  * uint8       start day
  * int32       start time (ms since local midnight)
  * int16       offset of the local time zone from UTC (minutes)
  * int64       start time as a serialized .NET DateTime (not used here)

The rest of the file is a sequence of data blocks. Each has a 39 byte header
followed by int16 samples, interleaved by channel (recorded channels only).
  * int32       trace number
  * int32       block number within the trace
  * float64     offset of the trace (ms)
  * float64     offset of the block within the trace (ms)
  * int32       number of samples per channel
  * uint8       1 for the first block of a trace
  * uint8       1 for the last block of a trace
  * int32       stimulation loop number
  * uint8       stimulation step number
  * int32       size of the samples in bytes

The number of traces and blocks in the file header are the values requested
before the acquisition, and a recording that was stopped early contains fewer
blocks, so the blocks are counted from the file itself.

Each trace is exposed as one segment.
"""

import datetime
import os
import warnings

import numpy as np

from .baserawio import (
    BaseRawIO,
    _event_channel_dtype,
    _signal_buffer_dtype,
    _signal_channel_dtype,
    _signal_stream_dtype,
    _spike_channel_dtype,
)
from neo.core import NeoReadWriteError

_NUM_ELECTRODES = 64

_file_header_dtype = np.dtype(
    [
        ("num_traces", "<i4"),
        ("blocks_per_trace", "<i4"),
        ("version", "u1"),
        ("sampling_frequency", "<f8"),
        ("trace_duration_ms", "<f8"),
        ("voltage_range", "<f8"),
        ("raw_to_mv", "<f8"),
        ("active_channels", "u1", (_NUM_ELECTRODES,)),
        ("start_year", "<i2"),
        ("start_month", "u1"),
        ("start_day", "u1"),
        ("start_ms", "<i4"),
        ("utc_offset_minutes", "<i2"),
        ("start_dotnet", "<i8"),
    ]
)

_block_header_dtype = np.dtype(
    [
        ("trace_number", "<i4"),
        ("block_number", "<i4"),
        ("trace_offset_ms", "<f8"),
        ("block_offset_ms", "<f8"),
        ("num_samples", "<i4"),
        ("is_first", "u1"),
        ("is_last", "u1"),
        ("stimulation_loop", "<i4"),
        ("stimulation_step", "u1"),
        ("num_bytes", "<i4"),
    ]
)


class Med64RawIO(BaseRawIO):
    """
    Class for reading MED64 `.modat` files

    Parameters
    ----------
    filename: str | Path
        The `.modat` file to read

    Notes
    -----
    * Each trace in the file is one segment.
    * Channel ids are the zero-based positions of the electrodes in the array,
      so they are preserved when only some of the channels were recorded.
    * The `.modat.bin` files exported by Mobius have no header and are not
      supported here. They can be read with RawBinarySignalIO.

    Examples
    --------
    >>> from neo.rawio import Med64RawIO
    >>> reader = Med64RawIO(filename="recording.modat")
    >>> reader.parse_header()
    >>> raw_chunk = reader.get_analogsignal_chunk(block_index=0, seg_index=0, stream_index=0)
    >>> float_chunk = reader.rescale_signal_raw_to_float(raw_chunk, stream_index=0)
    """

    extensions = ["modat"]
    rawmode = "one-file"

    def __init__(self, filename=""):
        BaseRawIO.__init__(self)
        self.filename = filename

    def _source_name(self):
        return self.filename

    def _parse_header(self):
        file_size = os.path.getsize(self.filename)
        if file_size < _file_header_dtype.itemsize:
            raise NeoReadWriteError(f"{self.filename} is too short to be a MED64 .modat file")
        file_header = np.fromfile(self.filename, dtype=_file_header_dtype, count=1)[0]

        sampling_frequency = float(file_header["sampling_frequency"])
        active_flags = file_header["active_channels"]
        if not np.all(active_flags <= 1) or not np.any(active_flags) or not sampling_frequency > 0:
            raise NeoReadWriteError(f"{self.filename} does not have a valid MED64 .modat header")
        if file_header["version"] != 1:
            warnings.warn(
                f"This file has MED64 format version {file_header['version']}. Only version 1 has been tested."
            )
        active_channels = np.flatnonzero(active_flags)
        self._num_channels = active_channels.size
        self._sampling_frequency = sampling_frequency

        self._parse_data_blocks(file_size)
        self._memmap = np.memmap(self.filename, dtype="u1", mode="r")

        stream_id = "0"
        # The samples are not contiguous in the file so there is no buffer to describe
        buffer_id = ""
        signal_buffers = np.array([], dtype=_signal_buffer_dtype)
        signal_streams = np.array([("Signals", stream_id, buffer_id)], dtype=_signal_stream_dtype)
        signal_channels = np.array(
            [
                (
                    f"ch{channel}",
                    str(channel),
                    sampling_frequency,
                    "int16",
                    "mV",
                    float(file_header["raw_to_mv"]),
                    0.0,
                    stream_id,
                    buffer_id,
                )
                for channel in active_channels
            ],
            dtype=_signal_channel_dtype,
        )

        self.header = {}
        self.header["nb_block"] = 1
        self.header["nb_segment"] = [len(self._segments)]
        self.header["signal_buffers"] = signal_buffers
        self.header["signal_streams"] = signal_streams
        self.header["signal_channels"] = signal_channels
        self.header["spike_channels"] = np.array([], dtype=_spike_channel_dtype)
        self.header["event_channels"] = np.array([], dtype=_event_channel_dtype)

        self._generate_minimal_annotations()
        block_annotations = self.raw_annotations["blocks"][0]
        rec_datetime = self._get_rec_datetime(file_header)
        block_annotations["rec_datetime"] = rec_datetime
        for segment, annotations in zip(self._segments, block_annotations["segments"]):
            annotations["trace_number"] = segment["trace_number"]
            if rec_datetime is not None:
                annotations["rec_datetime"] = rec_datetime + datetime.timedelta(seconds=segment["t_start"])

    @staticmethod
    def _get_rec_datetime(file_header):
        try:
            timezone = datetime.timezone(datetime.timedelta(minutes=int(file_header["utc_offset_minutes"])))
            midnight = datetime.datetime(
                int(file_header["start_year"]),
                int(file_header["start_month"]),
                int(file_header["start_day"]),
                tzinfo=timezone,
            )
        except ValueError:
            return None
        return midnight + datetime.timedelta(milliseconds=int(file_header["start_ms"]))

    def _parse_data_blocks(self, file_size):
        """
        Walk through the block headers and group the blocks into one segment per trace.
        """
        header_size = _block_header_dtype.itemsize
        bytes_per_sample = 2 * self._num_channels
        traces = []
        position = _file_header_dtype.itemsize
        with open(self.filename, "rb") as f:
            while position < file_size:
                f.seek(position)
                buffer = f.read(header_size)
                if len(buffer) < header_size:
                    warnings.warn("The file ends with an incomplete data block, which is ignored.")
                    break
                block = np.frombuffer(buffer, dtype=_block_header_dtype)[0]
                num_samples, num_bytes = int(block["num_samples"]), int(block["num_bytes"])
                if num_samples <= 0 or num_bytes != num_samples * bytes_per_sample:
                    raise NeoReadWriteError(
                        f"Invalid MED64 data block at byte {position}: {num_bytes} bytes for {num_samples} "
                        f"samples of {self._num_channels} channels"
                    )
                data_offset = position + header_size
                position = data_offset + num_bytes
                if position > file_size:
                    warnings.warn("The file ends with an incomplete data block, which is ignored.")
                    break

                trace_number = int(block["trace_number"])
                if not traces or traces[-1]["trace_number"] != trace_number:
                    t_start = (float(block["trace_offset_ms"]) + float(block["block_offset_ms"])) / 1000.0
                    traces.append(
                        {
                            "trace_number": trace_number,
                            "t_start": t_start,
                            "first_block_offset_ms": float(block["block_offset_ms"]),
                            "data_offsets": [],
                            "sample_starts": [0],
                        }
                    )
                trace = traces[-1]
                expected_ms = (
                    trace["first_block_offset_ms"] + trace["sample_starts"][-1] / self._sampling_frequency * 1000.0
                )
                # block offsets can be rounded to the millisecond
                if abs(float(block["block_offset_ms"]) - expected_ms) > 1.0:
                    raise NeoReadWriteError(
                        f"Data block {block['block_number']} of trace {trace_number} starts at "
                        f"{block['block_offset_ms']} ms but was expected at {expected_ms} ms. "
                        "Traces with gaps are not supported."
                    )
                trace["data_offsets"].append(data_offset)
                trace["sample_starts"].append(trace["sample_starts"][-1] + num_samples)

        if not traces:
            raise NeoReadWriteError(f"{self.filename} does not contain any complete data block")
        for trace in traces:
            trace["sample_starts"] = np.array(trace["sample_starts"], dtype="int64")
        self._segments = traces

    def _segment_t_start(self, block_index, seg_index):
        return self._segments[seg_index]["t_start"]

    def _segment_t_stop(self, block_index, seg_index):
        segment = self._segments[seg_index]
        return segment["t_start"] + segment["sample_starts"][-1] / self._sampling_frequency

    def _get_signal_size(self, block_index, seg_index, stream_index):
        return int(self._segments[seg_index]["sample_starts"][-1])

    def _get_signal_t_start(self, block_index, seg_index, stream_index):
        return self._segments[seg_index]["t_start"]

    def _get_analogsignal_chunk(self, block_index, seg_index, i_start, i_stop, stream_index, channel_indexes):
        sample_starts = self._segments[seg_index]["sample_starts"]
        data_offsets = self._segments[seg_index]["data_offsets"]
        i_start = 0 if i_start is None else i_start
        i_stop = int(sample_starts[-1]) if i_stop is None else i_stop
        if channel_indexes is None:
            channel_indexes = slice(None)

        num_selected = np.arange(self._num_channels)[channel_indexes].size
        raw_signals = np.empty((max(i_stop - i_start, 0), num_selected), dtype="int16")
        if raw_signals.shape[0] == 0:
            return raw_signals

        first = np.searchsorted(sample_starts, i_start, side="right") - 1
        last = np.searchsorted(sample_starts, i_stop, side="left")
        for index in range(first, last):
            block_start, block_stop = int(sample_starts[index]), int(sample_starts[index + 1])
            start, stop = max(i_start, block_start), min(i_stop, block_stop)
            samples = np.ndarray(
                shape=(block_stop - block_start, self._num_channels),
                dtype="<i2",
                buffer=self._memmap,
                offset=data_offsets[index],
            )
            raw_signals[start - i_start : stop - i_start] = samples[start - block_start : stop - block_start][
                :, channel_indexes
            ]
        return raw_signals
