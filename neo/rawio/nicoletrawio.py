"""
This module implements a reader for .e files produced by the NicoletOne EEG-System.

This reader is based on a MATLAB implementation of a .e file reader (https://github.com/ieeg-portal/Nicolet-Reader).
The original authors of the MATLAB implementation are Joost Wagenaar, Cristian Donos, Jan Brogger and Callum Stewart.
According to the original authors, their implementation is not based on official file specifications,
but on examining the file in a hex-editor, and intricate knowledge of the recording system.

All timestamps in the file are recorded in local time. To account for this, the module returns timezone-naive datetime objects.

Author: Murezi Capaul <murezi.capaul@kliniklengg.ch>
"""

from __future__ import annotations

import numpy as np
import warnings
from datetime import datetime, timedelta, timezone

from neo.rawio.baserawio import (
    BaseRawIO,
    _signal_channel_dtype,
    _signal_stream_dtype,
    _signal_buffer_dtype,
    _spike_channel_dtype,
    _event_channel_dtype,
)


class NicoletRawIO(BaseRawIO):
    """
    The Class to read in .e files produced by the NicoletOne EEG-System.
    The code is reverse-enginnered from a MATLAB-based implementation.
    The file format is closed, meaning there are no public official file specifications.

    Parameters
    ----------
    filename: str, default : None
        The .e file to be loaded
    """

    extensions = ["e"]
    rawmode = "one-file"

    LABELSIZE = 32
    TSLABELSIZE = 64
    UNITSIZE = 16
    ITEMNAMESIZE = 64
    TAGS_DICT = {
        "ExtraDataTags": "ExtraDataTags",
        "SegmentStream": "SegmentStream",
        "DataStream": "DataStream",
        "InfoChangeStream": "InfoChangeStream",
        "InfoGuids": "InfoGuids",
        "{A271CCCB-515D-4590-B6A1-DC170C8D6EE2}": "TSGUID",
        "{8A19AA48-BEA0-40D5-B89F-667FC578D635}": "DERIVATIONGUID",
        "{F824D60C-995E-4D94-9578-893C755ECB99}": "FILTERGUID",
        "{02950361-35BB-4A22-9F0B-C78AAA5DB094}": "DISPLAYGUID",
        "{8E94EF21-70F5-11D3-8F72-00105A9AFD56}": "FILEINFOGUID",
        "{E4138BC0-7733-11D3-8685-0050044DAAB1}": "SRINFOGUID",
        "{C728E565-E5A0-4419-93D2-F6CFC69F3B8F}": "EVENTTYPEINFOGUID",
        "{D01B34A0-9DBD-11D3-93D3-00500400C148}": "AUDIOINFOGUID",
        "{BF7C95EF-6C3B-4E70-9E11-779BFFF58EA7}": "CHANNELGUID",
        "{2DEB82A1-D15F-4770-A4A4-CF03815F52DE}": "INPUTGUID",
        "{5B036022-2EDC-465F-86EC-C0A4AB1A7A91}": "INPUTSETTINGSGUID",
        "{99A636F2-51F7-4B9D-9569-C7D45058431A}": "PHOTICGUID",
        "{55C5E044-5541-4594-9E35-5B3004EF7647}": "ERRORGUID",
        "{223A3CA0-B5AC-43FB-B0A8-74CF8752BDBE}": "VIDEOGUID",
        "{0623B545-38BE-4939-B9D0-55F5E241278D}": "DETECTIONPARAMSGUID",
        "{CE06297D-D9D6-4E4B-8EAC-305EA1243EAB}": "PAGEGUID",
        "{782B34E8-8E51-4BB9-9701-3227BB882A23}": "ACCINFOGUID",
        "{3A6E8546-D144-4B55-A2C7-40DF579ED11E}": "RECCTRLGUID",
        "{D046F2B0-5130-41B1-ABD7-38C12B32FAC3}": "GUID TRENDINFOGUID",
        "{CBEBA8E6-1CDA-4509-B6C2-6AC2EA7DB8F8}": "HWINFOGUID",
        "{E11C4CBA-0753-4655-A1E9-2B2309D1545B}": "VIDEOSYNCGUID",
        "{B9344241-7AC1-42B5-BE9B-B7AFA16CBFA5}": "SLEEPSCOREINFOGUID",
        "{15B41C32-0294-440E-ADFF-DD8B61C8B5AE}": "FOURIERSETTINGSGUID",
        "{024FA81F-6A83-43C8-8C82-241A5501F0A1}": "SPECTRUMGUID",
        "{8032E68A-EA3E-42E8-893E-6E93C59ED515}": "SIGNALINFOGUID",
        "{30950D98-C39C-4352-AF3E-CB17D5B93DED}": "SENSORINFOGUID",
        "{F5D39CD3-A340-4172-A1A3-78B2CDBCCB9F}": "DERIVEDSIGNALINFOGUID",
        "{969FBB89-EE8E-4501-AD40-FB5A448BC4F9}": "ARTIFACTINFOGUID",
        "{02948284-17EC-4538-A7FA-8E18BD65E167}": "STUDYINFOGUID",
        "{D0B3FD0B-49D9-4BF0-8929-296DE5A55910}": "PATIENTINFOGUID",
        "{7842FEF5-A686-459D-8196-769FC0AD99B3}": "DOCUMENTINFOGUID",
        "{BCDAEE87-2496-4DF4-B07C-8B4E31E3C495}": "USERSINFOGUID",
        "{B799F680-72A4-11D3-93D3-00500400C148}": "EVENTGUID",
        "{AF2B3281-7FCE-11D2-B2DE-00104B6FC652}": "SHORTSAMPLESGUID",
        "{89A091B3-972E-4DA2-9266-261B186302A9}": "DELAYLINESAMPLESGUID",
        "{291E2381-B3B4-44D1-BB77-8CF5C24420D7}": "GENERALSAMPLESGUID",
        "{5F11C628-FCCC-4FDD-B429-5EC94CB3AFEB}": "FILTERSAMPLESGUID",
        "{728087F8-73E1-44D1-8882-C770976478A2}": "DATEXDATAGUID",
        "{35F356D9-0F1C-4DFE-8286-D3DB3346FD75}": "TESTINFOGUID",
    }

    INFO_PROPS = [
        "patientID",
        "firstName",
        "middleName",
        "lastName",
        "altID",
        "mothersMaidenName",
        "DOB",
        "DOD",
        "street",
        "sexID",
        "phone",
        "notes",
        "dominance",
        "siteID",
        "suffix",
        "prefix",
        "degree",
        "apartment",
        "city",
        "state",
        "country",
        "language",
        "height",
        "weight",
        "race",
        "religion",
        "maritalStatus",
    ]

    HC_EVENT = {
        "{A5A95612-A7F8-11CF-831A-0800091B5BDA}": "Annotation",
        "{A5A95646-A7F8-11CF-831A-0800091B5BDA}": "Seizure",
        "{08784382-C765-11D3-90CE-00104B6F4F70}": "Format change",
        "{6FF394DA-D1B8-46DA-B78F-866C67CF02AF}": "Photic",
        "{481DFC97-013C-4BC5-A203-871B0375A519}": "Posthyperventilation",
        "{725798BF-CD1C-4909-B793-6C7864C27AB7}": "Review progress",
        "{96315D79-5C24-4A65-B334-E31A95088D55}": "Exam start",
        "{A5A95608-A7F8-11CF-831A-0800091B5BDA}": "Hyperventilation",
        "{A5A95617-A7F8-11CF-831A-0800091B5BDA}": "Impedance",
        "{A5A95645-A7F8-11CF-831A-0800091B5BDA}": "Event Comment",
        "{C3B68051-EDCF-418C-8D53-27077B92DE22}": "Spike",
        "{99FFE0AA-B8F9-49E5-8390-8F072F4E00FC}": "EEG Check",
        "{A5A9560A-A7F8-11CF-831A-0800091B5BDA}": "Print",
        "{A5A95616-A7F8-11CF-831A-0800091B5BDA}": "Patient Event",
        "{0DE05C94-7D03-47B9-864F-D586627EA891}": "Eyes closed",
        "{583AA2C6-1F4E-47CF-A8D4-80C69EB8A5F3}": "Eyes open",
        "{BAE4550A-8409-4289-9D8A-0D571A206BEC}": "Eating",
        "{1F3A45A4-4D0F-4CC4-A43A-CAD2BC2D71F2}": "ECG",
        "{B0BECF64-E669-42B1-AE20-97A8B0BBEE26}": "Toilet",
        "{A5A95611-A7F8-11CF-831A-0800091B5BDA}": "Fix Electrode",
        "{08EC3F49-978D-4FE4-AE77-4C421335E5FF}": "Prune",
        "{0A205CD4-1480-4F02-8AFF-4E4CD3B21078}": "Artifact",
        "{A5A95609-A7F8-11CF-831A-0800091B5BDA}": "Print D",
        "{A5A95637-A7F8-11CF-831A-0800091B5BDA}": "Tachycardia",
        "{A0172995-4A24-401C-AB68-B585474E4C07}": "Seizure",
        "{FF37D596-5703-43F9-A3F3-FA572C5D958C}": "Spike wave",
        "{9DF82C59-6520-46E5-940F-16B1282F3DD6}": "EEG Check-theta li T",
        "{06519E79-3C7B-4535-BA76-2AD76B6C65C8}": "Kom.-*",
        "{CA4FCAD4-802E-4214-881A-E9C1C6549ABD}": "Arousal",
        "{A5A95603-A7F8-11CF-831A-0800091B5BDA}": "Blink",
        "{77A38C02-DCD4-4774-A47D-40437725B278}": "+Anfallsmuster D-?",
        "{32DB96B9-ED12-429A-B98D-27B2A82AD61F}": "spike wave",
        "{24387A0E-AA04-40B4-82D4-6D58F24D59AB}": "Anfallsmuster",
        "{A5A95636-A7F8-11CF-831A-0800091B5BDA}": "Bradycardia",
        "{93A2CB2C-F420-4672-AA62-18989F768519}": "Detections Inactive",
        "{8C5D49BA-7105-4355-BF6C-B35B9A4E594A}": "EEG-Check",
        "{5A946B85-2E1D-46B8-9FB2-C0519C9BE681}": "Zaehneputzen",
        "{48DA028A-5264-4620-AD03-C8787951E237}": "Bewegt",
        "{C15CFF61-0326-4276-A08F-0BFC2354E7CC}": "Kratzt",
        "{F4DD5874-23BA-4FFA-94DD-BE436BB6910F}": "Anfall",
        "{A5A95610-A7F8-11CF-831A-0800091B5BDA}": "Flash",
        "{8CB92AA7-A886-4013-8D52-6CD1C71C72B4}": "ETP",
    }

    def __init__(self, filename=""):
        BaseRawIO.__init__(self)
        self.filename = filename

    def _source_name(self):
        """
        Returns path of the input file
        """
        return self.filename

    def _parse_header(self):
        """
        Parses the default header structure and generates some more annotions
        """
        self._extract_header_information()
        self.segments_properties = self._get_segment_properties()

        self.header = {}
        self.header["nb_block"] = 1
        self.header["nb_segment"] = [int(self._get_index_instances("SegmentStream")[0]["section_l"] / 152)]
        self.header["signal_buffers"] = np.array([("Signals", "0")], dtype=_signal_buffer_dtype)
        self.header["signal_channels"] = self._create_signal_channels_from_all_segments()
        self.header["signal_streams"] = np.array(
            [(f"Signals {signal_id}", signal_id, "0") for signal_id in self.signal_streams.values()],
            dtype=_signal_stream_dtype,
        )
        self.header["spike_channels"] = np.array([], dtype=_spike_channel_dtype)
        self.header["event_channels"] = np.array(
            [("Event", "0", "event"), ("Epoch", "1", "epoch")], dtype=_event_channel_dtype
        )
        self.event_kv = self._get_event_list()
        self.events = self._get_events()
        self.montages, self.display = self._get_montage()
        self.raw_signal = self._get_raw_signal()
        self._generate_minimal_annotations()
        self._generate_additional_annotations()

    def _get_tags(self):
        """
        Get tags that specify the index of different information within the main index pointers
        """
        tags_structure = [
            ("tag", "S80"),
            ("index", "uint32"),
        ]

        with open(self.filename, "rb") as fid:
            fid.seek(172)
            n_tags = self.read_as_list(fid, [("n_tags", "uint32")])
            tags = [self.read_as_dict(fid, tags_structure) for _ in range(n_tags)]
            for entry in tags:
                entry["id_str"] = self.TAGS_DICT.get(entry["tag"], "UNKNOWN")
        return tags, n_tags

    def _get_qi(self):
        """
        Get QI that specifies the number of main index pointers, and where they are located within the file
        """
        qi_structure = [
            ("n_entries", "uint32"),
            ("misc1", "uint32"),
            ("index_idx", "uint32"),
            ("misc3", "uint32"),
            ("l_qi", "uint64"),
            ("first_idx", "uint64", self.n_tags),
        ]
        with open(self.filename, "rb") as fid:
            fid.seek(172208)
            qi = self.read_as_dict(fid, qi_structure)
        return qi

    def _get_main_index(self):
        """
        Get all main index pointers. They show where
        """
        main_index = []
        current_index = 0
        next_index_pointer = self.qi["index_idx"]
        with open(self.filename, "rb") as fid:
            while current_index < self.qi["n_entries"]:
                fid.seek(next_index_pointer)
                nr_index = self.read_as_list(fid, [("nr_index", "uint64")])
                var = self.read_as_list(fid, [("var", "uint64", int(3 * nr_index))])
                for i in range(nr_index):
                    main_index.append(
                        {
                            "section_idx": int(var[3 * (i)]),
                            "offset": int(var[3 * (i) + 1]),
                            "block_l": int(var[3 * (i) + 2] % 2**32),
                            "section_l": round(var[3 * (i) + 2] / (2**32)),
                        }
                    )
                next_index_pointer = self.read_as_list(fid, [("next_index_pointer", "uint64")])
                current_index = current_index + (i + 1)
        return main_index

    def _get_dynamic_packets_data(self):
        """
        Read the data within the dynamic packets
        """
        dynamic_packet_structure = [
            ("guid_list", "uint8", 16),
            ("date", "float64"),
            ("datefrace", "float64"),
            ("internal_offset_start", "uint64"),
            ("packet_size", "uint64"),
        ]
        dynamic_packets = []
        [dynamic_packets_instace] = self._get_index_instances(id_str="InfoChangeStream")
        offset = dynamic_packets_instace["offset"]
        n_dynamic_packets = int(dynamic_packets_instace["section_l"] / 48)
        with open(self.filename, "rb") as fid:
            fid.seek(offset)
            for i in range(n_dynamic_packets):
                guid_offset = offset + (i + 1) * 48
                dynamic_packet = self.read_as_dict(fid, dynamic_packet_structure)
                dynamic_packet["date"] = self._convert_ole_to_datetime(dynamic_packet["date"])
                guid_as_str = self._convert_to_guid(dynamic_packet["guid_list"])
                id_str = self.TAGS_DICT.get(guid_as_str, "UNKNOWN")
                dynamic_packet["offset"] = int(guid_offset)
                dynamic_packet["guid"] = guid_as_str.replace("-", "").replace("{", "").replace("}", "")
                dynamic_packet["guid_as_str"] = guid_as_str
                dynamic_packet["id_str"] = id_str
                dynamic_packets.append(dynamic_packet)

        with open(self.filename, "rb") as fid:
            for i in range(n_dynamic_packets):
                data = []
                dynamic_packet_instances = self._get_index_instances(tag=dynamic_packets[i]["guid_as_str"])
                internal_offset = 0
                remaining_data_to_read = int(dynamic_packets[i]["packet_size"])
                current_target_start = int(dynamic_packets[i]["internal_offset_start"])
                for j in range(len(dynamic_packet_instances)):
                    current_instance = dynamic_packet_instances[j]
                    if (internal_offset <= (current_target_start)) & (
                        (internal_offset + current_instance["section_l"]) >= current_target_start
                    ):
                        start_at = current_target_start
                        stop_at = min(
                            start_at + remaining_data_to_read, internal_offset + current_instance["section_l"]
                        )
                        read_length = stop_at - start_at
                        file_pos_start = current_instance["offset"] + start_at - internal_offset
                        fid.seek(int(file_pos_start))
                        data_part = self.read_as_list(fid, [("data", "uint8", read_length)])
                        data = data + list(data_part)
                        remaining_data_to_read = remaining_data_to_read - read_length
                        current_target_start = current_target_start + read_length
                    internal_offset = internal_offset + current_instance["section_l"]
                dynamic_packets[i]["data"] = np.array(data)
        return dynamic_packets

    def _get_patient_info(self):
        """
        Read patient metadata
        """
        [idx_instance] = self._get_index_instances(id_str="PATIENTINFOGUID")
        patient_info_structure = [
            ("guid", "uint8", 16),
            ("l_section", "uint64"),
            ("n_values", "uint64"),
            ("n_bstr", "uint64"),
        ]
        with open(self.filename, "rb") as fid:
            fid.seek(idx_instance["offset"])
            patient_info = self.read_as_dict(fid, patient_info_structure)
            for i in range(patient_info["n_values"]):
                id_temp = self.read_as_list(fid, [("value", "uint64")])
                if id_temp in [7, 8]:
                    value = self.read_as_list(fid, [("value", "float64")])
                    value = self._convert_ole_to_datetime(value)
                elif id_temp in [23, 24]:
                    value = self.read_as_list(fid, [("value", "float64")])
                else:
                    value = 0
                patient_info[self.INFO_PROPS[int(id_temp) - 1]] = value
            if patient_info["n_bstr"] != 0:
                str_setup = self.read_as_list(fid, [("setup", "uint64", int(patient_info["n_bstr"] * 2))])
                for i in range(0, int(patient_info["n_bstr"] * 2), 2):
                    id_temp = str_setup[i]
                    value = "".join(
                        [self.read_as_list(fid, [("value", "S2")]) for _ in range(int(str_setup[i + 1]) + 1)]
                    ).strip()
                    patient_info[self.INFO_PROPS[int(id_temp) - 1]] = value

        for prop in self.INFO_PROPS:
            if prop not in patient_info.keys():
                patient_info[prop] = None
        return patient_info

    def _get_signal_properties(self):
        """
        Get the properties for every signal channel
        """
        signal_properties_segment = [
            ("name", "S2", self.LABELSIZE),
            ("transducer", "S2", self.UNITSIZE),
            ("guid", "uint8", 16),
            ("bipolar", "uint32"),
            ("ac", "uint32"),
            ("high_filter", "uint32"),
            ("color", "uint32"),
        ]
        signal_properties = []
        signal_structure_segment = [
            ("guid", "uint8", 16),
            ("name", "S1", self.ITEMNAMESIZE),
        ]
        idx_instances = self._get_index_instances("SIGNALINFOGUID")
        for instance in idx_instances:
            with open(self.filename, "rb") as fid:
                fid.seek(instance["offset"])
                signal_structure = self.read_as_dict(fid, signal_structure_segment)
                fid.seek(664, 1)
                n_idx = self.read_as_dict(fid, [("n_idx", "uint16"), ("misc1", "uint16", 3)])
                for _ in range(n_idx["n_idx"]):
                    properties = self.read_as_dict(fid, signal_properties_segment)
                    signal_properties.append(properties)
                    fid.seek(256, 1)
        return signal_structure, signal_properties

    def _get_channel_info(self):
        """
        Get the properties for every signal channel
        """
        channel_properties = []
        channel_structure_structure = [
            [
                ("guid", "uint8", 16),
                ("name", "S1", self.ITEMNAMESIZE),
            ],
            [
                ("reserved", "uint8", 16),
                ("device_id", "uint8", 16),
            ],
        ]
        idx_instance = self._get_index_instances("CHANNELGUID")[0]
        with open(self.filename, "rb") as fid:
            fid.seek(idx_instance["offset"])
            channel_structure = self.read_as_dict(fid, channel_structure_structure[0])
            fid.seek(152, 1)
            channel_structure = channel_structure | self.read_as_dict(fid, channel_structure_structure[1])
            fid.seek(488, 1)
            n_index = self.read_as_list(fid, [("n_index", "int32", 2)])
            current_index = 0
            for _ in range(n_index[1]):
                channel_properties_structure = [
                    ("sensor", "S2", self.LABELSIZE),
                    ("sampling_rate", "float64"),
                    ("on", "uint32"),
                    ("l_input_id", "uint32"),
                    ("l_input_setting_id", "uint32"),
                ]
                info = self.read_as_dict(fid, channel_properties_structure)
                fid.seek(128, 1)
                if info["on"]:
                    index_id = current_index
                    current_index += 1
                else:
                    index_id = -1
                info["index_id"] = index_id
                channel_properties.append(info)
                fid.seek(4, 1)

        return channel_structure, channel_properties

    def _get_ts_properties(self):
        """
        Get the properties of every timestream.
        """
        ts_packets_properties = []
        ts_packets = [packet for packet in self.dynamic_packets if packet["id_str"] == "TSGUID"]
        for ts_packet in ts_packets:
            ts_properties = []
            elems = self._typecast(ts_packet["data"][752:756])[0]
            offset = 760
            for _ in range(elems):
                internal_offset = 0
                top_range = offset + self.TSLABELSIZE
                label = self._transform_ts_properties(ts_packet["data"][offset:top_range], np.uint16)
                internal_offset += 2 * self.TSLABELSIZE
                top_range = offset + internal_offset + self.LABELSIZE
                active_sensor = self._transform_ts_properties(
                    ts_packet["data"][(offset + internal_offset) : top_range], np.uint16
                )
                internal_offset = internal_offset + self.TSLABELSIZE
                top_range = offset + internal_offset + 8
                ref_sensor = self._transform_ts_properties(
                    ts_packet["data"][(offset + internal_offset) : top_range], np.uint16
                )
                internal_offset += 64
                low_cut, internal_offset = self._read_ts_properties(
                    ts_packet["data"], offset, internal_offset, np.float64
                )
                high_cut, internal_offset = self._read_ts_properties(
                    ts_packet["data"], offset, internal_offset, np.float64
                )
                sampling_rate, internal_offset = self._read_ts_properties(
                    ts_packet["data"], offset, internal_offset, np.float64
                )
                resolution, internal_offset = self._read_ts_properties(
                    ts_packet["data"], offset, internal_offset, np.float64
                )
                mark, internal_offset = self._read_ts_properties(ts_packet["data"], offset, internal_offset, np.uint16)
                notch, internal_offset = self._read_ts_properties(ts_packet["data"], offset, internal_offset, np.uint16)
                eeg_offset, internal_offset = self._read_ts_properties(
                    ts_packet["data"], offset, internal_offset, np.float64
                )
                offset += 552
                ts_properties.append(
                    {
                        "label": label,
                        "active_sensor": active_sensor,
                        "ref_sensor": ref_sensor,
                        "low_cut": low_cut,
                        "high_cut": high_cut,
                        "sampling_rate": sampling_rate,
                        "resolution": resolution,
                        "notch": notch,
                        "mark": mark,
                        "eeg_offset": eeg_offset,
                    }
                )
            ts_packets_properties.append(ts_properties)
        return ts_packets, ts_packets_properties

    def _get_segment_properties(self):
        """
        Get the properties of each segment
        """
        segments_properties = []
        [segment_instance] = self._get_index_instances("SegmentStream")
        n_segments = int(segment_instance["section_l"] / 152)
        with open(self.filename, "rb") as fid:
            fid.seek(segment_instance["offset"], 0)
            for seg_index in range(n_segments):
                segment_info = {}
                segment_info["date_ole"] = self.read_as_list(fid, [("date", "float64")])
                date_str = self._convert_ole_to_datetime(segment_info["date_ole"])
                fid.seek(8, 1)
                segment_info["duration"] = self.read_as_list(fid, [("duration", "float64")])
                fid.seek(128, 1)
                segment_signal_channels = self._create_signal_channels(dtype=_signal_channel_dtype, seg_index=seg_index)
                segment_info["signal_channels"] = segment_signal_channels
                segment_info["ch_names"] = {channel['id'] : channel['name'] for channel in segment_signal_channels}
                segment_info["sampling_rates"] = {channel['id'] : channel['sampling_rate'] for channel in segment_signal_channels}
                segment_info["scale"] = {channel['id'] : channel['gain'] for channel in segment_signal_channels}
                segment_info["date"] = date_str
                segment_info["start_date"] = date_str.date()
                segment_info["start_time"] = date_str.time()
                segment_info["duration"] = timedelta(seconds=segment_info["duration"])
                segments_properties.append(segment_info)

        return segments_properties

    def _get_event_list(self):

        event_kv_structure = [
            [("guid", "uint8", 16)],
            [("description", "S2", 256), ("abbreviation", "S2", 32)],
        ]

        events_lookup = {}

        event_info_instance = self._get_index_instances(id_str="EVENTTYPEINFOGUID")

        for i, instance in enumerate(event_info_instance):
            with open(self.filename, "rb") as fid:
                offset = instance["offset"]
                fid.seek(offset)
                pkt_structure = [
                    [
                        ("guid", "uint8", 16),
                        ("len", "uint64"),
                    ],
                    [
                        ("n_events", "uint32"),
                    ],
                ]
                pkt = self.read_as_dict(fid, pkt_structure[0])
                pkt["guid"] = self._convert_to_guid(pkt["guid"])
                fid.seek(720, 1)
                pkt = pkt | self.read_as_dict(fid, pkt_structure[1])
                fid.seek(4, 1)
                for _ in range(pkt["n_events"]):
                    event_kv = self.read_as_dict(fid, event_kv_structure[0])
                    event_kv["guid"] = self._convert_to_guid(event_kv["guid"])
                    fid.seek(16, 1)
                    event_kv = event_kv | self.read_as_dict(fid, event_kv_structure[1])
                    events_lookup[event_kv["guid"]] = event_kv
                    fid.seek(68 * 8, 1)

        self.events_lookup = events_lookup

    def _get_events(self):
        """
        Get all events
        """
        events = []
        epochs = []
        event_packet_guid = "{B799F680-72A4-11D3-93D3-00500400C148}"
        event_instances = self._ensure_list(self._get_index_instances(tag="Events"))
        for i, instance in enumerate(event_instances):
            offset = instance["offset"]
            if i == 1:
                offset += 248
            with open(self.filename, "rb") as fid:
                pkt_structure = [
                    ("guid", "uint8", 16),
                    ("len", "uint64"),
                ]
                fid.seek(offset)
                pkt = self.read_as_dict(fid, pkt_structure)
                pkt["guid"] = self._convert_to_guid(pkt["guid"])
                n_events = 0
                while pkt["guid"] == event_packet_guid:
                    event_structure = [
                        [
                            ("date_ole", "float64"),
                            ("date_fraction", "float64"),
                            ("duration", "float64"),
                        ],
                        [
                            ("user", "S2", 12),
                            ("text_length", "uint64"),
                            ("guid", "uint8", 16),
                        ],
                        [("status", "S2", 32)],
                    ]

                    fid.seek(8, 1)
                    event = self.read_as_dict(fid, event_structure[0])
                    fid.seek(48, 1)
                    event = event | self.read_as_dict(fid, event_structure[1])
                    fid.seek(16, 1)
                    event = event | self.read_as_dict(fid, event_structure[2])
                    event["date"] = self._convert_ole_to_datetime(event["date_ole"], event["date_fraction"])
                    event["timestamp"] = (event["date"] - self.segments_properties[0]["date"]).total_seconds()

                    event["guid"] = self._convert_to_guid(event["guid"])
                    event_str = self.events_lookup.get(
                        event["guid"],
                        {
                            "guid": event["guid"],
                            "description": event["guid"],
                            "abbreviation": event["guid"],
                        },
                    )
                    if event["timestamp"] < -1 and event_str["abbreviation"] == event["guid"]:
                        if pkt["len"] > 1e6:  # Packet Length of more than 1e6 indicates a corrupted event
                            warnings.warn(
                                f"Corrupted event, only {n_events - 1} events were correctly read", BytesWarning
                            )
                            break
                        offset += int(pkt["len"])
                        fid.seek(offset)
                        pkt = self.read_as_dict(fid, pkt_structure)
                        pkt["guid"] = self._convert_to_guid(pkt["guid"])
                        if pkt["guid"] == event_packet_guid:
                            continue
                        else:
                            warnings.warn(
                                f"Corrupted event, only {n_events - 1} events were correctly read", BytesWarning
                            )
                            break

                    n_events += 1
                    # Annotations or Comments have different names depending on the language settings of the recording system, hence use GUIDs
                    if event["guid"] in [
                        "{A5A95612-A7F8-11CF-831A-0800091B5BDA}",
                        "{A5A95645-A7F8-11CF-831A-0800091B5BDA}",
                    ]:
                        fid.seek(31, 1)
                        annotation = self.read_as_list(fid, [("annotation", "S2", event["text_length"])])
                        event["label"] = annotation
                    else:
                        event["label"] = event_str["abbreviation"]
                        event["description"] = event_str["description"]

                    event["block_index"] = 0
                    seg_index = 0
                    segment_time_range = [segment["date"] for segment in self.segments_properties]
                    for segment_time in segment_time_range[1:]:
                        if segment_time <= event["date"]:
                            seg_index += 1
                    event["seg_index"] = seg_index
                    event["block_index"] = 0
                    event["type"] = "0" if event["duration"] == 0 else "1"

                    offset += int(pkt["len"])
                    fid.seek(offset)
                    pkt = self.read_as_dict(fid, pkt_structure)
                    pkt["guid"] = self._convert_to_guid(pkt["guid"])

                    if event["duration"] == 0:
                        event["type"] = "0"
                        events.append(event)
                    else:
                        event["type"] = "1"
                        epochs.append(event)

        return [events, epochs]

    def _convert_ole_to_datetime(
        self, timestamp_ole, date_fraction=0, ole_epoch=datetime(1899, 12, 30, 0, 0, 0)
    ):
        """
        Date is saved as OLE in local time. Transform this to timezone-naive datetime object and return it.
        If the timestamp is before the OLE Epoch plus 1 day (1899-12-31 00:00:00) or after 2100 due to a corrupted event, return the datetime object for 1899-12-30 00:00:00
        """

        if timestamp_ole <= 1 or timestamp_ole > 200 * 365.24:
            timestamp_ole = 0
            date_fraction = 0

        date = ole_epoch + timedelta(seconds=timestamp_ole * 24 * 3600, milliseconds=date_fraction)

        return date

    def _get_montage(self):
        """
        Read the montages
        """
        montages = []
        montage_instances = self._get_index_instances(id_str="DERIVATIONGUID")
        with open(self.filename, "rb") as fid:
            montage_info_structure = [
                [
                    ("name", "S2", 32),
                ],
                [
                    ("n_derivations", "uint32"),
                    ("n_derivations_2", "uint32"),
                ],
                [
                    ("derivation_name", "S2", 64),
                    ("signal_name_1", "S2", 32),
                    ("signal_name_2", "S2", 32),
                ],
            ]
            fid.seek(int(montage_instances[0]["offset"]) + 40)
            montage_info = self.read_as_dict(fid, montage_info_structure[0])
            fid.seek(640, 1)
            montage_info = montage_info | self.read_as_dict(fid, montage_info_structure[1])

            for i in range(montage_info["n_derivations"]):
                montage = montage_info | self.read_as_dict(fid, montage_info_structure[2])
                fid.seek(264, 1)
                montages.append(montage)
            display_instances = self._get_index_instances(id_str="DISPLAYGUID")
            display_structure = [
                [("name", "S2", 32)],
                [
                    ("n_traces", "uint32"),
                    ("n_traces_2", "uint32"),
                ],
                [("color", "uint32")],
            ]
            fid.seek(int(display_instances[0]["offset"]) + 40)
            display = self.read_as_dict(fid, display_structure[0])
            fid.seek(640, 1)
            display = display | self.read_as_dict(fid, display_structure[1])
            if display["n_traces"] == montage_info["n_derivations"]:
                for i in range(display["n_traces"]):
                    fid.seek(32, 1)
                    montages[i]["disp_name"] = display["name"]
                    montages[i]["color"] = self.read_as_list(fid, display_structure[2])
            else:
                warnings.warn("Could not match montage derivations with display color table")
        return montages, display

    def get_nr_samples(self, block_index=0, seg_index=0, stream_index=0):
        """
        Get the number of samples for a given signal stream in a given segment
        """
        duration_s = self.segments_properties[seg_index]["duration"].total_seconds()
        return [
            int(channel['sampling_rate'] * duration_s)
            for channel in self.header["signal_channels"]
            if channel["stream_id"] == str(stream_index)
        ]

    def _get_raw_signal(self):
        """
        Create a memmap of the raw signal
        """
        earliest_signal_index = [tag["tag"] for tag in self.tags].index("0")
        offset = [index["offset"] for index in self.main_index if index["section_idx"] == earliest_signal_index][0]

        raw_signal = np.memmap(self.filename, dtype="i2", offset=offset, mode="r")
        self.signal_data_offset = offset
        return raw_signal

    def _extract_header_information(self):
        """
        Create header information by reading file metadata
        """
        self.tags, self.n_tags = self._get_tags()
        self.qi = self._get_qi()
        self.main_index = self._get_main_index()
        self.all_section_ids = [entry["section_idx"] for entry in self.main_index]
        self.dynamic_packets = self._get_dynamic_packets_data()
        self.patient_info = self._get_patient_info()
        self.signal_structure, self.signal_properties = self._get_signal_properties()
        self.channel_structure, self.channel_properties = self._get_channel_info()
        self.ts_packets, self.ts_packets_properties = self._get_ts_properties()

    def _create_signal_channels_from_all_segments(self):
        per_segment_channels = {}
        for segment_properties in self.segments_properties:
            for channel in segment_properties['signal_channels']:
                if channel['name'] not in per_segment_channels.keys():
                    per_segment_channels[channel['name']] = [channel]
                else:
                    per_segment_channels[channel['name']].append(channel)

        file_channels = []
        for channel_name, channel_info in per_segment_channels.items():
            if len(np.unique([info for info in channel_info])) > 1:
                warnings.warn(f'Channel {channel_name} has disparate channel metadata between segments, skipping {channel_name}')
            elif len(channel_info) < self.header["nb_segment"][0]:
                warnings.warn(f'Channel {channel_name} is not present in all segments, skipping {channel_name}')
            else:
                file_channels.append(channel_info[0])

        return np.array(file_channels)

    def _create_signal_channels(self, dtype, seg_index=0):
        """
        Create information for signal channels based on channel properties, timestream and signal_properties
        """
        if seg_index >= len(self.ts_packets_properties):
            warnings.warn(
                f"No timestream found for segment {seg_index}. Using timestream of segment {len(self.ts_packets_properties) - 1}."
            )
            seg_index = len(self.ts_packets_properties) - 1

        signal_channels = []
        signal_streams = {}
        stream_id = 0
        channel_id = 0
        if (
            self.channel_properties
        ):  # Use channel_properties as ground truth, as they cannot be changed between segements
            for channel in self.channel_properties:
                if not channel["on"]:
                    continue
                signal = next((item for item in self.signal_properties if item["name"] == channel["sensor"]), None)
                timestream = next(
                    (
                        item
                        for item in self.ts_packets_properties[seg_index]
                        if item["active_sensor"] == channel["sensor"]
                    ),
                    None,
                )
                if signal is None:
                    channel_id += 1
                    warnings.warn(
                        f"No signal found for channel {channel['sensor']} in segment {seg_index}. Skipping channel."
                    )
                    continue
                if timestream is None:
                    channel_id += 1
                    warnings.warn(
                        f"No Scaling and EEG-Offset found for channel {channel['sensor']} in segment {seg_index}. Skipping channel."
                    )
                    continue

                if (channel["sampling_rate"], signal["transducer"]) not in signal_streams.keys():
                    signal_streams[(channel["sampling_rate"], signal["transducer"])] = stream_id
                    stream_id += 1

                signal_channels.append(
                    (
                        channel["sensor"],
                        channel_id,
                        int(channel["sampling_rate"]),
                        "int16",
                        signal["transducer"],
                        timestream["resolution"],
                        timestream["eeg_offset"],
                        signal_streams[(channel["sampling_rate"], signal["transducer"])],
                        "0",
                    )
                )
                channel_id += 1
        elif self.ts_packets_properties[
            seg_index
        ]:  # When channel properties are missing, use timestream of the current segment
            warnings.warn(
                f"Channel Properties not found. Extrapolating Signal Channels from Timestream of segment {seg_index}. Please check output to confirm correct channels."
            )
            for channel in self.ts_packets_properties[seg_index]:
                signal = next(
                    (item for item in self.signal_properties if item["name"] == channel["active_sensor"]), None
                )
                if signal is None:
                    channel_id += 1
                    warnings.warn(
                        f"No signal found for channel {channel['active_sensor']} in segment {seg_index}. Skipping channel."
                    )
                    continue
                if (channel["sampling_rate"], signal["transducer"]) not in signal_streams.keys():
                    signal_streams[(channel["sampling_rate"], signal["transducer"])] = stream_id
                    stream_id += 1

                signal_channels.append(
                    (
                        channel["active_sensor"],
                        channel_id,
                        int(channel["sampling_rate"]),
                        "int16",
                        signal["transducer"],
                        channel["resolution"],
                        channel["eeg_offset"],
                        signal_streams[(channel["sampling_rate"], signal["transducer"])],
                        "0",
                    )
                )
                channel_id += 1
        else:
            raise IOError("Signal channels could not be generated. File cannot be read by IO-Module.")

        self.signal_streams = signal_streams
        return np.array(signal_channels, dtype=dtype)

    def _generate_additional_annotations(self):
        """
        Add file metadata to all blocks and segments
        """
        for block_index in range(self.header["nb_block"]):
            bl_annotations = self.raw_annotations["blocks"][block_index]
            bl_annotations["date"] = self.segments_properties[0]["date"]
            try:
                bl_annotations["firstname"] = self.patient_info["firstName"]
                bl_annotations["surname"] = self.patient_info["lastName"]
            except KeyError:
                bl_annotations["name"] = self.patient_info["altID"]
            bl_annotations["duration"] = sum(
                [properties["duration"].total_seconds() for properties in self.segments_properties]
            )
            for i, seg_annotations in enumerate(bl_annotations["segments"]):
                try:
                    seg_annotations["firstname"] = self.patient_info["firstName"]
                    seg_annotations["surname"] = self.patient_info["lastName"]
                except KeyError:
                    seg_annotations["name"] = self.patient_info["altID"]
                seg_annotations["date"] = self.segments_properties[i]["date"]
                seg_annotations["duration"] = self.segments_properties[i]["duration"].total_seconds()
                seg_annotations["t_start"] = (self.segments_properties[i]["date"] - bl_annotations["date"]).total_seconds()

    def _get_analogsignal_chunk(
        self,
        block_index: int = 0,
        seg_index: int = 0,
        i_start: int = None,
        i_stop: int = None,
        stream_index: int = None,
        channel_indexes: np.ndarray | list | slice = None,
    ):
        """
        Read a chunk of signal from the memmap
        """
        if block_index >= self.header["nb_block"]:
            raise IndexError(f"Block Index out of range. There are {self.header['nb_block']} blocks in the file")

        if seg_index >= self.header["nb_segment"][block_index]:
            raise IndexError(
                f"Segment Index out of range. There are {self.header['nb_segment'][block_index]} segments for block {block_index}"
            )

        if channel_indexes is None:
            channels = np.array([
                    channel['id'] for channel in self.header['signal_channels'] if channel["stream_id"] == str(stream_index)
                ], dtype = np.uint16)
        elif isinstance(channel_indexes, slice):
            if channel_indexes == slice(None):
                channels = np.array([
                    channel['id'] for channel in self.header['signal_channels'] if channel["stream_id"] == str(stream_index)
                ], dtype = np.uint16)
            else:
                channels = np.array([
                                channel['id'] for channel in self.header['signal_channels'] if channel["stream_id"] == str(stream_index)
                            ], dtype = np.uint16)[channel_indexes]
        else:
            channel_indexes = np.asarray(channel_indexes)
            if any(channel_indexes < 0):
                raise IndexError("Channel Indices cannot be negative")
            stream_channel_indexes = np.array([
                            int(channel['id']) for channel in self.header['signal_channels'] if channel["stream_id"] == str(stream_index)
                        ], dtype = np.uint16)
            channels_exist = np.isin(channel_indexes, range(len(stream_channel_indexes)))
            if not np.all(channels_exist):
                raise IndexError(
                    f"Channels {channel_indexes[~channels_exist]} in stream {stream_index} do not exist in segment {seg_index}. "
                )
            channels = stream_channel_indexes[channel_indexes]
        if i_start is None:
            i_start = 0

        if i_stop is None:
            i_stop = max(self.get_nr_samples(seg_index=seg_index, stream_index=stream_index))

        if i_start < 0 or i_stop > max(self.get_nr_samples(seg_index=seg_index, stream_index=stream_index)):
            raise IndexError("Start or Stop Index out of bounds")

        cum_segment_duration = [0] + list(
            np.cumsum([(segment["duration"].total_seconds()) for segment in self.segments_properties])
        )
        data = np.empty([(i_stop - i_start) * len(channels)], dtype = self.raw_signal.dtype)
        section_slices = []
        for channel_index in channels:
            current_samplingrate = self.segments_properties[seg_index]["sampling_rates"][str(channel_index)]

            [tag_idx] = [tag["index"] for tag in self.tags if tag["tag"] == str(channel_index)]
            all_sections = [j for j, idx_id in enumerate(self.all_section_ids) if idx_id == tag_idx]
            section_lengths = [
                int(index["section_l"] / 2) for j, index in enumerate(self.main_index) if j in all_sections
            ]
            cum_section_lengths = [0] + list(np.cumsum(section_lengths))
            skip_values = cum_segment_duration[seg_index] * current_samplingrate
            first_section_for_seg = self._get_relevant_section(cum_section_lengths, skip_values)
            last_section_for_seg = self._get_relevant_section(
                cum_section_lengths,
                skip_values + current_samplingrate * self.segments_properties[seg_index]["duration"].total_seconds(),
            )
            sections = all_sections[first_section_for_seg:last_section_for_seg]
            sections_length = section_lengths[first_section_for_seg:last_section_for_seg]
            section_slices.append(self._get_section_slices(sections, sections_length, i_start, i_stop))

        np_idx = 0
        for slices in section_slices:
            for single_slice in slices:
                slice_length = single_slice.stop - single_slice.start
                data[np_idx : (np_idx + slice_length)] = self.raw_signal[single_slice.start : single_slice.stop]
                np_idx += slice_length
        return np.reshape(data, (len(section_slices), int(np_idx / len(section_slices)))).T

    def _get_section_slices(self, sections, sections_length, i_start, i_stop):
        section_slices = []

        cum_sections_length = [0] + list(np.cumsum(sections_length[:-1]))

        for section_index, section_length, cum_section_length in zip(sections, sections_length, cum_sections_length):
            offset = int((self.main_index[section_index]["offset"] - self.signal_data_offset) / 2)

            if i_start >= (cum_section_length + section_length) or i_stop <= cum_section_length:
                continue

            if i_start <= (cum_section_length) and i_stop >= (cum_section_length + section_length):
                section_slices.append(slice(offset, offset + section_length))

            elif i_start > (cum_section_length) and i_stop >= (cum_section_length + section_length):
                section_slices.append(slice(offset + i_start - cum_section_length, offset + section_length))

            elif i_start <= cum_section_length and i_stop < (cum_section_length + section_length):
                section_slices.append(slice(offset, offset + i_stop - cum_section_length))

            elif i_start > cum_section_length and i_stop < (cum_section_length + section_length):
                section_slices.append(
                    slice(offset + i_start - cum_section_length, offset + i_stop - cum_section_length)
                )

        return section_slices

    def _segment_t_start(self, block_index: int, seg_index: int):
        """
        Get start time for a given segment
        """
        return self.raw_annotations["blocks"][block_index]["segments"][seg_index]["t_start"]

    def _segment_t_stop(self, block_index: int, seg_index: int):
        """
        Get stop time for a given segment
        """
        return (
            self._segment_t_start(block_index, seg_index)
            + self.raw_annotations["blocks"][block_index]["segments"][seg_index]["duration"]
        )

    def _get_signal_size(self, block_index: int = 0, seg_index: int = 0, stream_index: int = 0):
        """
        Get the maximum number of samples in a channel for a given stream and given segment
        """
        return max(self.get_nr_samples(block_index=block_index, seg_index=seg_index, stream_index=stream_index))

    def _get_signal_t_start(self, block_index: int = 0, seg_index: int = 0, stream_index: int = 0):
        return self._segment_t_start(block_index, seg_index)

    def _spike_count(self, block_index: int, seg_index: int, spike_channel_index: int):
        return 0

    def _get_spike_timestamps(
        self, block_index: int, seg_index: int, spike_channel_index: int, t_start: float | None, t_stop: float | None
    ):
        return None

    def _rescale_spike_timestamp(self, spike_timestamps: np.ndarray, dtype: np.dtype):
        return None

    def _event_count(self, block_index: int = 0, seg_index: int = 0, event_channel_index: int = 0):
        """
        Get the number of events for a given segment and event channel
        """
        return len(
            [
                event
                for event in self.events[event_channel_index]
                if (event["block_index"] == block_index and event["seg_index"] == seg_index)
            ]
        )

    def _get_event_timestamps(
        self,
        block_index: int = 0,
        seg_index: int = 0,
        event_channel_index: int = 0,
        t_start: float = None,
        t_stop: float = None,
    ):
        """
        Get timestamps of all events for a given segment and event channel. Optionally, provide a time range
        """
        events = [
            event
            for event in self.events[event_channel_index]
            if (event["block_index"] == block_index and event["seg_index"] == seg_index)
        ]
        timestamp = np.array(
            [event["timestamp"] for event in events],
            dtype="float64",
        )
        durations = np.array(
            [event["duration"] for event in events],
            dtype="float64",
        )
        labels = np.array([event["label"] for event in events], dtype="U")
        if t_start is not None:
            keep = timestamp >= t_start
            timestamp, durations, labels = timestamp[keep], durations[keep], labels[keep]
        if t_stop is not None:
            keep = timestamp <= t_stop
            timestamp, durations, labels = timestamp[keep], durations[keep], labels[keep]
        return timestamp, durations, labels

    def _rescale_event_timestamp(self, event_timestamps: np.ndarray, dtype: np.dtype, event_channel_index: int):
        event_times = event_timestamps.astype(dtype)
        return event_times

    def _rescale_epoch_duration(self, raw_duration: np.ndarray, dtype: np.dtype, event_channel_index: int):
        durations = raw_duration.astype(dtype)
        return durations

    def _get_index_instances(self, id_str="", tag=""):
        """
        Return the main index information for an id_string or a tag
        """
        identifier = "id_str"
        if tag:
            identifier = "tag"
            id_str = tag
        try:
            info_idx = [entry[identifier] for entry in self.tags].index(id_str)
            matching_idx = [entry["section_idx"] == info_idx for entry in self.main_index]
            idx_instance = [entry for entry, match in zip(self.main_index, matching_idx) if match]
        except:
            raise IOError(f'No entries for instance "{id_str}" found, file {self.filename} cannot be read.')
        return idx_instance

    def read_as_dict(self, fid, dtype):
        """
        Read bytes from the given binary file and return the results as a dictionary
        """
        info = dict()
        dt = np.dtype(dtype)
        h = np.frombuffer(fid.read(dt.itemsize), dt)[0]
        for k in dt.names:
            v = h[k]
            v = self._process_bytes(v, dt[k])
            info[k] = v
        return info

    def read_as_list(self, fid, dtype):
        """
        Read bytes from the given binary file and return the results as a list
        """
        dt = np.dtype(dtype)
        if dt.itemsize == 0:
            return []
        h = np.frombuffer(fid.read(dt.itemsize), dt)[0][0]
        h = self._process_bytes(h, dt[0])
        return h

    def _process_bytes(self, byte_data, data_type):
        """
        Concatenate list of byte data into a single string and decode string data
        """
        is_list_of_binaries = type(byte_data) == np.ndarray and type(byte_data[0]) == np.bytes_
        byte_obj = b"".join(byte_data) if is_list_of_binaries else byte_data
        bytes_decoded = self._decode_string(byte_obj) if data_type.kind == "S" or is_list_of_binaries else byte_obj
        return bytes_decoded

    def _decode_string(self, string):
        """
        Decode string data
        """
        try:
            string = string.decode("utf8")
        except:
            string = string.decode("latin_1")
        string = string.replace("\x03", "")
        string = string.replace("\x00", "")
        return string

    def _convert_to_guid(self, hex_list, guid_format="{3}{2}{1}{0}-{5}{4}-{7}{6}-{8}{9}-{10}{11}{12}{13}{14}{15}"):
        """
        Shuffle around a list of hexadecimal numbers into the given guid_format
        """
        dec_list = [f"{nr:x}".upper().rjust(2, "0") for nr in hex_list]
        return "{" + guid_format.format(*dec_list) + "}"

    def _typecast(self, data, dtype_in=np.uint8, dtype_out=np.uint32):
        """
        Change the datatype of given data
        """
        data = np.array(data, dtype=dtype_in)
        return data.view(dtype_out)

    def _transform_ts_properties(self, data, dtype):
        """
        For some timestream properties, if the list contains 1 floating-point number, return it as a value.
        Else, paste all entries it into a single string
        """
        cast_list = list(self._typecast(data, dtype_out=dtype))
        if dtype == np.float64:
            [cast_list] = cast_list
            return cast_list
        else:
            return self._transform_char(cast_list)

    def _transform_char(self, line):
        """
        paste all entries in a given list together
        """
        if type(line) != list:
            line = [line]
        line = "".join([chr(item) for item in line if chr(item) != "\x00"])
        return line

    def _read_ts_properties(self, data, offset, internal_offset, dtype):
        """
        Read timestream properties from some data, given an offset, and process the timestream properties
        """
        offset_modifier = 8 if (dtype == np.float64) else 2
        top_range = offset + internal_offset + offset_modifier
        value = self._transform_ts_properties(data[(offset + internal_offset) : top_range], dtype)
        internal_offset += offset_modifier
        return (value, internal_offset)

    def _get_relevant_section(self, lengths_list, to_compare):
        """
        Get the section that contains the given sampling point
        """
        datapoint_section_index = [j for j, length in enumerate(lengths_list) if length > to_compare]
        if not datapoint_section_index:
            datapoint_section_index = [len(lengths_list)]
        section_index = min(datapoint_section_index) - 1
        return section_index

    def _ensure_list(self, output):
        """
        Ensure the output is a list. If it is a single element, wrap it in a list.
        If it is already a list, return it as is.
        """
        if not isinstance(output, list):
            return [output]
        return output
