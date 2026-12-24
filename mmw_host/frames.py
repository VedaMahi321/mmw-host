"""Frame and TLV parsing for TI mmWave demo UART output.

Frame header (40 bytes, little-endian): magic word {0x0102,0x0304,0x0506,0x0708} as four
uint16, then eight uint32: version, totalPacketLen, platform, frameNumber, timeCpuCycles,
numDetectedObj, numTLVs, subFrameNumber. totalPacketLen includes the header; SDK 3.x pads
the packet to a multiple of 32 bytes. Each TLV: uint32 type, uint32 length (payload only).
Sources: docs/FORMATS.md."""
from __future__ import annotations

import struct
from dataclasses import dataclass, field
from typing import Iterator

MAGIC = bytes.fromhex("0201040306050807")
_HDR = struct.Struct("<8s8I")
HEADER_LEN = _HDR.size          # 40
_TLV = struct.Struct("<2I")


class ParseError(ValueError):
    pass


@dataclass
class FrameHeader:
    version: int
    total_len: int
    platform: int
    frame_number: int
    time_cpu_cycles: int
    num_detected: int
    num_tlvs: int
    subframe: int

    @property
    def version_str(self) -> str:
        v = self.version
        return f"{v >> 24 & 0xFF}.{v >> 16 & 0xFF}.{v >> 8 & 0xFF}.{v & 0xFF}"


@dataclass
class TLV:
    type: int
    payload: bytes
    decoded: object = None       # filled by the decoder registry when the type is known


@dataclass
class Frame:
    header: FrameHeader
    tlvs: list = field(default_factory=list)

    def get(self, tlv_type: int):
        """Decoded payload of the first TLV of this type, or None."""
        for t in self.tlvs:
            if t.type == tlv_type:
                return t.decoded if t.decoded is not None else t.payload
        return None


def parse_frame(buf: bytes, decode: bool = True) -> Frame:
    """Parse one complete frame starting at buf[0] (which must be the magic word)."""
    if len(buf) < HEADER_LEN:
        raise ParseError(f"need {HEADER_LEN} header bytes, got {len(buf)}")
    magic, *f = _HDR.unpack_from(buf, 0)
    if magic != MAGIC:
        raise ParseError("magic word not at start of buffer")
    hdr = FrameHeader(*f)
    if hdr.total_len < HEADER_LEN or hdr.total_len > len(buf):
        raise ParseError(f"totalPacketLen {hdr.total_len} outside buffer of {len(buf)} bytes")
    off, tlvs = HEADER_LEN, []
    for i in range(hdr.num_tlvs):
        if off + _TLV.size > hdr.total_len:
            raise ParseError(f"TLV {i} header runs past the packet end")
        typ, ln = _TLV.unpack_from(buf, off)
        off += _TLV.size
        if off + ln > hdr.total_len:
            raise ParseError(f"TLV {i} (type {typ}) length {ln} runs past the packet end")
        tlvs.append(TLV(typ, bytes(buf[off:off + ln])))
        off += ln
    frame = Frame(hdr, tlvs)
    if decode:
        from .tlv import decode_frame
        decode_frame(frame)
    return frame


def iter_frames(stream: bytes, decode: bool = True) -> Iterator[tuple[int, Frame]]:
    """Yield (offset, Frame) for every complete frame in a byte buffer. Bytes before a magic
    word, and frames that fail to parse, are skipped (resynchronising on the next magic)."""
    pos = 0
    while True:
        k = stream.find(MAGIC, pos)
        if k < 0 or len(stream) - k < HEADER_LEN:
            return
        total = struct.unpack_from("<I", stream, k + 12)[0]
        if total < HEADER_LEN or k + total > len(stream):
            if k + total > len(stream) and total >= HEADER_LEN:
                return                       # incomplete last frame
            pos = k + 1
            continue
        try:
            yield k, parse_frame(stream[k:k + total], decode=decode)
            pos = k + total
        except ParseError:
            pos = k + 1


def build_frame(tlvs, frame_number=0, platform=0xA1843, version=0x03060000, num_detected=0,
                subframe=0, time_cpu_cycles=0, pad_to=32) -> bytes:
    """Encode a frame (for tests and simulators). tlvs: iterable of (type, payload bytes)."""
    tlvs = list(tlvs)
    body = b"".join(_TLV.pack(t, len(p)) + p for t, p in tlvs)
    total = HEADER_LEN + len(body)
    if pad_to:
        total = -(-total // pad_to) * pad_to
    hdr = _HDR.pack(MAGIC, version, total, platform, frame_number, time_cpu_cycles, num_detected,
                    len(tlvs), subframe)
    return (hdr + body).ljust(total, b"\0")
