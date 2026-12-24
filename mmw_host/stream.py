"""Incremental frame assembly from a byte stream (serial port, socket, replay)."""
from __future__ import annotations

import struct
from .frames import MAGIC, HEADER_LEN, ParseError, parse_frame

MAX_FRAME = 1 << 20          # a declared length above this is treated as corruption


class FrameAssembler:
    """feed(bytes) -> list of Frames. Keeps partial frames between calls, resynchronises on
    the magic word after garbage or a corrupt frame, and counts what it dropped."""

    def __init__(self, decode=True, max_frame=MAX_FRAME):
        self.buf = bytearray()
        self.decode = decode
        self.max_frame = max_frame
        self.dropped_bytes = 0
        self.bad_frames = 0

    def feed(self, data: bytes):
        self.buf += data
        out = []
        while True:
            k = self.buf.find(MAGIC)
            if k < 0:
                keep = len(MAGIC) - 1                  # a magic word may straddle the next chunk
                drop = max(0, len(self.buf) - keep)
                self.dropped_bytes += drop
                del self.buf[:drop]
                return out
            if k:
                self.dropped_bytes += k
                del self.buf[:k]
            if len(self.buf) < HEADER_LEN:
                return out
            total = struct.unpack_from("<I", self.buf, 12)[0]
            if total < HEADER_LEN or total > self.max_frame:
                self.bad_frames += 1
                self.dropped_bytes += 1
                del self.buf[:1]
                continue
            if len(self.buf) < total:
                return out
            try:
                out.append(parse_frame(bytes(self.buf[:total]), decode=self.decode))
                del self.buf[:total]
            except (ParseError, ValueError):
                self.bad_frames += 1
                self.dropped_bytes += 1
                del self.buf[:1]
