"""Record/replay of raw sensor bytes, so a session can be re-run exactly without hardware.

File layout (.mmwrec, version 1):
  b"MMWREC1\\n"
  one line of UTF-8 JSON metadata (device, config text, start time, tool version, notes)
  repeated chunks: <d host_time_s> <I nbytes> <nbytes raw bytes as read from the data port>
Raw bytes are stored, not parsed frames, so a parser fix can be applied to old recordings."""
from __future__ import annotations

import json
import struct
import time
from typing import Iterator

FILE_MAGIC = b"MMWREC1\n"
_CHUNK = struct.Struct("<dI")


class Recorder:
    def __init__(self, path, meta=None):
        from . import __version__
        self.f = open(path, "wb")
        m = {"format": 1, "tool": f"mmw-host {__version__}", "created_unix": time.time(), **(meta or {})}
        self.f.write(FILE_MAGIC + json.dumps(m, sort_keys=True).encode() + b"\n")

    def write(self, data: bytes, t: float | None = None):
        if data:
            self.f.write(_CHUNK.pack(time.time() if t is None else t, len(data)) + data)

    def close(self):
        self.f.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


def read_meta(path) -> dict:
    with open(path, "rb") as f:
        if f.read(len(FILE_MAGIC)) != FILE_MAGIC:
            raise ValueError("not an mmwrec file")
        return json.loads(f.readline())


def chunks(path) -> Iterator[tuple[float, bytes]]:
    """Yield (host_time_s, raw bytes). A truncated last chunk (power cut mid-write) is dropped."""
    with open(path, "rb") as f:
        if f.read(len(FILE_MAGIC)) != FILE_MAGIC:
            raise ValueError("not an mmwrec file")
        f.readline()
        while True:
            h = f.read(_CHUNK.size)
            if len(h) < _CHUNK.size:
                return
            t, n = _CHUNK.unpack(h)
            data = f.read(n)
            if len(data) < n:
                return
            yield t, data


def replay(path, decode=True):
    """Yield (host_time_s, Frame) for every frame in a recording, in order."""
    from .stream import FrameAssembler
    asm = FrameAssembler(decode=decode)
    for t, data in chunks(path):
        for fr in asm.feed(data):
            yield t, fr
