"""A simulated sensor that behaves like a serial port, for tests and demos without hardware.

It answers CLI lines (echo, "Done" or an error, then a prompt), switches baud rate on
`baudRate N`, streams synthetic frames after `sensorStart`, and can reproduce two faults seen on
real boards: dropping characters of a line sent in one burst at high baud, and stalling after
the first frame."""
from __future__ import annotations

import time
import numpy as np

from .frames import build_frame
from .tlv import encode_ext_points, POINT_DTYPE

PROMPT = b"mmwDemo:/>"


class FakeBoard:
    def __init__(self, low_power=True, known=None, drop_burst_above=None, stall_after_first=False,
                 frame_period_s=0.05, seed=0, clock=time.monotonic):
        self.low_power = low_power                   # True: xWRL-style ext point cloud on the CLI port
        self.known = set(known or ()) | {"sensorStart", "sensorStop", "baudRate", "frameCfg",
                                          "profileCfg", "channelCfg", "chirpComnCfg", "guiMonitor"}
        self.drop_burst_above = drop_burst_above     # baud above which a multi-byte write loses bytes
        self.stall_after_first = stall_after_first
        self.frame_period_s = frame_period_s
        self.rng = np.random.default_rng(seed)
        self.clock = clock
        self.baudrate = 115200
        self._out = bytearray()
        self._line = bytearray()
        self.running = False
        self._t_next = None
        self.frames_sent = 0
        self.lines = []

    # --- serial-port interface -------------------------------------------------------------
    def write(self, data: bytes):
        if self.drop_burst_above and self.baudrate > self.drop_burst_above and len(data) > 1:
            data = data[::2]                         # characters lost when sent in a burst
        for b in data:
            if b == 0x0A:
                self._handle(self._line.decode(errors="replace").strip())
                self._line.clear()
            elif b != 0x0D:
                self._line.append(b)
        return len(data)

    @property
    def in_waiting(self):
        self._stream()
        return len(self._out)

    def read(self, n=1):
        self._stream()
        d = bytes(self._out[:n]); del self._out[:n]
        return d

    # --- behaviour ---------------------------------------------------------------------------
    def _handle(self, line):
        if not line:
            return
        self.lines.append(line)
        cmd = line.split()[0]
        reply = line.encode() + b"\r\n"
        if cmd not in self.known:
            reply += b"'" + cmd.encode() + b"' is not recognized as a CLI command\r\n"
        else:
            if cmd == "sensorStart":
                self.running, self._t_next = True, self.clock()
            elif cmd == "sensorStop":
                self.running = False
            reply += b"Done\r\n"
        self._out += reply + PROMPT
        if cmd == "baudRate" and cmd in self.known:
            self.baudrate = int(line.split()[1])

    def _frame(self):
        n = int(self.rng.integers(0, 12))
        if self.low_power:
            p = np.zeros(n, dtype=[(k, "f4") for k in ("x", "y", "z", "doppler", "snr", "noise")])
            p["x"], p["y"] = self.rng.uniform(-3, 3, n), self.rng.uniform(1, 30, n)
            p["doppler"], p["snr"], p["noise"] = self.rng.uniform(-5, 5, n), self.rng.uniform(5, 20, n), 10
            tl = [(301, encode_ext_points(p))]
            return build_frame(tl, frame_number=self.frames_sent + 1, platform=0xA6432, version=0x05030002,
                               num_detected=n)
        p = np.zeros(n, POINT_DTYPE)
        p["x"], p["y"], p["doppler"] = self.rng.uniform(-3, 3, n), self.rng.uniform(1, 30, n), self.rng.uniform(-5, 5, n)
        return build_frame([(1, p.tobytes())], frame_number=self.frames_sent + 1, num_detected=n)

    def _stream(self):
        if not self.running:
            return
        now = self.clock()
        while self._t_next is not None and now >= self._t_next:
            if self.stall_after_first and self.frames_sent >= 1:
                self._t_next = None
                return
            self._out += self._frame()
            self.frames_sent += 1
            self._t_next += self.frame_period_s
