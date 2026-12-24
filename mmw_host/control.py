"""Sensor control over the CLI UART: send a configuration, start, stop, and watch for stalls.

Works with any port object that has write(), read(n), in_waiting and a settable baudrate
(pyserial's Serial, or mmw_host.fakeboard.FakeBoard for tests).

Behaviour handled here, as seen on real boards:
- every CLI line is answered with an echo and a status ("Done", or an error text), then the
  prompt;
- a configuration line `baudRate N` switches the whole UART on boards that share one port for
  CLI and data; the host must follow after the board's reply;
- at high baud rates some boards drop characters from a line sent in one write; sending one
  character at a time with a short gap avoids it (char_gap_s);
- comment lines (starting with %) and blank lines are not sent.
"""
from __future__ import annotations

import re
import time
from dataclasses import dataclass, field

from .frames import MAGIC

PROMPT_RE = re.compile(rb"[A-Za-z0-9_]+:/>\s*$")
ERROR_WORDS = (b"error", b"invalid", b"not supported", b"unknown")


class CliError(RuntimeError):
    pass


@dataclass
class CommandResult:
    line: str
    reply: str
    ok: bool


@dataclass
class Control:
    port: object
    char_gap_s: float = 0.0          # >0: send one character at a time (needed at 1.25 Mbaud on some boards)
    reply_timeout_s: float = 2.0
    log: list = field(default_factory=list)
    pending: bytearray = field(default_factory=bytearray)   # data bytes that arrived with a reply

    def take_pending(self) -> bytes:
        """Data bytes read while waiting for a CLI reply. On boards that share one port for CLI
        and data, the first frame can arrive right behind the reply to sensorStart; feed these
        bytes to the frame assembler before reading the port again, or that frame is lost."""
        d = bytes(self.pending); self.pending.clear()
        return d

    def _read_reply(self, deadline):
        buf = bytearray()
        while time.monotonic() < deadline:
            n = self.port.in_waiting
            if n:
                buf += self.port.read(n)
                if PROMPT_RE.search(bytes(buf)) or b"Done" in buf or any(w in buf.lower() for w in ERROR_WORDS):
                    # wait a moment for the rest of the reply (status and prompt arrive together)
                    t_end = time.monotonic() + 0.02
                    while time.monotonic() < t_end:
                        if self.port.in_waiting:
                            buf += self.port.read(self.port.in_waiting)
                    return bytes(buf)
            else:
                time.sleep(0.001)
        return bytes(buf)

    def send(self, line: str) -> CommandResult:
        line = line.strip()
        data = (line + "\n").encode()
        if self.char_gap_s > 0:
            for b in data:
                self.port.write(bytes([b]))
                time.sleep(self.char_gap_s)
        else:
            self.port.write(data)
        reply = self._read_reply(time.monotonic() + self.reply_timeout_s)
        k = reply.find(MAGIC)
        if k >= 0:                                   # frame data behind the reply: keep it for the parser
            self.pending += reply[k:]
            reply = reply[:k]
        low = reply.lower()
        ok = b"done" in low and not any(w in low for w in ERROR_WORDS)
        res = CommandResult(line, reply.decode(errors="replace"), ok)
        self.log.append(res)
        return res

    def configure(self, cfg_text: str, stop_on_error=True, follow_baud=True):
        """Send every command line of a .cfg text. Returns the list of CommandResults.
        A `baudRate N` line switches port.baudrate to N after the board replies."""
        out = []
        for raw in cfg_text.splitlines():
            line = raw.split("%", 1)[0].strip()
            if not line:
                continue
            res = self.send(line)
            out.append(res)
            if not res.ok and stop_on_error:
                raise CliError(f"board rejected '{line}': {res.reply.strip()!r}")
            parts = line.split()
            if follow_baud and parts[0] == "baudRate" and len(parts) > 1 and res.ok:
                time.sleep(0.05)
                self.port.baudrate = int(parts[1])
        return out

    def stop(self):
        return self.send("sensorStop")


class StallWatch:
    """Call on_stall() when no frame has arrived for timeout_s while the sensor is meant to run.
    A board that stops streaming after one frame (seen on real hardware after a reconfigure
    without a reset) is caught by this; the reset itself is board-specific and is the caller's."""

    def __init__(self, timeout_s=1.0, on_stall=None, clock=time.monotonic):
        self.timeout_s, self.on_stall, self.clock = timeout_s, on_stall, clock
        self.last = None
        self.stalls = 0

    def frame(self):
        self.last = self.clock()

    def check(self):
        if self.last is not None and self.clock() - self.last > self.timeout_s:
            self.stalls += 1
            self.last = None
            if self.on_stall:
                self.on_stall()
            return True
        return False
