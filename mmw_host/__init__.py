"""mmw-host: host-side tools for TI mmWave radar sensors (frame parsing, record/replay).

Formats follow TI's public documentation; see docs/FORMATS.md for the source of each field.
Not affiliated with or endorsed by Texas Instruments."""
from .frames import (MAGIC, HEADER_LEN, FrameHeader, Frame, parse_frame, iter_frames, build_frame,
                     TLV, ParseError)
from . import track
__version__ = "0.0.2"
