"""TLV payload decoders. Each decoder follows a public TI document (docs/FORMATS.md).
Types whose numeric ID or layout we could not confirm from a public document are left raw."""
from __future__ import annotations

import struct
import numpy as np

# SDK 3.x out-of-box demo (TI "Understanding the Out of Box Demo Data Output")
DETECTED_POINTS = 1
RANGE_PROFILE = 2
NOISE_PROFILE = 3
AZIMUTH_STATIC_HEATMAP = 4
RANGE_DOPPLER_HEATMAP = 5
STATS = 6
SIDE_INFO = 7
AZIMUTH_ELEVATION_STATIC_HEATMAP = 8
TEMPERATURE_STATS = 9
# MMWAVE-L-SDK 5 (xWRL6432/xWRL1432) demo; ID from TI Radar Toolbox table, layout from the
# L-SDK MMWAVE_DEMO page
EXT_DETECTED_POINTS = 301

POINT_DTYPE = np.dtype([("x", "<f4"), ("y", "<f4"), ("z", "<f4"), ("doppler", "<f4")])
SIDE_DTYPE = np.dtype([("snr", "<i2"), ("noise", "<i2")])          # 1 LSB = 0.1 dB
EXT_POINT_DTYPE = np.dtype([("x", "<i2"), ("y", "<i2"), ("z", "<i2"), ("doppler", "<i2"),
                            ("snr", "u1"), ("noise", "u1")])
_STATS = struct.Struct("<6I")
_TEMP = struct.Struct("<2I10H")
_EXT_UNITS = struct.Struct("<4f2H")


def _points(p, hdr):
    if len(p) % POINT_DTYPE.itemsize:
        raise ValueError("detected-points length is not a multiple of 16")
    return np.frombuffer(p, POINT_DTYPE).copy()


def _side(p, hdr):
    if len(p) % 4:
        raise ValueError("side-info length is not a multiple of 4")
    a = np.frombuffer(p, SIDE_DTYPE)
    return {"snr_db": a["snr"] * 0.1, "noise_db": a["noise"] * 0.1}


def _profile_q9(p, hdr):
    """SDK 3.x: uint16 per range bin, sum of log2 magnitudes in Q9."""
    return np.frombuffer(p, "<u2") / 512.0


def _rd_heatmap(p, hdr):
    return np.frombuffer(p, "<u2").copy()          # reshape needs (range, doppler) sizes from the config


def _stats(p, hdr):
    if len(p) != _STATS.size:
        raise ValueError(f"stats length {len(p)} != 24")
    keys = ("inter_frame_processing_time_us", "transmit_output_time_us", "inter_frame_processing_margin_us",
            "inter_chirp_processing_margin_us", "active_frame_cpu_load_pct", "inter_frame_cpu_load_pct")
    return dict(zip(keys, _STATS.unpack(p)))


def _temperature(p, hdr):
    if len(p) != _TEMP.size:
        raise ValueError(f"temperature length {len(p)} != 28")
    v = _TEMP.unpack(p)
    names = ("rx0", "rx1", "rx2", "rx3", "tx0", "tx1", "tx2", "pm", "dig0", "dig1")
    return {"valid": v[0], "time_ms": v[1], **{f"{n}_c": t for n, t in zip(names, v[2:])}}


def _ext_points(p, hdr):
    """L-SDK fixed-point point cloud: 20-byte unit header, then 10 bytes per point."""
    if len(p) < _EXT_UNITS.size:
        raise ValueError("ext point cloud shorter than its unit header")
    xyz_u, dop_u, snr_u, noise_u, n, _minor = _EXT_UNITS.unpack_from(p, 0)
    body = p[_EXT_UNITS.size:]
    if len(body) != n * EXT_POINT_DTYPE.itemsize:
        raise ValueError(f"ext point cloud: {n} points declared, {len(body)} payload bytes")
    a = np.frombuffer(body, EXT_POINT_DTYPE)
    out = np.empty(n, dtype=[("x", "f4"), ("y", "f4"), ("z", "f4"), ("doppler", "f4"),
                             ("snr", "f4"), ("noise", "f4")])
    out["x"], out["y"], out["z"] = a["x"] * xyz_u, a["y"] * xyz_u, a["z"] * xyz_u
    out["doppler"] = a["doppler"] * dop_u
    out["snr"], out["noise"] = a["snr"] * snr_u, a["noise"] * noise_u
    return out


DECODERS = {
    DETECTED_POINTS: _points,
    RANGE_PROFILE: _profile_q9,
    NOISE_PROFILE: _profile_q9,
    RANGE_DOPPLER_HEATMAP: _rd_heatmap,
    STATS: _stats,
    SIDE_INFO: _side,
    TEMPERATURE_STATS: _temperature,
    EXT_DETECTED_POINTS: _ext_points,
}


def decode_frame(frame):
    for t in frame.tlvs:
        fn = DECODERS.get(t.type)
        if fn is not None:
            t.decoded = fn(t.payload, frame.header)
    return frame


def encode_ext_points(points, xyz_unit=0.01, doppler_unit=0.01, snr_unit=0.1, noise_unit=0.1):
    """Inverse of _ext_points, for tests and simulators. points: array with x,y,z,doppler,snr,noise."""
    n = len(points)
    a = np.empty(n, EXT_POINT_DTYPE)
    a["x"] = np.round(points["x"] / xyz_unit); a["y"] = np.round(points["y"] / xyz_unit)
    a["z"] = np.round(points["z"] / xyz_unit); a["doppler"] = np.round(points["doppler"] / doppler_unit)
    a["snr"] = np.round(points["snr"] / snr_unit); a["noise"] = np.round(points["noise"] / noise_unit)
    return _EXT_UNITS.pack(xyz_unit, doppler_unit, snr_unit, noise_unit, n, 0) + a.tobytes()
