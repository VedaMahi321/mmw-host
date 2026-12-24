import os, random, struct
import numpy as np
import pytest
import mmw_host as M
from mmw_host import tlv as T
from mmw_host.stream import FrameAssembler
from mmw_host import record as R

DATA = os.environ.get("MMW_HOST_FIXTURES", os.path.join(os.path.dirname(__file__), "data"))
REAL = os.path.join(DATA, "awrl1432_bsd_desk_401frames.bin")


def sdk3_frame(n_pts=5, fn=7, seed=0):
    rng = np.random.default_rng(seed)
    pts = np.zeros(n_pts, T.POINT_DTYPE)
    for k in ("x", "y", "z", "doppler"):
        pts[k] = rng.normal(size=n_pts)
    side = np.zeros(n_pts, T.SIDE_DTYPE); side["snr"] = rng.integers(0, 400, n_pts); side["noise"] = 100
    prof = rng.integers(0, 60000, 256).astype("<u2")
    stats = struct.pack("<6I", 1, 2, 3, 4, 5, 6)
    temp = struct.pack("<2I10H", 1, 1234, *range(40, 50))
    tl = [(1, pts.tobytes()), (7, side.tobytes()), (2, prof.tobytes()), (6, stats), (9, temp)]
    return M.build_frame(tl, frame_number=fn, num_detected=n_pts), pts, side, prof


def test_header_is_40_bytes_and_magic():
    assert M.HEADER_LEN == 40
    assert M.MAGIC == struct.pack("<4H", 0x0102, 0x0304, 0x0506, 0x0708)


def test_sdk3_roundtrip_and_padding():
    b, pts, side, prof = sdk3_frame()
    assert len(b) % 32 == 0
    f = M.parse_frame(b)
    assert f.header.frame_number == 7 and f.header.num_tlvs == 5 and f.header.version_str == "3.6.0.0"
    np.testing.assert_array_equal(f.get(1), pts)
    np.testing.assert_allclose(f.get(7)["snr_db"], side["snr"] * 0.1)
    np.testing.assert_allclose(f.get(2), prof / 512.0)
    assert f.get(6)["active_frame_cpu_load_pct"] == 5
    t = f.get(9)
    assert t["valid"] == 1 and t["time_ms"] == 1234 and t["rx0_c"] == 40 and t["dig1_c"] == 49


def test_ext_points_roundtrip_within_one_lsb():
    rng = np.random.default_rng(1)
    p = np.zeros(50, dtype=[("x", "f4"), ("y", "f4"), ("z", "f4"), ("doppler", "f4"), ("snr", "f4"), ("noise", "f4")])
    p["x"], p["y"], p["z"] = rng.uniform(-20, 20, 50), rng.uniform(0, 60, 50), rng.uniform(-2, 2, 50)
    p["doppler"], p["snr"], p["noise"] = rng.uniform(-40, 40, 50), rng.uniform(0, 25, 50), rng.uniform(0, 25, 50)
    units = dict(xyz_unit=0.005, doppler_unit=0.002, snr_unit=0.1, noise_unit=0.1)
    f = M.parse_frame(M.build_frame([(301, T.encode_ext_points(p, **units))], platform=0xA6432, num_detected=50))
    q = f.get(301)
    for k, u in (("x", .005), ("y", .005), ("z", .005), ("doppler", .002), ("snr", .1), ("noise", .1)):
        assert np.max(np.abs(q[k] - p[k])) <= u / 2 + 1e-6


def test_ext_points_count_mismatch_raises():
    p = T.encode_ext_points(np.zeros(3, dtype=[(k, "f4") for k in ("x", "y", "z", "doppler", "snr", "noise")]))
    with pytest.raises(ValueError):
        M.parse_frame(M.build_frame([(301, p[:-1])]))


def test_unknown_types_kept_raw():
    f = M.parse_frame(M.build_frame([(4242, b"abc")]))
    assert f.tlvs[0].decoded is None and f.get(4242) == b"abc"


@pytest.mark.parametrize("cut", [10, 39, 45])
def test_truncated_frame_raises(cut):
    b, *_ = sdk3_frame()
    with pytest.raises(M.ParseError):
        M.parse_frame(b[:cut])


def test_tlv_overrun_raises():
    b = bytearray(M.build_frame([(2, b"\0" * 8)]))
    struct.pack_into("<I", b, 44, 4000)          # TLV length now runs past the packet
    with pytest.raises(M.ParseError):
        M.parse_frame(bytes(b))


def test_iter_frames_resyncs_past_garbage_and_corruption():
    frames = [sdk3_frame(fn=i, seed=i)[0] for i in range(5)]
    bad = bytearray(frames[2]); struct.pack_into("<I", bad, 12, 7)     # impossible total length
    stream = b"junk" + frames[0] + b"\x02\x01xx" + frames[1] + bytes(bad) + frames[3] + frames[4][:-10]
    got = [f.header.frame_number for _, f in M.iter_frames(stream)]
    assert got == [0, 1, 3]


def test_assembler_matches_whole_buffer_for_any_chunking():
    frames = [sdk3_frame(fn=i, seed=i)[0] for i in range(20)]
    stream = b"\x00" * 13 + b"".join(frames)
    rnd = random.Random(3)
    for _ in range(20):
        asm, got, i = FrameAssembler(), [], 0
        while i < len(stream):
            n = rnd.randint(1, 300)
            got += [f.header.frame_number for f in asm.feed(stream[i:i + n])]
            i += n
        assert got == list(range(20))
        assert asm.dropped_bytes == 13


def test_record_replay_roundtrip_and_truncated_tail(tmp_path):
    frames = [sdk3_frame(fn=i, seed=i)[0] for i in range(6)]
    stream = b"".join(frames)
    path = tmp_path / "s.mmwrec"
    with R.Recorder(path, meta={"device": "test", "cfg": "sensorStart"}) as rec:
        for i in range(0, len(stream), 97):
            rec.write(stream[i:i + 97], t=float(i))
    assert R.read_meta(path)["device"] == "test"
    assert [f.header.frame_number for _, f in R.replay(path)] == list(range(6))
    raw = path.read_bytes()
    path.write_bytes(raw[:-50])                     # power cut mid-chunk
    assert [f.header.frame_number for _, f in R.replay(path)] == list(range(5))


@pytest.mark.skipif(not os.path.exists(REAL), reason="real capture not included; set MMW_HOST_FIXTURES")
def test_real_awrl1432_capture():
    """401 frames from an xWRL1432 BSD demo (SDK 5.3.0.2), desk scene, 10 Nov 2026."""
    b = open(REAL, "rb").read()
    fr = [f for _, f in M.iter_frames(b)]
    assert len(fr) == 401
    assert all(f.header.platform == 0xA6432 and f.header.total_len % 32 == 0 for f in fr)
    n = 0
    for f in fr:
        p = f.get(301)
        if p is not None:
            assert len(p) == f.header.num_detected
            n += len(p)
    assert n == 3803
    nums = [f.header.frame_number for f in fr]
    assert nums == sorted(nums)
