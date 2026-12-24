import pytest
from mmw_host.control import Control, CliError, StallWatch
from mmw_host.fakeboard import FakeBoard
from mmw_host.stream import FrameAssembler

CFG = """% comment line
channelCfg 7 3 0
profileCfg 0 77 7 3 40 0 0 70 1 256 5209 0 0 30

baudRate 1250000
frameCfg 0 2 64 0 100 1 0
guiMonitor -1 1 0 0 0 0 0
sensorStart
"""


class Clock:
    def __init__(self): self.t = 0.0
    def __call__(self): return self.t


def test_configure_follows_baud_and_skips_comments():
    b = FakeBoard()
    res = Control(b).configure(CFG)
    assert [r.line.split()[0] for r in res] == ["channelCfg", "profileCfg", "baudRate", "frameCfg", "guiMonitor", "sensorStart"]
    assert all(r.ok for r in res) and b.baudrate == 1250000 and b.running


def test_rejected_command_raises():
    with pytest.raises(CliError):
        Control(FakeBoard()).configure("channelCfg 7 3 0\nnoSuchCmd 1\n")


def test_burst_loss_at_high_baud_and_char_pacing_fix():
    b = FakeBoard(drop_burst_above=921600)
    with pytest.raises(CliError):
        Control(b).configure("baudRate 1250000\nframeCfg 0 2 64 0 100 1 0\n")
    b = FakeBoard(drop_burst_above=921600)
    c = Control(b)
    c.configure("baudRate 1250000\n")
    c.char_gap_s = 0.0005
    assert c.configure("frameCfg 0 2 64 0 100 1 0\n")[0].ok


def test_frames_after_start_parse():
    clk = Clock()
    b = FakeBoard(clock=clk)
    c = Control(b)
    c.configure(CFG)
    asm = FrameAssembler()
    frames = asm.feed(c.take_pending())
    for _ in range(40):
        clk.t += 0.05
        frames += asm.feed(b.read(b.in_waiting))
    nums = [f.header.frame_number for f in frames]
    assert len(nums) >= 39 and nums == list(range(1, len(nums) + 1))
    assert all(f.get(301) is not None for f in frames)


def test_stall_after_first_frame_is_caught():
    clk = Clock()
    b = FakeBoard(clock=clk, stall_after_first=True)
    c = Control(b)
    c.configure(CFG)
    hits = []
    w = StallWatch(timeout_s=0.5, on_stall=lambda: hits.append(clk.t), clock=clk)
    asm = FrameAssembler()
    for _f in asm.feed(c.take_pending()):
        w.frame()
    for _ in range(30):
        clk.t += 0.05
        for _f in asm.feed(b.read(b.in_waiting)):
            w.frame()
        w.check()
    assert b.frames_sent == 1 and len(hits) == 1 and w.stalls == 1


def test_first_frame_behind_start_reply_is_not_lost():
    """Regression: on a shared CLI/data port the first frame arrives with the sensorStart reply."""
    clk = Clock()
    b = FakeBoard(clock=clk)
    c = Control(b)
    c.configure(CFG)
    assert "Done" in c.log[-1].reply and b"\x02\x01" not in c.log[-1].reply.encode()
    first = FrameAssembler().feed(c.take_pending())
    assert [f.header.frame_number for f in first] == [1]
