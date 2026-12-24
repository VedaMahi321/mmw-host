# mmw-host

Host-side Python tools for Texas Instruments mmWave radar sensors (both the mmWave SDK 3.x boards and the MMWAVE-L-SDK 5 low-power boards such as the xWRL1432 and xWRL6432):

- parse frames and TLVs;
- assemble frames from a byte stream, resynchronising after garbage or corruption;
- record raw sensor bytes and replay them exactly, with no hardware.

Every field decoded follows a public TI document; [docs/FORMATS.md](docs/FORMATS.md) gives the source for each one and notes where the documents disagree with real captures. Not affiliated with or endorsed by Texas Instruments.

- send a configuration over the CLI port (comments skipped, `baudRate` followed, optional one-character-at-a-time pacing for boards that drop bytes at high baud), and keep a frame that arrives behind the `sensorStart` reply on shared CLI/data ports;
- detect a sensor that stops streaming;
- test all of it against a simulated board, without hardware.

Status: early (0.0.x). TLV types 302, 1034 and 1035 of the xWRL demos are left undecoded until a public source for their layout is found.

```python
import mmw_host as M
from mmw_host import record
for t, frame in record.replay("ride.mmwrec"):
    pts = frame.get(301)          # or frame.get(1) on SDK 3.x boards
```

With a real board (pyserial):

```python
import serial
from mmw_host.control import Control
from mmw_host.stream import FrameAssembler

port = serial.Serial("COM4", 115200, timeout=0)
ctl = Control(port)
ctl.configure(open("profile.cfg").read())
asm = FrameAssembler()
frames = asm.feed(ctl.take_pending())
while True:
    for frame in asm.feed(port.read(port.in_waiting or 1)):
        print(frame.header.frame_number, frame.get(301))
```

## Tracking

`mmw_host.track` is a textbook multi-target tracker for a stationary sensor: a constant-velocity extended Kalman filter on `[x, y, v_r]` measurements (Bar-Shalom, Li and Kirubarajan, 2001), global-nearest-neighbour association inside a chi-square gate (Hungarian method), M-of-N confirmation and deletion after missed scans, plus a single-linkage point grouper. The tests check the measurement Jacobian against finite differences, the assignment against brute force and the filter's consistency by Monte Carlo (average NEES about 4, NIS about 3). It does not estimate the sensor's own motion or separate fixed scenery from moving objects, so on a moving platform the points need that handling first.

```python
import numpy as np
from mmw_host.track import Tracker, TrackerConfig, cluster_points
tr = Tracker(TrackerConfig(dt=0.1))
pts = frame.get(1)                                    # SDK 3.x points: x, y, z, doppler
z = np.column_stack([pts["x"], pts["y"], pts["doppler"]])
for t in tr.step(z):
    print(t.id, t.s)                                  # [x, y, vx, vy]
```

Tests need no hardware: `pip install -e .[test] && python -m pytest`.
