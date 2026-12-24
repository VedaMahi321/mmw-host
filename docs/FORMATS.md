# Data formats and where each one comes from

Every decoded field is taken from a public Texas Instruments document. Where a document is
wrong or silent, this file says so, and the code follows what real captures show.

**S1.** "Understanding the Out of Box Demo Data Output" (TI, mmWave SDK 3.x out-of-box demo; copy posted on TI's E2E forum, 2020).
**S2.** "xWRL6432 MMWAVE-L-SDK: Mmwave Demo", SDK 05.04.00.01, software-dl.ti.com/ra-processors/esd/MMWAVE-L-SDK/05_04_00_01/exports/api_guide_xwrL64xx/MMWAVE_DEMO.html
**S3.** "Understanding UART Data Output Format", TI Radar Toolbox 3.00.00.05 (type-ID table, seen in search results only; the page body could not be fetched).

## Frame header (S1, S2)
Magic word: four little-endian uint16 values {0x0102, 0x0304, 0x0506, 0x0708}. Then eight uint32 fields: version, totalPacketLen (header included), platform, frameNumber, timeCpuCycles, numDetectedObj, numTLVs, subFrameNumber.

- **Length:** 40 bytes. S1 states 44 and S2 states 52, but both list fields that add up to 40, and real captures from an xWRL1432 (SDK 5.3.0.2) and an IWR1843 agree with 40.
- **Padding (S1):** the packet is padded to a multiple of 32 bytes. The xWRL1432 captures also follow this.

## TLV header (S1, S2)
uint32 type, uint32 length. The length counts the payload only (S1 says this explicitly; S2's length formulas agree).

## Types decoded

| Type | Name | Layout | Source |
|---|---|---|---|
| 1 | Detected points | float32 x, y, z (m), doppler (m/s); 16 bytes per point | S1, S2 |
| 2 | Range profile | uint16 per range bin, Q9 log2 magnitude sum | S1 |
| 3 | Noise profile | as type 2, at the maximum Doppler bin | S1 |
| 5 | Range-Doppler heatmap | uint16, range-major (SDK 3.x). S2 gives uint32 for the L-SDK, so decode only with the device known. | S1 |
| 6 | Statistics | 6 × uint32 (processing time, transmit time, two margins, two CPU loads). S1 labels this payload "Type: 7" in one place; its own table says 6. | S1 |
| 7 | Side info | 2 × 16-bit per point, 0.1 dB per LSB. S1 says uint16, S2 says int16; decoded as int16. | S1, S2 |
| 9 | Temperature | uint32 valid, uint32 time (ms), 10 × uint16 °C | S1 |
| 301 | Extended (fixed-point) point cloud | 4 × float32 units (xyz, doppler, snr, noise) + uint16 count[2], then int16 x, y, z, doppler + uint8 snr, noise per point | ID: S3; layout: S2 |

## Types seen but left raw
- **4 and 8 (static heatmaps):** layout is known (S1), but reshaping needs the antenna count from the config. Not decoded yet.
- **302, 1034, 1035 (xWRL1432 demos):** neither public document read so far gives their numeric IDs. 1035 appears to be a track list in the BSD demo, but its field order is unconfirmed. Left raw until a public source is found.

## Notes from real captures
- In an xWRL1432 BSD-demo capture (SDK 5.3.0.2, 401 frames, not included in this repository), about 25% of the 301 points sit at exactly (0, 0, 0). They are reported by the firmware itself (near-field or leakage), not produced by the decoder.
