---
title: GAMBIT Firmware Review
created: 2026-12-23
updated: 2026-12-23
status: In Progress
tags: [firmware, gambit, magnetometer, streaming, review]
related:
  - docs/gambit-firmware-interface.md
  - docs/technical/gambit-telemetry-data-flow.md
  - docs/technical/gambit-firmware-improvements.md
---

# GAMBIT firmware review: v0.4.2, and what v0.4.3 changes

The first full read of `src/device/GAMBIT/app.js`. Evidence is marked: **recorded** (seen in 14 recordings made with
0.4.x firmware, 30,148 samples), **code** (follows from the source or the sensor's datasheet), **unverified** (needs a Puck).
v0.4.3 passes `node --test src/device/GAMBIT/app.test.mjs`, which runs the file on a mock Puck.
**It has not run on a Puck.**

## The main fault: 5 magnetometer readings a second instead of 26

Three faults add up. The device runs a 190 ms cycle:

1. The sample timer runs at 26 Hz (38 ms).
2. The magnetometer is never left on. Each `Puck.mag()`, and each `Puck.magTemp()` after it, powers it up, takes one
   reading and powers it down. The pair holds everything up for about 80 ms.
3. The timer is then behind, so the next samples run back to back at about 21 ms, which is what one sample costs.
   By the time it has caught up, the next reading is due.

It reads every fifth sample because the device is in `LOW_POWER`, without saying so:

- Grip needs a calibration (a long press) that no recording shows. Without it a lit device is always "on a table".
- "On a table" switches the mode to `LOW_POWER`, even in the middle of a stream.
- The packet's mode code ends in `|| 1`, so `LOW_POWER` (0) is sent as `NORMAL` (1).

The old file on the mock Puck gives spacings of 21, 21, 21, 21 and 101 ms with one new value in five, labelled NORMAL.
The recordings give 22, 22, 22, 22 and 102 ms, one in five, labelled NORMAL. The mock's call costs were fitted to the
recordings; the one-in-five pattern and the wrong label were not.

## Changed in v0.4.3

| Fault in v0.4.2 | Evidence | Change |
|---|---|---|
| Magnetometer powered up for every reading | recorded, code | `Puck.magOn(40)` when a stream starts, `magOff()` when it stops; every sample takes the last reading |
| Temperature read with every reading | code | Read with the light sensor instead |
| `LOW_POWER` sent as `NORMAL` | recorded, code | Correct code |
| Context switches the mode mid-stream, but not the timer or accelerometer rate | recorded, code | No automatic switch while streaming |
| Degauss during a stream could change the readings' sign or offset | code | Refused while streaming |

On the mock Puck: samples 37 to 39 ms apart, and a new value in each.

40 Hz, not 80: it is above the sample rate, and the maker lists 550 µA against 900 µA.

## Found, not changed

### Affects the data

| Fault | Evidence |
|---|---|
| **The gyro clips.** Its range is ±245 °/s nominal; 0.8 % of samples are at the limit, up to 2.6 % in a session. Fast wrist turns are lost, and heading with them. | recorded |
| **About 8 % of samples never arrive** (1 to 18 % by session), counted from the five-sample cycle. Packets have no sequence number, so the receiver cannot tell. Cause unknown: the radio, the device's buffer, or the client's checks. | recorded; cause unverified |
| **The client drops real movement.** `BinaryTelemetryParser` rejects samples under 0.49 g or over 2.44 g, or where gravity seems to turn over 60° in one sample. A checksum would tell damage from movement. | code |
| **A field value was stamped before it was read,** by up to 80 ms. v0.4.3 makes that at most 25 ms of age. | code |
| **Fast modes cannot work.** One sample costs about 21 ms, so about 47 Hz is the ceiling. `HIGH_RES` asks for 52 and `BURST` for 104. | recorded, code |
| **Three gyro scales are in use:** 114.28 counts per °/s in `sensor-units.ts`, 131 in the client's orientation tracker (13 % too slow), and 134 in the maker's reference. | code |

### Broken features

| Feature | Fault | Evidence |
|---|---|---|
| FIFO streaming | Talks to the motion sensor on pins D19 and D20. Those belong to the magnetometer; the motion sensor is on D14 and D15. It cannot have worked. | code, maker's pin list |
| FIFO streaming | Sends 416 samples a second as JSON, tens of kB a second, far above what the link carried here | code |
| Degauss at boot | The one-shot calls power the sensor down, and it is off at boot. The two pulses probably reach nothing. If they did, ending on RESET leaves the element set the opposite way. | code; effect unverified |
| Adaptive streaming | Counts control messages, not data packets, so it always sees almost nothing delivered and drops to `LOW_POWER` | code |
| Signal strength | Read from `getSecurityStatus().rssi`, a field the maker's reference does not list. Always "unknown". | code |
| Beacon | Its length byte says 11 where 10 follow, so receivers may drop the packet | code; effect unverified |
| "Deep sleep" | Stops the stream and changes the mode. Nothing sleeps, and touch wake keeps polling. | code |

### Smaller

- A button press stops the stream, but the client's keepalive calls `getData()` every 20 s and starts it again, with the clock back at zero.
- Grip has two thresholds, 300 in the packet and 500 for context.
- `showModeIndicator()` cancels the streaming light.
- `emit()` is unused and duplicates the sampling code.
- `Puck.getBatteryPercentage()` is deprecated for `E.getBattery()`.

## When a Puck is available

1. Load v0.4.3 and stream for a minute with the ring magnets moving.
2. Spacing should be near 38 ms with none over 60, and nearly every sample should have a new field value.
3. If gaps remain, time `Puck.accel()`, `Puck.mag()`, `Puck.magTemp()`, `Puck.light()` and `Puck.capSense()` one at a time.
4. Check that readings have the same sign and size as v0.4.2 with a magnet held still.
5. Then a packet format with a sequence number, a "new field value" flag and a checksum, and a wider gyro range. Both ends must change together.
