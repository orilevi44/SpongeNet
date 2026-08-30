#!/usr/bin/env python3
"""
SpongeNet / BrainChip - host-side data acquisition
==================================================
Reads the Strategy A frame stream from the Arduino Mega, maps every
source-detector pair to its physical PCB coordinates, and writes a long-form
CSV that is ready to feed the deep-learning pipeline.

Optodes are referred to by their exact PCB silkscreen designator (D1..D32).

Usage
-----
    python data_logger.py --port COM5 --frames 10
    python data_logger.py --port COM5 --continuous
    python data_logger.py --port COM5 --settle        # TIA settling-time capture
    python data_logger.py --port COM5 --dark          # noise-floor characterisation
    python data_logger.py --list                      # show available serial ports

Requires: pyserial   (pip install pyserial)
"""

import argparse
import csv
import hashlib
import json
import math
import os
import sys
import time
from datetime import datetime

try:
    import serial
    from serial.tools import list_ports
except ImportError:
    sys.exit("pyserial is not installed.  Run:  pip install pyserial")


# --------------------------------------------------------------------------
# Constants that must stay in sync with the firmware
# --------------------------------------------------------------------------
ADC_BITS = 16
ADC_VREF = 5.0                      # bipolar +/-5 V
ADC_FULL_SCALE = 32768.0
LSB_VOLTS = ADC_VREF / ADC_FULL_SCALE          # 152.588 uV
MIN_VALID_SEPARATION_MM = 15.0
N_ADC = 8

# --------------------------------------------------------------------------
# TIA OUTPUT RAIL - measured 2026-08-05, NOT the ADC full scale
# --------------------------------------------------------------------------
# Firing D32 drove six detectors spanning 6.0 to 24.1 mm separation to
# 21462..21475 counts, agreeing to 0.062% where diffuse reflectance should
# differ by ~100x. That is the TIA op-amp clamping at
#     21470 counts x 152.588 uV = 3.276 V   (a 3.3 V rail)
# The ADC never reaches its own full scale (32767), so the original
# SATURATION_COUNTS = 32000 test could never fire. Anything at or above the
# rail is not a measurement.
TIA_RAIL_COUNTS = 21400
TIA_NEAR_RAIL_COUNTS = 20000        # already in the non-linear knee
SATURATION_COUNTS = TIA_RAIL_COUNTS

# Usable span: 0 .. 21400 of a +/-32768 ADC = 32.6% of the converter's range.
USABLE_FRACTION = TIA_RAIL_COUNTS / (2 * ADC_FULL_SCALE)

# Diffuse reflectance falls by orders of magnitude across the separations in
# this array, so a source whose response varies by less than this factor across
# the eight detectors is not illuminating them at all.
FLAT_SOURCE_RATIO = 1.5

DEFAULT_MAP = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                           "..", "config", "optode_map.json")



# --------------------------------------------------------------------------
# Row parsing
# --------------------------------------------------------------------------
def split_row(line, payload_start, n_expected=N_ADC):
    """Parse '<TAG>,<index>,v0..vN[,key,value,...]' into (values, meta).

    Firmware v1.5 appended ',good,<n>,zeros,<n>' to the K, D and R rows. The
    previous parser did float() on every field after the index and died on the
    literal 'good'. This stops at the first non-numeric field and reads whatever
    follows as key/value pairs, so the host survives future firmware additions
    instead of crashing on them.
    """
    parts = line.split(",")
    vals, i = [], payload_start
    while i < len(parts) and len(vals) < n_expected:
        try:
            vals.append(float(parts[i]))
        except ValueError:
            break
        i += 1
    meta = {}
    while i + 1 < len(parts):
        key = parts[i].strip()
        try:
            meta[key] = float(parts[i + 1])
        except ValueError:
            meta[key] = parts[i + 1]
        i += 2
    return vals, meta


# --------------------------------------------------------------------------
# Geometry
# --------------------------------------------------------------------------
class OptodeMap:
    """Loads optode_map.json and answers geometry questions by PCB designator."""

    def __init__(self, path):
        with open(path, "r", encoding="utf-8") as fh:
            raw = json.load(fh)

        # ADC channel index -> detector designator, and detector -> (x, y)
        self.detectors = {}          # "D16" -> {"ch": 0, "x": .., "y": ..}
        self.ch_to_det = {}          # 0 -> "D16"
        for name, d in raw["detectors_VBPW34S"].items():
            ch = int(str(d["adc_channel"]).replace("ch", ""))
            self.detectors[name] = {"ch": ch, "x": d["x_mm"], "y": d["y_mm"]}
            self.ch_to_det[ch] = name

        # LEDs, both wavelengths merged, tagged with nm
        self.leds = {}               # "D32" -> {"pca": 0, "nm": 740, "x": .., "y": ..}
        for key, nm in (("leds_740nm", 740), ("leds_850nm", 850)):
            for name, d in raw[key].items():
                pca = int(str(d["pca9685_channel"]).replace("ch", ""))
                self.leds[name] = {"pca": pca, "nm": nm,
                                   "x": d["x_mm"], "y": d["y_mm"]}

        # Surface the channel-map status so a stale JSON cannot silently
        # mislabel a whole dataset again.
        self.status = raw.get("_channel_map_status", {})
        self.dead_ch = self.status.get("dead_pca_channels", [])

        missing = [c for c in range(N_ADC) if c not in self.ch_to_det]
        if missing:
            raise ValueError(f"optode map has no detector for ADC channel(s) {missing}")

    def separation(self, led_name, det_name):
        a, b = self.leds[led_name], self.detectors[det_name]
        return math.hypot(a["x"] - b["x"], a["y"] - b["y"])

    def summary(self):
        n_valid = sum(1 for L in self.leds for D in self.detectors
                      if self.separation(L, D) >= MIN_VALID_SEPARATION_MM)
        total = len(self.leds) * len(self.detectors)
        return (f"{len(self.leds)} sources x {len(self.detectors)} detectors "
                f"= {total} pairs, {n_valid} valid (>= {MIN_VALID_SEPARATION_MM:g} mm)")


# --------------------------------------------------------------------------
# CSV writer
# --------------------------------------------------------------------------
CSV_HEADER = [
    "frame_id", "timestamp_iso", "arduino_ms",
    "led_name", "led_nm", "led_pca_ch", "led_drive", "led_x_mm", "led_y_mm",
    "det_name", "adc_ch", "det_x_mm", "det_y_mm",
    "separation_mm", "valid_pair",
    "n_avg", "dark_counts", "lit_counts", "signal_counts",
    "dark_volts", "lit_volts", "signal_volts",
    "railed", "near_rail", "flat_source", "usable",
]


class FrameWriter:
    def __init__(self, path, omap):
        self.omap = omap
        self.path = path
        self.fh = open(path, "w", newline="", encoding="utf-8")
        self.w = csv.writer(self.fh)
        self.w.writerow(CSV_HEADER)
        self.rows_written = 0
        self.n_railed = 0
        self.flat_sources = 0

    def write_measurement(self, frame_id, arduino_ms, led_name, nm, pca_ch,
                          n_avg, dark, lit, drive=4096):
        """dark / lit are lists of 8 averaged ADC counts in ch0..ch7 order."""
        ts = datetime.now().isoformat(timespec="milliseconds")
        led = self.omap.leds[led_name]

        # A source whose signal is the SAME on every detector is not producing
        # a measurable optical path - the reading is a supply/ground shift that
        # appears when the LED switches on. Because that shift is synchronous
        # with the LED it lands in the lit phase and not the dark phase, so
        # dark subtraction does not remove it and it is arithmetically
        # indistinguishable from signal. Flag it here so it never reaches the
        # training set.
        sigs = [lit[c] - dark[c] for c in range(N_ADC)
                if lit[c] < TIA_RAIL_COUNTS]
        pos = [v for v in sigs if v > 0]
        flat = int(len(pos) >= 4 and max(pos) / min(pos) < FLAT_SOURCE_RATIO)
        self.flat_sources += flat
        for ch in range(N_ADC):
            det_name = self.omap.ch_to_det[ch]
            det = self.omap.detectors[det_name]
            sep = self.omap.separation(led_name, det_name)
            sig = lit[ch] - dark[ch]
            railed = int(lit[ch] >= TIA_RAIL_COUNTS)
            near = int(TIA_NEAR_RAIL_COUNTS <= lit[ch] < TIA_RAIL_COUNTS)
            valid = int(sep >= MIN_VALID_SEPARATION_MM)
            self.n_railed += railed
            self.w.writerow([
                frame_id, ts, arduino_ms,
                led_name, nm, pca_ch, drive, f"{led['x']:.2f}", f"{led['y']:.2f}",
                det_name, ch, f"{det['x']:.2f}", f"{det['y']:.2f}",
                f"{sep:.2f}", valid,
                n_avg, f"{dark[ch]:.2f}", f"{lit[ch]:.2f}", f"{sig:.2f}",
                f"{dark[ch] * LSB_VOLTS:.6f}",
                f"{lit[ch] * LSB_VOLTS:.6f}",
                f"{sig * LSB_VOLTS:.6f}",
                railed, near, flat,
                # 'usable' is the column the ML pipeline should filter on:
                # far enough apart, not clamped, and from a source that
                # actually produces optical structure.
                int(valid and not railed and not flat),
            ])
            self.rows_written += 1

    def close(self):
        self.fh.close()


# --------------------------------------------------------------------------
# Live console rendering
# --------------------------------------------------------------------------
def render_frame(omap, frame_id, measurements, elapsed_ms):
    """measurements: list of (led_name, nm, dark[8], lit[8])"""
    det_names = [omap.ch_to_det[c] for c in range(N_ADC)]

    print(f"\n=== FRAME {frame_id}  ({elapsed_ms} ms) - signal in mV ===")
    print(f"    RAIL = {TIA_RAIL_COUNTS} counts ({TIA_RAIL_COUNTS * LSB_VOLTS:.3f} V)   "
          f"1 LSB = {LSB_VOLTS * 1000:.4f} mV   "
          f"'.' = pair < {MIN_VALID_SEPARATION_MM:g} mm   '~' = sub-LSB")
    print("  LED   nm  " + "".join(f"{d:>9}" for d in det_names))

    n_rail = n_near = n_sub = 0
    usable = []
    for led_name, nm, dark, lit in measurements:
        cells = ""
        for ch in range(N_ADC):
            sep = omap.separation(led_name, omap.ch_to_det[ch])
            mv = (lit[ch] - dark[ch]) * LSB_VOLTS * 1000.0
            if lit[ch] >= TIA_RAIL_COUNTS:
                cells += f"{'RAIL':>9}"
                n_rail += 1
            elif sep < MIN_VALID_SEPARATION_MM:
                cells += f"{mv:>8.1f}."
            else:
                if lit[ch] >= TIA_NEAR_RAIL_COUNTS:
                    n_near += 1
                if 0 < abs(mv) < LSB_VOLTS * 1000:
                    cells += f"{mv:>8.3f}~"
                    n_sub += 1
                else:
                    cells += f"{mv:>9.1f}"
                usable.append(abs(mv))
        print(f"  {led_name:<5}{nm:>4}  {cells}")

    print("\n  per-source check - a real diffuse source must vary strongly with separation")
    print(f"  {'src':>5} {'nm':>5} {'railed':>7} {'min_mV':>9} {'max_mV':>9} {'max/min':>9}  verdict")
    n_flat = 0
    for led_name, nm, dark, lit in measurements:
        vals = [(lit[c] - dark[c]) * LSB_VOLTS * 1000.0 for c in range(N_ADC)
                if lit[c] < TIA_RAIL_COUNTS]
        nr = sum(1 for c in range(N_ADC) if lit[c] >= TIA_RAIL_COUNTS)
        pos = [v for v in vals if v > 0]
        if len(pos) < 2:
            print(f"  {led_name:>5} {nm:>5} {nr:>7} {'-':>9} {'-':>9} {'-':>9}  all railed")
            continue
        ratio = max(pos) / min(pos)
        if ratio < FLAT_SOURCE_RATIO:
            verdict = "*** FLAT - no optical structure, artefact only"
            n_flat += 1
        elif ratio < 3.0:
            verdict = "weak structure"
        else:
            verdict = "real optical structure"
        print(f"  {led_name:>5} {nm:>5} {nr:>7} {min(pos):>9.1f} {max(pos):>9.1f} "
              f"{ratio:>9.2f}  {verdict}")
    if n_flat:
        print(f"\n  !! {n_flat}/{len(measurements)} sources produce the same reading on every")
        print(f"     detector. That is a supply/ground shift from the LED current, not")
        print(f"     light. It is synchronous with the LED, so dark subtraction does NOT")
        print(f"     remove it. Those pairs are marked flat_source=1 and usable=0.")

    nonzero = [v for v in usable if v > 0]
    if nonzero:
        vmax, vmin = max(nonzero), min(nonzero)
        dr = vmax / vmin
        print(f"\n  usable pairs ({len(nonzero)}): max {vmax:.2f} mV, min {vmin:.4f} mV"
              f"  -> {dr:.0f}x = {math.log2(dr):.1f} bits")
        headroom = TIA_RAIL_COUNTS * LSB_VOLTS * 1000 / vmax
        print(f"  headroom to rail: {headroom:.2f}x  "
              f"({'room to raise drive' if headroom > 1.5 else 'near the clamp'})")
    if n_rail:
        print(f"  !! {n_rail} reading(s) AT THE TIA RAIL - clamped at "
              f"{TIA_RAIL_COUNTS * LSB_VOLTS:.3f} V, no information in them.")
        print(f"     Lower the drive for those sources ('g<n>' or the per-LED table).")
    if n_near:
        print(f"  !  {n_near} reading(s) within the non-linear knee below the rail.")
    if n_sub:
        print(f"  !  {n_sub} valid pair(s) below 1 LSB ({LSB_VOLTS * 1000:.4f} mV) - "
              f"these are averaging artefacts, not measurements. Increase n or drive.")


# --------------------------------------------------------------------------
# Serial helpers
# --------------------------------------------------------------------------
def pick_port(explicit):
    ports = list(list_ports.comports())
    if explicit:
        return explicit
    if not ports:
        sys.exit("No serial ports found. Is the Arduino plugged in?")
    # Prefer something that looks like an Arduino
    for p in ports:
        blob = f"{p.description} {p.manufacturer}".lower()
        if "arduino" in blob or "ch340" in blob or "usb serial" in blob:
            print(f"[auto] using {p.device}  ({p.description})")
            return p.device
    print(f"[auto] using {ports[0].device}  ({ports[0].description})")
    return ports[0].device


def open_serial(port, baud, timeout=2.0):
    ser = serial.Serial(port, baud, timeout=timeout)
    # Opening the port toggles DTR and resets the Mega. Wait for the banner.
    print(f"[serial] {port} @ {baud} - waiting for the Arduino to boot...")
    t0 = time.time()
    while time.time() - t0 < 8.0:
        line = ser.readline().decode("utf-8", errors="replace").strip()
        if line:
            print("  " + line)
        if line.startswith("#READY"):
            return ser
    print("[warn] never saw #READY. Continuing anyway - send '?' if things look wrong.")
    return ser


def readline(ser):
    return ser.readline().decode("utf-8", errors="replace").strip()


# --------------------------------------------------------------------------
# Acquisition modes
# --------------------------------------------------------------------------
def parse_measurement(line):
    """M,<led>,<pca>,<nm>,<n>[,<drive>],d0..d7,l0..l7

    Accepts both the v1.0 layout (no drive field) and the v1.1 layout,
    so old raw logs stay readable.
    """
    parts = line.split(",")
    if len(parts) == 6 + 2 * N_ADC:           # v1.1, with drive
        drive, off = int(parts[5]), 6
    elif len(parts) == 5 + 2 * N_ADC:         # v1.0, no drive
        drive, off = 4096, 5
    else:
        raise ValueError(f"expected {5 + 2 * N_ADC} or {6 + 2 * N_ADC} fields, "
                         f"got {len(parts)}")
    led, pca, nm, n = parts[1], int(parts[2]), int(parts[3]), int(parts[4])
    vals = [float(v) for v in parts[off:]]
    return led, pca, nm, n, drive, vals[:N_ADC], vals[N_ADC:]


def acquire(ser, omap, writer, n_frames, quiet, raw_log):
    """Run n_frames scans (0 = run until Ctrl-C) and write them to CSV."""
    frames_done = 0
    try:
        while n_frames == 0 or frames_done < n_frames:
            ser.write(b"s\n")
            frame_id, arduino_ms, measurements = None, 0, []
            t_deadline = time.time() + 20.0

            while time.time() < t_deadline:
                line = readline(ser)
                if not line:
                    continue
                if raw_log:
                    raw_log.write(line + "\n")

                if line.startswith("#FRAME"):
                    f = line.split(",")
                    frame_id, arduino_ms = int(f[1]), int(f[2])
                    measurements = []
                elif line.startswith("M,"):
                    try:
                        led, pca, nm, n, drive, dark, lit = parse_measurement(line)
                    except ValueError as e:
                        print(f"[parse] {e}  <- {line[:70]}")
                        continue
                    if led not in omap.leds:
                        print(f"[map] firmware reported unknown LED '{led}' - skipped")
                        continue
                    measurements.append((led, nm, dark, lit))
                    writer.write_measurement(frame_id, arduino_ms, led, nm, pca,
                                             n, dark, lit, drive)
                elif line.startswith("#ERR") or line.startswith("#WARN"):
                    print("[arduino] " + line)
                elif line.startswith("#END"):
                    f = line.split(",")
                    elapsed = int(f[2])
                    # #END carries railed / near_rail / dark_high / zero_dropped.
                    # The frame path was the ONLY mode not surfacing these, which
                    # is how a frame taken over a 51%-dropout link printed a
                    # clean-looking grid with no warning at all.
                    meta = {}
                    i = 3
                    while i + 1 < len(f):
                        try:
                            meta[f[i]] = int(f[i + 1]); i += 2
                        except ValueError:
                            i += 1
                    dropped = meta.get("zero_dropped", 0)
                    if dropped:
                        print(f"\n[!!] {dropped} all-zero ADC read(s) were discarded "
                              f"during this frame.")
                        print("[!!] The ADC link is dropping reads. This frame is NOT "
                              "trustworthy.")
                        print("[!!] Fix the link ('Y' monitor) and re-acquire.")
                    if not quiet:
                        render_frame(omap, frame_id, measurements, elapsed)
                    else:
                        print(f"frame {frame_id}: {len(measurements)}/16 sources, "
                              f"{elapsed} ms, {writer.rows_written} rows total")
                    frames_done += 1
                    break
            else:
                print("[timeout] no #END received - is the firmware running?")
                break
    except KeyboardInterrupt:
        print("\n[stop] interrupted by user")
    finally:
        ser.write(b"x\n")            # make sure no LED is left on
    return frames_done


def settling_test(ser, omap, out_dir, led_index):
    """Capture the raw TIA step response so the 5 ms budget can be verified."""
    path = os.path.join(out_dir, "settling_response.csv")
    print(f"[settle] running settling capture on LED index {led_index}...")
    ser.write(f"t{led_index}\n".encode())

    rows, header_led, header_nm = [], "?", 0
    t_deadline = time.time() + 30.0
    while time.time() < t_deadline:
        line = readline(ser)
        if not line:
            continue
        if line.startswith("#SETTLE,"):
            f = line.split(",")
            header_led, header_nm = f[1], f[2]
            if "drive" in f:
                settle_drive = float(f[f.index("drive") + 1])
        elif line.startswith("T,"):
            v, _ = split_row(line, 2)
            if len(v) == N_ADC:
                rows.append([float(line.split(",")[1])] + v)
        elif line.startswith("#ZERO_REJECTS"):
            rejects = int(line.split(",")[1])
        elif line.startswith("#SETTLE_END"):
            break

    if not rows:
        print("[settle] no data received")
        return

    det_names = [omap.ch_to_det[c] for c in range(N_ADC)]
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["led", header_led, "nm", header_nm])
        w.writerow(["t_us"] + [f"{d}_counts" for d in det_names])
        w.writerows(rows)

    # Estimate settling time per channel: baseline = mean of t<0, final = mean
    # of the last 20 % of the capture, then find the first time the trace stays
    # within 1 % of final.
    if report_contamination(rejects):
        print("[settle] *** settling numbers below are unreliable.")

    # A drive below 4096 means the PCA9685 is PWMing at 1526 Hz (655 us period).
    # Equivalent-time sampling then lands each delay point at a different PWM
    # phase, so the "step response" is the PWM waveform, not the TIA settling.
    if settle_drive is not None and settle_drive < 4096:
        period = 1e6 / 1526.0
        on_us = period * settle_drive / 4096.0
        print(f"\n[settle] *** DRIVE IS {settle_drive:.0f}, NOT FULL-ON. The LED is being "
              f"PWMed at 1526 Hz")
        print(f"[settle]     ({period:.0f} us period, ON for {on_us:.0f} us). Each delay "
              f"point samples a")
        print(f"[settle]     DIFFERENT PWM phase, so this measures the PWM waveform, not")
        print(f"[settle]     settling. DO NOT set T_SETTLE_US from these numbers.")
        print(f"[settle]     Re-run with --drive 4096 (full-ON, no PWM) and read tau off")
        print(f"[settle]     whichever channels stay below the rail.")
    print(f"\n[settle] LED {header_led} ({header_nm} nm) - step response")
    print(f"{'det':>5} {'baseline':>10} {'noise_sd':>9} {'final':>10} {'step':>10} "
          f"{'t_99%':>10}  note")
    pre = [r for r in rows if r[0] < 0]
    tail_start = int(len(rows) * 0.8)
    t99_list, n_railed, n_noisy = [], 0, 0
    for ch in range(N_ADC):
        col_pre = [r[1 + ch] for r in pre]
        base = sum(col_pre) / max(len(col_pre), 1)
        # Pre-trigger scatter: with the LED still off this is pure noise/ambient.
        if len(col_pre) > 1:
            var = sum((v - base) ** 2 for v in col_pre) / (len(col_pre) - 1)
            noise = math.sqrt(var)
        else:
            noise = 0.0
        final = sum(r[1 + ch] for r in rows[tail_start:]) / (len(rows) - tail_start)
        step = final - base

        # The settling criterion is "stays within 1% of final". If the noise is
        # comparable to that 1% band, the criterion is tripped by noise
        # excursions rather than by the amplifier, and t_99% is meaningless.
        # This is what produced the identical 6200 us / 9700 us figures on every
        # channel in the un-shielded runs.
        band = abs(step) * 0.01
        noise_dominates = noise > band / 3.0 if band > 0 else True

        t99 = None
        if abs(step) > 20:
            for i, r in enumerate(rows):
                if r[0] < 0:
                    continue
                if all(abs(rr[1 + ch] - final) <= band for rr in rows[i:]):
                    t99 = r[0]
                    break

        note = ""
        if final >= TIA_RAIL_COUNTS:
            note = "*** AT TIA RAIL - clamp recovery, not settling"
            n_railed += 1
        elif final >= TIA_NEAR_RAIL_COUNTS:
            note = "near rail"
        elif noise_dominates:
            note = f"*** NOISE ({noise:.0f}) >= 1/3 of the 1% band ({band:.0f}) - t_99% unreliable"
            n_noisy += 1
        elif t99 is not None:
            t99_list.append(t99)
        t99s = f"{t99:.0f} us" if t99 is not None else "no step"
        print(f"{det_names[ch]:>5} {base:>10.1f} {noise:>9.1f} {final:>10.1f} "
              f"{step:>10.1f} {t99s:>10}  {note}")

    if n_noisy:
        print(f"\n[settle] !! {n_noisy}/{N_ADC} channels are too noisy for a valid "
              f"settling measurement.")
        print("[settle]    Seal the enclosure and re-run. Do NOT set T_SETTLE_US "
              "from these numbers.")

    if n_railed:
        print(f"\n[settle] !! {n_railed}/{N_ADC} channels hit the TIA rail "
              f"({TIA_RAIL_COUNTS} counts = {TIA_RAIL_COUNTS * LSB_VOLTS:.3f} V).")
        print("[settle]    Re-run with a lower drive so nothing clamps:")
        print("[settle]      in the serial monitor, 'g1024' then re-run --settle")
        print("[settle]    Only the UNCLAMPED channels give a trustworthy t_99%.")

    if t99_list:
        worst = max(t99_list)
        tau = worst / 4.605                       # single-pole 99% = 4.605 tau
        print(f"\n[settle] worst unclamped t_99% = {worst:.0f} us "
              f"-> implied tau ~ {tau:.0f} us")
        print(f"[settle] recommend T_SETTLE_US >= {int(math.ceil(worst * 1.25 / 500) * 500)} "
              f"(25% margin, rounded to 500 us)")
    print(f"\n[settle] saved -> {path}")


def report_contamination(rejects, good=None, expected=None):
    """Surface zero-read contamination. This was being silently dropped, which
    is how a ramp dataset scaled by 0.40 got as far as a linearity verdict."""
    bad = False
    if rejects:
        print(f"\n[!!] {rejects} all-zero ADC read(s) were discarded during this test.")
        bad = True
    if good is not None and expected and good < expected:
        pct = 100.0 * (expected - good) / expected
        print(f"[!!] only {good}/{expected} samples per block were usable ({pct:.1f}% lost).")
        bad = True
    if bad:
        print("[!!] The ADC link is dropping reads. Results below are NOT trustworthy.")
        print("[!!] Fix the link before using any calibration derived from this run.")
    return bad



CAL_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                        "..", "config", "drive_calibration.json")


# Keys in optode_map.json that a drive calibration actually depends on.
# Everything else in that file is documentation - findings, exclusions, status
# notes - and gets rewritten often. Keying staleness off the file's mtime made
# every documentation edit void a perfectly good calibration, which trains you
# to ignore the warning. That is worse than not having it.
GEOMETRY_KEYS = ("detectors_VBPW34S", "leds_850nm", "leds_740nm", "acquisition")


def geometry_fingerprint(map_path=None):
    """SHA-256 over the geometry-bearing parts of the optode map only.

    Changes to optode positions, ADC/PCA channel assignments, or the minimum
    separation move this hash. Adding a findings block does not.
    """
    map_path = os.path.abspath(map_path or DEFAULT_MAP)
    if not os.path.exists(map_path):
        return None
    with open(map_path, "r", encoding="utf-8") as fh:
        m = json.load(fh)
    geo = {k: m[k] for k in GEOMETRY_KEYS if k in m}
    blob = json.dumps(geo, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(blob.encode()).hexdigest()


def save_calibration(rows, target):
    """Persist the per-source drive table.

    The Arduino holds ledDrive[] in RAM and opening the serial port resets it,
    so without this the calibration cannot survive from one run to the next -
    which makes a multi-session dataset impossible to keep consistent.
    """
    cal = {"created": datetime.now().isoformat(),
           "target_counts": target,
           "rail_counts": TIA_RAIL_COUNTS,
           "geometry_sha256": geometry_fingerprint(),
           "geometry_keys": list(GEOMETRY_KEYS),
           "note": "FROZEN calibration. Re-running --calibrate mid-dataset would "
                   "let the instrument compensate for the anomaly you are trying "
                   "to measure. Load this with --load-cal instead.",
           "drives": [{"index": i, "led": r[0], "pca_ch": r[1], "drive": r[2],
                       "peak_counts": r[3], "peak_det": r[4]}
                      for i, r in enumerate(rows)]}
    os.makedirs(os.path.dirname(os.path.abspath(CAL_PATH)), exist_ok=True)
    with open(CAL_PATH, "w", encoding="utf-8") as fh:
        json.dump(cal, fh, indent=2)
    return CAL_PATH


def load_calibration(ser, path=None):
    """Push a saved drive table to the Arduino and verify every entry landed."""
    path = os.path.abspath(path or CAL_PATH)
    if not os.path.exists(path):
        sys.exit(f"[cal] no saved calibration at {path} - run --calibrate first")
    with open(path, "r", encoding="utf-8") as fh:
        cal = json.load(fh)

    print(f"[cal] loading frozen calibration from {path}")
    print(f"[cal]   created {cal['created']}, target {cal['target_counts']} counts")

    # Refuse to acquire against a calibration older than the optode map.
    # Drives are per-SOURCE, but the level that puts a peak at 60% of rail
    # depends on how much light the DETECTORS collect - so moving detectors
    # invalidates the calibration even though no source changed. Nothing else
    # in the pipeline would notice; you would simply rail or under-drive.
    map_path = os.path.abspath(DEFAULT_MAP)
    now_fp = geometry_fingerprint(map_path)
    was_fp = cal.get("geometry_sha256")

    if was_fp is None:
        # Calibration predates fingerprinting. Fall back to mtime, but say so,
        # because mtime cannot tell a geometry change from a comment.
        if os.path.exists(map_path) and os.path.getmtime(map_path) > os.path.getmtime(path):
            print("\n[cal] *** CANNOT VERIFY CALIBRATION ***")
            print("[cal] This calibration has no geometry fingerprint, so the only")
            print("[cal] check available is the file timestamp - and the map has been")
            print(f"[cal] touched since. map: {datetime.fromtimestamp(os.path.getmtime(map_path))}")
            print(f"[cal]                  cal: {datetime.fromtimestamp(os.path.getmtime(path))}")
            print("[cal] The edit may have been documentation only, but this file")
            print("[cal] cannot prove it.")
            sys.exit("[cal] Re-run --calibrate on the empty sponge before acquiring.")
    elif now_fp != was_fp:
        print("\n[cal] *** STALE CALIBRATION ***")
        print("[cal] The OPTODE GEOMETRY in the map has changed since these drives")
        print("[cal] were measured - optode positions, channel assignments, or the")
        print("[cal] minimum separation. Drives are per-source, but the level that")
        print("[cal] puts a peak at 60% of rail depends on where the detectors are.")
        print(f"[cal]   calibrated against : {was_fp[:16]}")
        print(f"[cal]   map is now         : {now_fp[:16]}")
        sys.exit("[cal] Re-run --calibrate on the empty sponge before acquiring.")
    else:
        print(f"[cal]   geometry verified, fingerprint {now_fp[:16]} unchanged")
    ok = True
    for d in cal["drives"]:
        ser.reset_input_buffer()
        ser.write(f"B{d['index']},{d['drive']}\n".encode())
        got = None
        t_end = time.time() + 2.0
        while time.time() < t_end:
            line = readline(ser)
            if line.startswith("#DRIVE_ONE,"):
                f = line.split(",")
                got = (f[1], int(f[2]))
                break
            if line.startswith("#ERR"):
                print(f"[cal]   arduino refused: {line}")
                break
        if got == (d["led"], d["drive"]):
            print(f"[cal]   {d['led']:>4} -> drive {d['drive']:<5} CONFIRMED")
        else:
            print(f"[cal]   {d['led']:>4} -> drive {d['drive']:<5} *** FAILED (got {got})")
            ok = False
    if not ok:
        sys.exit("[cal] calibration did not load cleanly - do not acquire against it")
    print("[cal] all sources confirmed. Drives are frozen for this run.")
    return cal



# --------------------------------------------------------------------------
# RAW FIRMWARE COMMAND PASS-THROUGH
# --------------------------------------------------------------------------
# Firmware commands ('F0', 'f', 'A', 'v3' ...) travel over the serial link.
# There was no way to send one from the GUI, so typing a firmware command into
# a text field silently became a --tag and produced a normally-named data file
# with no hint that the requested test never ran. This closes that hole.
def raw_command(ser, cmd, quiet_s=3.0, max_s=180.0):
    """Send one firmware command, echo output until the Arduino goes quiet."""
    cmd = cmd.strip()
    if not cmd:
        sys.exit("[cmd] empty command")
    print(f"[cmd] sending {cmd!r}")
    ser.reset_input_buffer()
    ser.write((cmd + "\n").encode())

    t_start = time.time()
    t_last = time.time()
    saw_ack = False
    lines = 0
    while time.time() - t_start < max_s:
        line = readline(ser)
        if line:
            t_last = time.time()
            lines += 1
            print("  " + line)
            if line.startswith("#CMD,"):
                saw_ack = True
            if line.startswith("#ERR"):
                print("[cmd] the firmware rejected that command.")
        elif time.time() - t_last > quiet_s:
            break

    if not saw_ack:
        print(f"[cmd] WARNING: no '#CMD,' acknowledgement came back for {cmd!r}.")
        print("[cmd] Every command since v1.7 acknowledges itself, so either the")
        print("[cmd] firmware is older than that or the command never arrived.")
    elif lines <= 2:
        print(f"[cmd] {cmd!r} was acknowledged but produced no output.")
    return saw_ack


# --------------------------------------------------------------------------
# PREFLIGHT LINK GUARD
# --------------------------------------------------------------------------
# The ADC dropout is intermittent and mains-locked. Four consecutive --link
# runs minutes apart gave 18.7%, 0.2%, 41.8%, 1.3% bad. A single 0.6 s check
# would have PASSED on two of those four, so one round is not a guard - it is
# a coin flip. Several consecutive clean rounds are required.
PREFLIGHT_ROUNDS = 3
PREFLIGHT_MAX_BAD = 0


def preflight_link(ser, rounds=PREFLIGHT_ROUNDS, max_bad=PREFLIGHT_MAX_BAD):
    """Require several consecutive perfect link rounds before acquiring.

    Returns True if clean. Prints a verdict either way. Cheap: ~0.6 s a round.
    """
    print(f"[preflight] link check, {rounds} consecutive rounds must be clean...")
    results = []
    for r in range(rounds):
        ser.reset_input_buffer()
        ser.write(b"Z\n")
        cls = None
        t_end = time.time() + 30.0
        while time.time() < t_end:
            line = readline(ser)
            if not line:
                continue
            if line.startswith("#LINK_CLASS,"):
                f = line.split(",")
                cls = {f[i]: int(f[i + 1]) for i in range(1, len(f) - 1, 2)}
            elif line.startswith("#LINK_END"):
                break
        if cls is None:
            print(f"[preflight]   round {r+1}: NO RESPONSE (firmware older than v2.0?)")
            return False
        n = sum(cls.values())
        bad = cls["all_zero"] + cls["partial_zero"]
        results.append((bad, n))
        flag = "clean" if bad <= max_bad else "FAIL"
        print(f"[preflight]   round {r+1}: {bad}/{n} bad ({bad/n:6.2%})  {flag}")
        if bad > max_bad:
            break

    worst = max(b / n for b, n in results)
    if all(b <= max_bad for b, _ in results):
        print(f"[preflight] PASS - {rounds} clean rounds. Proceeding.")
        return True

    worst_bad = max(b for b, _ in results)
    print(f"\n[preflight] *** BLOCKED: worst round {worst:.2%} bad reads ***")
    print("[preflight] Acquiring now would produce data that looks fine and is not.")

    # Do not assert a 50 Hz cause from a handful of events. Establishing that
    # failures cluster at mains period needs enough of them to see the period;
    # with 2 bad reads out of 600 any pattern claim is noise. Saying "mains-
    # locked" anyway sends you to the charger when the real cause may be a
    # wire you just nudged.
    if worst_bad >= 20:
        print(f"[preflight] {worst_bad} failures in a round is enough to have shown")
        print("[preflight] 50 Hz clustering before. That points at supply or ground,")
        print("[preflight] not a loose connection. Check in this order:")
        print("[preflight]   1. laptop charger UNPLUGGED - run on battery")
        print("[preflight]   2. anything else mains-powered touching the rig")
        print("[preflight]   3. VDRIVE ripple on the AD7606")
    else:
        print(f"[preflight] Only {worst_bad} bad read(s) in the worst round - too few to")
        print("[preflight] tell a mains problem from a mechanical one. Both are live:")
        print("[preflight]   - supply/ground: charger unplugged, nothing mains-powered")
        print("[preflight]     near the rig")
        print("[preflight]   - mechanical: anything moved, bumped or reseated since the")
        print("[preflight]     last clean run, especially the analog ground and the DB15")
        print("[preflight] Run 'Y' (live dropout monitor) and flex each connector. A")
        print("[preflight] number that jumps when you touch something is mechanical.")
    print("[preflight] Then re-run. Use --skip-preflight only to debug, never to")
    print("[preflight] collect a dataset.")
    return False


def calibrate(ser, omap, out_dir):
    """Per-source drive auto-calibration. Binary-searches each source so its
    brightest detector sits at ~60% of the TIA rail."""
    path = os.path.join(out_dir, "drive_calibration.csv")
    print("[cal] auto-calibrating per-source drive (~15 s)...")
    ser.write(b"A\n")
    rows, target = [], None
    t_end = time.time() + 180.0
    while time.time() < t_end:
        line = readline(ser)
        if not line:
            continue
        if line.startswith("#CAL,"):
            f = line.split(",")
            if "target_counts" in f:
                target = int(f[f.index("target_counts") + 1])
        elif line.startswith("C,"):
            f = line.split(",")
            rows.append((f[1], int(f[2]), int(f[3]), int(f[4]), f[5], ",".join(f[6:])))
        elif line.startswith("#CAL_END"):
            break
    if not rows:
        print("[cal] no data (firmware older than v1.9?)")
        return

    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["led", "pca_ch", "drive", "peak_counts", "peak_det", "status"])
        w.writerows(rows)

    print(f"\n[cal] target {target} counts ({target/TIA_RAIL_COUNTS*100:.0f}% of rail)")
    print(f"{'led':>5} {'pca':>4} {'drive':>7} {'peak':>8} {'%rail':>7} {'peak_det':>9}  status")
    drives = []
    for led, ch, drv, peak, pk, st in rows:
        drives.append(drv)
        print(f"{led:>5} {ch:>4} {drv:>7} {peak:>8} {peak/TIA_RAIL_COUNTS*100:>6.0f}% "
              f"{pk:>9}  {st}")

    if drives:
        spread = max(drives) / max(min(drives), 1)
        print(f"\n[cal] drive spread across sources: {min(drives)} to {max(drives)} "
              f"= {spread:.1f}x")
        if spread < 2.0:
            print("[cal] The sources need nearly the same drive, so a single global")
            print(f"[cal] 'g{int(sum(drives)/len(drives))}' would have worked almost as well.")
        else:
            print("[cal] The sources need substantially different drive. A single global")
            print("[cal] value cannot serve them all - per-source drive is the right call.")
    jpath = save_calibration(rows, target)
    print(f"\n[cal] saved -> {path}")
    print(f"[cal] frozen table -> {jpath}")
    print("[cal] From now on use --load-cal, NOT --calibrate. Re-calibrating mid-")
    print("[cal] dataset lets the instrument compensate for the anomaly you are")
    print("[cal] trying to measure: the binary search drives every peak back to")
    print(f"[cal] {target} counts regardless of what is in the sponge.")


def check_channels_distinct(vals, label=""):
    """Eight identical channel readings are not possible from real detectors -
    they sit at different distances from every source and carry different dark
    offsets. Identical values mean the serial readout is not stepping through
    the eight conversion results: it is emitting one value eight times."""
    if len(set(vals)) == 1 and vals[0] != 0:
        print(f"\n[!!] ALL EIGHT CHANNELS READ IDENTICALLY ({vals[0]:g}) {label}")
        print("[!!] Real detectors cannot agree exactly - they have different dark")
        print("[!!] offsets and see different light. The readout is not advancing")
        print("[!!] through the 8 conversion results; it is repeating one value.")
        print("[!!] Suspect the interface-mode strapping on the AD7606 (the pins that")
        print("[!!] select serial vs parallel, and the byte-select line).")
        return False
    return True


def link_forensics(ser, omap):
    """Classify HOW the ADC reads fail, to narrow the physical cause."""
    print("[link] classifying 600 reads...")
    ser.write(b"Z\n")
    cls = pat = perch = None
    t_end = time.time() + 60.0
    while time.time() < t_end:
        line = readline(ser)
        if not line:
            continue
        if line.startswith("#LINK_CLASS,"):
            f = line.split(",");  cls = {f[i]: int(f[i+1]) for i in range(1, len(f)-1, 2)}
        elif line.startswith("#LINK_PATTERN,"):
            f = line.split(",");  pat = {f[i]: int(f[i+1]) for i in range(1, len(f)-1, 2)}
        elif line.startswith("#LINK_PERCH"):
            perch = [x.split("=") for x in line.split(",")[1:]]
        elif line.startswith("#LINK_END"):
            break
    if not cls:
        print("[link] no data (firmware older than v2.0?)")
        return

    n = sum(cls.values())
    print(f"\n[link] {n} reads")
    print(f"  all-zero     : {cls['all_zero']:>4}  ({cls['all_zero']/n*100:5.1f}%)")
    print(f"  partial-zero : {cls['partial_zero']:>4}  ({cls['partial_zero']/n*100:5.1f}%)")
    print(f"  good         : {cls['good']:>4}  ({cls['good']/n*100:5.1f}%)")
    if perch:
        print("  zeros per channel: " + "  ".join(f"{a}={b}" for a, b in perch))

    print()
    if cls["partial_zero"] > cls["all_zero"] * 0.1 and cls["partial_zero"] > 5:
        print("[link] PARTIAL-zero reads are common. The transfer is starting and then")
        print("[link] losing bits, so the link EXISTS but is marginal. Suspect the MISO")
        print("[link] line itself: length, routing, missing ground return.")
    elif cls["all_zero"] > 0:
        print("[link] Failures are ALL-OR-NOTHING - whole transfers produce nothing,")
        print("[link] never a partial one. That is not a marginal signal; it is a line")
        print("[link] that is fully absent when it fails.")
        print("[link] Check, in order: AD7606 VDRIVE supply, DOUTA -> Mega pin 50,")
        print("[link] CS -> pin 53, SCK -> pin 52.")

    if pat:
        bad = cls["all_zero"] + cls["partial_zero"]
        if bad and pat["transitions"] >= 4:
            # Is the failure random, or does it keep time with something?
            # Random Bernoulli failures at rate p give (N-1)*2p(1-p) transitions.
            # Far fewer means the failures are CLUSTERED, and if the clusters
            # repeat at a fixed rate we can name the interferer by its frequency.
            pf = bad / n
            exp_trans = (n - 1) * 2 * pf * (1 - pf)
            runs = pat["transitions"] / 2.0
            dur = n * 0.001                       # the monitor samples at 1 kHz
            freq = runs / dur
            print(f"\n[link] transitions between good and bad: {pat['transitions']}")
            print(f"[link]   expected if purely random at p={pf:.3f}: {exp_trans:.0f}")
            print(f"[link] longest unbroken run of bad reads : {pat['longest_bad_run']}")
            print(f"[link] mean bad run {bad/runs:.1f} reads ({bad/runs:.1f} ms), "
                  f"mean good run {cls['good']/runs:.1f} reads")

            if exp_trans > pat["transitions"] * 2.5:
                print(f"\n[link] Failures are CLUSTERED, not random "
                      f"({exp_trans/pat['transitions']:.1f}x fewer transitions than chance).")
                print(f"[link] They repeat at {freq:.0f} Hz (period {1000/freq:.1f} ms).")
                for f0, label in ((50.0, "MAINS (50 Hz)"), (100.0, "mains 2nd harmonic (100 Hz)"),
                                  (60.0, "MAINS (60 Hz)"), (120.0, "mains 2nd harmonic (120 Hz)")):
                    if abs(freq - f0) / f0 < 0.12:
                        print(f"[link] *** That is {label}. A loose connector cannot keep")
                        print(f"[link]     time with the mains. This is interference or a")
                        print(f"[link]     mains-frequency supply disturbance, NOT a bad wire.")
                        print(f"[link]     Check: laptop charger unplugged? VDRIVE ripple?")
                        print(f"[link]     A line that lost its ground reference in rework?")
                        break
                else:
                    print(f"[link] Not a mains frequency. Look for something else cycling")
                    print(f"[link] at {freq:.0f} Hz - a switching supply, a fan, a PWM source.")
            elif pat["longest_bad_run"] > 20:
                print("\n[link] Long unbroken runs and roughly random spacing -> MECHANICAL.")
                print("[link] A contact is opening and staying open. Reseat and use --monitor.")
            else:
                print("\n[link] Failure spacing is close to random. Consistent with an")
                print("[link] intermittent contact. Try --monitor while pressing each jumper.")


def monitor(ser):
    """Live dropout monitor - reseat wires and watch the number."""
    print("[mon] live dropout monitor. Reseat the SPI jumpers and watch.")
    print("[mon] Ctrl-C to stop.\n")
    ser.write(b"Y\n")
    try:
        while True:
            line = readline(ser)
            if not line:
                continue
            if line.startswith("Y,"):
                f = line.split(",")
                bar = "#" * min(40, int(float(f[4]) / 2.5))
                print(f"  burst {int(f[1]):>4}  {int(f[3]):>4}/{int(f[2])} zeros  "
                      f"{float(f[4]):>6.2f}%  {f[5]:<9} {bar}")
            elif line.startswith("#MONITOR_END"):
                break
    except KeyboardInterrupt:
        ser.write(b"x\n")
        print("\n[mon] stopped")


def spi_stress(ser, out_dir):
    """Dropout rate vs SPI clock and sample rate. Answers 'is 4 MHz too fast?'
    with a measurement rather than a guess."""
    path = os.path.join(out_dir, "spi_stress.csv")
    print("[stress] sweeping SPI clock x sample rate (~5 s)...")
    ser.write(b"S\n")
    rows = []
    t_deadline = time.time() + 90.0
    while time.time() < t_deadline:
        line = readline(ser)
        if not line:
            continue
        if line.startswith("X,"):
            f = line.split(",")
            rows.append((int(f[1]), int(f[2]), int(f[3]), int(f[4]), float(f[5])))
        elif line.startswith("#STRESS_END"):
            break
    if not rows:
        print("[stress] no data (firmware older than v1.6?)")
        return

    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["clock_hz", "interval_us", "reads", "zeros", "pct"])
        w.writerows(rows)

    print(f"\n{'clock':>10} {'interval':>10} {'reads':>7} {'zeros':>7} {'dropout %':>10}")
    for hz, dt, n, z, pct in rows:
        print(f"{hz/1e6:>8.0f}M {dt:>9}us {n:>7} {z:>7} {pct:>10.2f}")

    by_clock = {}
    for hz, dt, n, z, pct in rows:
        by_clock.setdefault(hz, []).append(pct)
    worst = {hz: max(v) for hz, v in by_clock.items()}
    total = sum(z for _, _, _, z, _ in rows)

    print()
    if total == 0:
        print("[stress] No dropouts at any clock or rate. The SPI link is clean -")
        print("[stress] leave the clock at 4 MHz and do not rewire anything.")
        return
    spread = max(worst.values()) - min(worst.values())
    if spread < 0.5:
        print("[stress] Dropout rate is FLAT across 8/4/2/1 MHz.")
        print("[stress] Signal-integrity failures scale with clock speed; this does not.")
        print("[stress] So the clock and the wiring are NOT the cause - look at")
        print("[stress] conversion timing / device readiness (CONVST, BUSY, RESET, supply).")
    else:
        best = min(worst, key=lambda h: worst[h])
        print(f"[stress] Dropout rate DOES fall with clock speed "
              f"({max(worst.values()):.2f}% -> {min(worst.values()):.2f}%).")
        print(f"[stress] That is a signal-integrity signature. Set the clock with "
              f"'k{[8000000,4000000,2000000,1000000].index(best)}' "
              f"({best/1e6:.0f} MHz) and shorten/ground the SPI wiring.")
    print(f"\n[stress] saved -> {path}")


def noise_capture(ser, omap, out_dir):
    """Raw dark time series -> DFT -> name the interferer by its frequency."""
    path = os.path.join(out_dir, "dark_noise_spectrum.csv")
    print("[noise] capturing raw dark time series (all LEDs off)...")
    ser.write(b"n\n")

    rows, dt_us = [], 250.0
    rejects = 0
    t_deadline = time.time() + 60.0
    while time.time() < t_deadline:
        line = readline(ser)
        if not line:
            continue
        if line.startswith("#NOISE,"):
            f = line.split(",")
            if "dt_us" in f:
                dt_us = float(f[f.index("dt_us") + 1])
        elif line.startswith("Q,"):
            v, _ = split_row(line, 2)
            if len(v) == N_ADC:
                rows.append([float(line.split(",")[1])] + v)
        elif line.startswith("#ZERO_REJECTS"):
            rejects = int(line.split(",")[1])
        elif line.startswith("#NOISE_END"):
            break

    if len(rows) < 16:
        print("[noise] no data received (firmware older than v1.3?)")
        return

    det_names = [omap.ch_to_det[c] for c in range(N_ADC)]
    n = len(rows)
    fs = 1e6 / dt_us
    print(f"[noise] {n} samples at {dt_us:.0f} us -> fs = {fs:.0f} Hz, "
          f"resolution {fs/n:.1f} Hz, valid to {fs/2:.0f} Hz")

    # Plain DFT. n is only ~300, so this is instant and avoids a numpy dependency.
    spectra = []
    for ch in range(N_ADC):
        x = [r[1 + ch] for r in rows]
        mean = sum(x) / n
        x = [v - mean for v in x]                       # drop DC
        mags = []
        for k in range(1, n // 2):
            re = sum(x[t] * math.cos(2 * math.pi * k * t / n) for t in range(n))
            im = sum(x[t] * math.sin(2 * math.pi * k * t / n) for t in range(n))
            mags.append((k * fs / n, 2.0 * math.hypot(re, im) / n))
        spectra.append(mags)

    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["freq_hz"] + [f"{d}_amp_counts" for d in det_names])
        for i in range(len(spectra[0])):
            w.writerow([f"{spectra[0][i][0]:.1f}"]
                       + [f"{spectra[c][i][1]:.3f}" for c in range(N_ADC)])

    report_contamination(rejects)
    print(f"\n[noise] dominant components per channel")
    print(f"{'det':>5} {'rms_cnt':>9}   top 3 peaks (Hz @ counts)")
    peak_freqs = []
    for ch in range(N_ADC):
        x = [r[1 + ch] for r in rows]
        mean = sum(x) / n
        rms = math.sqrt(sum((v - mean) ** 2 for v in x) / n)
        top = sorted(spectra[ch], key=lambda p: -p[1])[:3]
        peak_freqs.append(top[0][0])
        cells = "  ".join(f"{f:>6.0f} Hz @ {a:>7.1f}" for f, a in top)
        print(f"{det_names[ch]:>5} {rms:>9.2f}   {cells}")

    dom = sorted(peak_freqs)[len(peak_freqs) // 2]      # median dominant peak
    bin1 = fs / n
    print(f"\n[noise] median dominant frequency across channels: {dom:.0f} Hz")

    # Mains rarely lands on a bin centre. At fs/n = 13.3 Hz bins, 50 Hz sits at
    # k = 3.75 and leaks into both bin 3 (40 Hz) and bin 4 (53 Hz) - so a pair of
    # peaks straddling 50 is one component, not two.
    near50 = [f for f in peak_freqs if 35 <= f <= 70]
    if len(near50) >= N_ADC // 2:
        print(f"[noise] NOTE: {len(near50)}/{N_ADC} channels peak between 35 and 70 Hz. "
              f"With {bin1:.1f} Hz bins,")
        print(f"[noise]       50 Hz falls at k=3.75 and leaks into both neighbours - "
              f"the 40 Hz and")
        print(f"[noise]       53 Hz peaks are one 50 Hz component. A 100 ms acquisition "
              f"window is")
        print(f"[noise]       exactly 5 mains periods, so normal frames already null it.")

    if dom <= bin1 * 1.5:
        print(f"[noise] -> bin 1 ({bin1:.1f} Hz) is the lowest resolvable frequency in a "
              f"{n * dt_us / 1000:.0f} ms")
        print("[noise]    capture. It catches ANY slow trend and cannot tell 0.1 Hz from "
              f"{bin1:.0f} Hz.")
        print("[noise]    Use --dark for drift: 20 blocks over ~2 s is the right timescale.")
    elif 90 <= dom <= 130:
        print("[noise] -> ~100 Hz: mains-driven room lighting is still reaching the detectors.")
        print("[noise]    A 100 ms window should already null this, so the leak is large")
        print("[noise]    enough to matter even after rejection. Seal it.")
    elif 40 <= dom <= 70:
        print("[noise] -> ~50 Hz: mains pickup. Could be electrical (ground loop) rather")
        print("[noise]    than optical - check whether it changes when you cover the box.")
    else:
        print(f"[noise] -> {dom:.0f} Hz: most likely a PWM-dimmed LED lamp, or a switching")
        print("[noise]    supply. Not mains-locked, so the 100 ms window does not reject it.")
        print("[noise]    Turn off nearby dimmable lighting and re-run.")
    print(f"\n[noise] saved -> {path}")
    print("[noise] Decisive test: run this twice, once with the room lights off.")
    print("[noise] If the peak disappears it is optical; if it survives it is electrical.")


def drive_ramp(ser, omap, out_dir, led_index):
    """Step one LED through 16 drive levels: locates the TIA rail per channel,
    checks that PWM duty maps linearly onto detected signal, and gives you the
    drive setting each source needs for Strategy C."""
    path = os.path.join(out_dir, f"drive_ramp_led{led_index}.csv")
    print(f"[ramp] stepping LED index {led_index} through 16 drive levels...")
    ser.write(f"v{led_index}\n".encode())

    rows, dark, led_name, nm = [], None, "?", "?"
    rejects = 0
    good_counts, zero_counts, nsamp = [], [], None
    t_deadline = time.time() + 120.0
    while time.time() < t_deadline:
        line = readline(ser)
        if not line:
            continue
        if line.startswith("#RAMP,"):
            f = line.split(",")
            led_name, nm = f[1], f[2]
            if "nsamp" in f:
                nsamp = float(f[f.index("nsamp") + 1])
        elif line.startswith("D,"):                 # dark reference row
            dark, m = split_row(line, 2)
            good_counts.append(m.get("good"))
            zero_counts.append(m.get("zeros"))
        elif line.startswith("R,"):
            v, m = split_row(line, 2)
            if len(v) == N_ADC:
                rows.append([float(line.split(",")[1])] + v)
                good_counts.append(m.get("good"))
                zero_counts.append(m.get("zeros"))
        elif line.startswith("#ZERO_REJECTS"):
            rejects = int(line.split(",")[1])
        elif line.startswith("#RAMP_END"):
            break

    if not rows:
        print("[ramp] no data received")
        return
    if dark is None:
        print("[ramp] no dark reference row - firmware older than v1.2?")
        dark = [0.0] * N_ADC

    det_names = [omap.ch_to_det[c] for c in range(N_ADC)]
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["led", led_name, "nm", nm, "rail_counts", TIA_RAIL_COUNTS])
        w.writerow(["drive"] + [f"{d}_abs_counts" for d in det_names]
                             + [f"{d}_signal_counts" for d in det_names])
        w.writerow([0] + [f"{v:.2f}" for v in dark] + [0.0] * N_ADC)
        for r in rows:
            w.writerow([r[0]] + [f"{r[1 + c]:.2f}" for c in range(N_ADC)]
                              + [f"{r[1 + c] - dark[c]:.2f}" for c in range(N_ADC)])

    gs = [g for g in good_counts if g is not None]
    contaminated = report_contamination(rejects, min(gs) if gs else None, nsamp)
    print(f"\n[ramp] LED {led_name} ({nm} nm) - ABSOLUTE counts vs PWM drive")
    print(f"[ramp] dark reference: " + " ".join(f"{v:.0f}" for v in dark))
    print("drive " + "".join(f"{d:>10}" for d in det_names))
    for r in rows:
        cells = "".join(
            f"{'RAIL':>10}" if r[1 + c] >= TIA_RAIL_COUNTS else f"{r[1 + c]:>10.1f}"
            for c in range(N_ADC))
        print(f"{int(r[0]):>5} {cells}")

    # Linearity: signal (absolute minus dark) should be proportional to duty.
    # The clamp test MUST be on the absolute level, not on the signal - that was
    # the v1.1 bug. A signal of 9425 sitting on 11987 counts of dark is exactly
    # at the 21400 rail, but looks perfectly healthy on its own.
    print(f"\n[ramp] linearity check (points below the rail only, "
          f"expect signal/drive to be constant):")
    print(f"{'det':>5} {'pts':>5} {'max_drive_ok':>13} {'lin_dev_%':>10}  suggestion")
    # Gate the points before judging linearity. Two failure modes otherwise:
    # low drives where the signal is tens of counts and the dark drift swamps it
    # (this alone produced a "255%" deviation on a channel whose low-drive
    # signals were NEGATIVE), and high drives where the amplifier is already
    # compressing well below the hard clamp.
    MIN_SIGNAL = 500                      # counts, comfortably above dark drift
    MAX_LEVEL = 0.70 * TIA_RAIL_COUNTS    # compression starts before the rail
    for c in range(N_ADC):
        pts = [(r[0], r[1 + c] - dark[c]) for r in rows
               if r[1 + c] <= MAX_LEVEL and r[1 + c] - dark[c] >= MIN_SIGNAL]
        if len(pts) < 3:
            print(f"{det_names[c]:>5} {len(pts):>5} {'-':>13} {'-':>10}  "
                  f"too few points in the valid window")
            continue
        ratios = [v / d for d, v in pts]
        mean_r = sum(ratios) / len(ratios)
        dev = max(abs(x - mean_r) for x in ratios) / mean_r * 100
        max_ok = max(d for d, _ in pts)
        # drive that would put this channel at ~60% of the rail, above the dark
        target = TIA_RAIL_COUNTS * 0.6 - dark[c]
        suggest = max(1, min(4096, int(target / mean_r))) if mean_r > 0 else 4096
        print(f"{det_names[c]:>5} {len(pts):>5} {int(max_ok):>13} {dev:>10.1f}  "
              f"drive~{suggest} for 60% of rail")

    print(f"\n[ramp] saved -> {path}")
    if contaminated:
        print("\n[ramp] *** LINEARITY VERDICT SUPPRESSED - the block means above are")
        print("[ramp]     diluted by discarded reads and the deviation figures are")
        print("[ramp]     dominated by that, not by PWM behaviour. Re-run when clean.")
        return
    print(f"[ramp] Deviation is measured only over signals >= {MIN_SIGNAL} counts and")
    print(f"[ramp] levels <= {MAX_LEVEL:.0f} counts (70% of rail).")
    print("[ramp]   under ~5%  : duty scaling is proportional, use it directly")
    print("[ramp]   5-20%      : usable, but store this curve and interpolate rather")
    print("[ramp]                than assuming signal is proportional to drive")
    print("[ramp]   over ~20%  : stay on full-ON and scale with integration length")
    print("[ramp] Note: high dark counts shrink every channel's usable span.")


def dark_test(ser, omap, out_dir):
    """Characterise offset and noise floor with every LED off."""
    path = os.path.join(out_dir, "dark_noise.csv")
    print("[dark] running dark / noise-floor test...")
    ser.write(b"d\n")

    rows, wrows = [], []
    rejects = 0
    good_counts, zero_counts, nsamp = [], [], None
    t_deadline = time.time() + 60.0
    while time.time() < t_deadline:
        line = readline(ser)
        if not line:
            continue
        if line.startswith("#DARK,"):
            f = line.split(",")
            if "nsamp" in f:
                nsamp = float(f[f.index("nsamp") + 1])
        elif line.startswith("K,"):
            v, m = split_row(line, 2)
            if len(v) == N_ADC:
                rows.append(v)
                good_counts.append(m.get("good"))
                zero_counts.append(m.get("zeros"))
        elif line.startswith("W,"):                 # within-block std (v1.3+)
            v, _ = split_row(line, 2)
            if len(v) == N_ADC:
                wrows.append(v)
        elif line.startswith("#ZERO_REJECTS"):
            rejects = int(line.split(",")[1])
        elif line.startswith("#DARK_END"):
            break

    if not rows:
        print("[dark] no data received")
        return

    det_names = [omap.ch_to_det[c] for c in range(N_ADC)]
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["block"] + [f"{d}_mean_counts" for d in det_names]
                             + [f"{d}_within_std" for d in det_names])
        for i, r in enumerate(rows):
            wr = wrows[i] if i < len(wrows) else [""] * N_ADC
            w.writerow([i] + r + list(wr))

    # Acceptance targets for a sealed enclosure.
    TARGET_MEAN, TARGET_STD = 1000.0, 10.0

    gs = [g for g in good_counts if g is not None]
    contaminated = report_contamination(rejects, min(gs) if gs else None, nsamp)
    if zero_counts and any(z for z in zero_counts if z):
        print(f"[dark] zeros discarded per block: "
              f"{[int(z) for z in zero_counts if z is not None]}")
    print(f"\n[dark] {len(rows)} blocks, all LEDs off")
    print(f"{'det':>5} {'mean_cnt':>10} {'std_cnt':>9} {'mean_mV':>9} {'std_uV':>9} "
          f"{'p-p_cnt':>9} {'%of rail':>9} {'headroom':>9}  verdict")
    worst_mean = worst_std = 0.0
    for ch in range(N_ADC):
        col = [r[ch] for r in rows]
        mean = sum(col) / len(col)
        var = sum((v - mean) ** 2 for v in col) / max(len(col) - 1, 1)
        std = math.sqrt(var)
        worst_mean, worst_std = max(worst_mean, mean), max(worst_std, std)
        head = TIA_RAIL_COUNTS - mean
        # The verdict is about NOISE only. A large mean is the shared TIA
        # operating point, which dark-subtraction removes exactly; it costs
        # headroom, not accuracy. Excess above the common floor is judged
        # separately below, since only that part can be light.
        verdict = "ok" if std <= TARGET_STD else "FAIL noise"
        print(f"{det_names[ch]:>5} {mean:>10.2f} {std:>9.3f} "
              f"{mean * LSB_VOLTS * 1000:>9.3f} {std * LSB_VOLTS * 1e6:>9.1f} "
              f"{max(col) - min(col):>9.2f} {mean / TIA_RAIL_COUNTS * 100:>8.1f}% "
              f"{head:>9.0f}  {verdict}")

    # Fast noise (inside a block) vs slow noise (between blocks). Flicker shows
    # up inside a block; drift only shows up between them. And a coefficient of
    # variation that is the same on every channel means the noise scales with
    # the light level - i.e. a flickering source, not electronics.
    if wrows:
        n_avg_block = int(nsamp) if nsamp else 100
        print(f"\n[dark] fast vs slow noise (ratio should be ~sqrt(n) for white noise;"
              f"\n[dark]  much larger means periodic interference cancelled by the window)")
        print(f"{'det':>5} {'within_sd':>10} {'between_sd':>11} {'ratio':>8} "
              f"{'CV %':>7}  interpretation")
        cvs = []
        for ch in range(N_ADC):
            col = [r[ch] for r in rows]
            mean = sum(col) / len(col)
            var = sum((v - mean) ** 2 for v in col) / max(len(col) - 1, 1)
            between = math.sqrt(var)
            within = sum(w[ch] for w in wrows) / len(wrows)
            cv = between / mean * 100 if mean else 0.0
            cvs.append(cv)
            # For pure white noise, averaging n samples divides the spread by
            # sqrt(n), so within/between should equal sqrt(n). Comparing the two
            # directly - as this used to - always reads as "flicker".
            expect = math.sqrt(n_avg_block)
            ratio_ok = within / between if between else float("inf")
            # Only 20 blocks, so between_sd carries roughly 16% standard error
            # and the ratio is correspondingly noisy. Flag drift only when it is
            # unambiguous - a factor of 3 below sqrt(n), not a factor of 2.
            if ratio_ok > expect * 2.0:
                # Independent noise averages down by exactly sqrt(n) and no more.
                # A larger ratio means the noise is PERIODIC and the integration
                # window spans whole cycles of it, nulling it. That is not a
                # clean signal - it is a large interferer you happen to be
                # cancelling, and it will reappear the moment the window or the
                # interferer's frequency drifts.
                interp = (f"PERIODIC noise being nulled by the window "
                          f"(within={within:.0f} cnt is the real amplitude)")
            elif ratio_ok > expect / 3.0:
                interp = f"consistent with white noise (sqrt(n)={expect:.0f})"
            else:
                interp = "EXCESS LOW-FREQUENCY DRIFT"
            print(f"{det_names[ch]:>5} {within:>10.2f} {between:>11.2f} {ratio_ok:>8.2f} "
                  f"{cv:>7.2f}  {interp}")
        spread = max(cvs) - min(cvs)
        if contaminated:
            print("\n[dark] (noise-to-level analysis skipped: discarded reads scale "
                  "every channel identically\n[dark]  and would fake a "
                  "multiplicative-noise signature)")
        elif spread < 0.2 and max(cvs) > 0.1:
            print(f"\n[dark] Every channel shares the same {sum(cvs)/len(cvs):.2f}% "
                  f"noise-to-level ratio (spread {spread:.2f} pp).")
            print("[dark] That is MULTIPLICATIVE noise - it scales with the light level,")
            print("[dark] so it is a flickering light source, not converter or TIA noise.")
            print("[dark] Run --noise to identify it by frequency.")

    # The common floor shared by every channel is the TIA's DC operating point:
    # a fixed offset that dark-subtraction removes. Only the EXCESS above that
    # floor varies with position, and only that part can be light.
    means = [sum(r[ch] for r in rows) / len(rows) for ch in range(N_ADC)]
    floor = min(means)
    excess = max(m - floor for m in means)
    print(f"\n[dark] common floor across all 8 channels : {floor:.0f} counts "
          f"({floor * LSB_VOLTS:.3f} V)")
    print(f"[dark]   -> a shared DC offset is the TIA operating point, not light.")
    print(f"[dark]      It costs headroom but dark-subtraction removes it exactly.")
    print(f"[dark] largest excess above that floor    : {excess:.0f} counts "
          f"({excess / floor * 100:.1f}%)")
    print(f"[dark]   -> only this part can be residual light. "
          f"{'OK' if excess / floor < 0.01 else 'worth chasing'} (under ~1% is fine)")
    print(f"[dark] usable span above the floor        : "
          f"{TIA_RAIL_COUNTS - max(means):.0f} counts")
    print(f"\n[dark] noise target for a sealed enclosure: std < {TARGET_STD:.0f} counts")
    print(f"[dark] worst channel: mean {worst_mean:.1f}, std {worst_std:.2f}")
    if worst_std <= TARGET_STD:
        usable = (TIA_RAIL_COUNTS - max(means)) / (3 * max(worst_std, 1e-9))
        print(f"[dark] PASS - enclosure is light-tight enough.")
        print(f"[dark] usable dynamic range now {usable:,.0f}x "
              f"= {math.log2(usable):.1f} bits (rail / 3 sigma).")
        print(f"[dark] Next: re-run --settle (the earlier numbers were noise) then --ramp.")
    else:
        print(f"[dark] Noise floor still above target ({worst_std:.2f} > {TARGET_STD:.0f}).")
        print(f"[dark] Check seams, the USB cable entry, and any indicator LEDs "
              f"inside the box.")
    print(f"\n[dark] saved -> {path}")
    print("[dark] std here is your per-pair noise floor. Any signal below ~3x this "
          "value is not measurable.")


# --------------------------------------------------------------------------
# main
# --------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description="SpongeNet NIRS data logger")
    ap.add_argument("--port", help="serial port (auto-detected if omitted)")
    ap.add_argument("--baud", type=int, default=115200)
    ap.add_argument("--map", default=DEFAULT_MAP, help="path to optode_map.json")
    ap.add_argument("--out", default="data", help="output directory")
    ap.add_argument("--frames", type=int, default=1, help="number of frames (0 = until Ctrl-C)")
    ap.add_argument("--continuous", action="store_true", help="same as --frames 0")
    ap.add_argument("--tag", default="", help="label appended to the filename, e.g. no_tumor")
    ap.add_argument("--quiet", action="store_true", help="suppress the per-frame grid")
    ap.add_argument("--raw", action="store_true", help="also save the raw serial log")
    ap.add_argument("--settle", action="store_true", help="run the TIA settling-time capture")
    ap.add_argument("--settle-led", type=int, default=0, help="LED index for --settle (0 = D32)")
    ap.add_argument("--dark", action="store_true", help="run the dark / noise-floor test")
    ap.add_argument("--noise", action="store_true", help="raw dark capture + FFT to identify the interferer")
    ap.add_argument("--stress", action="store_true", help="SPI dropout rate vs clock and sample rate")
    ap.add_argument("--monitor", action="store_true", help="live dropout monitor while reseating wires")
    ap.add_argument("--link", action="store_true", help="classify HOW the ADC reads fail")
    ap.add_argument("--skip-preflight", action="store_true",
                    help="skip the mandatory link check before calibrate/acquire (debug only)")
    ap.add_argument("--calibrate", action="store_true", help="auto-calibrate per-source drive (ONCE, on the empty sponge)")
    ap.add_argument("--load-cal", nargs="?", const=True, default=None,
                    help="load the frozen drive table before acquiring (use this for every dataset run)")
    ap.add_argument("--ramp", action="store_true", help="drive ramp: find the TIA rail and check PWM linearity")
    ap.add_argument("--ramp-led", type=int, default=0, help="LED index for --ramp (0 = D32)")
    ap.add_argument("--drive", type=int, help="set the drive level for all LEDs (0..4096) before acquiring")
    ap.add_argument("--cmd", metavar="STR",
                    help="send one raw firmware command and print everything it says, "
                         "e.g. --cmd F0 for the drive sweep or --cmd f to report the PWM "
                         "state. Firmware commands are NOT filenames or tags - without "
                         "this they never reach the Arduino.")
    ap.add_argument("--list", action="store_true", help="list serial ports and exit")
    args = ap.parse_args()

    if args.list:
        for p in list_ports.comports():
            print(f"{p.device:<12} {p.description}")
        return

    omap = OptodeMap(os.path.abspath(args.map))
    print(f"[map] {omap.summary()}")
    if omap.dead_ch:
        wl = omap.status.get("working_wavelengths_nm", [])
        print(f"[map] VERIFIED {'/'.join(str(w) for w in wl)} nm only - "
              f"PCA channels {omap.dead_ch} drive nothing.")
        print(f"[map] All 740 nm LEDs are dark. Single-wavelength system until repaired.")

    os.makedirs(args.out, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    tag = f"_{args.tag}" if args.tag else ""

    ser = open_serial(pick_port(args.port), args.baud)
    time.sleep(0.3)
    ser.reset_input_buffer()

    try:
        if args.drive is not None:
            # Do NOT assume the command landed. Firmware <= v1.6 raced on the
            # argument bytes and could apply nothing while the host cheerfully
            # printed a confirmation. Wait for the Arduino to echo it back.
            want = max(0, min(4096, args.drive))
            ser.reset_input_buffer()
            ser.write(f"g{want}\n".encode())
            got = None
            t_end = time.time() + 3.0
            while time.time() < t_end:
                line = readline(ser)
                if line.startswith("#DRIVE_ALL,"):
                    got = int(line.split(",")[1])
                    break
                if line.startswith("#ERR"):
                    print(f"[drive] arduino refused: {line}")
                    break
            if got == want:
                print(f"[drive] all LEDs set to {got} - CONFIRMED by the Arduino"
                      f"{' (full-ON, no PWM)' if got >= 4096 else ''}")
            else:
                sys.exit(f"[drive] FAILED: asked for {want}, Arduino confirmed {got}. "
                         f"Firmware older than v1.7 raced on the argument bytes - "
                         f"reflash before trusting any drive-dependent measurement.")
            ser.reset_input_buffer()

        if args.cmd:
            raw_command(ser, args.cmd)
            return
        if args.settle:
            settling_test(ser, omap, args.out, args.settle_led)
            return
        if args.ramp:
            drive_ramp(ser, omap, args.out, args.ramp_led)
            return
        if args.dark:
            dark_test(ser, omap, args.out)
            return
        if args.noise:
            noise_capture(ser, omap, args.out)
            return
        if args.link:
            link_forensics(ser, omap)
            return
        if args.monitor:
            monitor(ser)
            return
        if args.stress:
            spi_stress(ser, args.out)
            return
        cal_used = None
        needs_link = args.calibrate or args.frames or args.continuous or args.load_cal
        if needs_link and not args.skip_preflight:
            if not preflight_link(ser):
                sys.exit("[preflight] aborted - link not clean")

        if args.calibrate:
            calibrate(ser, omap, args.out)
            cal_used = "freshly calibrated"
            if not (args.frames or args.continuous):
                return
        elif args.load_cal is not None:
            c = load_calibration(ser, None if args.load_cal is True else args.load_cal)
            cal_used = f"frozen table created {c['created']}"

        csv_path = os.path.join(args.out, f"spongenet_{stamp}{tag}.csv")
        writer = FrameWriter(csv_path, omap)
        raw_log = open(os.path.join(args.out, f"raw_{stamp}{tag}.log"), "w",
                       encoding="utf-8") if args.raw else None

        n = 0 if args.continuous else args.frames
        print(f"[run] acquiring {'until Ctrl-C' if n == 0 else f'{n} frame(s)'} "
              f"-> {csv_path}")
        done = acquire(ser, omap, writer, n, args.quiet, raw_log)

        writer.close()
        if raw_log:
            raw_log.close()

        # session metadata next to the data, so a CSV is never orphaned
        meta = {
            "created": datetime.now().isoformat(),
            "frames": done,
            "rows": writer.rows_written,
            "tag": args.tag,
            "port": ser.port,
            "baud": args.baud,
            "optode_map": os.path.abspath(args.map),
            "adc": {"bits": ADC_BITS, "range_v": ADC_VREF,
                    "lsb_volts": LSB_VOLTS, "oversampling": "OS=000 (hardware OS unavailable)"},
            "tia_rail_counts": TIA_RAIL_COUNTS,
            "tia_rail_volts": TIA_RAIL_COUNTS * LSB_VOLTS,
            "adc_range_used_fraction": USABLE_FRACTION,
            "railed_readings": writer.n_railed,
            "led_drive": args.drive if args.drive is not None else 4096,
            "min_valid_separation_mm": MIN_VALID_SEPARATION_MM,
            "strategy": "A - sequential TDM, paired dark frames, software averaging",
            "calibration": cal_used or "none - all sources at default full-ON",
        }
        with open(csv_path.replace(".csv", "_meta.json"), "w", encoding="utf-8") as fh:
            json.dump(meta, fh, indent=2)

        print(f"\n[done] {done} frame(s), {writer.rows_written} rows -> {csv_path}")
    finally:
        try:
            ser.write(b"x\n")
            time.sleep(0.1)
        except Exception:
            pass
        ser.close()


if __name__ == "__main__":
    main()
