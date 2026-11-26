"""
simulate_frames.py

Makes fake telescope images (a colour-sensor star field with a planet transit,
passing haze, and pointing drift) so you can test photometry.py before you
own a Dwarf 3.

    py -3.12 simulate_frames.py                 # writes ./sim_frames/*.fits
    py -3.12 photometry.py sim_frames --preview
    py -3.12 photometry.py sim_frames --star X Y --comp X Y --comp X Y

The hidden truth: a 1.5% transit, 3 hours long, in the middle of a 6-hour run.
"""
import argparse
import os
from datetime import datetime, timedelta, timezone

import numpy as np

H, W = 300, 400                 # raw sensor size (real Dwarf 3 is much bigger)
SIGMA = 3.5                     # star blur in raw pixels
# name: (x, y, brightness) in raw-pixel coordinates; the first is the target
STARS = [(240, 170, 2.0e6), (110, 90, 2.4e6), (320, 230, 1.7e6),
         (90, 220, 0.9e6), (300, 60, 0.5e6)]
BAYER = {"R": 0.6, "G": 1.0, "B": 0.5}   # relative sensitivity per colour
HOURS, CADENCE_S = 6.0, 30.0
TRANSIT_DEPTH, TRANSIT_HOURS = 0.015, 3.0


def transit_factor(hours):
    """1 outside transit, 1-depth inside (simple box with soft edges)."""
    centre = HOURS / 2
    half = TRANSIT_HOURS / 2
    ingress = 0.2
    x = np.abs(hours - centre)
    if x >= half:
        return 1.0
    if x > half - ingress:
        return 1 - TRANSIT_DEPTH * (half - x) / ingress
    return 1 - TRANSIT_DEPTH


def make_frame(hours, rng, pattern="RGGB"):
    """One raw Bayer image at time `hours` after the start."""
    yy, xx = np.mgrid[0:H, 0:W]
    drift_x = 0.8 * hours + rng.normal(0, 0.15)            # slow drift + jitter
    drift_y = -0.5 * hours + rng.normal(0, 0.15)
    haze = 1 - 0.05 * np.exp(-0.5 * ((hours - 1.5) / 0.4) ** 2)   # thin cloud passes
    scene = np.zeros((H, W))
    for i, (sx, sy, flux) in enumerate(STARS):
        f = flux * haze * (transit_factor(hours) if i == 0 else 1.0)
        scene += f / (2 * np.pi * SIGMA ** 2) * np.exp(
            -((xx - sx - drift_x) ** 2 + (yy - sy - drift_y) ** 2) / (2 * SIGMA ** 2))
    gain = np.zeros((H, W))
    for (r, c), colour in {(0, 0): pattern[0], (0, 1): pattern[1],
                           (1, 0): pattern[2], (1, 1): pattern[3]}.items():
        gain[r::2, c::2] = BAYER[colour]
    img = scene * gain + 800                                # sky level
    img = rng.poisson(np.clip(img, 0, None)) + rng.normal(0, 15, img.shape)
    return np.clip(img, 0, 65535).astype(np.uint16)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="sim_frames")
    ap.add_argument("--seed", type=int, default=7)
    args = ap.parse_args()
    from astropy.io import fits

    os.makedirs(args.out, exist_ok=True)
    rng = np.random.default_rng(args.seed)
    start = datetime(2026, 12, 1, 20, 0, 0, tzinfo=timezone.utc)
    n = int(HOURS * 3600 / CADENCE_S)
    for k in range(n):
        hours = k * CADENCE_S / 3600
        hdu = fits.PrimaryHDU(make_frame(hours, rng))
        t = start + timedelta(seconds=k * CADENCE_S)
        hdu.header["DATE-OBS"] = t.strftime("%Y-%m-%dT%H:%M:%S.%f")
        hdu.header["EXPTIME"] = 10.0
        hdu.writeto(os.path.join(args.out, f"frame_{k:04d}.fits"), overwrite=True)
    print(f"Wrote {n} frames to {args.out}/")
    print("Hidden truth: target is the star near raw (240,170), i.e. green (120, 85).")


if __name__ == "__main__":
    main()
