"""
photometry.py  -  Step 2 of the Exoplanet Project

Turns a folder of telescope images (FITS) into a light curve.

For every image it:
  1. extracts the green part of the colour sensor,
  2. finds your target star and comparison stars (re-centring each frame,
     because the telescope drifts),
  3. measures each star's brightness with aperture photometry,
  4. divides the target by the comparison stars (this cancels haze and
     thin cloud, which dim every star together),
  5. saves a CSV and a plot.

Usage
-----
    # 1. Look at the first image and list the brightest stars
    py -3.12 photometry.py my_frames --preview

    # 2. Pick the target and 2-3 comparison stars from that list
    py -3.12 photometry.py my_frames --star 210 140 --comp 80 60 --comp 330 220

The x, y numbers always refer to the GREEN image shown by --preview
(half the size of the raw image), not the raw sensor.
"""
import argparse
import csv
import glob
import os
from datetime import datetime, timezone

import numpy as np
import matplotlib.pyplot as plt
from scipy.ndimage import gaussian_filter, maximum_filter


# ----------------------------------------------------------------------------
# Image handling
# ----------------------------------------------------------------------------
def green_channel(img, pattern="RGGB"):
    """Average the two green pixels in every 2x2 block of a Bayer sensor.

    Returns an image half the width and height of the raw one.
    pattern = the colours of the top-left 2x2 block, read row by row
    (RGGB, GRBG, GBRG, BGGR), or "NONE" to leave the image as is.
    """
    img = img.astype(float)
    if pattern.upper() == "NONE":
        return img
    pat = pattern.upper()
    h, w = img.shape
    img = img[: h - h % 2, : w - w % 2]
    layout = {(0, 0): pat[0], (0, 1): pat[1], (1, 0): pat[2], (1, 1): pat[3]}
    greens = [pos for pos, colour in layout.items() if colour == "G"]
    return np.mean([img[r::2, c::2] for r, c in greens], axis=0)


def find_stars(img, n=10, edge=20):
    """Return the n brightest isolated stars as (x, y, peak)."""
    smooth = gaussian_filter(img, 1.5)
    bkg = np.median(smooth)
    noise = 1.4826 * np.median(np.abs(smooth - bkg))
    is_peak = (smooth == maximum_filter(smooth, size=15)) & (smooth > bkg + 8 * noise)
    ys, xs = np.nonzero(is_peak)
    h, w = img.shape
    keep = (xs > edge) & (xs < w - edge) & (ys > edge) & (ys < h - edge)
    xs, ys = xs[keep], ys[keep]
    order = np.argsort(smooth[ys, xs])[::-1][:n]
    return [(int(xs[i]), int(ys[i]), float(img[ys[i], xs[i]])) for i in order]


def centroid(img, x, y, box=10, iters=5):
    """Refine a star position by taking the flux-weighted centre in a box."""
    h, w = img.shape
    for _ in range(iters):
        x0, y0 = int(round(x)), int(round(y))
        xs = slice(max(x0 - box, 0), min(x0 + box + 1, w))
        ys = slice(max(y0 - box, 0), min(y0 + box + 1, h))
        sub = img[ys, xs]
        sub = np.clip(sub - np.median(sub), 0, None)
        total = sub.sum()
        if total <= 0:
            break
        yy, xx = np.mgrid[ys, xs]
        x = (sub * xx).sum() / total
        y = (sub * yy).sum() / total
    return x, y


def aperture_flux(img, x, y, r, r_in, r_out):
    """Sum the light inside a circle of radius r, minus the sky level
    measured in a ring between r_in and r_out."""
    h, w = img.shape
    pad = int(np.ceil(r_out)) + 2
    x0, y0 = int(round(x)), int(round(y))
    xs = slice(max(x0 - pad, 0), min(x0 + pad + 1, w))
    ys = slice(max(y0 - pad, 0), min(y0 + pad + 1, h))
    yy, xx = np.mgrid[ys, xs]
    d = np.hypot(xx - x, yy - y)
    sub = img[ys, xs]
    sky = np.median(sub[(d >= r_in) & (d <= r_out)])
    return float((sub[d <= r] - sky).sum()), float(sky)


# ----------------------------------------------------------------------------
# Core pipeline (works on plain arrays, so it can be tested without FITS files)
# ----------------------------------------------------------------------------
def process_frames(frames, target_xy, comp_xys, pattern="RGGB",
                   r=6.0, r_in=10.0, r_out=16.0, max_jump=4.0):
    """frames: iterable of (time_jd, raw_2d_array).

    Returns a dict of numpy arrays. Positions are tracked frame to frame.
    """
    stars = [target_xy] + list(comp_xys)
    pos = [tuple(map(float, s)) for s in stars]
    rows = []
    for k, (t, raw) in enumerate(frames):
        g = green_channel(raw, pattern)
        fluxes, skies, new_pos, lost = [], [], [], False
        for (px, py) in pos:
            cx, cy = centroid(g, px, py)
            if np.hypot(cx - px, cy - py) > max_jump:
                lost = True  # star jumped: probably a bad frame or lost lock
            f, s = aperture_flux(g, cx, cy, r, r_in, r_out)
            fluxes.append(f)
            skies.append(s)
            new_pos.append((cx, cy))
        if lost:
            print(f"  warning: frame {k} - a star moved more than {max_jump} px; "
                  "frame skipped")
            continue
        pos = new_pos
        rows.append([t, *fluxes, *pos[0], skies[0]])
    a = np.array(rows, dtype=float)
    n_comp = len(comp_xys)
    target = a[:, 1]
    comp = a[:, 2:2 + n_comp].sum(axis=1)
    rel = target / comp
    return dict(time=a[:, 0], target=target, comp=comp,
                rel=rel / np.median(rel),
                x=a[:, 1 + 1 + n_comp], y=a[:, 2 + 1 + n_comp],
                sky=a[:, -1])


# ----------------------------------------------------------------------------
# FITS reading
# ----------------------------------------------------------------------------
def to_jd(date_obs, exptime_s=0.0, offset_s=0.0):
    """ISO date string -> Julian Date at MID-exposure, plus a manual offset."""
    dt = datetime.fromisoformat(date_obs.strip().replace("Z", "+00:00"))
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    seconds = dt.timestamp() + exptime_s / 2 + offset_s
    return seconds / 86400.0 + 2440587.5


def list_fits(folder):
    files = set()
    for pat in ("*.fits", "*.fit", "*.fts", "*.FITS", "*.FIT"):
        files.update(glob.glob(os.path.join(folder, pat)))
    return sorted(files)


def read_fits(path):
    from astropy.io import fits  # imported here so the rest works without astropy
    with fits.open(path) as hdul:
        for hdu in hdul:
            if hdu.data is not None and hdu.data.ndim >= 2:
                data = np.array(hdu.data)
                header = hdu.header
                break
        else:
            raise ValueError(f"No image found in {path}")
    return data, header


def fits_frames(files, time_offset_s=0.0, pattern="RGGB"):
    """Yield (jd, raw_image) for each file. Prints a warning if times are missing."""
    warned = False
    for path in files:
        data, hdr = read_fits(path)
        if data.ndim == 3:  # already split into colour planes
            data = data[1]
            pattern = "NONE"
        date = hdr.get("DATE-OBS")
        exp = float(hdr.get("EXPTIME", hdr.get("EXPOSURE", 0.0)) or 0.0)
        if date:
            jd = to_jd(str(date), exp, time_offset_s)
        else:
            if not warned:
                print("  warning: no DATE-OBS in header; using file modified time")
                warned = True
            jd = os.path.getmtime(path) / 86400.0 + 2440587.5
        yield jd, data


# ----------------------------------------------------------------------------
# Output
# ----------------------------------------------------------------------------
def save_csv(res, path):
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["jd", "target_flux", "comp_flux", "rel_flux", "x", "y", "sky"])
        for row in zip(res["time"], res["target"], res["comp"], res["rel"],
                       res["x"], res["y"], res["sky"]):
            w.writerow([f"{row[0]:.6f}"] + [f"{v:.6f}" for v in row[1:]])


def plot_result(res, path, title="Light curve"):
    hours = (res["time"] - res["time"][0]) * 24
    fig, ax = plt.subplots(3, 1, figsize=(10, 9), sharex=True)
    ax[0].plot(hours, res["target"] / np.median(res["target"]), ".", ms=3, label="target")
    ax[0].plot(hours, res["comp"] / np.median(res["comp"]), ".", ms=3, label="comparison stars")
    ax[0].set(ylabel="Raw brightness", title="Raw: haze and drift affect both stars alike")
    ax[0].legend()
    ax[1].plot(hours, res["rel"], ".", color="0.6", ms=3)
    nbin = max(len(hours) // 30, 1)
    m = len(hours) // nbin * nbin
    ax[1].plot(hours[:m].reshape(-1, nbin).mean(1), res["rel"][:m].reshape(-1, nbin).mean(1),
               "o-", color="C3", ms=4, label=f"binned x{nbin}")
    ax[1].set(ylabel="Relative flux", title=f"{title}: target / comparison stars")
    ax[1].legend()
    ax[2].plot(hours, res["x"] - res["x"][0], label="x drift")
    ax[2].plot(hours, res["y"] - res["y"][0], label="y drift")
    ax[2].set(xlabel="Hours since first frame", ylabel="Pixels", title="Star position on sensor")
    ax[2].legend()
    plt.tight_layout()
    plt.savefig(path, dpi=130)


def show_preview(green, path):
    stars = find_stars(green)
    fig, ax = plt.subplots(figsize=(10, 7))
    lo, hi = np.percentile(green, [5, 99.7])
    ax.imshow(green, cmap="gray", vmin=lo, vmax=hi, origin="lower")
    print("\nBrightest stars in the GREEN image (x, y, peak value):")
    for i, (x, y, pk) in enumerate(stars, 1):
        print(f"  #{i}: x={x}, y={y}, peak={pk:.0f}")
        ax.plot(x, y, "o", mfc="none", mec="C1", ms=14)
        ax.text(x + 8, y + 8, str(i), color="C1", fontsize=12)
    ax.set(title="Green image: pick a target and 2-3 comparison stars",
           xlabel="x (pixels)", ylabel="y (pixels)")
    plt.tight_layout()
    plt.savefig(path, dpi=120)
    print(f"\nSaved {path}. Hover over a star in the window to read its x, y.")


# ----------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("folder", help="folder containing the FITS images")
    ap.add_argument("--preview", action="store_true", help="show first image + star list")
    ap.add_argument("--star", nargs=2, type=float, metavar=("X", "Y"), help="target star")
    ap.add_argument("--comp", nargs=2, type=float, metavar=("X", "Y"), action="append",
                    default=[], help="comparison star (repeat 2-3 times)")
    ap.add_argument("--bayer", default="RGGB", help="RGGB, GRBG, GBRG, BGGR or NONE")
    ap.add_argument("--aperture", type=float, default=6.0, help="radius in green pixels")
    ap.add_argument("--annulus", nargs=2, type=float, default=[10.0, 16.0],
                    help="inner and outer sky ring radii")
    ap.add_argument("--time-offset", type=float, default=0.0,
                    help="seconds to ADD to every timestamp (to fix the clock)")
    ap.add_argument("--out", default="lightcurve")
    args = ap.parse_args()

    files = list_fits(args.folder)
    if not files:
        raise SystemExit(f"No FITS files found in {args.folder}")
    print(f"Found {len(files)} images.")

    if args.preview:
        data, _ = read_fits(files[0])
        g = data[1] if data.ndim == 3 else green_channel(data, args.bayer)
        show_preview(g, "preview.png")
        plt.show()
        return

    if args.star is None or len(args.comp) < 1:
        raise SystemExit("Give --star X Y and at least one --comp X Y "
                         "(run with --preview first to find coordinates).")

    res = process_frames(
        fits_frames(files, args.time_offset, args.bayer),
        tuple(args.star), [tuple(c) for c in args.comp], pattern=args.bayer,
        r=args.aperture, r_in=args.annulus[0], r_out=args.annulus[1])

    n = len(res["time"])
    scatter = np.std(res["rel"]) * 100
    print(f"\nMeasured {n} usable frames.")
    print(f"Scatter of relative flux: {scatter:.2f}% (includes any transit)")
    save_csv(res, args.out + ".csv")
    plot_result(res, args.out + ".png")
    print(f"Saved {args.out}.csv and {args.out}.png")
    plt.show()


if __name__ == "__main__":
    main()
