"""
tess_transit.py  -  Step 1-3 of the Exoplanet Project

Download TESS data for a known transiting planet, build a light curve,
fit the transit dip, and compare the result with published values.

Usage
-----
    pip install numpy scipy matplotlib lightkurve
    python tess_transit.py                  # real TESS data, HD 209458 b
    python tess_transit.py --synthetic      # offline self-test, no internet
    python tess_transit.py --target "HD 189733" --period 2.21857 --depth 0.024

The analysis functions (flatten, fold, fit_transit) work on plain numpy
arrays. Later, the same functions can be reused on your Dwarf 3 photometry.
"""
import argparse
import numpy as np
import matplotlib
import matplotlib.pyplot as plt
from scipy.optimize import least_squares

# Published values to check against (approximate; confirm on NASA Exoplanet Archive)
KNOWN = {
    "HD 209458": dict(period=3.52474859, depth=0.015, duration_hr=3.0),
    "HD 189733": dict(period=2.21857567, depth=0.024, duration_hr=1.8),
}


# ----------------------------------------------------------------------------
# 1. Getting data
# ----------------------------------------------------------------------------
def load_tess(target, max_sectors=3):
    """Download TESS 2-minute SPOC light curves and return time (days), flux, err."""
    import lightkurve as lk  # imported here so --synthetic works without it

    print(f"Searching MAST for {target} ...")
    found = lk.search_lightcurve(target, mission="TESS", author="SPOC", exptime=120)
    if len(found) == 0:
        raise SystemExit("No TESS 2-minute data found for that target.")
    print(found)
    lcs = found[:max_sectors].download_all()
    lc = lcs.stitch()  # normalises each sector and joins them
    lc = lc.remove_nans().remove_outliers(sigma_upper=4, sigma_lower=20)
    return (lc.time.value.astype(float),
            lc.flux.value.astype(float),
            lc.flux_err.value.astype(float))


def make_synthetic(period=3.52474859, depth=0.015, duration_hr=3.0, days=40, seed=1):
    """Fake light curve (slow drift + noise + transits) for testing offline."""
    rng = np.random.default_rng(seed)
    t = np.arange(0, days, 2 / 1440)  # 2-minute cadence
    t0 = 1.234
    flux = trapezoid(t, t0, period, depth, duration_hr / 24, 0.2 * duration_hr / 24)
    flux = flux * (1 + 0.004 * np.sin(2 * np.pi * t / 7.3))  # stellar/instrument drift
    err = np.full_like(t, 0.0004)
    flux = flux + rng.normal(0, 0.0004, t.size)
    return t, flux, err, t0


# ----------------------------------------------------------------------------
# 2. Transit model (simple trapezoid: no extra libraries needed)
# ----------------------------------------------------------------------------
def trapezoid(t, t0, period, depth, duration, ingress):
    """Flux = 1 outside transit, 1-depth at the bottom, linear ingress/egress.

    duration = first-to-last contact time (days); ingress = ingress time (days).
    """
    phase_t = (t - t0 + 0.5 * period) % period - 0.5 * period  # time from mid-transit
    x = np.abs(phase_t)
    flux = np.ones_like(t)
    half = duration / 2
    flat = x <= half - ingress
    slope = (x > half - ingress) & (x < half)
    flux[flat] = 1 - depth
    flux[slope] = 1 - depth * (half - x[slope]) / ingress
    return flux


# ----------------------------------------------------------------------------
# 3. Cleaning: remove slow trends but protect the transit
# ----------------------------------------------------------------------------
def in_transit_mask(t, t0, period, duration, pad=1.5):
    phase_t = (t - t0 + 0.5 * period) % period - 0.5 * period
    return np.abs(phase_t) < pad * duration / 2


def flatten(t, flux, mask, window_days=1.0):
    """Divide by a running median computed from out-of-transit points only."""
    trend = np.empty_like(flux)
    good = ~mask
    tg, fg = t[good], flux[good]
    for i, ti in enumerate(t):
        lo, hi = np.searchsorted(tg, [ti - window_days / 2, ti + window_days / 2])
        trend[i] = np.median(fg[lo:hi]) if hi - lo > 10 else np.nan
    return flux / trend


# ----------------------------------------------------------------------------
# 4. Finding the transit time and fitting
# ----------------------------------------------------------------------------
def find_t0(t, flux, period, n_trial=400):
    """Fold at the known period and slide a box to find where the dip sits."""
    trial = np.linspace(0, period, n_trial, endpoint=False)
    box = 0.1  # days half-width, deliberately generous
    score = []
    for t0 in trial:
        ph = (t - t0 + 0.5 * period) % period - 0.5 * period
        inside = np.abs(ph) < box
        score.append(np.nanmean(flux[~inside]) - np.nanmean(flux[inside]) if inside.any() else -1)
    return trial[int(np.argmax(score))]


def fit_transit(t, flux, err, period, t0_guess, depth_guess, dur_guess):
    """Least-squares fit of t0, depth, duration, ingress. Period is held fixed."""
    def resid(p):
        t0, depth, dur, ing = p
        return (flux - trapezoid(t, t0, period, depth, dur, ing)) / err

    p0 = [t0_guess, depth_guess, dur_guess, 0.2 * dur_guess]
    lower = [t0_guess - 0.1, 0.0, 0.02, 0.005]
    upper = [t0_guess + 0.1, 0.2, 0.5, 0.2]
    sol = least_squares(resid, p0, bounds=(lower, upper), x_scale=[0.01, 0.01, 0.05, 0.01])
    # Parameter uncertainties from the Jacobian
    dof = max(len(t) - len(p0), 1)
    chi2_red = np.sum(sol.fun ** 2) / dof
    cov = np.linalg.inv(sol.jac.T @ sol.jac) * chi2_red
    return sol.x, np.sqrt(np.diag(cov)), chi2_red


def bin_phase(x, y, width):
    edges = np.arange(x.min(), x.max() + width, width)
    idx = np.digitize(x, edges)
    xb = np.array([x[idx == i].mean() for i in np.unique(idx)])
    yb = np.array([y[idx == i].mean() for i in np.unique(idx)])
    return xb, yb


# ----------------------------------------------------------------------------
# 5. Main
# ----------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", default="HD 209458")
    ap.add_argument("--period", type=float, default=None, help="days (default: built-in value)")
    ap.add_argument("--depth", type=float, default=None, help="rough fractional depth")
    ap.add_argument("--synthetic", action="store_true", help="offline test with fake data")
    ap.add_argument("--sectors", type=int, default=3)
    ap.add_argument("--save", default="light_curve.png")
    args = ap.parse_args()

    known = KNOWN.get(args.target, {})
    period = args.period or known.get("period")
    depth0 = args.depth or known.get("depth", 0.01)
    dur0 = known.get("duration_hr", 3.0) / 24
    if period is None:
        raise SystemExit("Unknown target: pass --period (days).")

    if args.synthetic:
        t, flux, err, true_t0 = make_synthetic(period, depth0, dur0 * 24)
        print(f"[synthetic] injected depth={depth0:.4f}, t0={true_t0:.4f}")
    else:
        t, flux, err = load_tess(args.target, args.sectors)

    # First pass: find the dip, mask it, flatten, then fit
    t0_guess = find_t0(t, flux / np.nanmedian(flux), period)
    mask = in_transit_mask(t, t0_guess, period, dur0)
    flat = flatten(t, flux, mask)
    ok = np.isfinite(flat)
    t, flat, err = t[ok], flat[ok], err[ok] / np.nanmedian(flux)

    p, perr, chi2 = fit_transit(t, flat, err, period, t0_guess, depth0, dur0)
    t0, depth, dur, ing = p

    oot = flat[~in_transit_mask(t, t0, period, dur)]
    print("\n===== RESULT =====")
    print(f"Mid-transit time : {t0:.5f} +/- {perr[0]:.5f}  (days, same time system as input)")
    print(f"Depth            : {depth*100:.3f} +/- {perr[1]*100:.3f} %")
    print(f"Duration         : {dur*24:.2f} +/- {perr[2]*24:.2f} hours")
    print(f"Out-of-transit scatter: {np.std(oot)*1e6:.0f} ppm per point")
    print(f"Reduced chi-squared   : {chi2:.2f}  (about 1 is a good fit)")
    if "depth" in known:
        diff = abs(depth - known["depth"]) / known["depth"] * 100
        print(f"Published depth ~{known['depth']*100:.2f}%  -> you differ by {diff:.0f}%")

    # Plots
    ph = (t - t0 + 0.5 * period) % period - 0.5 * period
    order = np.argsort(ph)
    fig, ax = plt.subplots(2, 1, figsize=(10, 8))
    ax[0].plot(t, flat, ".", ms=1, color="0.6")
    ax[0].set(title=f"{args.target}: full light curve (flattened)",
              xlabel="Time (days)", ylabel="Relative flux")
    near = np.abs(ph) < 0.4
    ax[1].plot(ph[near] * 24, flat[near], ".", ms=2, color="0.75", label="data")
    xb, yb = bin_phase(ph[near] * 24, flat[near], 10 / 60)
    ax[1].plot(xb, yb, "o", color="C0", ms=4, label="10-min bins")
    ax[1].plot(ph[order] * 24, trapezoid(t[order], t0, period, depth, dur, ing),
               "r-", label="fit")
    ax[1].set(title="Phase-folded transit", xlabel="Hours from mid-transit",
              ylabel="Relative flux")
    ax[1].legend()
    plt.tight_layout()
    plt.savefig(args.save, dpi=130)
    print(f"Saved plot to {args.save}")
    if matplotlib.get_backend().lower() != "agg":
        plt.show()


if __name__ == "__main__":
    main()
