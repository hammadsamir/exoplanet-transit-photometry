# Exoplanet Transit Photometry

My project to measure exoplanet transits with a small smart telescope (ZWO-style 35 mm lens, Dwarf 3) from Islamabad, Pakistan, using Python.

When a planet passes in front of its star, the star dims slightly. This project measures that dip and compares it with published values.

## Status

| Part | What it does | Tested on |
|------|--------------|-----------|
| `tess_transit.py` | Downloads NASA TESS data, flattens it, fits the transit | Real TESS data for HD 209458 b, plus a synthetic test |
| `photometry.py` | Turns a folder of FITS images into a light curve using differential photometry | Simulated images only |
| `simulate_frames.py` | Makes fake telescope images with a hidden transit, haze and drift | n/a |

**Not yet done:** testing `photometry.py` on real Dwarf 3 images, correcting the Dwarf 3 timestamp issue, and the machine-learning detrending step. Results from the simulated data are not scientific results.

## Setup

Python 3.12 is recommended. Very new Python versions may not have ready-made packages yet.

```
pip install -r requirements.txt
```

## Usage

### 1. Transit from TESS data

```
python tess_transit.py --synthetic     # offline test
python tess_transit.py                 # real data, HD 209458 b
python tess_transit.py --target "HD 189733"
```

Prints the fitted depth, duration and mid-transit time and saves `light_curve.png`. The transit model is a simple trapezoid, so the fitted depth can differ slightly from published values because it ignores limb darkening.

### 2. Photometry from telescope images

```
python simulate_frames.py                       # make fake frames
python photometry.py sim_frames --preview       # list the brightest stars
python photometry.py sim_frames --star 120 85 --comp 55 45 --comp 160 115
```

Outputs `lightcurve.csv` and `lightcurve.png`. Coordinates refer to the green channel image shown by `--preview`, which is half the size of the raw image.

On the simulated data (a hidden 1.5% transit, passing haze and pointing drift), the pipeline recovered a depth of about 1.50%.

## Known limitations

- The Bayer pattern is assumed to be `RGGB`; the Dwarf 3's real pattern is unconfirmed. Use `--bayer` to change it.
- Timestamps are not yet converted to barycentric time (BJD_TDB), and the reported Dwarf 3 clock error is not yet corrected (use `--time-offset` for a manual fix).
- A 35 mm lens only reaches bright stars with deep transits.
- Haze, smog and cloud over Islamabad will cancel many nights.

## Data and credits

TESS data are from NASA's MAST archive via the [lightkurve](https://lightkurve.github.io/lightkurve/) library.

## Author

Hammad Samir
