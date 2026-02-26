#!/usr/bin/env python3
"""Fit optimal warmup duration as a function of total training epochs.

Uses weighted least squares where each training duration's weight reflects
how well-determined its optimal warmup is (inverse-variance weighting from
bootstrap resampling of per-duration quadratic peak estimates).

Methodology:
1. Query wandb for probe eval results from warmup sweep series:
   - 2h series (configs: in1k_vits16_our-base2h_ep{N}_wu{M}.yaml) for
     100, 200, 400, 600 epoch durations
   - 2c series (configs: in1k_vits16_our-base2c{_wu{M}}.yaml) for
     300 epoch duration (the only series with a 300ep warmup sweep)
2. For each training duration, estimate the optimal warmup via bootstrap
   resampling of quadratic fits, with peaks clipped to a reasonable range.
   The bootstrap median is used as the point estimate and the bootstrap
   std as the uncertainty.
3. Fit scaling models (linear+offset, sqrt+offset, logarithmic, etc.)
   using inverse-variance weighted least squares, so sharp landscapes
   contribute more than flat ones (400ep, 600ep).
4. Report model comparison via AICc and Akaike weights.

Data sources:
- 2h series: seed=175000, crop_scale=[0.4, 1.0], ema=[0.9985]
  Durations: 100, 200, 400, 600 ep (warmup sweep at each)
- 2c series: seed=172000, crop_scale=[0.3, 1.0], ema=[0.998]
  Duration: 300 ep only (warmup sweep: wu=45,50,55,60,65,70)
- 600ep configs use seed=176000, crop_scale=[0.35, 1.0] (different from 2h)

Output:
- Per-duration landscape analysis with bootstrap peak estimates
- Weighted and unweighted scaling model fits
- Quick reference table of recommended warmup per training duration
"""

import re
from collections import defaultdict

import numpy as np
from scipy.optimize import curve_fit

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

ENTITY = "scottclowe"
PROJECT = "bootleg"

# Probe eval run name patterns
# 2h series: warmup sweeps at 100, 200, 400, 600 ep
RUN_PATTERN_2H = r"^probe.*__in1k_vits16_our-base2h_ep"
# 2c series: warmup sweep at 300 ep
RUN_PATTERN_2C = r"^probe.*__in1k_vits16_our-base2c"

# Preferred probe tag pattern. The "rfn" (remove_final_norm) probes are the
# most reliable — they remove the final LayerNorm before patch/CLS probes and
# add BatchNorm before CLS probe. Older probes (lrs, lrs2) lack these fixes
# and give systematically lower linear probe scores.
# Set to None to use all probe variants (mean across all).
PREFERRED_PROBE_TAG = "rfn"

# Exclude specific (epochs, warmup) points that lack the preferred probe tag.
# These use older probe configs and are not comparable to the rest.
EXCLUDE_POINTS = set()

# Probe metrics to average for composite score
PROBE_METRICS = [
    "Probe/epochwise/val/best_linear/top1",
    "Probe/epochwise/val/best_cls/top1",
    "Probe/epochwise/val/best_attentive/top1",
]

# Minimum epoch progress to consider a probe run complete
MIN_EPOCH_PROGRESS = 20

# Bootstrap parameters
N_BOOTSTRAP = 10000
BOOTSTRAP_SEED = 42

# Peak clipping: bootstrap peaks are clipped to [min_wu - CLIP_FRAC * range,
# max_wu + CLIP_FRAC * range] to prevent degenerate quadratic fits from
# producing wildly out-of-range peaks.
CLIP_FRAC = 0.5

# Default uncertainty for single-point durations (multiplier on typical std)
SINGLE_POINT_STD_MULTIPLIER = 1.5

# Cross-series uncertainty inflation factor. Set to 1.0 (no inflation).
# The 2c series (300ep) uses different hyperparameters than the 2h series,
# but different hyperparameters shift absolute performance, not necessarily
# the optimal warmup location.
CROSS_SERIES_STD_INFLATION = 1.0


# ---------------------------------------------------------------------------
# Data fetching
# ---------------------------------------------------------------------------


def query_wandb_probes():
    """Query wandb for probe eval results from the 2h and 2c warmup sweeps.

    When PREFERRED_PROBE_TAG is set, only returns runs whose probe tag
    (the part before ``__``) contains that substring. Falls back to all
    runs for pretrain configs that have no matching probe tag.
    """
    import wandb

    api = wandb.Api()

    # Collect all runs, grouped by (series, pretrain_basename) for filtering
    all_runs = []  # list of dicts with name, composite, metrics, series, probe_tag, basename
    for pattern, series_label in [(RUN_PATTERN_2H, "2h"), (RUN_PATTERN_2C, "2c")]:
        runs = api.runs(
            f"{ENTITY}/{PROJECT}",
            filters={
                "display_name": {"$regex": pattern},
                "state": {"$in": ["finished", "failed", "crashed"]},
            },
        )

        for run in runs:
            summary = dict(run.summary)

            # Check completion
            ep_prog = summary.get("epoch_progress", summary.get("Probe/epoch_progress"))
            if ep_prog is not None and ep_prog < MIN_EPOCH_PROGRESS:
                continue

            # Extract probe metrics
            metrics = {}
            for key in PROBE_METRICS:
                val = summary.get(key)
                if val is None:
                    break
                metrics[key] = val
            else:
                composite = np.mean(list(metrics.values()))
                parts = run.display_name.split("__", 1)
                probe_tag = parts[0] if len(parts) == 2 else ""
                basename = parts[1] if len(parts) == 2 else run.display_name
                all_runs.append(
                    {
                        "name": run.display_name,
                        "composite": composite,
                        "metrics": metrics,
                        "series": series_label,
                        "probe_tag": probe_tag,
                        "basename": basename,
                    }
                )

    # Filter by preferred probe tag if set
    if PREFERRED_PROBE_TAG:
        # Group by (series, basename)
        from collections import defaultdict

        groups = defaultdict(list)
        for r in all_runs:
            groups[(r["series"], r["basename"])].append(r)

        results = []
        n_preferred = 0
        n_fallback = 0
        for key, group_runs in groups.items():
            preferred = [r for r in group_runs if PREFERRED_PROBE_TAG in r["probe_tag"]]
            if preferred:
                results.extend(preferred)
                n_preferred += len(preferred)
            else:
                # No preferred probe for this config — fall back to all
                results.extend(group_runs)
                n_fallback += len(group_runs)
                if group_runs:
                    tags = {r["probe_tag"] for r in group_runs}
                    print(
                        f"  WARNING: No '{PREFERRED_PROBE_TAG}' probe for "
                        f"{key[0]}:{group_runs[0]['basename']}, "
                        f"using fallback tags: {sorted(tags)}"
                    )

        print(f"  Probe tag filter '{PREFERRED_PROBE_TAG}': {n_preferred} preferred, {n_fallback} fallback")
        return results
    else:
        for series_label in ["2h", "2c"]:
            n = sum(1 for r in all_runs if r["series"] == series_label)
            print(f"  {series_label} series: {n} completed runs")
        return all_runs


def parse_epoch_warmup(runs_data):
    """Parse run names into (epochs, warmup) -> [composite_scores] mapping.

    Handles two naming conventions:
    - 2h series: probe*__in1k_vits16_our-base2h_ep{N}_wu{M}
    - 2c series: probe*__in1k_vits16_our-base2c{_wu{M}}  (300ep, wu=50 default)
    """
    ep_wu_data = defaultdict(list)
    cross_series_durations = set()  # track which durations come from non-2h series

    for r in runs_data:
        parts = r["name"].split("__", 1)
        if len(parts) < 2:
            continue
        basename = parts[1]
        series = r.get("series", "2h")

        if series == "2h":
            # 2h series: ep{N}_wu{M} in the basename
            m = re.search(r"ep(\d+)_wu(\d+)", basename)
            if not m:
                continue
            epochs = int(m.group(1))
            warmup = int(m.group(2))

        elif series == "2c":
            # 2c series: all 300ep, warmup from _wu{M} suffix or default 50
            epochs = 300
            m = re.search(r"_wu(\d+)", basename)
            if m:
                warmup = int(m.group(1))
            elif basename == "in1k_vits16_our-base2c":
                warmup = 50  # base 2c config has warmup=50
            else:
                # Skip non-warmup-sweep 2c variants (e.g. _cs40, _ema9988)
                continue
            cross_series_durations.add(epochs)

        else:
            continue

        # Skip excluded points (e.g. configs missing the preferred probe tag)
        if (epochs, warmup) in EXCLUDE_POINTS:
            continue

        ep_wu_data[(epochs, warmup)].append(r["composite"])

    return dict(ep_wu_data), cross_series_durations


# ---------------------------------------------------------------------------
# Per-duration peak estimation
# ---------------------------------------------------------------------------


def estimate_peak_bootstrap(wus, scores, n_boot=N_BOOTSTRAP, seed=BOOTSTRAP_SEED, clip_frac=CLIP_FRAC):
    """Estimate optimal warmup via bootstrap resampling of quadratic fits.

    Parameters
    ----------
    wus : array-like
        Warmup values tested.
    scores : array-like
        Composite scores for each warmup value.
    n_boot : int
        Number of bootstrap iterations.
    seed : int
        Random seed for reproducibility.
    clip_frac : float
        Fraction of data range to extend clip bounds beyond min/max warmup.

    Returns
    -------
    dict with keys: peak, peak_std, ci_lo, ci_hi, raw_peak, n_valid_boots
    """
    wus = np.asarray(wus, dtype=float)
    scores = np.asarray(scores, dtype=float)
    n_pts = len(wus)

    # Clip bounds for bootstrap peaks
    wu_range = wus.max() - wus.min()
    clip_lo = wus.min() - clip_frac * wu_range
    clip_hi = wus.max() + clip_frac * wu_range

    # Raw quadratic peak (for reference)
    coeffs = np.polyfit(wus, scores, 2)
    if coeffs[0] < 0:
        raw_peak = -coeffs[1] / (2 * coeffs[0])
    else:
        raw_peak = float(wus[np.argmax(scores)])

    # Bootstrap
    rng = np.random.RandomState(seed)
    boot_peaks = []
    for _ in range(n_boot):
        idx = rng.choice(n_pts, size=n_pts, replace=True)
        if len(set(idx)) < 3:
            continue
        try:
            cb = np.polyfit(wus[idx], scores[idx], 2)
            if cb[0] < 0:  # concave
                pk = np.clip(-cb[1] / (2 * cb[0]), clip_lo, clip_hi)
            else:
                pk = float(wus[idx][np.argmax(scores[idx])])
            boot_peaks.append(pk)
        except (np.linalg.LinAlgError, ValueError):
            pass

    boot_peaks = np.array(boot_peaks)

    return {
        "peak": float(np.median(boot_peaks)),
        "peak_std": float(np.std(boot_peaks)),
        "ci_lo": float(np.percentile(boot_peaks, 2.5)),
        "ci_hi": float(np.percentile(boot_peaks, 97.5)),
        "raw_peak": raw_peak,
        "n_valid_boots": len(boot_peaks),
    }


def analyze_per_duration(ep_wu_data, cross_series_durations=None, verbose=True):
    """Estimate optimal warmup and uncertainty for each training duration.

    Parameters
    ----------
    ep_wu_data : dict
        Mapping of (epochs, warmup) -> [composite_scores].
    cross_series_durations : set or None
        Durations whose data comes from a different experimental series.
        Their peak_std is inflated by CROSS_SERIES_STD_INFLATION to account
        for systematic differences (seed, crop_scale, ema).
    verbose : bool
        Print detailed per-duration analysis.

    Returns
    -------
    dict mapping epochs -> {peak, peak_std, ci_lo, ci_hi, score_range, n_points, method, ...}
    """
    if cross_series_durations is None:
        cross_series_durations = set()

    durations = sorted({ep for ep, wu in ep_wu_data.keys()})
    per_duration = {}

    for dur in durations:
        points = []
        for (ep, wu), scores in sorted(ep_wu_data.items()):
            if ep != dur:
                continue
            avg_score = np.mean(scores)
            points.append((wu, avg_score))

        wus = np.array([p[0] for p in points])
        scores = np.array([p[1] for p in points])
        n_pts = len(points)
        score_range = float(scores.max() - scores.min()) if n_pts > 1 else 0.0

        if verbose:
            print(f"\n--- {dur} epochs ({n_pts} warmup values) ---")
            for wu, sc in sorted(points):
                print(f"  wu={wu:3.0f}: composite={sc:.3f}")
            print(f"  Score range: {score_range:.3f} pp")

        if n_pts >= 3:
            # Leave-one-out outlier detection: flag a point as an outlier if
            # BOTH conditions hold:
            # 1. Dropping it flips the quadratic from concave to convex
            #    (i.e., the peak only exists because of this one point)
            # 2. The point has a large residual from the quadratic fit
            #    (score deviates > 2 MAD from the fit)
            # This avoids false positives on flat landscapes where the
            # quadratic coefficient is near zero and any perturbation can
            # flip the sign.
            excluded = []
            if n_pts >= 5:  # need >=4 points remaining after exclusion
                coeffs_full = np.polyfit(wus, scores, 2)
                if coeffs_full[0] < 0:  # only check if currently concave
                    residuals = scores - np.polyval(coeffs_full, wus)
                    mad = np.median(np.abs(residuals - np.median(residuals)))
                    # MAD-based threshold (robust z-score > 2)
                    threshold = 2.0 * mad * 1.4826  # 1.4826 converts MAD to std
                    if threshold < 1e-10:
                        threshold = score_range * 0.3  # fallback for very flat data

                    for i in range(n_pts):
                        mask = np.ones(n_pts, dtype=bool)
                        mask[i] = False
                        coeffs_loo = np.polyfit(wus[mask], scores[mask], 2)
                        # Condition 1: concavity flip
                        flips = coeffs_loo[0] >= 0
                        # Condition 2: large residual
                        large_resid = abs(residuals[i]) > threshold
                        if flips and large_resid:
                            excluded.append(i)
                            if verbose:
                                print(
                                    f"  LOO outlier: wu={wus[i]:.0f} "
                                    f"(concavity flip + residual={residuals[i]:.3f}, "
                                    f"threshold={threshold:.3f})"
                                )

            if excluded:
                keep = np.ones(n_pts, dtype=bool)
                for i in excluded:
                    keep[i] = False
                wus_clean = wus[keep]
                scores_clean = scores[keep]
                if verbose:
                    print(f"  Using {keep.sum()}/{n_pts} points after outlier removal")
                result = estimate_peak_bootstrap(wus_clean, scores_clean)
                per_duration[dur] = {
                    **result,
                    "score_range": float(scores_clean.max() - scores_clean.min()),
                    "n_points": int(keep.sum()),
                    "n_points_original": n_pts,
                    "excluded_warmups": [float(wus[i]) for i in excluded],
                    "method": "bootstrap_median_loo",
                }
            else:
                result = estimate_peak_bootstrap(wus, scores)
                per_duration[dur] = {
                    **result,
                    "score_range": score_range,
                    "n_points": n_pts,
                    "method": "bootstrap_median",
                }

            if verbose:
                print(f"  Raw quadratic peak: {result['raw_peak']:.1f}")
                print(f"  Bootstrap median:   {result['peak']:.1f}")
                print(f"  Bootstrap std:      {result['peak_std']:.1f}")
                print(f"  Bootstrap 95% CI:   [{result['ci_lo']:.1f}, {result['ci_hi']:.1f}]")
                print(f"  Valid bootstraps:   {result['n_valid_boots']}/{N_BOOTSTRAP}")

        elif n_pts == 2:
            best_idx = np.argmax(scores)
            spacing = abs(float(wus[1] - wus[0]))
            per_duration[dur] = {
                "peak": float(wus[best_idx]),
                "peak_std": spacing * 0.75,
                "ci_lo": float(wus.min()) - spacing * 0.25,
                "ci_hi": float(wus.max()) + spacing * 0.25,
                "raw_peak": float(wus[best_idx]),
                "score_range": score_range,
                "n_points": n_pts,
                "method": "2pt_best",
            }
            if verbose:
                print(f"  Best of 2: wu={wus[best_idx]}")

        elif n_pts == 1:
            per_duration[dur] = {
                "peak": float(wus[0]),
                "peak_std": 15.0,  # placeholder, refined below
                "ci_lo": float(wus[0]) - 15,
                "ci_hi": float(wus[0]) + 15,
                "raw_peak": float(wus[0]),
                "score_range": 0.0,
                "n_points": n_pts,
                "method": "single_point",
            }
            if verbose:
                print(f"  Single point: wu={wus[0]}")

    # Refine single-point uncertainty based on typical CI width at other durations
    multi_pt_stds = [d["peak_std"] for d in per_duration.values() if d["n_points"] >= 3]
    if multi_pt_stds:
        typical_std = np.mean(multi_pt_stds)
        for dur in per_duration:
            if per_duration[dur]["n_points"] == 1:
                new_std = SINGLE_POINT_STD_MULTIPLIER * typical_std
                per_duration[dur]["peak_std"] = new_std
                per_duration[dur]["ci_lo"] = per_duration[dur]["peak"] - 2 * new_std
                per_duration[dur]["ci_hi"] = per_duration[dur]["peak"] + 2 * new_std
                if verbose:
                    print(
                        f"\n  Updated {dur}ep single-point std to {new_std:.1f} "
                        f"({SINGLE_POINT_STD_MULTIPLIER}x typical)"
                    )

    # Inflate uncertainty for cross-series durations
    for dur in cross_series_durations:
        if dur in per_duration:
            old_std = per_duration[dur]["peak_std"]
            new_std = old_std * CROSS_SERIES_STD_INFLATION
            per_duration[dur]["peak_std"] = new_std
            per_duration[dur]["ci_lo"] = per_duration[dur]["peak"] - 2 * new_std
            per_duration[dur]["ci_hi"] = per_duration[dur]["peak"] + 2 * new_std
            per_duration[dur]["cross_series"] = True
            if verbose:
                print(
                    f"\n  Inflated {dur}ep std {old_std:.1f} → {new_std:.1f} "
                    f"(cross-series ×{CROSS_SERIES_STD_INFLATION})"
                )

    return per_duration


# ---------------------------------------------------------------------------
# Scaling model fitting
# ---------------------------------------------------------------------------

# Model definitions: (name, function, n_params, initial_guess_or_None)
MODELS = [
    ("Linear+offset", lambda E, a, b: a + b * E, 2, None),
    ("Sqrt+offset", lambda E, a, b: a + b * np.sqrt(E), 2, None),
    ("Logarithmic", lambda E, a, b: a + b * np.log(E), 2, None),
    ("Proportional", lambda E, b: b * E, 1, None),
    ("Power+offset", lambda E, a, b, c: a + b * np.power(E, c), 3, [30, 0.01, 1.3]),
]


def fit_scaling_models(eps_arr, wus_arr, stds_arr, weighted=True, verbose=True):
    """Fit various scaling models to the (epochs, optimal_warmup) data.

    Parameters
    ----------
    eps_arr : array
        Training durations (epochs).
    wus_arr : array
        Estimated optimal warmup per duration.
    stds_arr : array
        Uncertainty (std) of each optimal warmup estimate.
    weighted : bool
        If True, use inverse-variance weighting.
    verbose : bool
        Print detailed results.

    Returns
    -------
    dict mapping model_name -> {popt, pcov, perr, chi2, rss, aicc, k, pred}
    """
    n = len(eps_arr)
    fits = {}

    sigma = stds_arr if weighted else None

    for name, func, k, p0 in MODELS:
        try:
            popt, pcov = curve_fit(
                func,
                eps_arr,
                wus_arr,
                sigma=sigma,
                absolute_sigma=True if weighted else False,
                p0=p0,
                maxfev=10000,
            )
            pred = func(eps_arr, *popt)
            rss = float(np.sum((wus_arr - pred) ** 2))
            chi2 = float(np.sum(((wus_arr - pred) / stds_arr) ** 2))
            perr = np.sqrt(np.diag(pcov))

            if weighted:
                # AICc based on chi-squared statistic
                aic = chi2 + 2 * k
            else:
                # AICc based on RSS (Gaussian likelihood)
                aic = n * np.log(rss / n) + 2 * k

            aicc = aic + 2 * k * (k + 1) / (n - k - 1) if n - k - 1 > 0 else float("inf")

            fits[name] = {
                "popt": popt,
                "pcov": pcov,
                "perr": perr,
                "chi2": chi2,
                "rss": rss,
                "aicc": aicc,
                "k": k,
                "pred": pred,
            }
        except Exception as e:
            if verbose:
                print(f"  {name} failed: {e}")

    if verbose and fits:
        label = "WEIGHTED" if weighted else "UNWEIGHTED"
        print(f"\n{'=' * 40}")
        print(f"{label} FITS")
        print(f"{'=' * 40}")

        best_aicc = min(f["aicc"] for f in fits.values())
        stat_name = "χ²" if weighted else "RSS"

        print(f"\n{'Model':<20s}  {'k':>2s}  {stat_name:>8s}  {'AICc':>8s}  {'ΔAICc':>6s}")
        for name in sorted(fits, key=lambda n: fits[n]["aicc"]):
            f = fits[name]
            stat = f["chi2"] if weighted else f["rss"]
            delta = f["aicc"] - best_aicc
            print(f"  {name:<18s}  {f['k']:2d}  {stat:8.3f}  {f['aicc']:8.2f}  {delta:+6.2f}")

        # Akaike weights
        aicc_vals = np.array([fits[n]["aicc"] for n in sorted(fits, key=lambda n: fits[n]["aicc"])])
        delta_aicc = aicc_vals - aicc_vals.min()
        raw_wt = np.exp(-0.5 * delta_aicc)
        akaike_wt = raw_wt / raw_wt.sum()
        print("\nAkaike weights:")
        for name, w in zip(sorted(fits, key=lambda n: fits[n]["aicc"]), akaike_wt):
            print(f"  {name:<18s}: {w:.4f}")

        # Best model details
        best_name = min(fits, key=lambda n: fits[n]["aicc"])
        f = fits[best_name]
        print(f"\nBest model: {best_name}")
        print(f"  Parameters: {f['popt']}")
        if weighted:
            print(f"  Parameter errors: {f['perr']}")
            print(f"  χ²/dof = {f['chi2']:.2f} / {n - f['k']} = {f['chi2'] / max(n - f['k'], 1):.2f}")
        print("  Per-point residuals:")
        for ep, wu, pred, std in zip(eps_arr, wus_arr, f["pred"], stds_arr):
            pull = (wu - pred) / std
            print(
                f"    {int(ep):4d} ep: data={wu:.1f}±{std:.1f}, pred={pred:.1f}, "
                f"resid={wu - pred:+.1f}, pull={pull:+.2f}σ"
            )

    return fits


# ---------------------------------------------------------------------------
# Predictions and quick reference
# ---------------------------------------------------------------------------


def print_predictions(fits, label="Linear+offset"):
    """Print quick reference table from the named model."""
    if label not in fits:
        print(f"Model '{label}' not found in fits.")
        return

    f = fits[label]

    # Find the function from MODELS
    func = None
    for mname, mfunc, _k, _ in MODELS:
        if mname == label:
            func = mfunc
            break
    else:
        print(f"Model '{label}' not found in MODELS list.")
        return

    print(f"\n{'=' * 60}")
    print(f"Quick reference: {label}")
    print(f"{'=' * 60}")

    popt = f["popt"]
    pcov = f["pcov"]

    # Format equation
    if label == "Linear+offset":
        print(f"  W* = {popt[0]:.0f} ± {f['perr'][0]:.0f} + ({popt[1]:.4f} ± {f['perr'][1]:.4f}) × E")
    elif label == "Sqrt+offset":
        print(f"  W* = {popt[0]:.0f} + {popt[1]:.3f} × √E")
    elif label == "Logarithmic":
        print(f"  W* = {popt[0]:.0f} + {popt[1]:.3f} × ln(E)")

    print(f"\n{'Epochs':>6s}  {'W*':>5s}  {'±1σ range':>14s}  {'Fraction':>8s}")
    for ep in [100, 200, 300, 400, 600, 800, 1000]:
        pred_val = func(ep, *popt)

        # Prediction uncertainty via error propagation
        if label == "Linear+offset":
            grad = np.array([1.0, ep])
        elif label == "Sqrt+offset":
            grad = np.array([1.0, np.sqrt(ep)])
        elif label == "Logarithmic":
            grad = np.array([1.0, np.log(ep)])
        elif label == "Proportional":
            grad = np.array([ep])
        else:
            grad = None

        if grad is not None and pcov.shape[0] == len(grad):
            pred_std = np.sqrt(grad @ pcov @ grad)
            lo = max(1, pred_val - pred_std)
            hi = pred_val + pred_std
            print(f"  {ep:4d}    {pred_val:5.0f}  [{lo:5.0f} – {hi:5.0f}]  {pred_val / ep * 100:6.1f}%")
        else:
            print(f"  {ep:4d}    {pred_val:5.0f}  {'':>14s}  {pred_val / ep * 100:6.1f}%")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main():
    print("Querying wandb for probe eval results...")
    runs_data = query_wandb_probes()
    print(f"Found {len(runs_data)} completed probe eval runs")

    ep_wu_data, cross_series_durations = parse_epoch_warmup(runs_data)
    durations = sorted({ep for ep, wu in ep_wu_data.keys()})
    print(f"Durations with data: {durations}")
    print(f"Total (epochs, warmup) combinations: {len(ep_wu_data)}")
    if cross_series_durations:
        print(
            f"Cross-series durations (uncertainty inflated ×{CROSS_SERIES_STD_INFLATION}): "
            f"{sorted(cross_series_durations)}"
        )

    # Step 1: Per-duration analysis
    print("\n" + "=" * 80)
    print("STEP 1: Per-duration landscape analysis")
    print("=" * 80)

    per_duration = analyze_per_duration(ep_wu_data, cross_series_durations, verbose=True)

    # Step 2: Summary
    print("\n\n" + "=" * 80)
    print("STEP 2: Summary of per-duration peak estimates")
    print("=" * 80)

    print(f"\n{'Epochs':>6s}  {'Peak':>7s}  {'Std':>6s}  {'95% CI':>18s}  {'Range':>6s}  {'Pts':>3s}  {'Method'}")
    for dur in sorted(per_duration.keys()):
        d = per_duration[dur]
        print(
            f"{dur:6d}  {d['peak']:7.1f}  {d['peak_std']:6.1f}  "
            f"[{d['ci_lo']:7.1f}, {d['ci_hi']:7.1f}]  "
            f"{d['score_range']:6.3f}  {d['n_points']:3d}  {d['method']}"
        )

    # Step 3: Prepare fitting data
    eps_arr = np.array(sorted(per_duration.keys()), dtype=float)
    wus_arr = np.array([per_duration[int(d)]["peak"] for d in eps_arr])
    stds_arr = np.array([per_duration[int(d)]["peak_std"] for d in eps_arr])

    # Normalized weights for display
    weights = 1.0 / stds_arr**2
    weights_norm = weights * len(weights) / weights.sum()

    print(f"\n\n{'=' * 80}")
    print("STEP 3: Fitting data (inverse-variance weights)")
    print(f"{'=' * 80}")
    print(f"\n{'Epochs':>6s}  {'Peak':>7s}  {'Std':>6s}  {'Rel weight':>10s}")
    for ep, wu, std, wn in zip(eps_arr, wus_arr, stds_arr, weights_norm):
        print(f"  {int(ep):4d}    {wu:5.1f}   {std:5.1f}   {wn:8.3f}")

    # Step 4: Weighted fits
    print(f"\n\n{'=' * 80}")
    print("STEP 4: Scaling model fits")
    print(f"{'=' * 80}")

    fits_w = fit_scaling_models(eps_arr, wus_arr, stds_arr, weighted=True, verbose=True)

    # Step 5: Unweighted fits for comparison
    fits_uw = fit_scaling_models(eps_arr, wus_arr, stds_arr, weighted=False, verbose=True)

    # Step 6: Quick reference
    print(f"\n\n{'=' * 80}")
    print("STEP 5: Quick reference tables")
    print(f"{'=' * 80}")

    if "Linear+offset" in fits_w:
        print_predictions(fits_w, "Linear+offset")

    # Step 7: Weighted vs unweighted comparison
    if "Linear+offset" in fits_w and "Linear+offset" in fits_uw:
        f_w = fits_w["Linear+offset"]
        f_uw = fits_uw["Linear+offset"]

        print(f"\n\n{'=' * 80}")
        print("STEP 6: Weighted vs unweighted linear+offset comparison")
        print(f"{'=' * 80}")

        print(f"\nUnweighted: W* = {f_uw['popt'][0]:.1f} + {f_uw['popt'][1]:.4f} × E")
        print(
            f"Weighted:   W* = {f_w['popt'][0]:.1f} ± {f_w['perr'][0]:.1f} "
            f"+ ({f_w['popt'][1]:.4f} ± {f_w['perr'][1]:.4f}) × E"
        )

        lin_func = {name: fn for name, fn, _k, _ in MODELS}["Linear+offset"]

        print(f"\n{'Epochs':>6s}  {'Unweighted':>10s}  {'Weighted':>10s}  {'Diff':>6s}")
        for ep in [100, 200, 300, 400, 600, 800]:
            uw_val = lin_func(ep, *f_uw["popt"])
            w_val = lin_func(ep, *f_w["popt"])
            print(f"  {ep:4d}    {uw_val:8.0f}    {w_val:8.0f}  {w_val - uw_val:+5.0f}")


if __name__ == "__main__":
    main()
