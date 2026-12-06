"""Analysis of the blackout sweep: figures + tables.

Usage:  python scripts/analyze_sweep.py [--runs runs [more_runs ...]] [--out runs/analysis] [--selection best]

RMIO port: --runs takes several folders (e.g. this repo's runs/ plus the MAPPO experiment's runs/),
and the methods are whichever of clean / masked / rmio / rmio_nocorr appear in the sweep CSVs.

Statistics: the unit of replication is the training seed (n per method, read from the data).
Per-seed capture rates are computed over 300 test episodes, then mean and
95% t-CI are taken across seeds. Within-method contrasts (drop vs. no-blackout,
hold vs. zero) are paired by seed. Standard- vs. blackout-training differences use a Welch
t-interval (independent training runs). The random baseline is a single
policy, so its CI is a Wilson binomial interval over episodes.
"""
import argparse
import glob
import os
import textwrap
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

# ---------------------------------------------------------------- style ----
C = {"clean": "#2a78d6", "masked": "#eb6834", "rmio": "#1baa7a", "rmio_nocorr": "#9b6bd3",
     "rmio-consensus": "#d9a400", "rmio-oracle": "#b0417f", "random": "#898781"}
LABEL = {"clean": "Standard training", "masked": "Blackout training", "rmio": "RMIO + reward smoothing",
         "rmio_nocorr": "RMIO + reward smoothing (no correction)",
         "rmio-consensus": "RMIO + reward smoothing + consensus",
         "rmio-oracle": "RMIO + reward smoothing + oracle", "random": "Random policy"}
INK, INK2, MUTED, GRID, AXIS, SURF = "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7", "#fcfcfb"
ALL_METHODS = ["clean", "masked", "rmio", "rmio_nocorr", "rmio-consensus", "rmio-oracle"]
METHODS = ["clean", "masked"]   # replaced in main() by the methods present in the sweep CSVs
# Between-method contrasts reported in Table 1 / A1 (b - a), when both methods are present
CONTRASTS = [("clean", "masked", "Blackout − Standard training"),
             ("clean", "rmio", "RMIO − Standard training"),
             ("masked", "rmio", "RMIO − Blackout training"),
             ("rmio_nocorr", "rmio", "RMIO − RMIO (no correction)"),
             ("rmio", "rmio-consensus", "Consensus − RMIO"),
             ("masked", "rmio-consensus", "Consensus − Blackout training"),
             ("rmio", "rmio-oracle", "Oracle − RMIO"),
             ("rmio-consensus", "rmio-oracle", "Oracle − Consensus")]
LENGTHS = ["none", "5", "10", "20", "40", "permanent"]
LEN_TICK = ["none", "5", "10", "20", "40", "perm."]

plt.rcParams.update({
    "figure.facecolor": SURF, "axes.facecolor": SURF, "savefig.facecolor": SURF,
    "font.size": 10, "axes.titlesize": 11, "axes.titleweight": "bold",
    "axes.labelcolor": INK2, "axes.edgecolor": AXIS, "axes.linewidth": 1,
    "xtick.color": INK2, "ytick.color": INK2, "xtick.major.size": 0, "ytick.major.size": 0,
    "axes.grid": True, "axes.grid.axis": "y", "grid.color": GRID, "grid.linewidth": 0.8,
    "axes.spines.top": False, "axes.spines.right": False, "axes.axisbelow": True,
    "legend.frameon": False, "lines.linewidth": 2, "lines.markersize": 7,
})


def tci(x, conf=0.95):
    """mean, half-width of t-CI across seeds."""
    x = np.asarray(x, float)
    x = x[~np.isnan(x)]
    if len(x) < 2:
        return (x.mean() if len(x) else np.nan), np.nan
    return x.mean(), stats.t.ppf((1 + conf) / 2, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x))


def welch(a, b, conf=0.95):
    """diff (b - a) and half-width of Welch CI."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    va, vb = a.var(ddof=1) / len(a), b.var(ddof=1) / len(b)
    df = (va + vb) ** 2 / (va ** 2 / (len(a) - 1) + vb ** 2 / (len(b) - 1))
    return b.mean() - a.mean(), stats.t.ppf((1 + conf) / 2, df) * np.sqrt(va + vb)


def wilson(k, n, z=1.96):
    p = k / n
    d = 1 + z ** 2 / n
    c = (p + z ** 2 / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z ** 2 / (4 * n ** 2)) / d
    return p, c - h, c + h


def fmt(m, h, pct=True):
    s = 100 if pct else 1
    p = 1 if (pct or abs(m) >= 10) else 2
    if np.isnan(h):
        return f"{m*s:.{p}f}"
    return f"{m*s:.{p}f} ± {h*s:.{p}f}"


def declutter(ys, gap):
    """Return label y-positions with at least `gap` between them, order preserved."""
    ys = np.asarray(ys, float)
    order = np.argsort(ys)
    pos = ys[order].copy()
    for i in range(1, len(pos)):
        pos[i] = max(pos[i], pos[i - 1] + gap)
    pos -= (pos.mean() - ys[order].mean())  # recentre on the data
    out = np.empty_like(pos)
    out[order] = pos
    return out


def off(i, width):
    """x offset of method i; identical to the original (i - 0.5) * width for two methods."""
    k = len(METHODS)
    return (i - (k - 1) / 2) * width * 2 / k


def rglob(runs, pattern):
    """glob over one or several run folders."""
    folders = [runs] if isinstance(runs, str) else runs
    return sorted(f for r in folders for f in glob.glob(os.path.join(r, pattern)))


def end_labels(ax, x, ys, texts, gap):
    for y, ty, t in zip(ys, declutter(ys, gap), texts):
        ax.annotate(t, (x, y), xytext=(x + 0.12, ty), textcoords="data", va="center",
                    color=INK2, fontsize=9)


# Project root (folder above scripts/), so default paths work from any working directory
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# ------------------------------------------------------- subset mode ----
KEEP = None          # {method: set(seeds)} when --seeds is given, else all runs
NOTE = ""            # footnote added to every figure (used to disclose a selected subset)
RUNS_LABEL = "all seeds"
INCLUDE_HOLD = False  # hold fill was test-only (never in training/validation); opt in with --include-hold


def parse_seeds(spec):
    """'clean:1,2,5;masked:2,4,5' -> {'clean': {1,2,5}, 'masked': {2,4,5}}"""
    out = {}
    for part in spec.split(";"):
        m, seeds = part.split(":")
        out[m.strip()] = {int(x) for x in seeds.split(",")}
    return out


def kept(method, seed):
    return KEEP is None or method not in KEEP or int(seed) in KEEP[method]


# ----------------------------------------------------------------- load ----
def load(runs):
    files, seen = [], set()
    for f in rglob(runs, os.path.join("sweep", "*.csv")):
        if os.path.basename(f) in seen:   # e.g. the random baseline swept in both folders
            continue
        seen.add(os.path.basename(f))
        files.append(f)
    if not files:
        raise SystemExit(f"No sweep results found in {runs} (sweep/ subfolder). "
                         "Run the sweep first, or pass --runs <folder containing sweep/>.")
    d = pd.concat([pd.read_csv(f, dtype={"blackout_length": str}) for f in files], ignore_index=True)
    d["captured"] = d["captured"].astype(str).str.lower().eq("true")
    d["cbb"] = d["captured_before_blackout"].astype(str).str.lower().eq("true")
    d["fill"] = d["fill"].fillna("none")
    d.loc[d.method == "random", "selection"] = "random"
    d["training_seed"] = d["training_seed"].fillna(0).astype(int)
    if KEEP is not None:
        d = d[[kept(m, s) for m, s in zip(d.method, d.training_seed)]].reset_index(drop=True)
    return d


def cond_key(length, nb, fill):
    return (length, nb, fill if length != "none" else "none")


def per_seed(d, metric="captured"):
    """per (method, selection, seed, length, nb, fill) mean of metric."""
    g = d.groupby(["method", "selection", "training_seed", "blackout_length", "num_blinded", "fill"])[metric]
    return g.mean().rename(metric).reset_index()


def seed_vals(ps, method, sel, length, nb, fill, metric="captured", drop_seeds=()):
    length, nb, fill = cond_key(length, nb if length != "none" else 0, fill)
    q = ps[(ps.method == method) & (ps.selection == sel) & (ps.blackout_length == length)
           & (ps.num_blinded == nb) & (ps.fill == fill) & (~ps.training_seed.isin(drop_seeds))]
    return q.sort_values("training_seed").set_index("training_seed")[metric]


# -------------------------------------------------------------- figures ----
def save(fig, out, name):
    if NOTE:
        wrapped = textwrap.fill(NOTE, width=int(fig.get_figwidth() * 17))
        fig.text(0.01, -0.06 if name.startswith("fig1") else -0.02, wrapped, ha="left", va="top",
                 fontsize=8.5, color=INK2, style="italic")
    # Write to a temp file, then swap it in. Retry because image viewers on Windows
    # (e.g. Photos) briefly lock a file they are displaying when it changes.
    for ext, kw in ((".png", {"dpi": 200}), (".pdf", {})):
        final = os.path.join(out, name + ext)
        tmp = os.path.join(out, f".tmp_{name}{ext}")
        fig.savefig(tmp, bbox_inches="tight", format=ext[1:], **kw)
        for attempt in range(50):
            try:
                os.replace(tmp, final)
                break
            except OSError:
                if attempt == 49:
                    raise
                time.sleep(0.1)
    plt.close(fig)


def caption(fig, text, bottom=0.08):
    """Lay out the figure leaving room for a small caption line under the axes."""
    fig.tight_layout(rect=(0, bottom, 1, 1))
    # fig.text(0.01, 0.01, text, ha="left", va="bottom", fontsize=8.5, color=INK2)


# Fig 1 / Table B1 stop at the last regular validation point (every 96 episodes).
# Episode 2048 is the off-grid end-of-base-training evaluation. Set to None to show it.
FIG1_MAX_EPISODE = 2016


# Panel layout of multi-panel figures, set by --layout in main().
# vertical = panels stacked in one column; horizontal = side by side (original layout).
VERTICAL = True


def panels(n, horiz_size, vert_size, share=True):
    # squeeze=False + ravel: always an array of axes, also with a single panel (one method only)
    if VERTICAL:
        fig, axes = plt.subplots(n, 1, figsize=vert_size, sharex=True, sharey=share, squeeze=False)
    else:
        fig, axes = plt.subplots(1, n, figsize=horiz_size, sharey=share, squeeze=False)
    return fig, axes.ravel()


def label_panels(fig, axes, xlabel, ylabel, vert_ylabel=None):
    """Vertical: x label on bottom panel, y label on every panel (or one shared
    fig-level label if vert_ylabel is given). Horizontal: x label on every panel,
    y label on the left panel."""
    if VERTICAL:
        axes[-1].set_xlabel(xlabel)
        if vert_ylabel:
            fig.supylabel(vert_ylabel, fontsize=plt.rcParams["axes.labelsize"],
                          color=plt.rcParams["axes.labelcolor"])
        else:
            for ax in axes:
                ax.set_ylabel(ylabel)
    else:
        for ax in axes:
            ax.set_xlabel(xlabel)
        axes[0].set_ylabel(ylabel)


def suptitle(fig, text):
    """Long titles break at ' | ' when vertical (narrow figure); one line when horizontal."""
    text = text.replace(" | ", "\n" if VERTICAL else " ")
    fig.suptitle(text, x=0.01, ha="left", fontweight="bold")


def curve(lc, col):
    c = lc.set_index("episode")[col]
    return c if FIG1_MAX_EPISODE is None else c[c.index <= FIG1_MAX_EPISODE]


def fig_learning(runs, out):
    fig, axes = panels(2, (10, 3.6), (6.4, 6.6))
    for ax, col, title in zip(axes, ["val_capture_noloss", "val_capture_blackout"],
                              ["Validation: no blackout", "Validation: hard blackout"]):
        for m in METHODS:
            curves = []
            for f in rglob(runs, os.path.join(f"{m}_n3_*_s*", "learning_curve.csv")):
                if not kept(m, os.path.basename(os.path.dirname(f)).rsplit("_s", 1)[1]):
                    continue
                if not os.path.exists(os.path.join(os.path.dirname(f), "training_summary.json")):
                    continue  # still training
                lc = pd.read_csv(f)
                curves.append(curve(lc, col))
            if not curves:
                continue
            df = pd.concat(curves, axis=1).dropna()
            x = df.index.values
            mu = df.mean(1).values * 100
            hw = np.array([tci(r.values)[1] for _, r in df.iterrows()]) * 100
            ax.fill_between(x, mu - hw, mu + hw, color=C[m], alpha=0.15, lw=0)
            ax.plot(x, mu, color=C[m], marker="o", mec=SURF, mew=1.5, label=LABEL[m])
        ax.set_title(title, loc="left")
    label_panels(fig, axes, "Training episode", "Capture rate (%)")
    axes[0].set_ylim(0, 100)
    axes[0].legend(loc="lower right")
    fig.suptitle("Fig 1: Learning curve after validation", x=0.01, ha="left", fontweight="bold")
    fig.tight_layout()
    # fig.tight_layout(rect=(0, 0.09, 1, 1))
    # fig.text(0.01, 0.01, "Each point is validation on 100 episodes (same episodes every time); band = 95% CI across seeds.\n"
    #          "Validation every 96 episodes; curves end at 2016, the last regular point before 2048.",
    #          ha="left", va="bottom", fontsize=8.5, color=INK2)
    save(fig, out, "fig1_learning_curves")


def rand_curve(d, length, nb, fill):
    length, nb, fill = cond_key(length, nb if length != "none" else 0, fill)
    r = d[(d.method == "random") & (d.blackout_length == length) & (d.num_blinded == nb) & (d.fill == fill)]
    return wilson(r.captured.sum(), len(r))


def fig_capture_vs_length(d, ps, sel, out, fill="zero", name="fig2_capture_vs_length", drop=False):
    fig, axes = panels(2, (10, 3.8), (6.4, 6.8))
    x = np.arange(len(LENGTHS))
    for ax, nb in zip(axes, [1, 2]):
        ends = []
        for i, m in enumerate(METHODS):
            mu, hw = zip(*[tci(seed_vals(ps, m, sel, L, nb, fill)) for L in LENGTHS])
            mu, hw = np.array(mu) * 100, np.array(hw) * 100
            o = off(i, 0.08)
            ax.errorbar(x + o, mu, yerr=hw, color=C[m], capsize=3, elinewidth=1.2, label=LABEL[m])
            ends.append(mu[-1])
        end_labels(ax, x[-1], ends, [f"{v:.0f}%" for v in ends], gap=5)
        rr = np.array([rand_curve(d, L, nb, fill) for L in LENGTHS]) * 100
        ax.plot(x, rr[:, 0], color=C["random"], ls="--", lw=1.5, marker="", label=LABEL["random"])
        ax.set_xticks(x, LEN_TICK)
        ax.set_title(f"{nb} pursuer{'s' if nb > 1 else ''} blinded", loc="left")
        ax.set_xlim(-0.3, len(LENGTHS) - 0.4)
    label_panels(fig, axes, "Blackout length in steps", "Capture rate (%)")
    axes[0].set_ylim(0, 100)
    axes[0].legend(loc="lower left", bbox_to_anchor=(0, 0.12))  # v2: random line at ~7% would sit under the legend
    fig.suptitle("Fig 2: Capture rate vs blackout rate", x=0.01, ha="left", fontweight="bold")
    fig.tight_layout()
    # caption(fig, f"{fill.capitalize()} fill, '{sel}' checkpoint; mean ± 95% CI over {RUNS_LABEL}.")
    save(fig, out, name)


def fig_drop(ps, sel, out, fill="zero"):
    fig, axes = panels(2, (10, 3.8), (6.4, 6.8))
    Ls = LENGTHS[1:]
    x = np.arange(len(Ls))
    for ax, nb in zip(axes, [1, 2]):
        ax.axhline(0, color=AXIS, lw=1)
        ends = []
        for i, m in enumerate(METHODS):
            base = seed_vals(ps, m, sel, "none", 0, "none")
            res = [tci(seed_vals(ps, m, sel, L, nb, fill) - base) for L in Ls]
            mu, hw = np.array([r[0] for r in res]) * 100, np.array([r[1] for r in res]) * 100
            o = off(i, 0.08)
            ax.errorbar(x + o, mu, yerr=hw, color=C[m], marker="o", capsize=3, elinewidth=1.2,
                        label=LABEL[m], mec=SURF, mew=1.5)
            ends.append(mu[-1])
        end_labels(ax, x[-1], ends, [f"{v:+.0f}" for v in ends], gap=2)
        ax.set_xticks(x, LEN_TICK[1:])
        ax.set_title(f"{nb} pursuer{'s' if nb > 1 else ''} blinded", loc="left")
        ax.set_xlim(-0.3, len(Ls) - 0.4)
    # vertical: one shared label, since the two-line label repeated per stacked panel overlaps itself
    label_panels(fig, axes, "Blackout length in steps",
                 "Change in capture rate\n between standard cond. and blackout cond.",
                 vert_ylabel="Change in capture rate between standard cond. and blackout cond.")
    axes[0].legend(loc="lower left")
    fig.suptitle("Fig 3: Capture rate difference", x=0.01, ha="left", fontweight="bold")
    fig.tight_layout()
    # caption(fig, f"Change from each method's own no-blackout capture rate. {fill.capitalize()} fill, '{sel}' checkpoint; "
    #              f"mean ± 95% CI, paired by seed ({RUNS_LABEL}).")
    save(fig, out, "fig3_drop_vs_length")


def fig_fill(ps, sel, out):
    fig, axes = panels(2, (10, 3.6), (6.4, 6.6))
    Ls = LENGTHS[1:]
    x = np.arange(len(Ls))
    for ax, nb in zip(axes, [1, 2]):
        ax.axhline(0, color=AXIS, lw=1)
        for i, m in enumerate(METHODS):
            res = [tci(seed_vals(ps, m, sel, L, nb, "hold") - seed_vals(ps, m, sel, L, nb, "zero")) for L in Ls]
            mu, hw = np.array([r[0] for r in res]) * 100, np.array([r[1] for r in res]) * 100
            o = off(i, 0.12)
            ax.errorbar(x + o, mu, yerr=hw, color=C[m], marker="o", ls="none", capsize=3,
                        elinewidth=1.2, label=LABEL[m], mec=SURF, mew=1.5)
        ax.set_xticks(x, LEN_TICK[1:])
        ax.set_title(f"{nb} pursuer{'s' if nb > 1 else ''} blinded", loc="left")
    label_panels(fig, axes, "Blackout length in steps", "Hold − zero fill\ncapture rate (pts)")
    axes[0].legend(loc="lower left")
    suptitle(fig, "Fig 5: Effect of fill strategy: hold last observation vs. zero | (above 0 = hold better)")
    fig.tight_layout()
    save(fig, out, "fig5_fill_hold_vs_zero")


def survival(eps, T=100):
    t = np.arange(0, T + 1)
    cs = eps.capture_step.where(eps.captured, np.inf).values
    return t, np.array([(cs > s).mean() for s in t])


def fig_survival(d, sel, out):
    k = len(METHODS)
    fig, axes = panels(k, (5 * k, 3.6), (6.4, 3.3 * k))
    for ax, m in zip(axes, METHODS):
        for (L, nb, fill), ls, lab in [(("none", 0, "none"), "-", "No blackout"),
                                       (("permanent", 2, "zero"), "--", "Permanent, 2 blinded (zero)")]:
            q = d[(d.method == m) & (d.selection == sel) & (d.blackout_length == L)
                  & (d.num_blinded == nb) & (d.fill == fill)]
            curves = []
            for s, e in q.groupby("training_seed"):
                t, S = survival(e)
                curves.append(S)
            curves = np.array(curves) * 100
            ax.fill_between(t, np.percentile(curves, 25, 0), np.percentile(curves, 75, 0),
                            color=C[m], alpha=0.12, lw=0)  # band = 25th-75th percentile across seeds
            ax.plot(t, curves.mean(0), color=C[m], ls=ls, label=lab)
        r = d[(d.method == "random") & (d.blackout_length == "none")]
        t, S = survival(r)
        ax.plot(t, S * 100, color=C["random"], ls=":", lw=1.5, label="Random policy")
        ax.set_title(LABEL[m], loc="left")
        ax.set_xlim(0, 100)
    label_panels(fig, axes, "Episode step", "Prey uncaptured (%)")
    axes[0].set_ylim(0, 100)
    axes[0].legend(loc="lower left")
    fig.suptitle("Fig 4: Time to capture", x=0.01, ha="left", fontweight="bold")
    fig.tight_layout()
    # caption(fig, f"Share of episodes with the prey still free at each step. Line = mean over {RUNS_LABEL}, "
    #              f"band = min–max across seeds; '{sel}' checkpoint.")
    save(fig, out, "fig4_time_to_capture")


COORD = [("spread", "Formation spread"), ("max_angular_gap", "Max angular gap (deg)"),
         ("mean_distance", "Mean pursuer–prey distance"), ("collisions", "Collisions / episode")]
COND_SHOW = [("none", 0, "none", "none"), ("20", 2, "zero", "2 for 20"),
             ("permanent", 1, "zero", "perm  1"), ("permanent", 2, "zero", "perm  2")]


def fig_coord(d, sel, out):
    fig, axes = panels(4, (12, 3.4), (6.4, 9.6), share=False)
    x = np.arange(len(COND_SHOW))
    for ax, (col, title) in zip(axes, COORD):
        ps = per_seed(d, col)
        for i, m in enumerate(METHODS):
            res = [tci(seed_vals(ps, m, sel, L, nb, f, metric=col)) for L, nb, f, _ in COND_SHOW]
            mu, hw = np.array([r[0] for r in res]), np.array([r[1] for r in res])
            o = off(i, 0.2)
            ax.errorbar(x + o, mu, yerr=hw, color=C[m], marker="o", ls="none", capsize=3,
                        elinewidth=1.2, label=LABEL[m], mec=SURF, mew=1.5)
        ax.set_xticks(x, [c[3] for c in COND_SHOW], fontsize=8.5)
        ax.set_title(title, loc="left", fontsize=10)
    axes[0].legend(loc="best", fontsize=8.5)
    suptitle(fig, "Fig 6: Coordination metrics by condition | (zero fill; length / #blinded; mean ± 95% CI)")
    fig.tight_layout()
    save(fig, out, "fig6_coordination")


def below_threshold(runs):
    """{(method, seed)} of runs that never reached the validation threshold (training_summary.json)."""
    import json
    bad = set()
    for f in rglob(runs, os.path.join("*_n3_*_s*", "training_summary.json")):
        name = os.path.basename(os.path.dirname(f))
        with open(f) as fh:
            if not json.load(fh).get("reached_threshold", True):
                bad.add((name.split("_")[0], int(name.rsplit("_s", 1)[1])))
    return bad


def fig_seeds_strip(ps, sel, out, runs):
    """Many seeds: one dot per seed (jittered), mean ± 95% CI beside each strip."""
    conds = [("none", 0, "none", "No blackout"), ("permanent", 1, "zero", "Permanent, 1 blinded"),
             ("permanent", 2, "zero", "Permanent, 2 blinded")]
    bad = below_threshold(runs)
    rng = np.random.default_rng(0)
    fig, ax = plt.subplots(figsize=(8, 4.4))
    x = np.arange(len(conds))
    for i, m in enumerate(METHODS):
        o = off(i, 0.36)
        for j, (L, nb, f, _) in enumerate(conds):
            v = seed_vals(ps, m, sel, L, nb, f) * 100
            jit = rng.uniform(-0.07, 0.07, len(v))
            failed = np.array([(m, s) in bad for s in v.index])
            ax.scatter(x[j] + o + jit[~failed], v.values[~failed], s=16, color=C[m], alpha=0.45, lw=0, zorder=2)
            ax.scatter(x[j] + o + jit[failed], v.values[failed], s=22, facecolor=SURF, edgecolor=C[m],
                       lw=1.4, zorder=3)
            mu, hw = tci(v.values)
            ax.errorbar(x[j] + o + 0.13, mu, yerr=hw, color=C[m], capsize=3, elinewidth=1.4, marker="D", ms=7,
                        mec=SURF, mew=1.5, zorder=4)
            ax.annotate(f"{mu:.1f}", (x[j] + o + 0.13, mu), xytext=(7, 0), textcoords="offset points",
                        va="center", fontsize=8.5, color=INK2)
    handles = [plt.Line2D([], [], color=C[m], marker="o", ls="none", ms=6, label=LABEL[m]) for m in METHODS]
    handles.append(plt.Line2D([], [], color=INK2, marker="D", ls="none", ms=6, mec=SURF,
                              label="Mean ± 95% CI"))
    if bad:
        handles.append(plt.Line2D([], [], marker="o", ls="none", ms=6, mfc=SURF, mec=INK2, mew=1.4,
                                  label="Run below validation threshold"))
    ax.legend(handles=handles, loc="lower left", fontsize=8.5)
    ax.set_xticks(x, [c[3] for c in conds])
    ax.set_xlabel("Condition (zero fill)")
    ax.set_ylabel("Capture rate (%)")
    ax.set_ylim(0, 100)
    ax.set_xlim(-0.6, len(conds) - 0.35)
    ax.set_title(f"Fig 7: Per-seed capture rates (one dot = one training seed, {len(SEEDS)} per method)", loc="left")
    fig.tight_layout()
    save(fig, out, "fig7_per_seed")


def fig_seeds(ps, sel, out, runs=None):
    if len(SEEDS) > MAX_SEED_COLUMNS and runs is not None:
        return fig_seeds_strip(ps, sel, out, runs)
    conds = [("none", 0, "none", "none"), ("permanent", 1, "zero", "perm 1"), ("permanent", 2, "zero", "perm 2")]
    fig, ax = plt.subplots(figsize=(7, 4))
    x = np.arange(len(conds))
    for i, m in enumerate(METHODS):
        o = off(i, 0.25)
        V = pd.concat([seed_vals(ps, m, sel, L, nb, f) for L, nb, f, _ in conds], axis=1) * 100
        many = len(V) > MAX_SEED_COLUMNS
        for s, row in V.iterrows():
            ax.plot(x + o, row.values, color=C[m], alpha=0.15 if many else 0.45, lw=0.6 if many else 1,
                    marker="o", ms=3 if many else 6, mec=SURF if not many else "none")
        dx = -0.07 if m == "clean" else 0.07
        for y, ty, s in zip(V.iloc[:, 0].values, declutter(V.iloc[:, 0].values, 2.6), V.index):
            if KEEP is not None or many:
                break
            ax.annotate(f"s{s}", (x[0] + o, y), xytext=(x[0] + o + dx, ty), textcoords="data",
                        va="center", ha="right" if m == "clean" else "left", fontsize=7.5, color=MUTED)
        ax.plot(x + o, V.mean().values, color=C[m], lw=2.5, marker="D", ms=8, mec=SURF, label=LABEL[m] + " (mean)")
    ax.set_xticks(x, [c[3] for c in conds])
    ax.set_xlabel("Condition (zero fill)")
    ax.set_ylabel("Capture rate (%)")
    ax.set_ylim(0, 100)
    ax.legend(loc="lower left")
    ax.set_title("Fig 7: Per-seed capture rates (thin lines = individual seeds)", loc="left")
    fig.tight_layout()
    save(fig, out, "fig7_per_seed")


# --------------------------------------------------------------- tables ----
def write_long(df, out, name):
    """Long-format CSV with policy names (LABEL) instead of the code names clean/masked/random."""
    df.assign(method=df["method"].map(lambda m: LABEL.get(m, m))).to_csv(os.path.join(out, name + ".csv"), index=False)


def write_table(df, out, name, title):
    df.to_csv(os.path.join(out, name + ".csv"), index=False)
    with open(os.path.join(out, name + ".md"), "w", encoding="utf-8") as f:
        cols = [str(c) for c in df.columns]
        lines = ["| " + " | ".join(cols) + " |", "|" + "|".join("---" for _ in cols) + "|"]
        lines += ["| " + " | ".join(str(v) for v in r) + " |" for r in df.itertuples(index=False)]
        f.write(f"**{title}**\n\n" + "\n".join(lines) + "\n")
    with open(os.path.join(out, name + ".tex"), "w", encoding="utf-8") as f:
        f.write(df.to_latex(index=False, escape=True).replace("±", r"$\pm$"))


def all_conditions():
    yield ("none", 0, "none")
    for L in LENGTHS[1:]:
        for nb in (1, 2):
            for fl in (("zero", "hold") if INCLUDE_HOLD else ("zero",)):
                yield (L, nb, fl)


def cond_label(L, nb, fl):
    return "no blackout" if L == "none" else f"{L} / {nb} / {fl}"


def table_main(d, ps, sel, out, conds, name, title, include_return=False):
    # capture rate conditional on the episode reaching blackout start
    d_nc = d[~d.cbb]
    ps_nc = per_seed(d_nc)
    rows = []
    for L, nb, fl in conds:
        row = {"Condition (length / blinded / fill)": cond_label(L, nb, fl)}
        vals = {m: seed_vals(ps, m, sel, L, nb, fl) for m in METHODS}
        for m in METHODS:
            row[LABEL[m]] = fmt(*tci(vals[m]))
        p, lo, hi = rand_curve(d, L, nb, fl)
        row[LABEL["random"]] = f"{p*100:.1f}"
        for a, b, contrast in CONTRASTS:
            if a in vals and b in vals:
                row[contrast] = fmt(*welch(vals[a], vals[b]))
        if L != "none":
            for m in METHODS:
                row[f"{LABEL[m]} (reached blackout)"] = fmt(*tci(seed_vals(ps_nc, m, sel, L, nb, fl)))
        else:
            for m in METHODS:
                row[f"{LABEL[m]} (reached blackout)"] = "—"
        if include_return:
            pr = per_seed(d, "env_return")
            for m in METHODS:
                row[f"{LABEL[m]} return"] = fmt(*tci(seed_vals(pr, m, sel, L, nb, fl, metric="env_return")), pct=False)
        rows.append(row)
    write_table(pd.DataFrame(rows), out, name, title)
    return pd.DataFrame(rows)


def table_coord(d, sel, out):
    rows = []
    for L, nb, f, lab in COND_SHOW:
        for m in METHODS:
            row = {"Condition": lab, "Method": LABEL[m]}
            for col, title in [("captured", "Capture %")] + COORD + [("capture_step", "Capture step (if captured)")]:
                src = d[d.captured] if col == "capture_step" else d
                ps = per_seed(src, col)
                mu, hw = tci(seed_vals(ps, m, sel, L, nb, f, metric=col))
                row[title] = fmt(mu, hw, pct=(col == "captured"))
            rows.append(row)
    write_table(pd.DataFrame(rows), out, "table2_coordination", "Table 2. Coordination metrics (zero fill, mean ± 95% CI over seeds)")


def table_ckpt(d, out):
    have = d[d.selection.isin(["best", "best_noloss", "final"])].groupby(["method", "training_seed"]).selection.nunique()
    full = {s for (m, s), k in have.items() if k == 3}
    d = d[d.training_seed.isin(full) | (d.method == "random")]
    ps = per_seed(d)
    rows = []
    for sel in ["best", "best_noloss", "final"]:
        for m in METHODS:
            base = seed_vals(ps, m, sel, "none", 0, "none")
            row = {"Checkpoint": sel, "Method": LABEL[m], "No blackout": fmt(*tci(base))}
            for L, nb, f, lab in COND_SHOW[1:]:
                v = seed_vals(ps, m, sel, L, nb, f)
                row[lab] = fmt(*tci(v))
                row[f"Δ {lab}"] = fmt(*tci(v - base))
            rows.append(row)
    write_table(pd.DataFrame(rows), out, "tableA2_checkpoint_sensitivity",
                f"Table A2. Checkpoint-selection sensitivity (zero fill, capture %, mean ± 95% CI; Δ = paired drop vs. no blackout; "
                f"seeds with all three checkpoints swept: {sorted(full)})")


# ------------------------------------------- figure data (B-tables) ----
SEEDS = [1, 2, 3, 4, 5]   # replaced in main() by the seeds actually present
MAX_SEED_COLUMNS = 10      # wider tables keep only mean/CI; per-seed values go to *_long.csv
P = lambda v: round(float(v) * 100, 1)  # fraction -> percent, 1 dp


def seed_row(v, prefix=""):
    if len(SEEDS) > MAX_SEED_COLUMNS:
        return {}
    return {f"{prefix}s{s}": P(v.get(s, np.nan)) for s in SEEDS}


def data_fig1(runs, out):
    rows, long = [], []
    for col, vname in [("val_capture_noloss", "no blackout"), ("val_capture_blackout", "hard blackout")]:
        for m in METHODS:
            cur = {}
            for s in SEEDS:
                found = rglob(runs, os.path.join(f"{m}_n3_*_s{s}", "learning_curve.csv"))
                if found:
                    cur[s] = curve(pd.read_csv(found[0]), col)
            df = pd.DataFrame(cur).dropna()
            long += [{"validation": vname, "method": m, "training_seed": s, "episode": int(ep), "capture_pct": P(v)}
                     for s in df.columns for ep, v in df[s].items()]
            for ep, r in df.iterrows():
                rows.append({"Validation": vname, "Method": LABEL[m], "Episode": int(ep), **seed_row(r),
                             "Mean": P(r.mean()), "±CI": P(tci(r.values)[1]), "Min": P(r.min()), "Max": P(r.max())})
    write_table(pd.DataFrame(rows), out, "tableB1_fig1_learning_curves",
                "Table B1. Data for Fig 1: validation capture rate (%) per seed at each evaluation point")
    write_long(pd.DataFrame(long), out, "tableB1_long_per_seed")


def data_capture_per_seed(d, ps, sel, out):
    rows = []
    for L, nb, fl in all_conditions():
        row = {"Condition (length / blinded / fill)": cond_label(L, nb, fl)}
        for m in METHODS:
            v = seed_vals(ps, m, sel, L, nb, fl)
            mu, hw = tci(v)
            row.update(seed_row(v, prefix=f"{LABEL[m]} "))
            row[f"{LABEL[m]} mean"], row[f"{LABEL[m]} ±CI"] = P(mu), P(hw)
        p, lo, hi = rand_curve(d, L, nb, fl)
        row["random"], row["random CI low"], row["random CI high"] = P(p), P(lo), P(hi)
        rows.append(row)
    write_table(pd.DataFrame(rows), out, "tableB2_fig2_capture_per_seed",
                f"Table B2. Data for Fig 2 (zero-fill rows): capture rate (%) per seed, all {len(list(all_conditions()))} conditions ('{sel}' checkpoint). Random CI = Wilson 95%.")
    # long format, every checkpoint
    long = ps.copy()
    long["capture_pct"] = (long.pop("captured") * 100).round(2)
    write_long(long.sort_values(["method", "selection", "training_seed", "blackout_length", "num_blinded", "fill"]),
               out, "tableB2_long_all_checkpoints")


def paired_table(ps, sel, out, name, title, fn):
    rows = []
    for nb in (1, 2):
        for L in LENGTHS[1:]:
            row = {"Blinded": nb, "Length": L}
            for m in METHODS:
                v = fn(m, L, nb)
                mu, hw = tci(v)
                row.update(seed_row(v, prefix=f"{LABEL[m]} "))
                row[f"{LABEL[m]} mean"], row[f"{LABEL[m]} ±CI"] = P(mu), P(hw)
            rows.append(row)
    write_table(pd.DataFrame(rows), out, name, title)


def data_fig4(d, sel, out):
    # perm / 1 / zero is included so the table also backs the slide Fig 4 (plot_blackout_only.py)
    conds = [("none", 0, "none", "no blackout"), ("permanent", 1, "zero", "perm / 1 / zero"),
             ("permanent", 2, "zero", "perm / 2 / zero")]
    cols, long = {}, []
    for m in METHODS:
        for L, nb, fl, lab in conds:
            q = d[(d.method == m) & (d.selection == sel) & (d.blackout_length == L)
                  & (d.num_blinded == nb) & (d.fill == fl)]
            S = {}
            for s, e in q.groupby("training_seed"):
                t, S[s] = survival(e)
                long += [{"method": m, "condition": lab, "training_seed": s, "step": int(k), "pct_uncaptured": P(v)}
                         for k, v in zip(t, S[s])]
            A = np.array([S[s] for s in sorted(S)])
            cols[f"{LABEL[m]} {lab} mean"] = A.mean(0)
            cols[f"{LABEL[m]} {lab} min"] = A.min(0)
            cols[f"{LABEL[m]} {lab} p25"] = np.percentile(A, 25, 0)
            cols[f"{LABEL[m]} {lab} p75"] = np.percentile(A, 75, 0)
            cols[f"{LABEL[m]} {lab} max"] = A.max(0)
    t, S = survival(d[(d.method == "random") & (d.blackout_length == "none")])
    cols["random no blackout"] = S
    # Random policy under the slide's blackout; it ignores observations, so this should equal the column above
    t, S = survival(d[(d.method == "random") & (d.blackout_length == "permanent")
                      & (d.num_blinded == 2) & (d.fill == "zero")])
    cols["random perm / 2 / zero"] = S
    df =pd.DataFrame({"Step": t, **{k: np.round(v * 100, 1) for k, v in cols.items()}})
    write_table(df, out, "tableB4_fig4_time_to_capture",
                "Table B4. Data for Fig 4: % of episodes with prey still uncaptured at each step (across-seed mean / min / 25th / 75th percentile / max; Fig 4 band = 25th-75th)")
    write_long(pd.DataFrame(long), out, "tableB4_long_per_seed")


def data_fig6(d, sel, out):
    rows = []
    for col, title in COORD:
        ps = per_seed(d, col)
        for L, nb, f, lab in COND_SHOW:
            for m in METHODS:
                v = seed_vals(ps, m, sel, L, nb, f, metric=col)
                mu, hw = tci(v)
                rows.append({"Metric": title, "Condition": lab, "Method": LABEL[m],
                             **({} if len(SEEDS) > MAX_SEED_COLUMNS else
                                {f"s{s}": round(float(v.get(s, np.nan)), 3) for s in SEEDS}),
                             "Mean": round(mu, 3), "±CI": round(hw, 3)})
    long = pd.concat([per_seed(d, col).assign(metric=col).rename(columns={col: "value"}) for col, _ in COORD])
    write_long(long[long.selection == sel], out, "tableB6_long_per_seed")
    write_table(pd.DataFrame(rows), out, "tableB6_fig6_coordination_per_seed",
                "Table B6. Data for Fig 6: coordination metrics per seed (zero fill)")


def data_fig7(ps, sel, out):
    rows = []
    for L, nb, f, lab in [("none", 0, "none", "none"), ("permanent", 1, "zero", "perm 1"),
                          ("permanent", 2, "zero", "perm 2")]:
        for m in METHODS:
            v = seed_vals(ps, m, sel, L, nb, f)
            rows.append({"Condition": lab, "Method": LABEL[m], **seed_row(v), "Mean": P(v.mean())})
    write_table(pd.DataFrame(rows), out, "tableB7_fig7_per_seed",
                "Table B7. Data for Fig 7: capture rate (%) per seed (zero fill)")


def export_figure_data(d, ps, sel, runs, out):
    data_fig1(runs, out)
    data_capture_per_seed(d, ps, sel, out)
    paired_table(ps, sel, out, "tableB3_fig3_drop_per_seed",
                 "Table B3. Data for Fig 3: change in capture rate vs. own no-blackout baseline (pts), per seed, zero fill. CI = paired t over seeds",
                 lambda m, L, nb: seed_vals(ps, m, sel, L, nb, "zero") - seed_vals(ps, m, sel, "none", 0, "none"))
    if INCLUDE_HOLD:
        paired_table(ps, sel, out, "tableB5_fig5_hold_minus_zero_per_seed",
                     "Table B5. Data for Fig 5: hold − zero fill capture rate (pts), per seed. CI = paired t over seeds",
                     lambda m, L, nb: seed_vals(ps, m, sel, L, nb, "hold") - seed_vals(ps, m, sel, L, nb, "zero"))
    data_fig4(d, sel, out)
    data_fig6(d, sel, out)
    data_fig7(ps, sel, out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", default=[os.path.join(ROOT, "runs")],
                    help="one or more run folders (each with sweep/ and the run subfolders)")
    ap.add_argument("--out", default=os.path.join(ROOT, "runs", "analysis"))
    ap.add_argument("--selection", default="best")
    ap.add_argument("--seeds", help="subset of runs, e.g. 'clean:1,2,5;masked:2,4,5' (figures only)")
    ap.add_argument("--note", default="", help="footnote printed on every figure")
    ap.add_argument("--include-hold", action="store_true",
                    help="also report hold-fill conditions (Fig 5, Table B5, hold rows of A1/B2)")
    ap.add_argument("--methods", help="comma-separated subset of methods to report, e.g. "
                    "'masked,rmio,rmio-consensus' (default: every method found)")
    ap.add_argument("--layout", choices=["vertical", "horizontal"], default="vertical",
                    help="multi-panel figures: stacked in one column (vertical) or side by side (horizontal)")
    a = ap.parse_args()
    global KEEP, NOTE, RUNS_LABEL, INCLUDE_HOLD, VERTICAL
    VERTICAL = a.layout == "vertical"
    NOTE = a.note
    INCLUDE_HOLD = a.include_hold
    if a.seeds:
        KEEP = parse_seeds(a.seeds)
        sizes = {len(v) for v in KEEP.values()}
        RUNS_LABEL = f"{sizes.pop()} selected runs" if len(sizes) == 1 else "selected runs"
    os.makedirs(a.out, exist_ok=True)
    d = load(a.runs)
    if not INCLUDE_HOLD:
        d = d[d.fill != "hold"].reset_index(drop=True)
    ps = per_seed(d)
    sel = a.selection
    global SEEDS, METHODS
    present = set(d.method)
    METHODS = [m for m in ALL_METHODS if m in present]
    if a.methods:
        wanted = [m.strip() for m in a.methods.split(",")]
        unknown = set(wanted) - set(METHODS)
        if unknown:
            raise SystemExit(f"--methods: not in the data: {sorted(unknown)} (found {METHODS})")
        METHODS = [m for m in METHODS if m in wanted]
        d = d[d.method.isin(METHODS + ["random"])].reset_index(drop=True)
        ps = per_seed(d)
    SEEDS = sorted(int(s) for s in d[(d.selection == sel) & d.method.isin(METHODS)].training_seed.unique())
    if KEEP is None:
        RUNS_LABEL = f"{len(SEEDS)} seeds"

    fig_learning(a.runs, a.out)
    fig_capture_vs_length(d, ps, sel, a.out)
    fig_drop(ps, sel, a.out)
    fig_survival(d, sel, a.out)
    if INCLUDE_HOLD:
        fig_fill(ps, sel, a.out)
    fig_coord(d, sel, a.out)
    fig_seeds(ps, sel, a.out, a.runs)
    if KEEP is not None:          # subset mode: figures only (tables would list individual runs)
        print("wrote", a.out)
        return

    key = [("none", 0, "none"), ("20", 1, "zero"), ("20", 2, "zero"), ("40", 2, "zero"),
           ("permanent", 1, "zero"), ("permanent", 2, "zero")]
    table_main(d, ps, sel, a.out, key, "table1_main_results",
               f"Table 1. Capture rate (%) on key conditions ('{sel}' checkpoint, mean ± 95% CI over {RUNS_LABEL})")
    table_main(d, ps, sel, a.out, list(all_conditions()), "tableA1_all_conditions",
               f"Table A1. All {len(list(all_conditions()))} sweep conditions ('{sel}' checkpoint"
               f"{'' if INCLUDE_HOLD else ', zero fill only'})", include_return=True)
    table_coord(d, sel, a.out)
    table_ckpt(d, a.out)
    export_figure_data(d, ps, sel, a.runs, a.out)
    print("wrote", a.out)


if __name__ == "__main__":
    main()
