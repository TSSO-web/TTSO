from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.ticker import ScalarFormatter, NullFormatter
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

INPUT_DIR  = ".."
OUTPUT_DIR = ".."
RHO_XLSX   = "exp_rho_correlation.xlsx"
SIGMA_XLSX = "exp2_sigma_sensitivity.xlsx"

LANG       = "en"
DPI        = 300
SAVE_PDF   = True
SAVE_PNG   = True

C_IN     = "#0072B2"
C_OOS    = "#D55E00"
C_STAGE1 = "#9AA0A6"
C_LATE   = "#B2182B"
C_WAIT   = "#EF8A62"
C_EARLY  = "#FDDBC7"
ZONE_GREY = "#DADADA"

TXT = {
    "zh": {
        "rho_x": r"Common-factor correlation $\rho$",
        "sig_x": r"Log-normal scale parameter $\sigma$",
        "rec_y": "Expected recourse cost",
        "tot_y": "Expected total cost (log scale)",
        "shr_y": "Share of expected total cost (%)",
        "in":    "In-sample (20 training scenarios)",
        "oos":   "Out-of-sample (1000 test scenarios)",
        "stage1": "Stage-1 (routing)",
        "late":  "Late",
        "wait":  "Wait",
        "early": "Early",
        "t_ra":  "(a) Correlation sensitivity: expected recourse",
        "t_rb":  "(b) Out-of-sample recourse composition",
        "t_sa":  "(a) Magnitude sensitivity: expected total cost",
        "t_sb":  "(b) Total-cost composition (normalized)",
        "tl":    "Not converged\n(TIME_LIMIT)",
        "nlab":  "n={}",
    },
    "en": {
        "rho_x": r"Common-factor correlation $\rho$",
        "sig_x": r"Log-normal scale parameter $\sigma$",
        "rec_y": "Expected recourse cost",
        "tot_y": "Expected total cost (log scale)",
        "shr_y": "Share of expected total cost (%)",
        "in":    "In-sample (20 training scen.)",
        "oos":   "Out-of-sample (1000 test scen.)",
        "stage1": "Stage-1 (routing)",
        "late":  "Late",
        "wait":  "Wait",
        "early": "Early",
        "t_ra":  "(a) Correlation sensitivity: expected recourse",
        "t_rb":  "(b) Out-of-sample recourse composition",
        "t_sa":  "(a) Magnitude sensitivity: expected total cost",
        "t_sb":  "(b) Total-cost composition (normalized)",
        "tl":    "Not converged\n(TIME_LIMIT)",
        "nlab":  "n={}",
    },
}


def configure_cjk_font():
    import matplotlib.font_manager as fm
    candidates = [
        "Microsoft YaHei", "SimHei", "PingFang SC", "Songti SC", "Heiti SC",
        "STHeiti", "Noto Sans CJK SC", "Source Han Sans SC", "Source Han Sans CN",
        "WenQuanYi Zen Hei", "WenQuanYi Micro Hei", "Noto Sans CJK JP",
        "Arial Unicode MS",
    ]
    available = {f.name for f in fm.fontManager.ttflist}
    for name in candidates:
        if name in available:
            mpl.rcParams["font.sans-serif"] = [name] + mpl.rcParams["font.sans-serif"]
            return name
    print("[warning] No CJK font found; CJK text may render as boxes. "
          "Install Noto Sans CJK, or set LANG='en'.")
    return None


def set_style():
    mpl.rcParams.update({
        "figure.dpi": 110,
        "savefig.dpi": DPI,
        "savefig.bbox": "tight",
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
        "font.size": 11,
        "axes.titlesize": 12,
        "axes.labelsize": 12,
        "axes.linewidth": 0.9,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.unicode_minus": False,
        "xtick.direction": "out",
        "ytick.direction": "out",
        "xtick.labelsize": 10,
        "ytick.labelsize": 10,
        "legend.fontsize": 9.5,
        "legend.frameon": False,
        "lines.linewidth": 1.8,
        "lines.markersize": 6,
        "mathtext.default": "regular",
    })
    if LANG == "zh":
        configure_cjk_font()


def load_workbook(fname):
    path = Path(INPUT_DIR) / fname
    if not path.exists():
        raise FileNotFoundError(
            f"result file not found: {path.resolve()} -- check INPUT_DIR and the file name.")
    agg = pd.read_excel(path, sheet_name="aggregated")
    res = pd.read_excel(path, sheet_name="results")
    return agg, res


def plot_mean(ax, x, y, conv_mask, color, marker, label):
    x = np.asarray(x, float); y = np.asarray(y, float)
    conv_mask = np.asarray(conv_mask, bool)
    k = int(np.where(conv_mask)[0].max())
    ax.plot(x[:k + 1], y[:k + 1], ls="-", color=color, lw=1.9,
            zorder=5, label=label)
    if k < len(x) - 1:
        ax.plot(x[k:], y[k:], ls="--", color=color, lw=1.6, zorder=5)
    ax.scatter(x[conv_mask], y[conv_mask], marker=marker, s=46,
               color=color, edgecolors=color, linewidths=0.8, zorder=6)
    if (~conv_mask).any():
        ax.scatter(x[~conv_mask], y[~conv_mask], marker=marker, s=50,
                   facecolors="white", edgecolors=color, linewidths=1.5,
                   zorder=6)


def scatter_instances(ax, res, gcol, ycol, color, rng, marker="o"):
    for g, sub in res.groupby(gcol):
        jit = rng.uniform(-1, 1, len(sub)) * 0.018
        xj = float(g) + jit
        opt = (sub["status"] == "OPTIMAL").to_numpy()
        yv = sub[ycol].to_numpy()
        ax.scatter(xj[opt], yv[opt], s=15, color=color, marker=marker,
                   alpha=0.32, linewidths=0, zorder=3)
        if (~opt).any():
            ax.scatter(xj[~opt], yv[~opt], s=24, marker=marker,
                       facecolors="white", edgecolors=color, alpha=0.85,
                       linewidths=1.0, zorder=4)


def make_rho_figure(t):
    agg, res = load_workbook(RHO_XLSX)
    agg = agg.sort_values("rho").reset_index(drop=True)
    rho = agg["rho"].to_numpy(float)
    conv = np.ones_like(rho, dtype=bool)

    fig, (axA, axB) = plt.subplots(1, 2, figsize=(11.0, 4.3))

    in_m  = agg["in_recourse_mean"].to_numpy();  in_s  = agg["in_recourse_std"].to_numpy()
    oos_m = agg["oos_recourse_mean"].to_numpy(); oos_s = agg["oos_recourse_std"].to_numpy()

    axA.fill_between(rho, in_m - in_s,  in_m + in_s,  color=C_IN,  alpha=0.15, lw=0)
    axA.fill_between(rho, oos_m - oos_s, oos_m + oos_s, color=C_OOS, alpha=0.15, lw=0)
    plot_mean(axA, rho, in_m,  conv, C_IN,  "s", t["in"])
    plot_mean(axA, rho, oos_m, conv, C_OOS, "o", t["oos"])

    axA.set_xlabel(t["rho_x"]); axA.set_ylabel(t["rec_y"])
    axA.set_xticks(rho); axA.set_xlim(-0.04, 0.94)
    axA.set_ylim(bottom=0)
    axA.grid(axis="y", ls=":", lw=0.6, color="0.82")
    axA.set_title(t["t_ra"], pad=8)
    axA.legend(loc="upper left")

    wait  = agg["oos_wait_cost_mean"].to_numpy()
    late  = agg["oos_late_cost_mean"].to_numpy()
    early = agg["oos_early_cost_mean"].to_numpy()
    tot_m = agg["oos_recourse_mean"].to_numpy()
    tot_s = agg["oos_recourse_std"].to_numpy()
    bw = 0.10
    axB.bar(rho, late,  bw, color=C_LATE,  label=t["late"])
    axB.bar(rho, wait,  bw, bottom=late,        color=C_WAIT,  label=t["wait"])
    axB.bar(rho, early, bw, bottom=late + wait, color=C_EARLY, label=t["early"],
            edgecolor="0.6", linewidth=0.3)
    axB.errorbar(rho, tot_m, yerr=tot_s, fmt="none", ecolor="0.25",
                 elinewidth=1.0, capsize=3, zorder=6)

    axB.set_xlabel(t["rho_x"]); axB.set_ylabel(t["rec_y"])
    axB.set_xticks(rho); axB.set_xlim(-0.08, 0.98)
    axB.set_ylim(bottom=0)
    axB.grid(axis="y", ls=":", lw=0.6, color="0.82")
    axB.set_title(t["t_rb"], pad=8)
    axB.legend(loc="upper left", ncol=1)

    fig.tight_layout(w_pad=2.2)
    save_figure(fig, "fig_rho_sensitivity")
    plt.close(fig)


def make_sigma_figure(t):
    agg, res = load_workbook(SIGMA_XLSX)
    agg = agg.sort_values("sigma").reset_index(drop=True)
    sig = agg["sigma"].to_numpy(float)
    step = float(np.min(np.diff(sig))) if len(sig) > 1 else 0.2

    opt_all = res.groupby("sigma")["status"].apply(lambda s: bool((s == "OPTIMAL").all()))
    conv = np.array([bool(opt_all.get(s, False)) for s in sig])
    counts = res.groupby("sigma").size()
    full_n = int(counts.max())
    sig_conv_max = float(sig[conv].max())

    rng = np.random.default_rng(0)

    fig, (axA, axB) = plt.subplots(1, 2, figsize=(11.0, 4.3))

    scatter_instances(axA, res, "sigma", "in_total",  C_IN,  rng, marker="s")
    scatter_instances(axA, res, "sigma", "oos_total", C_OOS, rng, marker="o")
    plot_mean(axA, sig, agg["in_total_mean"].to_numpy(),  conv, C_IN,  "s", t["in"])
    plot_mean(axA, sig, agg["oos_total_mean"].to_numpy(), conv, C_OOS, "o", t["oos"])

    axA.set_yscale("log")
    axA.set_ylim(8e2, 4e4)
    sf = ScalarFormatter(); sf.set_scientific(False)
    axA.yaxis.set_major_formatter(sf)
    axA.yaxis.set_minor_formatter(NullFormatter())
    axA.set_xlabel(t["sig_x"]); axA.set_ylabel(t["tot_y"])
    axA.set_xticks(sig); axA.set_xlim(sig.min() - step * 0.7, sig.max() + step * 0.7)
    axA.grid(which="major", axis="y", ls=":", lw=0.6, color="0.80")
    axA.grid(which="minor", axis="y", ls=":", lw=0.4, color="0.90")
    axA.set_title(t["t_sa"], pad=8)

    for s in sig:
        n = int(counts.get(s, 0))
        if n < full_n:
            axA.text(s, 8.9e2, t["nlab"].format(n), ha="center", va="bottom",
                     fontsize=8, color="0.30")

    handles = [
        Line2D([0], [0], color=C_IN,  ls="-", marker="s", mfc=C_IN,  label=t["in"]),
        Line2D([0], [0], color=C_OOS, ls="-", marker="o", mfc=C_OOS, label=t["oos"]),
    ]
    axA.legend(handles=handles, loc="upper left")

    base  = agg["in_stage1_mean"].to_numpy()
    late  = agg["in_late_cost_mean"].to_numpy()
    wait  = agg["in_wait_cost_mean"].to_numpy()
    early = agg["in_early_cost_mean"].to_numpy()
    tot   = agg["in_total_mean"].to_numpy()
    pc = lambda a: 100.0 * a / tot
    p_base, p_late, p_wait, p_early = pc(base), pc(late), pc(wait), pc(early)

    xpos = np.arange(len(sig))
    axB.bar(xpos, p_base, 0.62, color=C_STAGE1, label=t["stage1"])
    axB.bar(xpos, p_late, 0.62, bottom=p_base, color=C_LATE, label=t["late"])
    axB.bar(xpos, p_wait, 0.62, bottom=p_base + p_late, color=C_WAIT, label=t["wait"])
    axB.bar(xpos, p_early, 0.62, bottom=p_base + p_late + p_wait,
            color=C_EARLY, label=t["early"], edgecolor="0.6", linewidth=0.3)

    xlabels = []
    for s in sig:
        lab = f"{s:g}"
        if not bool(opt_all.get(s, False)):
            lab += "*"
        xlabels.append(lab)
    axB.set_xticks(xpos); axB.set_xticklabels(xlabels)
    axB.set_xlabel(t["sig_x"]); axB.set_ylabel(t["shr_y"])
    axB.set_ylim(0, 100); axB.set_yticks(range(0, 101, 20))
    axB.grid(axis="y", ls=":", lw=0.6, color="0.82")
    axB.set_title(t["t_sb"], pad=8)
    axB.legend(loc="upper center", bbox_to_anchor=(0.5, -0.24),
               ncol=4, columnspacing=1.1, handlelength=1.3)

    fig.tight_layout(w_pad=2.2)
    save_figure(fig, "fig_sigma_sensitivity")
    plt.close(fig)


def save_figure(fig, stem):
    out = Path(OUTPUT_DIR); out.mkdir(parents=True, exist_ok=True)
    saved = []
    if SAVE_PDF:
        p = out / f"{stem}.pdf"; fig.savefig(p);            saved.append(str(p))
    if SAVE_PNG:
        p = out / f"{stem}.png"; fig.savefig(p, dpi=DPI);   saved.append(str(p))
    for s in saved:
        print(f"  written: {Path(s).resolve()}")


def main():
    set_style()
    t = TXT.get(LANG, TXT["en"])
    print("=" * 60)
    print(f"Plot language: {LANG} | output dir: {Path(OUTPUT_DIR).resolve()}")
    print("-" * 60)
    print("[figure 1] rho correlation sensitivity")
    make_rho_figure(t)
    print("[figure 2] sigma delay-magnitude sensitivity")
    make_sigma_figure(t)
    print("=" * 60)
    print("All done.")


if __name__ == "__main__":
    main()
