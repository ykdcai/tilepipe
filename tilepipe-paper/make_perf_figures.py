"""Measured-performance figures for the TilePipe README.

    uv run --with matplotlib python tilepipe-paper/make_perf_figures.py

Unlike paper/figures/make_figures.py (schematics), EVERY figure here is drawn
from archived benchmark output under bench_results/. Each figure's docstring
names the directories it reads. Nothing is hand-entered except the NVLink5
roofline annotation.

Hardware: 8x B200, NVLink5. DeepSeek-V3 shapes, uniform routing.
"""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent
BENCH = ROOT / "bench_results"
OUT = Path(__file__).parent / "figures"
OUT.mkdir(exist_ok=True)

plt.rcParams.update(
    {
        "font.size": 8,
        "font.family": "serif",
        "axes.linewidth": 0.6,
        "xtick.major.width": 0.6,
        "ytick.major.width": 0.6,
        "axes.grid": True,
        "grid.linewidth": 0.4,
        "grid.alpha": 0.35,
        "grid.color": "#B0B0B0",
        "legend.frameon": False,
        "figure.dpi": 200,
    }
)

# Okabe-Ito, colour-blind safe. Fixed assignment: a backend keeps its hue in
# every figure, so identity never depends on which series a panel happens to show.
SIMT16 = "#E69F00"  # orange
SIMT32 = "#0072B2"  # blue
TMA = "#009E73"  # green
FI = "#CC79A7"  # pink -- FlashInfer
INK = "#333333"
MUTED = "#767676"

NVLINK5_GBS = 900.0  # per-direction roofline, annotation only


def save(fig, name):
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"{name}.{ext}", bbox_inches="tight")
    plt.close(fig)
    print(f"  wrote figures/{name}.png / .pdf")


def load(path):
    return json.loads((BENCH / path / "results.json").read_text())


def baseline(ax, y=1.0, label="serial baseline", xf=0.985, ha="right"):
    ax.axhline(y, color=INK, lw=0.8, ls=(0, (4, 3)), zorder=1)
    ax.annotate(
        label,
        xy=(xf, y),
        xycoords=("axes fraction", "data"),
        ha=ha,
        va="bottom",
        fontsize=6.5,
        color=MUTED,
    )


# --------------------------------------------------------------------------
# Figure 1 -- SM scaling of the two copy engines.
#   bench_results/{push_combine,tma_dispatch}_4gpu_h7168_topk8_e128_{simt,tma}_20260731_*
#   Controlled A/B: impl is the only variable (warps=16, stages=12, workers=4).
# --------------------------------------------------------------------------
SCALING = {
    "combine": (
        "push_combine_4gpu_h7168_topk8_e128_simt_20260731_195944",
        "push_combine_4gpu_h7168_topk8_e128_tma_20260731_200528",
    ),
    "dispatch": (
        "tma_dispatch_4gpu_h7168_topk8_e128_simt_20260731_200114",
        "tma_dispatch_4gpu_h7168_topk8_e128_tma_20260731_200610",
    ),
}


def rows_at(d, tokens):
    rows = [r for r in load(d)["rows"] if r["tokens"] == tokens]
    rows.sort(key=lambda r: r["ctas"])
    return [r["ctas"] for r in rows], [r["gbps"] for r in rows]


def fig1_sm_scaling(tokens=16384):
    fig, axes = plt.subplots(2, 2, figsize=(6.6, 4.6), sharex=True)
    for col, (kind, (sd, td)) in enumerate(SCALING.items()):
        x_s, g_s = rows_at(sd, tokens)
        x_t, g_t = rows_at(td, tokens)

        ax = axes[0][col]
        ax.axhline(NVLINK5_GBS, color=MUTED, lw=0.7, ls=(0, (2, 2)))
        ax.annotate(
            "NVLink5 roofline ~900 GB/s",
            xy=(0.5, NVLINK5_GBS),
            xycoords=("axes fraction", "data"),
            ha="center",
            va="bottom",
            fontsize=6,
            color=MUTED,
        )
        ax.plot(x_s, g_s, "-o", color=SIMT16, lw=1.6, ms=4.5, label="SIMT", zorder=3)
        ax.plot(x_t, g_t, "-s", color=TMA, lw=1.6, ms=4.5, label="TMA", zorder=3)
        ax.set_ylim(0, 1000)
        ax.set_title(f"{kind}", fontsize=8.5, color=INK, pad=4)
        if col == 0:
            ax.set_ylabel("achieved GB/s")
        ax.legend(loc="lower right", fontsize=7)

        ax = axes[1][col]
        ax.plot(x_s, [g / c for g, c in zip(g_s, x_s)], "-o", color=SIMT16, lw=1.6, ms=4.5,
                label="SIMT", zorder=3)
        ax.plot(x_t, [g / c for g, c in zip(g_t, x_t)], "-s", color=TMA, lw=1.6, ms=4.5,
                label="TMA", zorder=3)
        ax.set_xlabel("comm SMs")
        ax.set_ylim(0, 56)
        if col == 0:
            ax.set_ylabel("GB/s per SM")

        # Direct-label TMA's peak -- the point of the figure.
        peak = max(zip(x_t, [g / c for g, c in zip(g_t, x_t)]), key=lambda p: p[1])
        ax.annotate(
            f"{peak[1]:.0f}",
            xy=peak,
            xytext=(0, 5),
            textcoords="offset points",
            ha="center",
            fontsize=6.5,
            color=TMA,
        )

    for ax in axes.flat:
        ax.set_xticks([8, 12, 16, 24, 36, 48])
        ax.tick_params(length=2.5)
    fig.suptitle(
        f"Copy-engine SM scaling -- 4 GPUs, hidden=7168, {tokens} tokens/rank",
        fontsize=9,
        color=INK,
        y=0.98,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.955))
    save(fig, "fig1_sm_scaling")


# --------------------------------------------------------------------------
# Figure 2 -- collectives vs FlashInfer. Parsed from bench_results/final_results.txt
# --------------------------------------------------------------------------
def parse_final_results():
    out, kind, world = {}, None, None
    for line in (BENCH / "final_results.txt").read_text().splitlines():
        s = line.strip()
        if s in ("COMBINE", "DISPATCH"):
            kind = s.lower()
        elif s.endswith("GPUs") and kind:
            world = int(s.split()[0])
        elif kind and world and s and s[0].isdigit():
            f = s.split()
            if len(f) == 8:
                out.setdefault((kind, world), []).append(
                    {
                        "tokens": int(f[0]),
                        "fi_ms": float(f[1]),
                        "tp_ms": float(f[3]),
                        "fi_gbs": float(f[2]),
                        "tp_gbs": float(f[4]),
                        "vol": float(f[5].rstrip("x")),
                        "perf": float(f[6].rstrip("x")),
                        "ratio": float(f[7].rstrip("x")),
                    }
                )
    return out


def fig0_bandwidth(tokens=16384):
    """Headline: bandwidth vs SM budget for both copy engines.

    bench_results/{push_combine,tma_dispatch}_4gpu_h7168_topk8_e128_{simt,tma}_20260731_*
    Controlled A/B -- `impl` is the only variable (warps=16, stages=12, workers=4).
    """
    fig, axes = plt.subplots(1, 2, figsize=(6.8, 3.0), sharey=True)
    for ax, kind in zip(axes, ("dispatch", "combine")):
        sd, td = SCALING[kind]
        x_s, g_s = rows_at(sd, tokens)
        x_t, g_t = rows_at(td, tokens)

        ax.axhline(NVLINK5_GBS, color=MUTED, lw=0.8, ls=(0, (3, 2)))
        ax.annotate("NVLink5 roofline ~900 GB/s", xy=(0.5, NVLINK5_GBS),
                    xycoords=("axes fraction", "data"), ha="center", va="bottom",
                    fontsize=6.2, color=MUTED)
        ax.plot(x_s, g_s, "-o", color=SIMT16, lw=1.8, ms=5, label="SIMT", zorder=3)
        ax.plot(x_t, g_t, "-s", color=TMA, lw=1.8, ms=5, label="TMA", zorder=3)

        # Call out the gap in the SM-starved regime -- the point of the figure.
        i = x_s.index(12)
        lo, hi = g_s[i], g_t[i]
        ax.annotate("", xy=(12, hi), xytext=(12, lo),
                    arrowprops=dict(arrowstyle="<->", color=INK, lw=0.9,
                                    shrinkA=2.5, shrinkB=2.5))
        ax.annotate(f"{hi / lo:.1f}x at 12 SMs", xy=(11.4, hi), xytext=(0, 7),
                    textcoords="offset points", ha="right", va="bottom",
                    fontsize=7, color=INK)

        ax.set_xticks([8, 12, 16, 24, 36, 48])
        ax.set_xlabel("comm SMs")
        ax.set_ylim(0, 1000)
        ax.set_title(kind, fontsize=9, color=INK, pad=4)
        ax.tick_params(length=2.5)
        ax.legend(loc="lower right", fontsize=7.5)
    axes[0].set_ylabel("achieved GB/s")
    fig.suptitle(
        f"MoE collectives, standalone -- 4 GPUs, hidden=7168, {tokens} tokens/rank",
        fontsize=9, color=INK, y=1.0,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    save(fig, "fig0_bandwidth")


def fig2_vs_flashinfer():
    data = parse_final_results()
    fig, axes = plt.subplots(1, 2, figsize=(6.6, 2.9), sharey=True)
    for ax, kind in zip(axes, ("combine", "dispatch")):
        for world, colour, marker in ((4, SIMT32, "o"), (8, TMA, "s")):
            rows = data[(kind, world)]
            ax.plot([r["tokens"] for r in rows], [r["ratio"] for r in rows],
                    "-", marker=marker, color=colour, lw=1.6, ms=4.5,
                    label=f"{world} GPUs", zorder=3)
        baseline(ax, 1.0, "parity")
        ax.set_xscale("log", base=2)
        ax.set_xticks([2048, 4096, 8192, 16384, 32768])
        ax.set_xticklabels(["2K", "4K", "8K", "16K", "32K"])
        ax.set_xlabel("total tokens per rank")
        ax.set_title(kind, fontsize=8.5, color=INK, pad=4)
        ax.tick_params(length=2.5)
        ax.legend(loc="upper right", fontsize=7)
    axes[0].set_ylabel("TilePipe / FlashInfer time\n(lower is better)")
    axes[0].set_ylim(0.6, 3.4)
    fig.suptitle(
        "Communication collectives vs FlashInfer (GEMM held out)",
        fontsize=9, color=INK, y=1.0,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    save(fig, "fig2_vs_flashinfer")


# --------------------------------------------------------------------------
# Figure 3 -- overlap gain vs the serial baseline.
#   combine : bench_results/sync{4,8}/gemm_combine_*_20260804_*
#   dispatch: bench_results/dsimt32/... (4 GPU, SIMT @32 warps)
# --------------------------------------------------------------------------
COMBINE_RUNS = {
    4: "sync4/gemm_combine_4gpu_N4096_K7168_topk8_20260804_205220",
    8: "sync8/gemm_combine_8gpu_N4096_K7168_topk8_20260804_205748",
}
DISPATCH_RUN = "dsimt32/dispatch_gemm_4gpu_simt_N4096_K7168_topk8_20260804_215121"
# 8-GPU dispatch->GEMM. NOTE: SIMT at the DEFAULT 16 warps, and from 2026-07-28
# (an older dependency stack). The tuned 32-warp config was only discovered on
# 08-04 and has never been run at 8 GPUs, so this understates the pipeline --
# at 4 GPUs, 32 warps is worth a further 1.05-1.20x over 16.
DISPATCH_RUN_W8 = "dispatch_gemm_8gpu_simt_N4096_K7168_topk8_20260728_153045"


def combine_gain(world, max_tokens=None):
    """(tokens, gain, comm SMs at which it was achieved)."""
    out = []
    for r in load(COMBINE_RUNS[world])["runs"]:
        if max_tokens and r["tokens"] > max_tokens:
            continue
        c = max(r["vs_serial"], key=lambda k: r["vs_serial"][k]["med"])
        out.append((r["tokens"], r["vs_serial"][c]["med"], int(c)))
    return out


def dispatch_gain(d=DISPATCH_RUN, max_tokens=None):
    out = []
    for r in load(d)["runs"]:
        if max_tokens and r["tokens"] > max_tokens:
            continue
        k = min(r["overlapped_ms"], key=lambda k: r["overlapped_ms"][k])
        out.append((r["tokens"], r["serial_ms"] / r["overlapped_ms"][k],
                    int(k.split("/")[0])))
    return out


def fig3_overlap_gain():
    fig, ax = plt.subplots(figsize=(4.6, 3.0))
    # Same pipeline keeps its hue across world sizes; the 8-GPU series is
    # separated by an open marker + dashed line, never by hue alone.
    cap = 16384
    series = [
        ("GEMM -> combine", combine_gain(8, cap), SIMT32, "o", "-", SIMT32, -9),
        ("dispatch -> GEMM (SIMT @16 warps)", dispatch_gain(DISPATCH_RUN_W8, cap),
         TMA, "s", "-", TMA, 9),
    ]
    for label, pts, colour, marker, ls, face, dx in series:
        ax.plot([p[0] for p in pts], [p[1] for p in pts], marker=marker, ls=ls,
                color=colour, lw=1.6, ms=4.5, mfc=face, mew=1.4, label=label, zorder=3)
        # Each point is the best of a comm-SM sweep; label which budget won.
        for tok, gain, sms in pts:
            ax.annotate(f"{sms}", xy=(tok, gain), xytext=(dx, 6),
                        textcoords="offset points",
                        ha="left" if dx > 0 else "right", va="bottom",
                        fontsize=6.5, color=colour)
    baseline(ax, xf=0.30, ha="center")
    ax.set_xscale("log", base=2)
    ax.set_xticks([2048, 4096, 8192, 16384])
    ax.set_xticklabels(["2K", "4K", "8K", "16K"])
    ax.set_xlabel("total tokens per rank")
    ax.set_ylabel("speedup vs serial")
    ax.set_ylim(0.88, 1.22)
    ax.tick_params(length=2.5)
    ax.legend(loc="lower right", fontsize=7)
    ax.annotate("labels = comm SMs at the optimum", xy=(0.02, 0.97),
                xycoords="axes fraction", ha="left", va="top",
                fontsize=6.5, color=MUTED)
    ax.set_title("Overlap gain over the serial pipeline -- 8 GPUs",
                 fontsize=9, color=INK, pad=5)
    fig.tight_layout()
    save(fig, "fig3_overlap_gain")


# --------------------------------------------------------------------------
# Figure 4 -- the fastest collective makes the worst overlap.
#   Three archived runs, same day / shape / sweep; only the backend differs.
# --------------------------------------------------------------------------
BACKENDS = [
    ("SIMT, 16 warps", "dsimt16/dispatch_gemm_4gpu_simt_N4096_K7168_topk8_20260804_215055",
     SIMT16, "o"),
    ("SIMT, 32 warps", DISPATCH_RUN, SIMT32, "^"),
    ("TMA", "sync4/dispatch_gemm_4gpu_tma_N4096_K7168_topk8_20260804_213558", TMA, "s"),
]


def fig4_fast_kernel_worse_overlap(tokens=16384):
    fig, axes = plt.subplots(1, 2, figsize=(6.6, 2.9))
    for label, d, colour, marker in BACKENDS:
        runs = load(d)["runs"]
        row = next(r for r in runs if r["tokens"] == tokens)
        sms = sorted(int(k) for k in row["dispatch_ms"])
        axes[0].plot(sms, [row["dispatch_ms"][str(s)] for s in sms], marker=marker,
                     color=colour, lw=1.6, ms=4.5, label=label, zorder=3)
        axes[1].plot([r["tokens"] for r in runs],
                     [r["serial_ms"] / min(r["overlapped_ms"].values()) for r in runs],
                     marker=marker, color=colour, lw=1.6, ms=4.5, label=label, zorder=3)

    axes[0].set_xlabel("comm SMs")
    axes[0].set_ylabel("dispatch collective (ms)")
    axes[0].set_xticks([8, 12, 16, 24])
    axes[0].set_title(f"standalone kernel, {tokens} tokens/rank\nTMA is fastest",
                      fontsize=8, color=INK, pad=4)
    axes[0].legend(loc="upper right", fontsize=7)

    baseline(axes[1])
    axes[1].set_xscale("log", base=2)
    axes[1].set_xticks([2048, 4096, 8192, 16384, 32768])
    axes[1].set_xticklabels(["2K", "4K", "8K", "16K", "32K"])
    axes[1].set_xlabel("total tokens per rank")
    axes[1].set_ylabel("speedup vs serial")
    axes[1].set_ylim(0.85, 1.25)
    axes[1].set_title("fused dispatch -> GEMM\nTMA never wins", fontsize=8, color=INK, pad=4)

    for ax in axes:
        ax.tick_params(length=2.5)
    fig.tight_layout()
    save(fig, "fig4_fast_kernel_worse_overlap")


# --------------------------------------------------------------------------
# Figure 5 -- where the time actually goes, serial vs overlapped.
#   bench_results/sync{4,8}/gemm_combine_*  -- per-STREAM spans. In the
#   overlapped run the two streams carry one kernel each and both spans are
#   measured from the same start event, so they can be drawn on one clock.
#   Neither total includes the trailing local reduce.
# --------------------------------------------------------------------------
GEMM_C = "#4D4D4D"
WAIT_C = "#BFBFBF"


def fig5_gantt(world=4, tokens=16384):
    r = next(x for x in load(COMBINE_RUNS[world])["runs"] if x["tokens"] == tokens)
    c = min(r["push_overlapped"], key=lambda k: r["push_overlapped"][k]["med"])

    serial_total = r["serial_push"]["med"]
    serial_comm = r["serial_push_comm"]["med"]
    serial_gemm = serial_total - serial_comm
    ovl_gemm = r["ovl_gemm"][c]["med"]
    ovl_push = r["ovl_push"][c]["med"]
    ovl_total = r["push_overlapped"][c]["med"]
    push_alone = r["push_alone"][c]["med"]
    ready = r["ovl_push_ready"][c]["med"]

    fig, ax = plt.subplots(figsize=(6.8, 2.6))
    h = 0.52
    ax.barh(2, serial_gemm, h, color=GEMM_C, zorder=3)
    ax.barh(2, serial_comm, h, left=serial_gemm, color=SIMT32, zorder=3)
    ax.barh(1, ovl_gemm, h, color=GEMM_C, zorder=3)
    # Three-way split of the overlapped comm span. `ovl_ready` runs the SAME
    # kernel co-resident with the GEMM but with the gate PRE-SATISFIED, so it
    # never blocks: ready-minus-alone is contention, ovl-minus-ready is time
    # spent spinning on tiles the GEMM has not published yet.
    contention = max(0.0, ready - push_alone)
    data_wait = ovl_push - push_alone - contention
    ax.barh(0, push_alone, h, color=SIMT32, zorder=3)
    ax.barh(0, contention, h, left=push_alone, color="#7FB2D4", zorder=3)
    # Hatched: a decomposition of DURATION, not a claim about when the waiting
    # happens -- spin and transfer interleave across the whole span.
    ax.barh(0, data_wait, h, left=push_alone + contention, color=WAIT_C,
            hatch="///", edgecolor="white", lw=0, zorder=3)

    ax.text(serial_gemm / 2, 2, "GEMM", ha="center", va="center", color="white", fontsize=7.5)
    ax.text(serial_gemm + serial_comm / 2, 2, "combine", ha="center", va="center",
            color="white", fontsize=7.5)
    ax.text(ovl_gemm / 2, 1, "GEMM (on %d fewer SMs)" % int(c), ha="center", va="center",
            color="white", fontsize=7.5)
    ax.text(push_alone / 2, 0, "combine", ha="center", va="center", color="white", fontsize=7.5)
    ax.text(push_alone + contention + data_wait / 2, 0,
            f"waiting for tiles +{data_wait:.2f}", ha="center",
            va="center", color=INK, fontsize=7)
    if contention > 0.15:
        ax.annotate(f"contention\n+{contention:.2f}",
                    xy=(push_alone + contention / 2, -0.32), ha="center", va="top",
                    fontsize=6.5, color=MUTED)

    for y, t in ((2, serial_total), (1, ovl_gemm), (0, ovl_push)):
        ax.text(t + 0.09, y, f"{t:.2f} ms", va="center", ha="left", fontsize=7.5, color=INK)

    ax.axvline(serial_total, color=INK, lw=0.8, ls=(0, (4, 3)), zorder=1)
    ax.annotate("", xy=(serial_total, 2.62), xytext=(ovl_total, 2.62),
                arrowprops=dict(arrowstyle="<->", color=INK, lw=0.9))
    ax.text((serial_total + ovl_total) / 2, 2.75,
            f"{serial_total - ovl_total:.2f} ms saved ({serial_total / ovl_total:.2f}x)",
            ha="center", va="bottom", fontsize=7.5, color=INK)

    ax.set_yticks([2, 1, 0])
    ax.set_yticklabels(["serial", "overlapped\nGEMM", "overlapped\ncombine"], fontsize=8)
    ax.set_xlabel("milliseconds")
    ax.set_xlim(0, serial_total * 1.16)
    ax.set_ylim(-0.85, 3.0)
    ax.grid(axis="y", visible=False)
    ax.tick_params(length=2.5)
    ax.set_title(
        f"GEMM -> combine, {world} GPUs, {tokens} tokens/rank "
        f"(overlapped comm runs on {c} SMs)",
        fontsize=9, color=INK, pad=6,
    )
    fig.tight_layout()
    save(fig, "fig5_gantt")


# --------------------------------------------------------------------------
# Figure 6 -- dispatch -> GEMM, serial vs overlapped.
#   bench_results/dsimt32/... (4 GPUs, SIMT @32 warps).
#   NOTE: dispatch_gemm.py records only wall totals -- gemm_ms, dispatch_ms[c],
#   serial_ms, overlapped_ms[c]. There are no per-stream spans as there are for
#   gemm_combine, so the overlapped bar CANNOT be split into its GEMM and
#   dispatch parts. The standalone dispatch is drawn as a reference rule, not
#   as a measured span.
# --------------------------------------------------------------------------
def fig6_gantt_dispatch(tokens=16384, d=DISPATCH_RUN_W8):
    j = load(d)
    r = next(x for x in j["runs"] if x["tokens"] == tokens)
    key = min(r["overlapped_ms"], key=lambda k: r["overlapped_ms"][k])
    c = int(key.split("/")[0])
    ovl_total = r["overlapped_ms"][key]
    serial_total = r["serial_ms"]
    gemm = r["gemm_ms"]
    serial_disp = serial_total - gemm
    disp_alone = r["dispatch_ms"][str(c)]

    fig, ax = plt.subplots(figsize=(6.8, 2.4))
    h = 0.52
    ax.barh(1, serial_disp, h, color=TMA, zorder=3)
    ax.barh(1, gemm, h, left=serial_disp, color=GEMM_C, zorder=3)
    ax.barh(0, ovl_total, h, color=GEMM_C, zorder=3)

    ax.text(serial_disp / 2, 1, "dispatch", ha="center", va="center",
            color="white", fontsize=7.5)
    ax.text(serial_disp + gemm / 2, 1, "GEMM", ha="center", va="center",
            color="white", fontsize=7.5)
    ax.text(ovl_total / 2, 0, f"dispatch + GEMM concurrently ({c} comm SMs)",
            ha="center", va="center", color="white", fontsize=7.5)

    # Reference only -- how long the collective takes on its own at this SM
    # count. Not a span within the overlapped run; that is not instrumented.
    ax.plot([0, disp_alone], [-0.42, -0.42], color=TMA, lw=1.6, solid_capstyle="butt")
    for xx in (0, disp_alone):
        ax.plot([xx, xx], [-0.47, -0.37], color=TMA, lw=1.6)
    ax.text(disp_alone + 0.1, -0.42, f"dispatch alone at {c} SMs = {disp_alone:.2f} ms",
            va="center", ha="left", fontsize=6.8, color=MUTED)

    for y, t in ((1, serial_total), (0, ovl_total)):
        ax.text(t + 0.09, y, f"{t:.2f} ms", va="center", ha="left", fontsize=7.5, color=INK)
    ax.axvline(serial_total, color=INK, lw=0.8, ls=(0, (4, 3)), zorder=1)
    ax.annotate("", xy=(serial_total, 1.62), xytext=(ovl_total, 1.62),
                arrowprops=dict(arrowstyle="<->", color=INK, lw=0.9))
    ax.text((serial_total + ovl_total) / 2, 1.75,
            f"{serial_total - ovl_total:.2f} ms saved ({serial_total / ovl_total:.2f}x)",
            ha="center", va="bottom", fontsize=7.5, color=INK)

    ax.set_yticks([1, 0])
    ax.set_yticklabels(["serial", "overlapped"], fontsize=8)
    ax.set_xlabel("milliseconds")
    ax.set_xlim(0, serial_total * 1.16)
    ax.set_ylim(-0.75, 2.0)
    ax.grid(axis="y", visible=False)
    ax.tick_params(length=2.5)
    ax.set_title(
        f"dispatch -> GEMM, {r['world']} GPUs, {tokens} tokens/rank "
        f"(SIMT @{j['config']['comm_warps']} warps)",
        fontsize=9, color=INK, pad=6)
    fig.tight_layout()
    save(fig, "fig6_gantt_dispatch")


if __name__ == "__main__":
    print("writing figures to", OUT)
    fig0_bandwidth()
    fig1_sm_scaling()
    fig2_vs_flashinfer()
    fig3_overlap_gain()
    fig4_fast_kernel_worse_overlap()
    fig5_gantt(world=8)
    fig6_gantt_dispatch()
