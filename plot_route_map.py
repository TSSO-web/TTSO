import argparse
import heapq
import importlib
import json
import math
import os
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, Rectangle, FancyArrowPatch
from matplotlib.lines import Line2D


def setup_style():
    plt.rcParams.update({
        "font.family":      "serif",
        "font.serif":       ["Times New Roman", "Liberation Serif",
                             "Nimbus Roman", "DejaVu Serif"],
        "mathtext.fontset": "stix",
        "axes.unicode_minus": False,
        "pdf.fonttype":     42,
        "ps.fonttype":      42,
        "font.size":        16,
        "axes.labelsize":   18,
        "axes.titlesize":   18,
        "xtick.labelsize":  7.5,
        "ytick.labelsize":  7.5,
        "legend.fontsize":  6.6,
        "axes.linewidth":   0.8,
    })


C_ADVANCE   = "#C0392B"
C_RETURN    = "#2471A3"
C_DEPOT     = "#F1C40F"
C_NODE_FILL = "#ABEBC6"
C_NODE_EDGE = "#1E8449"
C_SPLIT     = "#7D3C98"
C_WINDOW    = "#D6EAF8"
C_DEADLINE  = "#922B21"
C_LOWER     = "#909497"
C_PLAN      = "#1F618D"
C_BOX       = "#FAD7A0"
C_BOX_EDGE  = "#B9770E"
C_POINTS    = "#CA6F1E"
C_LATE      = "#E74C3C"
C_BAND_A    = "#F4F6F7"
C_BAND_B    = "#FBFCFC"


PASSABLE_CHARS = {".", "G"}


def parse_map(path: Path) -> np.ndarray:
    lines = [ln.rstrip("\n") for ln in open(path, "r", encoding="utf-8")]
    height = width = None
    start = None
    for i, ln in enumerate(lines):
        tok = ln.strip().split()
        if not tok:
            continue
        if tok[0] == "height":
            height = int(tok[1])
        elif tok[0] == "width":
            width = int(tok[1])
        elif tok[0] == "map":
            start = i + 1
            break
    if height is None or width is None or start is None:
        raise ValueError(f"cannot parse .map header: {path}")
    grid = np.zeros((height, width), dtype=bool)
    for r in range(height):
        if start + r >= len(lines):
            break
        row = lines[start + r]
        for c in range(min(width, len(row))):
            grid[r, c] = row[c] in PASSABLE_CHARS
    return grid


SQRT2 = math.sqrt(2.0)
_MOVES = [(-1, 0, 1.0, False), (1, 0, 1.0, False),
          (0, -1, 1.0, False), (0, 1, 1.0, False),
          (-1, -1, SQRT2, True), (-1, 1, SQRT2, True),
          (1, -1, SQRT2, True), (1, 1, SQRT2, True)]


def shortest_path_cells(grid, src, dst):
    H, W = grid.shape
    if not (grid[src] and grid[dst]):
        return None, math.inf
    dist = {src: 0.0}
    came = {}
    pq = [(0.0, src)]
    while pq:
        d, u = heapq.heappop(pq)
        if u == dst:
            break
        if d > dist.get(u, math.inf):
            continue
        r, c = u
        for dr, dc, cost, is_diag in _MOVES:
            nr, nc = r + dr, c + dc
            if not (0 <= nr < H and 0 <= nc < W) or not grid[nr, nc]:
                continue
            if is_diag and not (grid[r + dr, c] and grid[r, c + dc]):
                continue
            nd = d + cost
            v = (nr, nc)
            if nd < dist.get(v, math.inf):
                dist[v] = nd
                came[v] = u
                heapq.heappush(pq, (nd, v))
    if dst not in dist:
        return None, math.inf
    path = [dst]
    x = dst
    while x != src:
        x = came[x]
        path.append(x)
    path.reverse()
    return path, dist[dst]


def cells_to_xy(cells):
    xs = [c + 0.5 for (_, c) in cells]
    ys = [r + 0.5 for (r, _) in cells]
    return xs, ys


def node_xy(loc):
    r, c = loc
    return c + 0.5, r + 0.5


def lw_for_count(n):
    return 0.8 + 0.95 * n


def add_arrow(ax, xs, ys, color, count, frac=0.6):
    if len(xs) < 2:
        return
    seg = np.hypot(np.diff(xs), np.diff(ys))
    total = seg.sum()
    if total <= 0:
        return
    target = frac * total
    acc = 0.0
    for i in range(len(seg)):
        if acc + seg[i] >= target:
            t = (target - acc) / seg[i] if seg[i] > 0 else 0.0
            x0 = xs[i] + t * (xs[i + 1] - xs[i])
            y0 = ys[i] + t * (ys[i + 1] - ys[i])
            x1 = xs[i + 1]
            y1 = ys[i + 1]
            ax.annotate("", xy=(x1, y1), xytext=(x0, y0),
                        arrowprops=dict(arrowstyle="-|>", color=color,
                                        lw=0.8,
                                        mutation_scale=7 + 0.9 * count,
                                        shrinkA=0, shrinkB=0),
                        zorder=3.5)
            return
        acc += seg[i]


def import_solver():
    here = os.path.dirname(os.path.abspath(__file__))
    for p in (here, os.getcwd()):
        if p and p not in sys.path:
            sys.path.insert(0, p)
    try:
        return importlib.import_module("RGLS_solver")
    except ImportError as exc:
        raise SystemExit(
            "[solve] cannot import 'RGLS_solver'. Keep RGLS_solver.py next "
            f"to this script (project root) or on PYTHONPATH. ({exc})")


def dget(d, key):
    if key in d:
        return d[key]
    return d[str(key)]


class Data:
    def __init__(self, instance, solution, grid):
        self.grid = grid
        meta = instance["metadata"]
        self.H, self.W = meta["map_grid_size"]
        self.K = meta["num_platforms"]
        self.N = meta["num_task_sets"]
        self.locations = [tuple(xy) for xy in meta["locations"]]

        self.task_sets = {ts["set_id"]: ts for ts in instance["task_sets"]}
        self.sv_of_set = {ts["set_id"]: ts["support_value"]
                          for ts in instance["task_sets"]}
        self.depot_start_set = next(ts["set_id"] for ts in instance["task_sets"]
                                    if ts["is_depot_start"])
        self.depot_end_set = next(ts["set_id"] for ts in instance["task_sets"]
                                  if ts["is_depot_end"])
        self.non_depot_sets = [ts["set_id"] for ts in instance["task_sets"]
                               if not ts["is_depot_start"] and not ts["is_depot_end"]]

        self.tw_of_task = {t["task_id"]: tuple(t["time_window"])
                           for t in instance["tasks"]}

        self.rep_of_set = {ts["set_id"]: ts["task_ids"][0]
                           for ts in instance["task_sets"]}

        self.plan_times = solution["plan_times"]
        self.scenario_detail = solution["scenario_detail"]

        cnt = Counter()
        for _, route in solution["routes"].items():
            for e in route:
                cnt[(e["from_set"], e["to_set"])] += 1
        self.edge_count = dict(cnt)

        succ = {}
        for (p, q) in self.edge_count:
            succ.setdefault(p, set()).add(q)
        self.split_nodes = {p for p, s in succ.items() if len(s) >= 2}

    def tau_of_set(self, sid):
        return float(dget(self.plan_times, self.rep_of_set[sid]))

    def window_of_set(self, sid):
        return self.tw_of_task[self.rep_of_set[sid]]

    def realized_of_set(self, sid):
        rep = self.rep_of_set[sid]
        return [float(dget(sd["realized_times"], rep)) for sd in self.scenario_detail]


def draw_spatial(ax, D):
    grid, H, W = D.grid, D.H, D.W

    img = np.where(grid, 1.0, 0.80)
    ax.imshow(img, cmap="gray", vmin=0.0, vmax=1.0, origin="upper",
              extent=[0, W, H, 0], interpolation="none", zorder=0)
    ax.set_xticks(np.arange(0, W + 1, 8))
    ax.set_yticks(np.arange(0, H + 1, 8))
    ax.grid(True, which="major", color="#FFFFFF", linewidth=0.0)
    ax.tick_params(length=2)

    for (p, q), count in sorted(D.edge_count.items(), key=lambda kv: -kv[1]):
        if p == q:
            continue
        path, _ = shortest_path_cells(grid, D.locations[p], D.locations[q])
        if path is None or len(path) < 2:
            continue
        xs, ys = cells_to_xy(path)
        returning = (q == D.depot_end_set)
        color = C_RETURN if returning else C_ADVANCE
        ax.plot(xs, ys, color=color, lw=lw_for_count(count), alpha=0.9,
                solid_capstyle="round", solid_joinstyle="round",
                zorder=(2.6 if returning else 2.0))
        add_arrow(ax, xs, ys, color, count, frac=0.62)

    for sid in D.non_depot_sets:
        x, y = node_xy(D.locations[sid])
        v = D.sv_of_set[sid]
        rad = 0.62 * math.sqrt(v)
        if sid in D.split_nodes:
            ax.add_patch(Circle((x, y), rad + 0.55, fill=False,
                                 ec=C_SPLIT, lw=1.5, zorder=4))
        ax.add_patch(Circle((x, y), rad, facecolor=C_NODE_FILL,
                             edgecolor=C_NODE_EDGE, lw=1.0, zorder=5))
        ax.text(x, y, str(v), ha="center", va="center", zorder=6,
                fontsize=min(12, 8 + 0.6 * v), fontweight="bold",
                color="#145A32")
        ax.text(x + rad + 0.2, y, f"S{sid}", ha="left", va="center",
                fontsize=6.0, color="#4A235A", zorder=6.5,
                bbox=dict(boxstyle="round,pad=0.06", fc="white",
                          ec="none", alpha=0.72))

    dx, dy = node_xy(D.locations[D.depot_start_set])
    ax.scatter([dx], [dy], marker="*", s=540, c=C_DEPOT,
               edgecolors="black", linewidths=0.8, zorder=7)
    ax.text(dx, dy - 1.9, "Depot", ha="center", va="top",
            fontsize=6.4, color="black", zorder=7)

    ax.set_xlim(0, W)
    ax.set_ylim(H, 0)
    ax.set_aspect("equal")
    ax.set_xlabel("X (grid cells)")
    ax.set_ylabel("Y (grid cells)")

    width_keys = [1, 2, 4, 6]
    handles = [Line2D([0], [0], color="0.35", lw=lw_for_count(n),
                      solid_capstyle="round", label=f"{n} platform" + ("s" if n > 1 else ""))
               for n in width_keys]
    handles += [
        Line2D([0], [0], color=C_ADVANCE, lw=2.2, label="advancing convoy"),
        Line2D([0], [0], color=C_RETURN, lw=2.2, label="return to depot"),
        Line2D([0], [0], marker="*", color="none", markerfacecolor=C_DEPOT,
               markeredgecolor="black", markersize=12, label="depot"),
        Line2D([0], [0], marker="o", color="none", markerfacecolor=C_NODE_FILL,
               markeredgecolor=C_NODE_EDGE, markersize=8,
               label="task set (number = $v$)"),
        Line2D([0], [0], marker="o", color="none", markerfacecolor="none",
               markeredgecolor=C_SPLIT, markersize=11, label="split / drop point"),
    ]
    ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, -0.16),
              framealpha=0.95, borderpad=0.4, labelspacing=0.3,
              columnspacing=1.0, handlelength=1.9, ncol=3,
              fontsize=6.2).set_zorder(20)


def draw_temporal(ax, D):
    rows = sorted(D.non_depot_sets,
                  key=lambda s: (-D.sv_of_set[s], D.tau_of_set(s)))
    n = len(rows)
    ypos = {sid: i for i, sid in enumerate(rows)}

    layer_of = [D.sv_of_set[s] for s in rows]
    band = 0
    i = 0
    while i < n:
        j = i
        while j < n and layer_of[j] == layer_of[i]:
            j += 1
        ax.axhspan(i - 0.5, j - 0.5, facecolor=(C_BAND_A if band % 2 == 0 else C_BAND_B),
                   zorder=0)
        if i > 0:
            ax.axhline(i - 0.5, color="#D5D8DC", lw=0.6, zorder=0.5)
        band += 1
        i = j

    all_T, all_b = [], []
    for sid in rows:
        i = ypos[sid]
        a, b = D.window_of_set(sid)
        tau = D.tau_of_set(sid)
        Ts = D.realized_of_set(sid)
        all_T += Ts
        all_b.append(b)
        tmax = max(Ts)

        ax.add_patch(Rectangle((a, i - 0.34), b - a, 0.68, facecolor=C_WINDOW,
                               edgecolor="none", alpha=0.75, zorder=1))
        if tmax > b:
            ax.add_patch(Rectangle((b, i - 0.34), tmax - b, 0.68,
                                   facecolor=C_LATE, edgecolor="none",
                                   alpha=0.22, zorder=1.4))
        ax.plot([a, a], [i - 0.34, i + 0.34], color=C_LOWER, lw=0.7, zorder=2)
        ax.plot([b, b], [i - 0.36, i + 0.36], color=C_DEADLINE, lw=1.6, zorder=2.2)

        bp = ax.boxplot([Ts], positions=[i], widths=0.5, vert=False,
                        patch_artist=True, manage_ticks=False, zorder=3,
                        showfliers=True,
                        flierprops=dict(marker="o", markersize=2.4,
                                        markerfacecolor=C_POINTS,
                                        markeredgecolor="none", alpha=0.6),
                        medianprops=dict(color="#7E5109", lw=1.1),
                        boxprops=dict(facecolor=C_BOX, edgecolor=C_BOX_EDGE, lw=0.8),
                        whiskerprops=dict(color=C_BOX_EDGE, lw=0.8),
                        capprops=dict(color=C_BOX_EDGE, lw=0.8))
        jit = (np.random.RandomState(sid).rand(len(Ts)) - 0.5) * 0.24
        ax.scatter(Ts, i + jit, s=6, color=C_POINTS, alpha=0.45,
                   edgecolors="none", zorder=3.6)

        ax.plot([tau, tau], [i - 0.34, i + 0.34], color=C_PLAN, lw=1.4, zorder=4)
        ax.scatter([tau], [i], marker="D", s=20, c=C_PLAN,
                   edgecolors="white", linewidths=0.4, zorder=4.5)

    ax.set_yticks(range(n))
    ax.set_yticklabels([f"S{sid}  (v={D.sv_of_set[sid]})" for sid in rows])
    ax.invert_yaxis()
    ax.set_ylim(n - 0.5, -0.5)
    lo = min(min(all_T), min(D.window_of_set(s)[0] for s in rows))
    hi = max(max(all_T), max(all_b))
    pad = 0.04 * (hi - lo)
    ax.set_xlim(lo - pad, hi + pad)
    ax.set_xlabel("Time")
    ax.tick_params(length=2)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)

    handles = [
        Rectangle((0, 0), 1, 1, facecolor=C_WINDOW, alpha=0.75,
                  label=r"time window $[a_i,b_i]$"),
        Line2D([0], [0], color=C_DEADLINE, lw=1.6, label=r"deadline $b_i$"),
        Line2D([0], [0], color=C_PLAN, lw=1.4, marker="D", markersize=4,
               markerfacecolor=C_PLAN, markeredgecolor="white",
               label=r"planned start $\tau_i$"),
        Line2D([0], [0], marker="s", color="none", markerfacecolor=C_BOX,
               markeredgecolor=C_BOX_EDGE, markersize=8,
               label=r"realized $T_i(\omega)$"),
        Rectangle((0, 0), 1, 1, facecolor=C_LATE, alpha=0.22,
                  label="lateness region"),
    ]
    ax.legend(handles=handles, loc="upper right", framealpha=0.92,
              borderpad=0.4, labelspacing=0.32, handlelength=1.6,
              fontsize=6.2).set_zorder(20)


def main():
    ap = argparse.ArgumentParser(description="B_05 (maze-32-32-4) figures")
    ap.add_argument("--instance", default="instances/maze-32-32-4.json")
    ap.add_argument("--map", default="mapf_maps/maze-32-32-4.map")
    ap.add_argument("--output_spatial", default="maze-32-32-4_routing.pdf",
                    help="output PDF for the spatial routing figure (former panel a)")
    ap.add_argument("--output_schedule", default="maze-32-32-4_schedule.pdf",
                    help="output PDF for the schedule figure (former panel b)")
    ap.add_argument("--time_limit", type=float, default=60.0,
                    help="RGLS time budget in seconds")
    ap.add_argument("--seed", type=int, default=42,
                    help="RGLS random seed")
    ap.add_argument("--verbose", action="store_true",
                    help="print the solver's own progress log")
    args = ap.parse_args()

    instance = json.load(open(Path(args.instance), "r", encoding="utf-8"))
    grid = parse_map(Path(args.map))

    solver = import_solver()
    name = instance["metadata"]["name"]
    print(f"[solve] RGLS on {name} (time_limit={args.time_limit:.0f}s, "
          f"seed={args.seed}) ...")
    solution = solver.solve_instance(instance, time_limit=args.time_limit,
                                     rgls_seed=args.seed, verbose=args.verbose)
    if not solution.get("plan_times"):
        raise SystemExit("[solve] no feasible solution found; "
                         "increase --time_limit or change --seed.")
    print(f"[solve] objective = {solution['objective']:.2f}  "
          f"(stage1 = {solution['stage1_cost']:.2f}, "
          f"recourse = {solution['expected_recourse']:.2f})")

    setup_style()
    D = Data(instance, solution, grid)


    fig_a, ax_a = plt.subplots(figsize=(4.0, 4.4))
    draw_spatial(ax_a, D)
    fig_a.savefig(args.output_spatial, bbox_inches="tight", dpi=300)
    plt.close(fig_a)
    print(f"[plot]  saved spatial figure  -> {args.output_spatial}")

    fig_b, ax_b = plt.subplots(figsize=(5.2, 3.7))
    draw_temporal(ax_b, D)
    fig_b.savefig(args.output_schedule, bbox_inches="tight", dpi=300)
    plt.close(fig_b)
    print(f"[plot]  saved schedule figure -> {args.output_schedule}")


if __name__ == "__main__":
    main()