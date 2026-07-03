import argparse
import copy
import json
import multiprocessing as mp
import queue
import re
import time
import traceback
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd


SETTINGS: Dict[str, Any] = {
    "instances_dir": None,
    "scales": ["small", "medium"],

    "compute_vss":  True,
    "compute_evpi": True,

    "mean_mode": "sample",

    "time_limit": 3600.0,
    "mip_gap":    0.0,
    "threads":    None,
    "verbose":    False,

    "output":         "vss_evpi_results.xlsx",
    "no_incremental": False,
}

INEQUALITY_TOL = 1e-4

SCALE_ORDER: Dict[str, int] = {"small": 0, "medium": 1, "large": 2}

DEFAULT_INSTANCES_DIR = Path(__file__).parent / "instances"

PER_INSTANCE_TIME_LIMIT = 1500.0


def solve_problem(
    instance:   Dict[str, Any],
    time_limit: Optional[float],
    mip_gap:    Optional[float],
    threads:    Optional[int],
    verbose:    bool,
) -> Dict[str, Any]:
    from gurobi_solver import solve_instance as _solve
    return _solve(
        instance,
        time_limit=time_limit,
        mip_gap=mip_gap,
        threads=threads,
        verbose=verbose,
    )


def _replace_scenarios(
    instance:       Dict[str, Any],
    new_scenarios:  List[Dict[str, Any]],
    name_suffix:    str,
) -> Dict[str, Any]:
    sub = copy.deepcopy(instance)
    sub["scenarios"] = new_scenarios
    sub["metadata"] = dict(sub["metadata"])
    sub["metadata"]["num_scenarios"] = len(new_scenarios)
    sub["metadata"]["name"] = f"{instance['metadata']['name']}__{name_suffix}"
    return sub


def make_mean_value_instance(
    instance:  Dict[str, Any],
    mean_mode: str = "sample",
) -> Dict[str, Any]:
    scenarios = instance["scenarios"]
    num_edges = len(instance["edges"])

    if mean_mode == "sample":
        tt = np.array([s["travel_times"] for s in scenarios], dtype=float)
        probs = np.array([s.get("probability", 1.0 / len(scenarios))
                          for s in scenarios], dtype=float)
        probs = probs / probs.sum()
        mean_tt = (probs[:, None] * tt).sum(axis=0)
    elif mean_mode == "analytic":
        cfg = instance.get("config", {})
        mu = float(cfg.get("lognormal_mu", 0.0))
        sigma = float(cfg.get("lognormal_sigma", 0.0))
        e_xi = float(np.exp(mu + 0.5 * sigma * sigma))
        nominal = np.array([e["nominal_time"] for e in instance["edges"]],
                           dtype=float)
        mean_tt = nominal * (1.0 + e_xi)
    else:
        raise ValueError(f"unknown mean_mode: {mean_mode!r}")

    mean_scenario = {
        "scenario_id":  0,
        "probability":  1.0,
        "travel_times": [round(float(v), 4) for v in mean_tt.tolist()],
    }
    assert len(mean_scenario["travel_times"]) == num_edges
    return _replace_scenarios(instance, [mean_scenario], name_suffix="EV")


def make_single_scenario_instance(
    instance: Dict[str, Any],
    s:        int,
) -> Dict[str, Any]:
    src = instance["scenarios"][s]
    one = {
        "scenario_id":  0,
        "probability":  1.0,
        "travel_times": list(src["travel_times"]),
    }
    return _replace_scenarios(instance, [one], name_suffix=f"WS{s}")


def stage1_cost_from_routes(
    instance: Dict[str, Any],
    routes:   Dict[Any, List[Dict[str, Any]]],
) -> float:
    edge_cost = {e["edge_id"]: float(e["cost"]) for e in instance["edges"]}
    total = 0.0
    for _, route in routes.items():
        for r in route:
            total += edge_cost[int(r["edge_id"])]
    return total


def evaluate_policy_on_scenarios(
    instance:   Dict[str, Any],
    routes:     Dict[Any, List[Dict[str, Any]]],
    plan_times: Dict[Any, float],
    scenarios:  List[Dict[str, Any]],
) -> Dict[str, float]:
    tasks = instance["tasks"]
    alpha = float(instance["penalties"]["alpha_wait"])
    beta = float(instance["penalties"]["beta_late"])
    gamma = float(instance["penalties"]["gamma_early"])

    st = {t["task_id"]: float(t["service_time"]) for t in tasks}
    tw = {t["task_id"]: (float(t["time_window"][0]), float(t["time_window"][1]))
          for t in tasks}
    depot_starts = {t["task_id"] for t in tasks if t["is_depot_start"]}
    non_depot_ids = [t["task_id"] for t in tasks
                     if not t["is_depot_start"] and not t["is_depot_end"]]

    pred_of: Dict[int, Tuple[int, int]] = {}
    for _, route in routes.items():
        for r in route:
            j = int(r["to_task"])
            i = int(r["from_task"])
            e_idx = int(r["edge_id"])
            pred_of[j] = (i, e_idx)

    topo: List[int] = []
    resolved = set(depot_starts)
    pending: List[int] = list(pred_of.keys())
    progressed = True
    while pending and progressed:
        progressed = False
        still: List[int] = []
        for j in pending:
            i, _ = pred_of[j]
            if i in resolved:
                topo.append(j)
                resolved.add(j)
                progressed = True
            else:
                still.append(j)
        pending = still

    plan = {int(k): float(v) for k, v in plan_times.items()}

    exp_wait_t = exp_late_t = exp_early_t = 0.0
    for scen in scenarios:
        tt = scen["travel_times"]
        prob = float(scen.get("probability", 1.0 / len(scenarios)))

        T_vals: Dict[int, float] = {tid: 0.0 for tid in depot_starts}
        for j in topo:
            i, e_idx = pred_of[j]
            if i in T_vals:
                T_vals[j] = T_vals[i] + st[i] + float(tt[e_idx])

        s_wait = s_late = s_early = 0.0
        for i in non_depot_ids:
            Ti = T_vals.get(i)
            if Ti is None:
                continue
            a_i, b_i = tw[i]
            tau_i = plan.get(i, 0.0)
            s_wait += max(Ti - tau_i, 0.0)
            s_late += max(Ti - b_i, 0.0)
            s_early += max(a_i - Ti, 0.0)

        exp_wait_t += prob * s_wait
        exp_late_t += prob * s_late
        exp_early_t += prob * s_early

    return {
        "expected_recourse":   alpha * exp_wait_t + beta * exp_late_t + gamma * exp_early_t,
        "expected_wait_cost":  alpha * exp_wait_t,
        "expected_late_cost":  beta * exp_late_t,
        "expected_early_cost": gamma * exp_early_t,
        "expected_wait_time":  exp_wait_t,
        "expected_late_time":  exp_late_t,
        "expected_early_time": exp_early_t,
    }


def policy_total_cost_on(
    instance:   Dict[str, Any],
    routes:     Dict[Any, List[Dict[str, Any]]],
    plan_times: Dict[Any, float],
    scenarios:  List[Dict[str, Any]],
) -> Dict[str, float]:
    stage1 = stage1_cost_from_routes(instance, routes)
    rec = evaluate_policy_on_scenarios(instance, routes, plan_times, scenarios)
    out = dict(rec)
    out["stage1"] = stage1
    out["total"] = stage1 + rec["expected_recourse"]
    return out


def compute_vss_evpi_for_instance(
    instance: Dict[str, Any],
    cfg:      Dict[str, Any],
    verbose:  bool = True,
) -> Dict[str, Any]:
    meta = instance["metadata"]
    name = meta["name"]
    scale = meta.get("scale", "?")
    Omega = len(instance["scenarios"])
    scen = instance["scenarios"]

    row: Dict[str, Any] = {
        "instance_name": name,
        "scale": scale,
        "seed": meta.get("seed"),
        "num_platforms": meta.get("num_platforms"),
        "num_task_sets": meta.get("num_task_sets"),
        "num_tasks": meta.get("num_tasks"),
        "num_edges": meta.get("num_edges"),
        "num_scenarios": Omega,
    }

    common = dict(
        time_limit=cfg["time_limit"],
        mip_gap=cfg["mip_gap"],
        threads=cfg["threads"],
        verbose=cfg["verbose"],
    )

    t0 = time.time()
    rp_res = solve_problem(instance, **common)
    row["rp_time_s"] = time.time() - t0
    row["rp_mip_gap"] = rp_res.get("gap")

    if rp_res.get("objective") is None or not rp_res.get("routes"):
        row["note"] = "RP found no feasible solution; cannot compute VSS/EVPI"
        if verbose:
            print(f"  [warning] {name}: RP has no feasible solution; skipping.")
        return row

    RP = float(rp_res["objective"])
    row["RP"] = RP
    row["RP_stage1"] = float(rp_res["stage1_cost"])
    row["RP_recourse"] = float(rp_res["expected_recourse"])
    row["RP_solver_obj"] = RP

    if cfg["compute_vss"]:
        mean_inst = make_mean_value_instance(instance, mean_mode=cfg["mean_mode"])
        t0 = time.time()
        ev_res = solve_problem(mean_inst, **common)
        row["ev_time_s"] = time.time() - t0
        row["ev_mip_gap"] = ev_res.get("gap")

        if ev_res.get("objective") is None or not ev_res.get("routes"):
            row["note"] = "EV found no feasible solution; VSS unavailable"
            if verbose:
                print(f"  [warning] {name}: EV has no feasible solution; skipping VSS.")
        else:
            from gurobi_solver import evaluate_fixed_first_stage_gurobi

            row["EV"] = float(ev_res["objective"])
            eev_eval = evaluate_fixed_first_stage_gurobi(
                instance,
                ev_res["routes"], ev_res["plan_times"],
                ev_res.get("convoy_flows", []),
                scen,
                time_limit=cfg["time_limit"], threads=cfg["threads"],
                verbose=cfg["verbose"],
            )
            if eev_eval is None:
                row["note"] = "EEV recourse infeasible; VSS unavailable"
                if verbose:
                    print(f"  [warning] {name}: EEV recourse infeasible; skipping VSS.")
            else:
                EEV = eev_eval["total"]
                row["EEV"] = EEV
                row["EEV_stage1"] = eev_eval["stage1"]
                row["EEV_recourse"] = eev_eval["expected_recourse"]
                row["VSS"] = EEV - RP
                row["VSS_pct"] = 100.0 * (EEV - RP) / RP if RP else None

    if cfg["compute_evpi"]:
        t0 = time.time()
        ws_sum = 0.0
        ws_ok = True
        for s in range(Omega):
            sub = make_single_scenario_instance(instance, s)
            ws_res = solve_problem(sub, **common)
            if ws_res.get("objective") is None:
                ws_ok = False
                if verbose:
                    print(f"  [warning] {name}: scenario {s} WS subproblem has no feasible solution.")
                break
            p_s = float(scen[s].get("probability", 1.0 / Omega))
            ws_sum += p_s * float(ws_res["objective"])
        row["ws_time_s"] = time.time() - t0

        if ws_ok:
            WS = ws_sum
            row["WS"] = WS
            row["EVPI"] = RP - WS
            row["EVPI_pct"] = 100.0 * (RP - WS) / RP if RP else None
        else:
            row["note"] = "some WS subproblem has no feasible solution; EVPI unavailable"

    warns: List[str] = []
    WS = row.get("WS")
    EEV = row.get("EEV")
    if WS is not None and WS - RP > INEQUALITY_TOL * max(1.0, abs(RP)):
        warns.append("WS>RP")
    if EEV is not None and RP - EEV > INEQUALITY_TOL * max(1.0, abs(RP)):
        warns.append("RP>EEV")
    if row.get("VSS") is not None and row["VSS"] < -INEQUALITY_TOL * max(1.0, abs(RP)):
        warns.append("VSS<0")
    if row.get("EVPI") is not None and row["EVPI"] < -INEQUALITY_TOL * max(1.0, abs(RP)):
        warns.append("EVPI<0")
    if warns:
        row["consistency_warn"] = ",".join(warns)
        if verbose:
            print(f"  [consistency warning] {name}: {row['consistency_warn']} "
                  f"(usually due to a nonzero MIP gap; reduce mip_gap)")

    return row


def save_results(rows: List[Dict[str, Any]], out_path: Path,
                 verbose: bool = False) -> None:
    df = pd.DataFrame(rows)
    if df.empty:
        return

    out_path.parent.mkdir(parents=True, exist_ok=True)

    agg = None
    if "RP" in df.columns:
        df_ok = df[df["RP"].notna()].copy()
        if not df_ok.empty:
            metric_cols = [c for c in ["WS", "EV", "EEV", "RP",
                                       "EVPI", "VSS", "EVPI_pct", "VSS_pct",
                                       "rp_time_s", "ev_time_s", "ws_time_s"]
                           if c in df_ok.columns]
            group_keys = [k for k in ["scale", "num_scenarios"] if k in df_ok.columns]
            if group_keys and metric_cols:
                g = df_ok.groupby(group_keys)
                mean_df = g[metric_cols].mean().add_suffix("_mean")
                std_df = g[metric_cols].std().add_suffix("_std")
                cnt = g.size().rename("n_instances")
                agg = pd.concat([cnt, mean_df, std_df], axis=1).reset_index()

    with pd.ExcelWriter(out_path, engine="openpyxl") as w:
        df.to_excel(w, sheet_name="results", index=False)
        if agg is not None:
            agg.to_excel(w, sheet_name="aggregated", index=False)

    if verbose:
        n_sheets = 2 if agg is not None else 1
        print(f"[save] written to {out_path} (results {len(df)} rows, {n_sheets} sheets)")


def parse_scale_and_seed_from_path(path: Path) -> Tuple[str, Optional[int]]:
    stem = path.stem
    m = re.match(r"^([a-zA-Z]+)_(\d+)$", stem)
    if m:
        return m.group(1).lower(), int(m.group(2))
    return stem.split("_")[0].lower(), None


def sort_paths_by_scale(paths: List[Path]) -> List[Path]:
    def key(p: Path):
        scale, seed = parse_scale_and_seed_from_path(p)
        return (SCALE_ORDER.get(scale, 99), seed if seed is not None else 0, p.stem)
    return sorted(paths, key=key)


def discover_instances(instances_dir: Path,
                       scales: Optional[List[str]]) -> List[Path]:
    paths = list(instances_dir.glob("*.json"))
    if scales:
        keep = {s.lower() for s in scales}
        paths = [p for p in paths
                 if parse_scale_and_seed_from_path(p)[0] in keep]
    return sort_paths_by_scale(paths)


def _fmt(v: Any, width: int = 10, prec: int = 2) -> str:
    if v is None or (isinstance(v, float) and not np.isfinite(v)):
        return f"{'-':>{width}}"
    if isinstance(v, float):
        return f"{v:>{width}.{prec}f}"
    return f"{str(v):>{width}}"


def print_header() -> None:
    cols = (f"{'instance':<22}{'|O|':>5}{'WS':>11}{'EV':>11}{'EEV':>11}"
            f"{'RP':>11}{'EVPI':>10}{'EVPI%':>8}{'VSS':>10}{'VSS%':>8}{'t(s)':>9}")
    print("-" * len(cols))
    print(cols)
    print("-" * len(cols))


def print_row(row: Dict[str, Any]) -> None:
    t_total = sum(row.get(k, 0.0) or 0.0
                  for k in ("rp_time_s", "ev_time_s", "ws_time_s"))
    line = (
        f"{str(row.get('instance_name',''))[:22]:<22}"
        f"{_fmt(row.get('num_scenarios'), 5, 0)}"
        f"{_fmt(row.get('WS'), 11)}"
        f"{_fmt(row.get('EV'), 11)}"
        f"{_fmt(row.get('EEV'), 11)}"
        f"{_fmt(row.get('RP'), 11)}"
        f"{_fmt(row.get('EVPI'), 10)}"
        f"{_fmt(row.get('EVPI_pct'), 8)}"
        f"{_fmt(row.get('VSS'), 10)}"
        f"{_fmt(row.get('VSS_pct'), 8)}"
        f"{_fmt(t_total, 9, 1)}"
    )
    print(line)


def resolve_settings(args: argparse.Namespace) -> Dict[str, Any]:
    s = dict(SETTINGS)
    if args.instances_dir is not None:
        s["instances_dir"] = args.instances_dir
    if args.output is not None:
        s["output"] = args.output
    if args.time_limit is not None:
        s["time_limit"] = args.time_limit
    if args.mip_gap is not None:
        s["mip_gap"] = args.mip_gap
    if args.threads is not None:
        s["threads"] = args.threads
    if args.scales is not None:
        s["scales"] = ([x.strip() for x in args.scales.split(",") if x.strip()]
                       if args.scales.lower() != "all" else None)
    if args.no_vss:
        s["compute_vss"] = False
    if args.no_evpi:
        s["compute_evpi"] = False
    if args.verbose:
        s["verbose"] = True
    if args.no_incremental:
        s["no_incremental"] = True
    return s


def _solve_instance_worker(path_str: str, idx: int,
                           cfg: Dict[str, Any], result_q: "mp.Queue") -> None:
    try:
        with open(path_str, "r", encoding="utf-8") as f:
            instance = json.load(f)
        row = compute_vss_evpi_for_instance(
            instance, cfg, verbose=cfg["verbose"],
        )
        row["instance_id"] = idx
        result_q.put(("ok", row))
    except Exception as exc:
        result_q.put(("error", {
            "name": type(exc).__name__,
            "msg": str(exc),
            "tb": traceback.format_exc(),
        }))


def main() -> None:
    parser = argparse.ArgumentParser(
        description="S-VRPMS-CC VSS / EVPI experiment. Edit SETTINGS at the top of the file, "
                    "or override via the CLI.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--instances_dir", type=str, default=None,
                        help="instances directory (overrides SETTINGS['instances_dir'])")
    parser.add_argument("--output", type=str, default=None,
                        help="Excel output path")
    parser.add_argument("--scales", type=str, default=None,
                        help="comma-separated scale filter, e.g. 'small,medium'; 'all' means no filter")
    parser.add_argument("--time_limit", type=float, default=None,
                        help="time limit per solve_instance call (seconds)")
    parser.add_argument("--mip_gap", type=float, default=None,
                        help="MIP relative gap target (0.0 gives the cleanest VSS/EVPI)")
    parser.add_argument("--threads", type=int, default=None,
                        help="number of Gurobi threads")
    parser.add_argument("--no_vss", action="store_true", help="do not compute VSS this run")
    parser.add_argument("--no_evpi", action="store_true", help="do not compute EVPI this run")
    parser.add_argument("--verbose", action="store_true",
                        help="print full solver logs")
    parser.add_argument("--no_incremental", action="store_true",
                        help="disable incremental saving")
    args = parser.parse_args()

    cfg = resolve_settings(args)

    instances_dir = (Path(cfg["instances_dir"]) if cfg["instances_dir"]
                     else DEFAULT_INSTANCES_DIR)
    if not instances_dir.is_dir():
        print(f"[error] instances directory does not exist: {instances_dir.resolve()}")
        return

    paths = discover_instances(instances_dir, cfg["scales"])
    if not paths:
        print(f"[error] directory {instances_dir.resolve()} contains no matching *.json instances "
              f"(scales={cfg['scales']})")
        return

    output_path = Path(cfg["output"])
    print("=" * 70)
    print("S-VRPMS-CC  VSS / EVPI value assessment")
    print("=" * 70)
    print(f"Instances dir:      {instances_dir.resolve()}")
    print(f"Instances found:    {len(paths)}  (scales={cfg['scales'] or 'all'})")
    print(f"Solver:        gurobi_solver (extensive form), used for RP/EV/EEV/WS")
    print(f"Metrics:      VSS={cfg['compute_vss']}, EVPI={cfg['compute_evpi']}")
    print(f"Mean mode:      {cfg['mean_mode']}")
    print(f"Per-step time limit:  {cfg['time_limit']:.0f} s,  MIPGap={cfg['mip_gap']}")
    print(f"Output Excel:    {output_path.resolve()}")
    if cfg["compute_evpi"]:
        print("Note: EVPI solves one deterministic subproblem per scenario; larger |Omega| is more expensive.")

    print_header()

    rows: List[Dict[str, Any]] = []
    overall_t0 = time.time()

    for idx, p in enumerate(paths, start=1):
        result_q: "mp.Queue" = mp.Queue()
        proc = mp.Process(target=_solve_instance_worker,
                          args=(str(p), idx, cfg, result_q))
        proc.start()
        try:
            status, payload = result_q.get(timeout=PER_INSTANCE_TIME_LIMIT)
        except queue.Empty:
            proc.terminate()
            proc.join(timeout=10)
            if proc.is_alive():
                proc.kill()
                proc.join()
            continue
        proc.join()

        if status == "ok":
            rows.append(payload)
            print_row(payload)
        else:
            err = payload
            print(f"[error] while processing instance {p} failed: {err['name']}: {err['msg']}")
            print(err["tb"])
            scale_tag, seed_tag = parse_scale_and_seed_from_path(p)
            rows.append({
                "instance_id": idx,
                "instance_name": p.stem,
                "scale": scale_tag,
                "seed": seed_tag,
                "note": f"error: {err['name']}: {err['msg']}",
            })

        if not cfg["no_incremental"]:
            save_results(rows, output_path, verbose=False)

    save_results(rows, output_path, verbose=True)

    elapsed = time.time() - overall_t0
    print("-" * 70)
    print(f"All done: {len(rows)} instances, total elapsed {elapsed:.1f} s "
          f"({elapsed / 60:.1f} min)")
    print(f"Excel output: {output_path.resolve()}")
    print("=" * 70)


if __name__ == "__main__":
    main()