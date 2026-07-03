from __future__ import annotations

import argparse
import os
import time
import traceback
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from gurobi_solver import (
    solve_instance as solve_gurobi,
    evaluate_fixed_first_stage_gurobi,
)
import generate_random_instances as gen


SETTINGS: Dict[str, Any] = {
    "experiment": "both",

    "time_limit": 3600.0,
    "mip_gap":    0.0,
    "threads":    None,

    "num_platforms": 5,
    "num_task_sets": 5,
    "omega_train":   20,
    "n_oos":         1000,

    "seeds": [101, 102, 103, 104, 105],

    "drop_non_optimal": True,

    "no_incremental": False,

    "output_dir": None,

    "verbose": False,
}

SIGMA_BASELINE = 0.6
RHO_BASELINE   = 0.3

SIGMA_VALUES = [0.2, 0.4, 0.6, 0.8, 1.0]
RHO_VALUES   = [0.0, 0.15, 0.30, 0.45, 0.60, 0.75, 0.90]

EXPERIMENTS: Dict[str, Dict[str, Any]] = {
    "sigma": {
        "param":     "sigma",
        "tag":       "exp2",
        "filename":  "exp2_sigma_sensitivity.xlsx",
        "values":    SIGMA_VALUES,
        "scen_base": 1000,
    },
    "rho": {
        "param":     "rho",
        "tag":       "exp_rho",
        "filename":  "exp_rho_correlation.xlsx",
        "values":    RHO_VALUES,
        "scen_base": 2000,
    },
}

METRICS: List[str] = [
    "num_tasks", "num_edges", "runtime_s",
    "in_total", "in_stage1", "in_recourse",
    "in_wait_cost", "in_late_cost", "in_early_cost",
    "in_wait_time", "in_late_time", "in_early_time",
    "oos_total", "oos_recourse",
    "oos_wait_cost", "oos_late_cost", "oos_early_cost",
    "oos_wait_time", "oos_late_time", "oos_early_time",
]


def result_columns(param: str) -> List[str]:
    return [
        param, "instance_seed", "instance_name",
        "num_tasks", "num_edges", "runtime_s", "status", "mip_gap",
        "in_total", "in_stage1", "in_recourse",
        "in_wait_cost", "in_late_cost", "in_early_cost",
        "in_wait_time", "in_late_time", "in_early_time",
        "oos_total", "oos_recourse",
        "oos_wait_cost", "oos_late_cost", "oos_early_cost",
        "oos_wait_time", "oos_late_time", "oos_early_time",
    ]


def sample_scenarios(instance: Dict[str, Any], mu: float, sigma: float,
                     rho: float, n: int, seed: int) -> List[Dict[str, Any]]:
    rng = np.random.default_rng(seed)
    num_sets_total = len(instance["task_sets"])
    pair_xi = gen.sample_pair_xi(num_sets_total, n, mu, sigma, rho, rng)
    return gen.assemble_scenarios(instance["edges"], pair_xi, n)


def build_instance(param: str, value: float, inst_seed: int,
                   scen_seed: int, omega: int, tag: str,
                   cfg: Dict[str, Any]) -> Tuple[Dict[str, Any], float, float, float]:
    conf = dict(gen.COMMON_CONFIG)
    conf.update(
        num_platforms=cfg["num_platforms"],
        num_task_sets=cfg["num_task_sets"],
        num_scenarios=omega,
        scale="medium",
        seed=inst_seed,
    )
    if param == "sigma":
        conf["lognormal_sigma"] = float(value)
    elif param == "rho":
        conf["pair_correlation"] = float(value)
    else:
        raise ValueError(f"unknown sweep parameter: {param!r}")

    inst = gen.generate_instance(conf)

    mu    = float(conf["lognormal_mu"])
    sigma = float(conf["lognormal_sigma"])
    rho   = float(conf["pair_correlation"])

    inst["metadata"] = dict(inst["metadata"])
    inst["metadata"]["name"] = (
        f"{tag}_train_inst{inst_seed}_scen{scen_seed}_omega{omega}"
    )
    return inst, mu, sigma, rho


def run_one(exp: Dict[str, Any], value: float, inst_seed: int,
            cfg: Dict[str, Any]) -> Tuple[Optional[Dict[str, Any]], str]:
    param     = exp["param"]
    tag       = exp["tag"]
    scen_seed = exp["scen_base"] + inst_seed
    omega     = cfg["omega_train"]

    inst, mu, sigma, rho = build_instance(param, value, inst_seed,
                                          scen_seed, omega, tag, cfg)
    meta = inst["metadata"]

    rp = solve_gurobi(
        inst,
        time_limit=cfg["time_limit"],
        mip_gap=cfg["mip_gap"],
        threads=cfg["threads"],
        verbose=cfg["verbose"],
    )
    status = rp.get("status", "UNKNOWN")

    if rp.get("objective") is None:
        return None, status
    if cfg["drop_non_optimal"] and status != "OPTIMAL":
        return None, status

    in_stage1   = float(rp["stage1_cost"])
    in_recourse = float(rp["expected_recourse"])
    in_total    = float(rp["objective"])
    routes      = rp["routes"]
    plan_times  = rp["plan_times"]
    convoy      = rp.get("convoy_flows", [])

    in_eval = evaluate_fixed_first_stage_gurobi(
        inst, routes, plan_times, convoy, inst["scenarios"],
        time_limit=cfg["time_limit"], threads=cfg["threads"], verbose=False,
    )
    if in_eval is None:
        print(f"    [warn] {meta['name']}: in-sample recourse infeasible; skipped.")
        return None, status

    oos_scen = sample_scenarios(inst, mu, sigma, rho, cfg["n_oos"], scen_seed)
    oos_eval = evaluate_fixed_first_stage_gurobi(
        inst, routes, plan_times, convoy, oos_scen,
        time_limit=cfg["time_limit"], threads=cfg["threads"], verbose=False,
    )
    if oos_eval is None:
        print(f"    [warn] {meta['name']}: out-of-sample recourse infeasible; skipped.")
        return None, status

    oos_recourse = float(oos_eval["expected_recourse"])

    row: Dict[str, Any] = {
        param:           float(value),
        "instance_seed": int(inst_seed),
        "instance_name": meta["name"],
        "num_tasks":     int(meta["num_tasks"]),
        "num_edges":     int(meta["num_edges"]),
        "runtime_s":     float(rp.get("runtime", 0.0)),
        "status":        status,
        "mip_gap":       rp.get("gap"),

        "in_total":      in_total,
        "in_stage1":     in_stage1,
        "in_recourse":   in_recourse,
        "in_wait_cost":  float(in_eval["expected_wait_cost"]),
        "in_late_cost":  float(in_eval["expected_late_cost"]),
        "in_early_cost": float(in_eval["expected_early_cost"]),
        "in_wait_time":  float(in_eval["expected_wait_time"]),
        "in_late_time":  float(in_eval["expected_late_time"]),
        "in_early_time": float(in_eval["expected_early_time"]),

        "oos_total":     in_stage1 + oos_recourse,
        "oos_recourse":  oos_recourse,
        "oos_wait_cost": float(oos_eval["expected_wait_cost"]),
        "oos_late_cost": float(oos_eval["expected_late_cost"]),
        "oos_early_cost": float(oos_eval["expected_early_cost"]),
        "oos_wait_time": float(oos_eval["expected_wait_time"]),
        "oos_late_time": float(oos_eval["expected_late_time"]),
        "oos_early_time": float(oos_eval["expected_early_time"]),
    }
    return row, status


def aggregate(df: pd.DataFrame, param: str) -> pd.DataFrame:
    if df.empty:
        return pd.DataFrame(columns=[param]
                            + [m + "_mean" for m in METRICS]
                            + [m + "_std" for m in METRICS])
    present = [m for m in METRICS if m in df.columns]
    grouped = df.groupby(param, sort=True)
    mean_df = grouped[present].mean().add_suffix("_mean")
    std_df  = grouped[present].std().add_suffix("_std")
    return pd.concat([mean_df, std_df], axis=1).reset_index()


def save_workbook(rows: List[Dict[str, Any]], param: str, path: Path) -> pd.DataFrame:
    cols = result_columns(param)
    df = pd.DataFrame(rows)
    df = df.reindex(columns=cols)
    if not df.empty:
        df = df.sort_values([param, "instance_seed"]).reset_index(drop=True)
    agg = aggregate(df, param)

    path.parent.mkdir(parents=True, exist_ok=True)
    with pd.ExcelWriter(path, engine="openpyxl") as writer:
        df.to_excel(writer, sheet_name="results", index=False)
        agg.to_excel(writer, sheet_name="aggregated", index=False)
    return df


def run_experiment(exp_key: str, cfg: Dict[str, Any], out_dir: Path) -> None:
    exp   = EXPERIMENTS[exp_key]
    param = exp["param"]
    path  = out_dir / exp["filename"]
    seeds = list(cfg["seeds"])

    print("=" * 78)
    print(f"Sweep: {param}   ->   {path.name}")
    print(f"  values : {exp['values']}")
    print(f"  seeds  : {seeds}   (in-sample Omega={cfg['omega_train']}, "
          f"OOS={cfg['n_oos']})")
    print(f"  fixed  : "
          + ("rho=%.2f" % RHO_BASELINE if param == "sigma"
             else "sigma=%.2f" % SIGMA_BASELINE))
    print("=" * 78)

    rows: List[Dict[str, Any]] = []
    total = len(exp["values"]) * len(seeds)
    done = 0

    for value in exp["values"]:
        for seed in seeds:
            done += 1
            label = f"[{done:>2}/{total}] {param}={value:<5} seed={seed}"
            t0 = time.time()
            try:
                row, status = run_one(exp, value, seed, cfg)
            except Exception as exc:
                print(f"  {label:<34} ERROR: {exc}")
                traceback.print_exc()
                continue

            dt = time.time() - t0
            if row is None:
                print(f"  {label:<34} skipped (status={status}, {dt:.1f}s)")
                continue

            rows.append(row)
            print(f"  {label:<34} {status:<9} "
                  f"in_total={row['in_total']:>11.2f}  "
                  f"oos_total={row['oos_total']:>11.2f}  ({dt:.1f}s)")

            if not cfg["no_incremental"]:
                save_workbook(rows, param, path)

    df = save_workbook(rows, param, path)
    print("-" * 78)
    print(f"  wrote {len(df)} rows -> {path}")
    if not df.empty:
        agg = aggregate(df, param)
        show = [param, "in_total_mean", "oos_total_mean",
                "in_recourse_mean", "oos_recourse_mean"]
        show = [c for c in show if c in agg.columns]
        with pd.option_context("display.width", 160,
                               "display.float_format", lambda v: f"{v:,.2f}"):
            print(agg[show].to_string(index=False))
    print()


def resolve_settings(args: argparse.Namespace) -> Dict[str, Any]:
    s = dict(SETTINGS)
    if args.experiment is not None:
        s["experiment"] = args.experiment
    if args.time_limit is not None:
        s["time_limit"] = args.time_limit
    if args.mip_gap is not None:
        s["mip_gap"] = args.mip_gap
    if args.threads is not None:
        s["threads"] = args.threads
    if args.n_oos is not None:
        s["n_oos"] = args.n_oos
    if args.omega_train is not None:
        s["omega_train"] = args.omega_train
    if args.seeds is not None:
        s["seeds"] = [int(x) for x in args.seeds.split(",") if x.strip()]
    if args.output_dir is not None:
        s["output_dir"] = args.output_dir
    if args.keep_non_optimal:
        s["drop_non_optimal"] = False
    if args.no_incremental:
        s["no_incremental"] = True
    if args.verbose:
        s["verbose"] = True
    return s


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Sensitivity-analysis runner for S-VRPMS-CC (paper Sec. IV-D).",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--experiment", choices=["sigma", "rho", "both"], default=None,
                   help="which sweep to run")
    p.add_argument("--time_limit", type=float, default=None,
                   help="time limit per Gurobi solve / evaluation (seconds)")
    p.add_argument("--mip_gap", type=float, default=None,
                   help="relative MIP gap for the exact first-stage solve")
    p.add_argument("--threads", type=int, default=None,
                   help="Gurobi thread count (default: adaptive)")
    p.add_argument("--n_oos", type=int, default=None,
                   help="number of out-of-sample scenarios")
    p.add_argument("--omega_train", type=int, default=None,
                   help="number of in-sample (SAA) scenarios")
    p.add_argument("--seeds", type=str, default=None,
                   help="comma-separated instance seeds, e.g. '101,102,103,104,105'")
    p.add_argument("--output_dir", type=str, default=None,
                   help="directory for the output workbooks "
                        "(default: this script's directory)")
    p.add_argument("--keep_non_optimal", action="store_true",
                   help="keep instances whose policy is not proven optimal")
    p.add_argument("--no_incremental", action="store_true",
                   help="write each workbook once at the end instead of per instance")
    p.add_argument("--verbose", action="store_true",
                   help="enable the Gurobi solver log")
    return p


def main() -> None:
    args = build_arg_parser().parse_args()
    cfg = resolve_settings(args)

    out_dir = (Path(cfg["output_dir"]).expanduser().resolve()
               if cfg["output_dir"] is not None
               else Path(__file__).resolve().parent)

    which = (["sigma", "rho"] if cfg["experiment"] == "both"
             else [cfg["experiment"]])

    print("Sensitivity analysis (medium configuration |K|=5, N=5)")
    print(f"  exact method : gurobi_solver (extensive form), "
          f"time_limit={cfg['time_limit']}s, mip_gap={cfg['mip_gap']}")
    print(f"  output dir   : {out_dir}")
    print(f"  sweeps       : {which}")
    print()

    for key in which:
        run_experiment(key, cfg, out_dir)

    print("Done.")


if __name__ == "__main__":
    main()