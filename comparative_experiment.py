import argparse
import gc
import json
import re
import time
import traceback
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
import pandas as pd
from openpyxl.styles import PatternFill

from solvers.gurobi_solver import solve_instance as solve_gurobi
from solvers.benders_solver import solve_instance as solve_benders
from solvers.RGLS_solver import solve_instance as solve_RGLS


SETTINGS: Dict[str, Any] = {
    "run_gurobi": True,
    "run_benders": True,
    "run_RGLS": True,

    "time_limit": 3600.0,
    "mip_gap": 0,
    "threads": None,

    "instances_dir": None,
    "output": "comparative_results.xlsx",

    "verbose": False,
    "no_incremental": False,
}


DEFAULT_INSTANCES_DIR = Path(__file__).parent / "instances"

SCALE_ORDER: Dict[str, int] = {
    "small": 0,
    "medium": 1,
    "large": 2,
}


SOLVER_REGISTRY: List[Dict[str, Any]] = [
    {
        "key": "gurobi",
        "settings_flag": "run_gurobi",
        "label": "Gurobi extensive-form",
        "prefix": "gurobi",
        "short": "gurobi",
        "solve_fn": solve_gurobi,
        "field_overrides": {},
        "extra_fields": [],
    },
    {
        "key": "benders",
        "settings_flag": "run_benders",
        "label": "Branch-and-Benders-Cut",
        "prefix": "benders",
        "short": "benders",
        "solve_fn": solve_benders,
        "field_overrides": {
            "num_vars": "master_vars",
            "num_constrs": "master_constrs",
        },
        "extra_fields": [
            ("num_benders_callbacks", "num_callbacks"),
            ("num_optimality_cuts", "num_opt_cuts"),
            ("num_feasibility_cuts", "num_feas_cuts"),
        ],
    },
    {
        "key": "RGLS",
        "settings_flag": "run_RGLS",
        "label": "Pure RGLS (no Gurobi)",
        "prefix": "RGLS",
        "short": "RGLS",
        "solve_fn": solve_RGLS,
        "field_overrides": {},
        "extra_fields": [
            ("rgls_time", "construct_time_s"),
            ("rgls_feasible", "warm_feasible"),
            ("rgls_stage1_est", "warm_stage1_est"),
            ("rgls_chain_length", "warm_chain_length"),
            ("rgls_iterations", "iters"),
            ("rgls_best_iter", "best_iter"),
            ("rgls_init_cost", "init_cost"),
            ("rgls_final_cost", "final_cost"),
            ("rgls_terminated_by_time", "term_by_time"),
        ],
    },
]

COMMON_RESULT_FIELDS: List[Tuple[str, str]] = [
    ("status", "status"),
    ("runtime", "runtime_s"),
    ("_wall_time", "wall_time_s"),
    ("build_time", "build_time_s"),
    ("gap", "gap"),
    ("objective", "objective"),
    ("bound", "bound"),
    ("stage1_cost", "stage1_cost"),
    ("expected_recourse", "expected_recourse"),
    ("num_vars", "num_vars"),
    ("num_constrs", "num_constrs"),
    ("error", "error"),
]


EXCEL_RESULTS_COLUMNS: List[str] = [
    "instance_id",
    "instance_name",
    "size",
    "K",
    "N",
    "num_tasks",
    "num_edges",
    "num_scenarios",
    "seed",

    "gurobi_gap",
    "gurobi_runtime_s",
    "gurobi_objective",

    "benders_runtime_s",
    "benders_objective",

    "RGLS_runtime_s",
    "RGLS_objective",
]


def load_instance(path: Path) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def parse_scale_and_seed_from_path(path: Path) -> Tuple[str, Optional[int]]:
    stem = path.stem
    m = re.match(r"^([A-Za-z]+)_(\d+)$", stem)
    if m:
        return m.group(1).lower(), int(m.group(2))
    return "unknown", None


def sort_paths_by_scale(paths: List[Path]) -> List[Path]:

    def key(p: Path):
        scale, seed = parse_scale_and_seed_from_path(p)
        seed_key = seed if seed is not None else 10 ** 9
        return (SCALE_ORDER.get(scale, 99), scale, seed_key, p.name)

    return sorted(paths, key=key)


def get_instance_size(instance: Dict[str, Any]) -> Dict[str, Any]:
    meta = instance["metadata"]
    return {
        "size": meta.get("scale", "unknown"),
        "K": meta["num_platforms"],
        "N": meta["num_task_sets"],
        "num_tasks": meta["num_tasks"],
        "num_edges": meta["num_edges"],
        "num_scenarios": meta["num_scenarios"],
        "seed": meta.get("seed"),
    }


def run_solver_safely(
        name: str,
        solver_fn,
        instance: Dict[str, Any],
        time_limit: float,
        mip_gap: float,
        threads: Optional[int],
        verbose: bool,
) -> Dict[str, Any]:
    t0 = time.time()
    try:
        result = solver_fn(
            instance,
            time_limit=time_limit,
            mip_gap=mip_gap,
            threads=threads,
            verbose=verbose,
        )
        result["_wall_time"] = time.time() - t0
        return result
    except Exception as exc:
        print(f"\n[warning] {name} solve failed: {type(exc).__name__}: {exc}")
        traceback.print_exc()
        return {
            "status": "ERROR",
            "error": f"{type(exc).__name__}: {exc}",
            "_wall_time": time.time() - t0,
            "objective": None,
            "bound": None,
            "gap": None,
            "runtime": None,
        }


def extract_row_fields(spec: Dict[str, Any], result: Dict[str, Any]) -> Dict[str, Any]:
    prefix = spec["prefix"]
    overrides = spec.get("field_overrides", {})

    row: Dict[str, Any] = {}
    for res_key, default_suffix in COMMON_RESULT_FIELDS:
        suffix = overrides.get(res_key, default_suffix)
        row[f"{prefix}_{suffix}"] = result.get(res_key)

    status_key = f"{prefix}_status"
    if row.get(status_key) is None:
        row[status_key] = "N/A"

    for res_key, suffix in spec.get("extra_fields", []):
        row[f"{prefix}_{suffix}"] = result.get(res_key)

    return row


def compute_cross_solver_fields(
        enabled: List[Dict[str, Any]],
        results_by_key: Dict[str, Dict[str, Any]],
) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    if len(enabled) < 2:
        return out

    ref_spec = enabled[0]
    ref_key = ref_spec["key"]
    ref_res = results_by_key[ref_key]
    ref_obj = ref_res.get("objective")
    ref_rt = ref_res.get("runtime")

    for spec in enabled[1:]:
        key = spec["key"]
        res = results_by_key[key]

        obj = res.get("objective")
        if ref_obj is not None and obj is not None and abs(ref_obj) > 1e-9:
            out[f"{key}_vs_{ref_key}_obj_diff_pct"] = abs(obj - ref_obj) / abs(ref_obj) * 100.0
        else:
            out[f"{key}_vs_{ref_key}_obj_diff_pct"] = None

        rt = res.get("runtime")
        if ref_rt is not None and rt is not None and rt > 1e-9:
            out[f"speedup_{key}_over_{ref_key}"] = ref_rt / rt
        else:
            out[f"speedup_{key}_over_{ref_key}"] = None

    return out


def run_one_instance(
        instance_path: Path,
        idx: int,
        total: int,
        enabled: List[Dict[str, Any]],
        time_limit: float,
        mip_gap: float,
        threads: Optional[int],
        verbose: bool,
        console_cols: List[Tuple[str, str, int]],
) -> Dict[str, Any]:
    instance = load_instance(instance_path)
    size = get_instance_size(instance)
    instance_name = instance["metadata"].get("name", instance_path.stem)

    if verbose:
        print(f"\n===== ({idx}/{total}) {instance_path.name} =====")
        print(f"[{instance_name}]  size={size['size']}, "
              f"K={size['K']}, N={size['N']}, "
              f"|V|={size['num_tasks']}, |E|={size['num_edges']}, "
              f"|Omega|={size['num_scenarios']}, seed={size['seed']}")

    row: Dict[str, Any] = {
        "instance_id": idx,
        "instance_name": instance_name,
        "size": size["size"],
        "K": size["K"],
        "N": size["N"],
        "num_tasks": size["num_tasks"],
        "num_edges": size["num_edges"],
        "num_scenarios": size["num_scenarios"],
        "seed": size["seed"],
    }

    results_by_key: Dict[str, Dict[str, Any]] = {}
    for spec in enabled:
        if verbose:
            print(f"  > calling {spec['label']} ({spec['key']}) ...")
        res = run_solver_safely(
            spec["key"], spec["solve_fn"],
            instance, time_limit, mip_gap, threads, verbose,
        )
        results_by_key[spec["key"]] = res
        row.update(extract_row_fields(spec, res))

    row.update(compute_cross_solver_fields(enabled, results_by_key))
    print_row(row, console_cols)

    del instance
    return row


META_CONSOLE_COLS: List[Tuple[str, str, int]] = [
    ("instance_id", "instance_id", 11),
    ("size", "size", 8),
    ("K", "K", 3),
    ("N", "N", 3),
    ("num_scenarios", "omega", 5),
    ("seed", "seed", 6),
]


def build_console_cols(enabled: List[Dict[str, Any]]) -> List[Tuple[str, str, int]]:
    cols = list(META_CONSOLE_COLS)
    for spec in enabled:
        prefix = spec["prefix"]
        short = spec["short"]
        time_label = f"{short}_time(s)"
        obj_label = f"{short}_obj"
        cols.append((f"{prefix}_runtime_s", time_label, max(10, len(time_label))))
        cols.append((f"{prefix}_objective", obj_label, max(12, len(obj_label))))
    return cols


def _fmt_cell(key: str, val: Any) -> str:
    if val is None:
        return "--"
    if key.endswith("_runtime_s"):
        return f"{val:.2f}"
    if key.endswith("_gap"):
        return f"{val * 100:.2f}%"
    if key.endswith("_objective"):
        return f"{val:.3f}"
    return str(val)


def print_header(console_cols: List[Tuple[str, str, int]]) -> None:
    parts = [f"{label:<{w}}" for (_, label, w) in console_cols]
    line = " | ".join(parts)
    print()
    print(line)
    print("-" * len(line))


def print_row(row: Dict[str, Any], console_cols: List[Tuple[str, str, int]]) -> None:
    parts: List[str] = []
    for key, _label, w in console_cols:
        s = _fmt_cell(key, row.get(key))
        if len(s) > w:
            s = s[: w - 3] + "..."
        parts.append(f"{s:<{w}}")
    print(" | ".join(parts))


def _compute_summary(
        df: pd.DataFrame,
        enabled: List[Dict[str, Any]],
) -> pd.DataFrame:
    rows: List[Dict[str, Any]] = [
        {"metric": "total instances", "value": len(df)},
    ]

    for spec in enabled:
        prefix = spec["prefix"]
        label = spec["label"]
        obj_col = f"{prefix}_objective"
        rt_col = f"{prefix}_runtime_s"
        gap_col = f"{prefix}_gap"

        if obj_col not in df.columns:
            continue
        ok = df.dropna(subset=[obj_col])
        n_ok = len(ok)
        rows.append({"metric": f"{label} successful instances", "value": n_ok})
        if n_ok == 0:
            continue
        rows.append({"metric": f"{label} mean runtime (s)", "value": ok[rt_col].mean()})
        rows.append({"metric": f"{label} median runtime (s)", "value": ok[rt_col].median()})
        if gap_col in ok.columns:
            rows.append({"metric": f"{label} mean gap (%)",
                         "value": ok[gap_col].mean() * 100.0})

    if len(enabled) >= 2:
        ref_spec = enabled[0]
        ref_key = ref_spec["key"]
        ref_label = ref_spec["label"]
        ref_prefix = ref_spec["prefix"]

        for spec in enabled[1:]:
            key = spec["key"]
            label = spec["label"]
            prefix = spec["prefix"]
            diff_col = f"{key}_vs_{ref_key}_obj_diff_pct"
            sp_col = f"speedup_{key}_over_{ref_key}"
            ref_obj = f"{ref_prefix}_objective"
            cur_obj = f"{prefix}_objective"

            both_ok = df.dropna(subset=[ref_obj, cur_obj])
            n_both = len(both_ok)
            rows.append({"metric": f"{label} and {ref_label} both-successful instances", "value": n_both})
            if n_both == 0:
                continue
            if diff_col in both_ok.columns:
                rows.append({"metric": f"{label} vs {ref_label} mean relative objective diff (%)",
                             "value": both_ok[diff_col].mean()})
                rows.append({"metric": f"{label} vs {ref_label} max relative objective diff (%)",
                             "value": both_ok[diff_col].max()})
            if sp_col in both_ok.columns:
                n_faster = int((both_ok[sp_col] > 1.0).sum())
                rows.append({"metric": f"{label} faster than {ref_label} -- instances faster",
                             "value": n_faster})
                rows.append({"metric": f"{label} faster than {ref_label} -- instances slower",
                             "value": n_both - n_faster})
                rows.append({"metric": f"{label} vs {ref_label} mean speedup",
                             "value": both_ok[sp_col].mean()})

    return pd.DataFrame(rows)


def save_results_to_excel(
        rows: List[Dict[str, Any]],
        output_path: Path,
        enabled: List[Dict[str, Any]],
        verbose: bool = True,
) -> None:
    if not rows:
        print("[warning] no result rows; skipping Excel save.")
        return

    df_full = pd.DataFrame(rows)
    df_summary = _compute_summary(df_full, enabled)

    if EXCEL_RESULTS_COLUMNS:
        cols_to_keep = [c for c in EXCEL_RESULTS_COLUMNS if c in df_full.columns]
        missing = [c for c in EXCEL_RESULTS_COLUMNS if c not in df_full.columns]
        df_results = df_full[cols_to_keep]
        if verbose and missing:
            print(f"[note] the following columns were omitted from the results sheet due to missing data: {missing}")
    else:
        df_results = df_full

    output_path.parent.mkdir(parents=True, exist_ok=True)

    with pd.ExcelWriter(output_path, engine="openpyxl") as writer:
        df_results.to_excel(writer, sheet_name="results", index=False)
        df_summary.to_excel(writer, sheet_name="summary", index=False)

        for sheet_name, frame in [("results", df_results), ("summary", df_summary)]:
            if frame.empty:
                continue
            ws = writer.sheets[sheet_name]
            for col_idx, col in enumerate(frame.columns, start=1):
                sample = frame[col].head(200)
                content_lens = [
                    len(str(v)) if v is not None and pd.notna(v) else 0
                    for v in sample
                ]
                max_len = max([len(str(col))] + content_lens)
                letter = ws.cell(row=1, column=col_idx).column_letter
                ws.column_dimensions[letter].width = min(max_len + 2, 50)

        yellow_fill = PatternFill(start_color="FFFF00", end_color="FFFF00", fill_type="solid")
        runtime_cols_to_highlight = {
            "gurobi_runtime_s",
            "benders_runtime_s",
            "RGLS_runtime_s",
        }
        if not df_results.empty:
            ws_results = writer.sheets["results"]
            for col_idx, col_name in enumerate(df_results.columns, start=1):
                if col_name in runtime_cols_to_highlight:
                    for row_idx in range(1, len(df_results) + 2):
                        ws_results.cell(row=row_idx, column=col_idx).fill = yellow_fill

    if verbose:
        print(f"[save] results written to {output_path} "
              f"({len(rows)} rows, results columns {len(df_results.columns)}, "
              f"summary has {len(df_summary)} metrics)")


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
    if args.verbose:
        s["verbose"] = True
    if args.no_incremental:
        s["no_incremental"] = True
    return s


def resolve_enabled_solvers(
        cli_only: Optional[str],
        cli_skip: Optional[str],
) -> List[Dict[str, Any]]:
    all_keys = [s["key"] for s in SOLVER_REGISTRY]

    if cli_only:
        raw = [k.strip().lower() for k in cli_only.split(",") if k.strip()]
        unknown = [k for k in raw if k not in all_keys]
        if unknown:
            raise SystemExit(
                f"[error] unknown solver in --only: {unknown}. available: {all_keys}"
            )
        enabled_set = set(raw)
    else:
        enabled_set = {
            s["key"] for s in SOLVER_REGISTRY
            if SETTINGS.get(s["settings_flag"], True)
        }

    if cli_skip:
        raw = [k.strip().lower() for k in cli_skip.split(",") if k.strip()]
        unknown = [k for k in raw if k not in all_keys]
        if unknown:
            raise SystemExit(
                f"[error] unknown solver in --skip: {unknown}. available: {all_keys}"
            )
        enabled_set -= set(raw)

    enabled = [s for s in SOLVER_REGISTRY if s["key"] in enabled_set]
    if not enabled:
        raise SystemExit(
            "[error] no solver enabled.\n"
            "  - check run_gurobi / run_benders / run_RGLS in SETTINGS at the top of the file;\n"
            "  - or specify which solvers to run via --only gurobi,RGLS."
        )
    return enabled


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Gurobi / Benders / RGLS three-way comparison experiment. "
                    "edit SETTINGS at the top of the file, or override via the CLI.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--instances_dir", type=str, default=None,
                        help="instances directory (overrides SETTINGS['instances_dir'])")
    parser.add_argument("--output", type=str, default=None,
                        help="Excel output path (overrides SETTINGS['output'])")
    parser.add_argument("--time_limit", type=float, default=None,
                        help="per-solver per-instance time limit (seconds, overrides SETTINGS)")
    parser.add_argument("--mip_gap", type=float, default=None,
                        help="MIP relative gap target (overrides SETTINGS)")
    parser.add_argument("--threads", type=int, default=None,
                        help="number of Gurobi threads (overrides SETTINGS)")
    parser.add_argument("--verbose", action="store_true",
                        help="print full solver logs and detailed progress")
    parser.add_argument("--no_incremental", action="store_true",
                        help="disable incremental saving; write the Excel once after all runs finish")
    parser.add_argument("--only", type=str, default=None,
                        help="comma-separated: run only the listed solvers "
                             "(e.g. 'gurobi,RGLS'); overrides the SETTINGS switches")
    parser.add_argument("--skip", type=str, default=None,
                        help="comma-separated: skip the listed solvers (e.g. 'benders')")
    args = parser.parse_args()

    cfg = resolve_settings(args)
    enabled = resolve_enabled_solvers(args.only, args.skip)

    instances_dir = (Path(cfg["instances_dir"]) if cfg["instances_dir"]
                     else DEFAULT_INSTANCES_DIR)
    if not instances_dir.is_dir():
        print(f"[error] instances directory does not exist: {instances_dir.resolve()}")
        return

    raw_paths = list(instances_dir.glob("*.json"))
    if not raw_paths:
        print(f"[error] directory {instances_dir.resolve()} contains no *.json instance files")
        return
    paths = sort_paths_by_scale(raw_paths)

    scale_counter: Dict[str, int] = {}
    for p in paths:
        s, _ = parse_scale_and_seed_from_path(p)
        scale_counter[s] = scale_counter.get(s, 0) + 1
    scale_summary = ", ".join(
        f"{k}={v}" for k, v in sorted(scale_counter.items(),
                                      key=lambda kv: SCALE_ORDER.get(kv[0], 99))
    )

    enabled_str = " + ".join(f"{spec['label']} ({spec['key']})" for spec in enabled)
    output_path = Path(cfg["output"])
    print(f"Enabled solvers:    {enabled_str}")
    if len(enabled) >= 2:
        print(f"Reference baseline:      {enabled[0]['label']}  (used for speedup / obj_diff)")
    print(f"Instances dir:      {instances_dir.resolve()}")
    print(f"Instances found:    {len(paths)}  ({scale_summary})")
    print(f"Solve order:      small -> medium -> large (within a scale, ascending by seed)")
    print(f"Time limit:      {cfg['time_limit']:.0f} s / solver")
    print(f"MIPGap target:   {cfg['mip_gap']}")
    print(f"Output Excel:    {output_path.resolve()}")

    console_cols = build_console_cols(enabled)
    print_header(console_cols)

    rows: List[Dict[str, Any]] = []
    overall_t0 = time.time()

    for idx, p in enumerate(paths, start=1):
        try:
            row = run_one_instance(
                p,
                idx=idx,
                total=len(paths),
                enabled=enabled,
                time_limit=cfg["time_limit"],
                mip_gap=cfg["mip_gap"],
                threads=cfg["threads"],
                verbose=cfg["verbose"],
                console_cols=console_cols,
            )
            rows.append(row)
        except Exception as exc:
            print(f"[error] while processing instance {p} an uncaught exception occurred: "
                  f"{type(exc).__name__}: {exc}")
            traceback.print_exc()
            scale_tag, seed_tag = parse_scale_and_seed_from_path(p)
            rows.append({
                "instance_id": idx,
                "instance_name": p.stem,
                "size": scale_tag,
                "seed": seed_tag,
                "preprocess_error": f"{type(exc).__name__}: {exc}",
            })

        gc.collect()

        if not cfg["no_incremental"]:
            save_results_to_excel(rows, output_path, enabled, verbose=False)

    save_results_to_excel(rows, output_path, enabled, verbose=True)

    elapsed = time.time() - overall_t0
    print()
    print("=" * 70)
    print(f"All done: {len(rows)} instances, total elapsed {elapsed:.1f} s "
          f"({elapsed / 60:.1f} min)")
    print(f"Excel output: {output_path.resolve()}")
    print("=" * 70)


if __name__ == "__main__":
    main()
