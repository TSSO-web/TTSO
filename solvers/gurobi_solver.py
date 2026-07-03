import argparse
import copy
import json
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import gurobipy as gp
from gurobipy import GRB


class InstanceData:

    def __init__(self, instance: Dict[str, Any]):
        self.raw = instance
        self.K: List[int] = list(range(instance["metadata"]["num_platforms"]))
        self.tasks: List[Dict[str, Any]] = instance["tasks"]
        self.task_sets: List[Dict[str, Any]] = instance["task_sets"]
        self.edges: List[Dict[str, Any]] = instance["edges"]
        self.scenarios: List[Dict[str, Any]] = instance["scenarios"]

        self.depot_start_ids: List[int] = [
            t["task_id"] for t in self.tasks if t["is_depot_start"]
        ]
        self.depot_end_ids: List[int] = [
            t["task_id"] for t in self.tasks if t["is_depot_end"]
        ]
        self.non_depot_ids: List[int] = [
            t["task_id"] for t in self.tasks
            if (not t["is_depot_start"] and not t["is_depot_end"])
        ]

        self.set_of_task: Dict[int, int] = {
            t["task_id"]: t["task_set_id"] for t in self.tasks
        }
        self.tw_of_task: Dict[int, Tuple[float, float]] = {
            t["task_id"]: (t["time_window"][0], t["time_window"][1])
            for t in self.tasks
        }
        self.st_of_task: Dict[int, float] = {
            t["task_id"]: t["service_time"] for t in self.tasks
        }

        self.tasks_in_set: Dict[int, List[int]] = {
            ts["set_id"]: list(ts["task_ids"]) for ts in self.task_sets
        }
        self.sv_of_set: Dict[int, int] = {
            ts["set_id"]: ts["support_value"] for ts in self.task_sets
        }
        self.all_set_ids: List[int] = [ts["set_id"] for ts in self.task_sets]
        self.depot_start_set_ids: List[int] = [
            ts["set_id"] for ts in self.task_sets if ts["is_depot_start"]
        ]
        self.depot_end_set_ids: List[int] = [
            ts["set_id"] for ts in self.task_sets if ts["is_depot_end"]
        ]
        self.non_depot_set_ids: List[int] = [
            ts["set_id"] for ts in self.task_sets
            if (not ts["is_depot_start"] and not ts["is_depot_end"])
        ]

        self.out_edges: Dict[int, List[int]] = {t["task_id"]: [] for t in self.tasks}
        self.in_edges: Dict[int, List[int]] = {t["task_id"]: [] for t in self.tasks}
        self.edge_idx_by_pair: Dict[Tuple[int, int], int] = {}
        for e in self.edges:
            eid = e["edge_id"]
            self.out_edges[e["from_task"]].append(eid)
            self.in_edges[e["to_task"]].append(eid)
            self.edge_idx_by_pair[(e["from_task"], e["to_task"])] = eid

        self.pairs_pq: List[Tuple[int, int]] = []
        for p in self.all_set_ids:
            if p in self.depot_end_set_ids:
                continue
            for q in self.all_set_ids:
                if q in self.depot_start_set_ids:
                    continue
                if q in self.depot_end_set_ids:
                    continue
                if p == q:
                    continue
                self.pairs_pq.append((p, q))

        self.alpha: float = instance["penalties"]["alpha_wait"]
        self.beta:  float = instance["penalties"]["beta_late"]
        self.gamma: float = instance["penalties"]["gamma_early"]
        self.Mt: float = instance["big_M"]["Mt"]
        self.MR: float = instance["big_M"]["MR"]

        self.nominal_time: List[float] = [e["nominal_time"] for e in self.edges]
        self.edge_cost: List[float] = [e["cost"] for e in self.edges]


def build_extensive_form(
    inst: InstanceData,
    gurobi_params: Optional[Dict[str, Any]] = None,
) -> Tuple[gp.Model, Dict[str, Any]]:
    model = gp.Model("S-VRPMS-CC-EF")

    if gurobi_params:
        for name, val in gurobi_params.items():
            model.setParam(name, val)


    x = model.addVars(
        inst.K, range(len(inst.edges)),
        vtype=GRB.BINARY, name="x",
    )

    d = model.addVars(
        inst.pairs_pq, vtype=GRB.BINARY, name="d",
    )

    tau = {}
    for t in inst.tasks:
        tid = t["task_id"]
        a, b = inst.tw_of_task[tid]
        tau[tid] = model.addVar(
            lb=a, ub=b, vtype=GRB.CONTINUOUS, name=f"tau_{tid}"
        )


    num_scenarios = len(inst.scenarios)
    Omega = range(num_scenarios)

    T = {}
    for s in Omega:
        for t in inst.tasks:
            tid = t["task_id"]
            a, b = inst.tw_of_task[tid]
            T[s, tid] = model.addVar(
                lb=0.0, ub=inst.Mt, vtype=GRB.CONTINUOUS,
                name=f"T_s{s}_i{tid}",
            )

    w = model.addVars(
        Omega, inst.non_depot_ids,
        lb=0.0, vtype=GRB.CONTINUOUS, name="w",
    )

    dplus = model.addVars(
        Omega, inst.non_depot_ids,
        lb=0.0, vtype=GRB.CONTINUOUS, name="dplus",
    )
    dminus = model.addVars(
        Omega, inst.non_depot_ids,
        lb=0.0, vtype=GRB.CONTINUOUS, name="dminus",
    )

    stage1_cost = gp.quicksum(
        inst.edge_cost[e] * x[k, e]
        for k in inst.K for e in range(len(inst.edges))
    )

    expected_recourse = gp.quicksum(
        inst.scenarios[s]["probability"] * (
            gp.quicksum(
                inst.alpha * w[s, i]
                + inst.beta * dplus[s, i]
                + inst.gamma * dminus[s, i]
                for i in inst.non_depot_ids
            )
        )
        for s in Omega
    )

    model.setObjective(stage1_cost + expected_recourse, GRB.MINIMIZE)


    for k in inst.K:
        model.addConstr(
            gp.quicksum(x[k, e]
                        for d_id in inst.depot_start_ids
                        for e in inst.out_edges[d_id]) <= 1,
            name=f"start_once_k{k}",
        )

    for k in inst.K:
        model.addConstr(
            gp.quicksum(x[k, e]
                        for d_id in inst.depot_end_ids
                        for e in inst.in_edges[d_id]) <= 1,
            name=f"end_once_k{k}",
        )

    for k in inst.K:
        for j in inst.non_depot_ids:
            model.addConstr(
                gp.quicksum(x[k, e] for e in inst.in_edges[j])
                - gp.quicksum(x[k, e] for e in inst.out_edges[j])
                == 0,
                name=f"flow_cons_k{k}_j{j}",
            )

    for j in inst.non_depot_ids:
        model.addConstr(
            gp.quicksum(x[k, e] for k in inst.K for e in inst.in_edges[j]) == 1,
            name=f"assign_once_j{j}",
        )

    for e_idx, e in enumerate(inst.edges):
        i, j = e["from_task"], e["to_task"]
        bar_t = inst.nominal_time[e_idx]
        st_i = inst.st_of_task[i]
        bar_x = gp.quicksum(x[k, e_idx] for k in inst.K)
        model.addConstr(
            tau[i] + st_i + bar_t - tau[j] <= inst.Mt * (1 - bar_x),
            name=f"plan_time_e{e_idx}",
        )

    for ts in inst.task_sets:
        if ts["is_depot_start"] or ts["is_depot_end"]:
            continue
        ids = inst.tasks_in_set[ts["set_id"]]
        for idx in range(1, len(ids)):
            model.addConstr(
                tau[ids[idx]] == tau[ids[0]],
                name=f"plan_sync_set{ts['set_id']}_i{ids[idx]}",
            )


    for (p, q) in inst.pairs_pq:
        model.addConstr(
            gp.quicksum(
                x[k, inst.edge_idx_by_pair[(i, j)]]
                for k in inst.K
                for i in inst.tasks_in_set[p]
                for j in inst.tasks_in_set[q]
                if (i, j) in inst.edge_idx_by_pair
            ) == inst.sv_of_set[q] * d[p, q],
            name=f"convoy_flow_p{p}_q{q}",
        )

    for (p, q) in inst.pairs_pq:
        for m in inst.all_set_ids:
            if m == p or m == q:
                continue
            if m in inst.depot_end_set_ids:
                continue
            model.addConstr(
                gp.quicksum(
                    x[k, inst.edge_idx_by_pair[(i, j)]]
                    for k in inst.K
                    for i in inst.tasks_in_set[m]
                    for j in inst.tasks_in_set[q]
                    if (i, j) in inst.edge_idx_by_pair
                ) <= inst.MR * (1 - d[p, q]),
                name=f"unique_pred_p{p}_q{q}_m{m}",
            )

    for q in inst.all_set_ids:
        if q in inst.depot_start_set_ids:
            continue
        if q in inst.depot_end_set_ids:
            continue
        model.addConstr(
            gp.quicksum(
                d[p, q] for p in inst.all_set_ids
                if (p, q) in inst.pairs_pq
            ) == 1,
            name=f"unique_in_q{q}",
        )


    for s in Omega:
        scen_times = inst.scenarios[s]["travel_times"]

        for e_idx, e in enumerate(inst.edges):
            i, j = e["from_task"], e["to_task"]
            t_tilde = scen_times[e_idx]
            st_i = inst.st_of_task[i]
            bar_x = gp.quicksum(x[k, e_idx] for k in inst.K)
            model.addConstr(
                T[s, i] + st_i + t_tilde - T[s, j] <= inst.Mt * (1 - bar_x),
                name=f"rec_time_s{s}_e{e_idx}",
            )

        for ts in inst.task_sets:
            if ts["is_depot_start"] or ts["is_depot_end"]:
                continue
            ids = inst.tasks_in_set[ts["set_id"]]
            for idx in range(1, len(ids)):
                model.addConstr(
                    T[s, ids[idx]] == T[s, ids[0]],
                    name=f"rec_sync_s{s}_set{ts['set_id']}_i{ids[idx]}",
                )


        for i in inst.non_depot_ids:
            a_i, b_i = inst.tw_of_task[i]
            model.addConstr(
                T[s, i] - b_i <= dplus[s, i],
                name=f"tw_late_s{s}_i{i}",
            )
            model.addConstr(
                a_i - T[s, i] <= dminus[s, i],
                name=f"tw_early_s{s}_i{i}",
            )

        for i in inst.non_depot_ids:
            model.addConstr(
                w[s, i] >= T[s, i] - tau[i],
                name=f"wait_s{s}_i{i}",
            )

    for d_id in inst.depot_start_ids:
        tau[d_id].LB = 0.0
        tau[d_id].UB = 0.0
        for s in Omega:
            T[s, d_id].LB = 0.0
            T[s, d_id].UB = 0.0

    model.update()
    return model, {
        "x": x, "d": d, "tau": tau,
        "T": T, "w": w, "dplus": dplus, "dminus": dminus,
    }


def extract_solution(
    inst: InstanceData,
    model: gp.Model,
    vars_: Dict[str, Any],
) -> Dict[str, Any]:
    status = model.Status
    result: Dict[str, Any] = {
        "status": _status_string(status),
        "status_code": status,
        "runtime": model.Runtime,
    }

    if model.SolCount <= 0:
        result["objective"] = None
        result["bound"] = model.ObjBound if hasattr(model, "ObjBound") else None
        result["gap"] = None
        return result

    x = vars_["x"]
    d = vars_["d"]
    tau = vars_["tau"]
    T = vars_["T"]
    w = vars_["w"]
    dplus = vars_["dplus"]
    dminus = vars_["dminus"]

    result["objective"] = model.ObjVal
    result["bound"] = model.ObjBound
    result["gap"] = model.MIPGap if model.IsMIP else 0.0

    stage1 = sum(
        inst.edge_cost[e] * x[k, e].X
        for k in inst.K for e in range(len(inst.edges))
    )
    recourse = result["objective"] - stage1
    result["stage1_cost"] = stage1
    result["expected_recourse"] = recourse

    routes: Dict[int, List[Dict[str, Any]]] = {k: [] for k in inst.K}
    for k in inst.K:
        for e_idx, e in enumerate(inst.edges):
            if x[k, e_idx].X > 0.5:
                routes[k].append({
                    "edge_id": e_idx,
                    "from_task": e["from_task"],
                    "to_task": e["to_task"],
                    "from_set": e["from_set"],
                    "to_set": e["to_set"],
                })
    result["routes"] = routes

    active_pairs: List[Tuple[int, int]] = []
    for (p, q) in inst.pairs_pq:
        if d[p, q].X > 0.5:
            active_pairs.append((p, q))
    result["convoy_flows"] = active_pairs

    result["plan_times"] = {
        tid: tau[tid].X for tid in tau
    }

    scenario_detail: List[Dict[str, Any]] = []
    for s in range(len(inst.scenarios)):
        detail = {
            "scenario_id": s,
            "probability": inst.scenarios[s]["probability"],
            "realized_times": {i: T[s, i].X for i in range(len(inst.tasks))},
            "wait": {i: w[s, i].X for i in inst.non_depot_ids},
            "late": {i: dplus[s, i].X for i in inst.non_depot_ids},
            "early": {i: dminus[s, i].X for i in inst.non_depot_ids},
        }
        detail["recourse_cost"] = sum(
            inst.alpha * detail["wait"][i]
            + inst.beta * detail["late"][i]
            + inst.gamma * detail["early"][i]
            for i in inst.non_depot_ids
        )
        scenario_detail.append(detail)
    result["scenario_detail"] = scenario_detail

    return result


def _status_string(status_code: int) -> str:
    status_map = {
        GRB.LOADED:         "LOADED",
        GRB.OPTIMAL:        "OPTIMAL",
        GRB.INFEASIBLE:     "INFEASIBLE",
        GRB.INF_OR_UNBD:    "INF_OR_UNBD",
        GRB.UNBOUNDED:      "UNBOUNDED",
        GRB.CUTOFF:         "CUTOFF",
        GRB.ITERATION_LIMIT: "ITERATION_LIMIT",
        GRB.NODE_LIMIT:     "NODE_LIMIT",
        GRB.TIME_LIMIT:     "TIME_LIMIT",
        GRB.SOLUTION_LIMIT: "SOLUTION_LIMIT",
        GRB.INTERRUPTED:    "INTERRUPTED",
        GRB.NUMERIC:        "NUMERIC",
        GRB.SUBOPTIMAL:     "SUBOPTIMAL",
        GRB.INPROGRESS:     "INPROGRESS",
        GRB.USER_OBJ_LIMIT: "USER_OBJ_LIMIT",
    }
    return status_map.get(status_code, f"UNKNOWN({status_code})")


def evaluate_fixed_first_stage_gurobi(
    instance:     Dict[str, Any],
    routes:       Dict[Any, List[Dict[str, Any]]],
    plan_times:   Dict[Any, float],
    convoy_flows: List[Tuple[int, int]],
    scenarios:    List[Dict[str, Any]],
    time_limit:   Optional[float] = None,
    threads:      Optional[int]   = None,
    verbose:      bool            = False,
) -> Optional[Dict[str, float]]:
    sub = copy.deepcopy(instance)
    sub["scenarios"] = scenarios
    sub["metadata"] = dict(sub["metadata"])
    sub["metadata"]["num_scenarios"] = len(scenarios)
    inst = InstanceData(sub)

    params: Dict[str, Any] = {
        "OutputFlag": 1 if verbose else 0,
        "Presolve":   0,
        "Heuristics": 0.0,
    }
    if time_limit is not None:
        params["TimeLimit"] = float(time_limit)
    if threads is not None:
        params["Threads"] = int(threads)

    model, v = build_extensive_form(inst, params)
    x, d, tau = v["x"], v["d"], v["tau"]
    w, dplus, dminus = v["w"], v["dplus"], v["dminus"]

    used = set()
    for k, route in routes.items():
        kk = int(k)
        for r in route:
            used.add((kk, int(r["edge_id"])))
    for (k, e) in x:
        val = 1.0 if (k, e) in used else 0.0
        x[k, e].LB = val
        x[k, e].UB = val

    active = {(int(p), int(q)) for (p, q) in convoy_flows}
    for (p, q) in d:
        val = 1.0 if (p, q) in active else 0.0
        d[p, q].LB = val
        d[p, q].UB = val

    plan = {int(k): float(val) for k, val in plan_times.items()}
    for tid, var in tau.items():
        if tid in plan:
            var.LB = plan[tid]
            var.UB = plan[tid]

    model.optimize()
    if model.SolCount <= 0:
        return None

    total = float(model.ObjVal)
    stage1 = float(sum(
        inst.edge_cost[e] * x[k, e].X
        for k in inst.K for e in range(len(inst.edges))
    ))

    alpha, beta, gamma = inst.alpha, inst.beta, inst.gamma
    exp_w = exp_l = exp_e = 0.0
    for s in range(len(inst.scenarios)):
        prob = float(inst.scenarios[s]["probability"])
        exp_w += prob * sum(w[s, i].X      for i in inst.non_depot_ids)
        exp_l += prob * sum(dplus[s, i].X  for i in inst.non_depot_ids)
        exp_e += prob * sum(dminus[s, i].X for i in inst.non_depot_ids)

    return {
        "total":               total,
        "stage1":              stage1,
        "expected_recourse":   total - stage1,
        "expected_wait_cost":  alpha * exp_w,
        "expected_late_cost":  beta  * exp_l,
        "expected_early_cost": gamma * exp_e,
        "expected_wait_time":  exp_w,
        "expected_late_time":  exp_l,
        "expected_early_time": exp_e,
    }


def solve_instance(
    instance: Dict[str, Any],
    time_limit: Optional[float] = None,
    mip_gap: Optional[float] = None,
    threads: Optional[int] = None,
    verbose: bool = True,
    log_file: Optional[str] = None,
) -> Dict[str, Any]:
    inst = InstanceData(instance)

    gurobi_params: Dict[str, Any] = {}
    gurobi_params["OutputFlag"] = 1 if verbose else 0
    if log_file is not None:
        gurobi_params["LogFile"] = log_file
    if time_limit is not None:
        gurobi_params["TimeLimit"] = float(time_limit)
    if mip_gap is not None:
        gurobi_params["MIPGap"] = float(mip_gap)
    if threads is not None:
        gurobi_params["Threads"] = int(threads)

    gurobi_params["Presolve"] = 0
    gurobi_params["Heuristics"] = 0.0

    t0 = time.time()
    model, vars_ = build_extensive_form(inst, gurobi_params)
    build_time = time.time() - t0

    if verbose:
        print(f"[Gurobi] model built in {build_time:.2f} s. "
              f"num vars = {model.NumVars}, num constrs = {model.NumConstrs}")

    model.optimize()

    result = extract_solution(inst, model, vars_)
    result["build_time"] = build_time
    result["num_vars"] = model.NumVars
    result["num_constrs"] = model.NumConstrs
    result["instance_name"] = instance["metadata"]["name"]

    return result


def print_summary(result: Dict[str, Any]) -> None:
    print("=" * 70)
    print(f"Instance:           {result['instance_name']}")
    print(f"Solve status:       {result['status']}")
    print(f"Build time:       {result.get('build_time', 0):.2f} s")
    print(f"Solve time:       {result.get('runtime', 0):.2f} s")
    print(f"Num vars:         {result.get('num_vars', 'N/A')}")
    print(f"Num constrs:         {result.get('num_constrs', 'N/A')}")

    if result.get("objective") is None:
        print("No feasible solution found.")
        print("=" * 70)
        return

    print(f"Objective:         {result['objective']:.4f}")
    print(f"Lower bound:           {result['bound']:.4f}")
    print(f"Relative gap:       {result['gap']*100:.4f} %")
    print(f"  - Stage-1 cost:   {result['stage1_cost']:.4f}")
    print(f"  - Expected recourse:  {result['expected_recourse']:.4f}")

    print("Active convoy flows (p -> q):")
    for (p, q) in result["convoy_flows"]:
        print(f"    S_{p} -> S_{q}")

    print("Per-platform routes (task sequence):")
    for k, edges in result["routes"].items():
        if not edges:
            print(f"    k={k}: (unused)")
            continue
        seq = _reconstruct_sequence(edges)
        print(f"    k={k}: {' -> '.join(str(t) for t in seq)}")
    print("=" * 70)


def _reconstruct_sequence(edges: List[Dict[str, Any]]) -> List[int]:
    if not edges:
        return []
    out_map = {e["from_task"]: e["to_task"] for e in edges}
    from_set = set(e["from_task"] for e in edges)
    to_set = set(e["to_task"] for e in edges)
    starts = list(from_set - to_set)
    if not starts:
        return [e["from_task"] for e in edges] + [edges[-1]["to_task"]]
    cur = starts[0]
    seq = [cur]
    visited = set()
    while cur in out_map and cur not in visited:
        visited.add(cur)
        cur = out_map[cur]
        seq.append(cur)
    return seq


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Gurobi solver for the extensive form of S-VRPMS-CC",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--instance", type=str, required=True,
                        help="path to the instance JSON file")
    parser.add_argument("--time_limit", type=float, default=3600.0,
                        help="Gurobi time limit (seconds)")
    parser.add_argument("--mip_gap", type=float, default=0.01,
                        help="Gurobi MIP relative gap target")
    parser.add_argument("--threads", type=int, default=None,
                        help="number of Gurobi threads (adaptive by default)")
    parser.add_argument("--quiet", action="store_true",
                        help="do not print the Gurobi solve log")
    parser.add_argument("--log_file", type=str, default=None,
                        help="path to the Gurobi log file")
    parser.add_argument("--output", type=str, default=None,
                        help="output path for the result JSON (not saved by default; summary only)")
    args = parser.parse_args()

    with open(args.instance, "r", encoding="utf-8") as f:
        instance = json.load(f)

    result = solve_instance(
        instance,
        time_limit=args.time_limit,
        mip_gap=args.mip_gap,
        threads=args.threads,
        verbose=not args.quiet,
        log_file=args.log_file,
    )

    print_summary(result)

    if args.output is not None:
        out_path = Path(args.output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(_json_safe(result), f, ensure_ascii=False, indent=2)
        print(f"\nResults saved to {out_path}")


def _json_safe(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): _json_safe(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_json_safe(x) for x in obj]
    if isinstance(obj, tuple):
        return [_json_safe(x) for x in obj]
    return obj


if __name__ == "__main__":
    main()
