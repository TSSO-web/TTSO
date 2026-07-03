import argparse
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
def _json_safe(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): _json_safe(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_json_safe(x) for x in obj]
    if isinstance(obj, tuple):
        return [_json_safe(x) for x in obj]
    return obj

class ScenarioSubproblem:

    def __init__(
        self,
        inst: InstanceData,
        scenario_id: int,
        verbose: bool = False,
    ):
        self.inst = inst
        self.scenario_id = scenario_id
        self.scen_times: List[float] = inst.scenarios[scenario_id]["travel_times"]

        self.model = gp.Model(f"sub_s{scenario_id}")
        self.model.setParam("OutputFlag", 1 if verbose else 0)
        self.model.setParam("InfUnbdInfo", 1)
        self.model.setParam("Method", 1)

        self._build_once()

    def _build_once(self) -> None:
        inst = self.inst

        self.T: Dict[int, gp.Var] = {}
        for t in inst.tasks:
            tid = t["task_id"]
            if t["is_depot_start"]:
                self.T[tid] = self.model.addVar(
                    lb=0.0, ub=0.0,
                    vtype=GRB.CONTINUOUS, name=f"T_{tid}",
                )
            else:
                self.T[tid] = self.model.addVar(
                    lb=0.0, ub=inst.Mt,
                    vtype=GRB.CONTINUOUS, name=f"T_{tid}",
                )

        self.w: Dict[int, gp.Var] = {}
        self.dplus: Dict[int, gp.Var] = {}
        self.dminus: Dict[int, gp.Var] = {}
        for i in inst.non_depot_ids:
            self.w[i] = self.model.addVar(
                lb=0.0, vtype=GRB.CONTINUOUS, name=f"w_{i}"
            )
            self.dplus[i] = self.model.addVar(
                lb=0.0, vtype=GRB.CONTINUOUS, name=f"dp_{i}"
            )
            self.dminus[i] = self.model.addVar(
                lb=0.0, vtype=GRB.CONTINUOUS, name=f"dm_{i}"
            )

        self.model.setObjective(
            gp.quicksum(
                inst.alpha * self.w[i]
                + inst.beta * self.dplus[i]
                + inst.gamma * self.dminus[i]
                for i in inst.non_depot_ids
            ),
            GRB.MINIMIZE,
        )

        self.time_coupling_constrs: Dict[int, gp.Constr] = {}
        for e_idx, e in enumerate(inst.edges):
            i = e["from_task"]
            j = e["to_task"]
            t_tilde = self.scen_times[e_idx]
            st_i = inst.st_of_task[i]
            rhs_init = inst.Mt - st_i - t_tilde
            self.time_coupling_constrs[e_idx] = self.model.addConstr(
                self.T[i] - self.T[j] <= rhs_init,
                name=f"tc_e{e_idx}",
            )

        self.late_constrs: Dict[int, gp.Constr] = {}
        for i in inst.non_depot_ids:
            _, b_i = inst.tw_of_task[i]
            self.late_constrs[i] = self.model.addConstr(
                self.T[i] - self.dplus[i] <= b_i,
                name=f"late_i{i}",
            )

        self.early_constrs: Dict[int, gp.Constr] = {}
        for i in inst.non_depot_ids:
            a_i, _ = inst.tw_of_task[i]
            self.early_constrs[i] = self.model.addConstr(
                -self.T[i] - self.dminus[i] <= -a_i,
                name=f"early_i{i}",
            )

        self.wait_constrs: Dict[int, gp.Constr] = {}
        for i in inst.non_depot_ids:
            self.wait_constrs[i] = self.model.addConstr(
                self.T[i] - self.w[i] <= 0.0,
                name=f"wait_i{i}",
            )

        self.sync_constrs: Dict[Tuple[int, int], gp.Constr] = {}
        for set_id in inst.non_depot_set_ids:
            ids = inst.tasks_in_set[set_id]
            for idx in range(1, len(ids)):
                self.sync_constrs[(set_id, ids[idx])] = self.model.addConstr(
                    self.T[ids[idx]] - self.T[ids[0]] == 0.0,
                    name=f"rec_sync_set{set_id}_i{ids[idx]}",
                )

        self.model.update()

    def update_rhs(
        self,
        x_hat_sum_over_k: Dict[int, float],
        tau_hat: Dict[int, float],
    ) -> None:
        inst = self.inst

        for e_idx, e in enumerate(inst.edges):
            i = e["from_task"]
            t_tilde = self.scen_times[e_idx]
            st_i = inst.st_of_task[i]
            sum_xe = x_hat_sum_over_k.get(e_idx, 0.0)
            self.time_coupling_constrs[e_idx].RHS = (
                inst.Mt * (1.0 - sum_xe) - st_i - t_tilde
            )

        for i in inst.non_depot_ids:
            self.wait_constrs[i].RHS = float(tau_hat.get(i, 0.0))


    def solve(self) -> int:
        self.model.optimize()
        return self.model.Status

    def get_optimal_duals(self) -> Dict[str, Any]:
        return {
            "Q": self.model.ObjVal,
            "pi_mu":    {e: self.time_coupling_constrs[e].Pi
                         for e in self.time_coupling_constrs},
            "pi_plus":  {i: self.late_constrs[i].Pi
                         for i in self.late_constrs},
            "pi_minus": {i: self.early_constrs[i].Pi
                         for i in self.early_constrs},
            "pi_wait":  {i: self.wait_constrs[i].Pi
                         for i in self.wait_constrs},
        }

    def get_farkas_rays(self) -> Dict[str, Any]:
        return {
            "pi_mu":    {e: self.time_coupling_constrs[e].FarkasDual
                         for e in self.time_coupling_constrs},
            "pi_plus":  {i: self.late_constrs[i].FarkasDual
                         for i in self.late_constrs},
            "pi_minus": {i: self.early_constrs[i].FarkasDual
                         for i in self.early_constrs},
            "pi_wait":  {i: self.wait_constrs[i].FarkasDual
                         for i in self.wait_constrs},
        }

    def recourse_solution(self) -> Dict[str, Any]:
        inst = self.inst
        return {
            "T":      {tid: self.T[tid].X      for tid in self.T},
            "w":      {i: self.w[i].X          for i in inst.non_depot_ids},
            "dplus":  {i: self.dplus[i].X      for i in inst.non_depot_ids},
            "dminus": {i: self.dminus[i].X     for i in inst.non_depot_ids},
        }


def build_master_problem(
    inst: InstanceData,
    gurobi_params: Optional[Dict[str, Any]] = None,
) -> Tuple[gp.Model, Dict[str, Any]]:
    model = gp.Model("S-VRPMS-CC-Benders-Master")

    if gurobi_params:
        for name, val in gurobi_params.items():
            model.setParam(name, val)

    model.setParam("LazyConstraints", 1)

    num_scenarios = len(inst.scenarios)
    num_edges = len(inst.edges)


    x = model.addVars(
        inst.K, range(num_edges),
        vtype=GRB.BINARY, name="x",
    )

    d = model.addVars(
        inst.pairs_pq, vtype=GRB.BINARY, name="d",
    )

    tau: Dict[int, gp.Var] = {}
    for t in inst.tasks:
        tid = t["task_id"]
        a, b = inst.tw_of_task[tid]
        tau[tid] = model.addVar(
            lb=a, ub=b, vtype=GRB.CONTINUOUS, name=f"tau_{tid}"
        )

    eta = model.addVars(
        range(num_scenarios),
        lb=0.0, ub=GRB.INFINITY,
        vtype=GRB.CONTINUOUS, name="eta",
    )

    stage1_cost = gp.quicksum(
        inst.edge_cost[e] * x[k, e]
        for k in inst.K for e in range(num_edges)
    )
    expected_recourse_var = gp.quicksum(
        inst.scenarios[s]["probability"] * eta[s]
        for s in range(num_scenarios)
    )
    model.setObjective(stage1_cost + expected_recourse_var, GRB.MINIMIZE)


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

    for set_id in inst.non_depot_set_ids:
        ids = inst.tasks_in_set[set_id]
        for idx in range(1, len(ids)):
            model.addConstr(
                tau[ids[idx]] == tau[ids[0]],
                name=f"plan_sync_set{set_id}_i{ids[idx]}",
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

    for d_id in inst.depot_start_ids:
        tau[d_id].LB = 0.0
        tau[d_id].UB = 0.0

    model.update()
    return model, {"x": x, "d": d, "tau": tau, "eta": eta}


def _sum_x_over_k(
    x_vars: Dict[Tuple[int, int], gp.Var],
    x_hat: Dict[Tuple[int, int], float],
    K: List[int],
    num_edges: int,
) -> Dict[int, float]:
    out: Dict[int, float] = {}
    for e in range(num_edges):
        s = 0.0
        for k in K:
            s += x_hat[(k, e)]
        out[e] = s
    return out


def _build_optimality_cut(
    inst: InstanceData,
    s: int,
    duals: Dict[str, Any],
    master_vars: Dict[str, Any],
    coef_tol: float = 1e-9,
) -> Tuple[gp.LinExpr, float]:
    x_vars = master_vars["x"]
    tau_vars = master_vars["tau"]
    scen_times = inst.scenarios[s]["travel_times"]
    Mt = inst.Mt

    pi_mu    = duals["pi_mu"]
    pi_plus  = duals["pi_plus"]
    pi_minus = duals["pi_minus"]
    pi_wait  = duals["pi_wait"]

    const = 0.0
    for e_idx, e in enumerate(inst.edges):
        pi_e = pi_mu[e_idx]
        if abs(pi_e) < coef_tol:
            continue
        i = e["from_task"]
        st_i = inst.st_of_task[i]
        t_tilde = scen_times[e_idx]
        const += pi_e * (Mt - st_i - t_tilde)

    for i in inst.non_depot_ids:
        a_i, b_i = inst.tw_of_task[i]
        const += pi_plus[i] * b_i
        const += pi_minus[i] * (-a_i)

    coeffs: List[float] = []
    vars_: List[gp.Var] = []

    for e_idx in range(len(inst.edges)):
        pi_e = pi_mu[e_idx]
        if abs(pi_e) < coef_tol:
            continue
        coef = -Mt * pi_e
        for k in inst.K:
            coeffs.append(coef)
            vars_.append(x_vars[k, e_idx])

    for i in inst.non_depot_ids:
        pi_w = pi_wait[i]
        if abs(pi_w) < coef_tol:
            continue
        coeffs.append(pi_w)
        vars_.append(tau_vars[i])

    cut_rhs = gp.LinExpr(coeffs, vars_)
    cut_rhs.addConstant(const)

    return cut_rhs, duals["Q"]


def _build_feasibility_cut(
    inst: InstanceData,
    s: int,
    farkas: Dict[str, Any],
    master_vars: Dict[str, Any],
    coef_tol: float = 1e-9,
) -> gp.LinExpr:
    dummy = {"Q": 0.0, **farkas}
    expr, _ = _build_optimality_cut(inst, s, dummy, master_vars, coef_tol)
    return expr


class BendersSolver:

    CUT_VIOLATION_TOL = 1e-5

    def __init__(
        self,
        inst: InstanceData,
        gurobi_params: Optional[Dict[str, Any]] = None,
        verbose_sub: bool = False,
    ):
        self.inst = inst
        self.master, self.master_vars = build_master_problem(inst, gurobi_params)
        self.subproblems: List[ScenarioSubproblem] = [
            ScenarioSubproblem(inst, s, verbose=verbose_sub)
            for s in range(len(inst.scenarios))
        ]

        self.num_callbacks: int = 0
        self.num_optimality_cuts: int = 0
        self.num_feasibility_cuts: int = 0

        self._last_x_hat: Dict[Tuple[int, int], float] = {}
        self._last_tau_hat: Dict[int, float] = {}

    def _callback(self, model: gp.Model, where: int) -> None:
        if where != GRB.Callback.MIPSOL:
            return

        self.num_callbacks += 1
        inst = self.inst
        x_vars = self.master_vars["x"]
        tau_vars = self.master_vars["tau"]
        eta_vars = self.master_vars["eta"]

        all_x_vars = [x_vars[k, e] for k in inst.K for e in range(len(inst.edges))]
        x_values = model.cbGetSolution(all_x_vars)
        x_hat: Dict[Tuple[int, int], float] = {}
        idx = 0
        for k in inst.K:
            for e in range(len(inst.edges)):
                x_hat[(k, e)] = x_values[idx]
                idx += 1

        tau_hat: Dict[int, float] = {
            tid: model.cbGetSolution(tau_vars[tid])
            for tid in tau_vars
        }
        eta_hat: Dict[int, float] = {
            s: model.cbGetSolution(eta_vars[s])
            for s in range(len(inst.scenarios))
        }

        self._last_x_hat = x_hat
        self._last_tau_hat = tau_hat

        xe_sum = _sum_x_over_k(x_vars, x_hat, inst.K, len(inst.edges))

        for s, sp in enumerate(self.subproblems):
            sp.update_rhs(xe_sum, tau_hat)
            status = sp.solve()

            if status == GRB.OPTIMAL:
                duals = sp.get_optimal_duals()
                Q_s = duals["Q"]

                if eta_hat[s] < Q_s - self.CUT_VIOLATION_TOL:
                    cut_rhs, _ = _build_optimality_cut(
                        inst, s, duals, self.master_vars,
                    )
                    model.cbLazy(eta_vars[s] >= cut_rhs)
                    self.num_optimality_cuts += 1

            elif status == GRB.INFEASIBLE:
                farkas = sp.get_farkas_rays()
                cut_rhs = _build_feasibility_cut(
                    inst, s, farkas, self.master_vars,
                )
                model.cbLazy(cut_rhs <= 0)
                self.num_feasibility_cuts += 1

            else:
                print(f"[Benders warning] scenario {s} subproblem returned an abnormal status "
                      f"{_status_string(status)}; skipping this cut.")

    def solve(self) -> None:
        def _cb(model: gp.Model, where: int) -> None:
            self._callback(model, where)
        self.master.optimize(_cb)

    def extract_result(self) -> Dict[str, Any]:
        inst = self.inst
        model = self.master
        x_vars = self.master_vars["x"]
        d_vars = self.master_vars["d"]
        tau_vars = self.master_vars["tau"]
        eta_vars = self.master_vars["eta"]

        status_code = model.Status
        result: Dict[str, Any] = {
            "status": _status_string(status_code),
            "status_code": status_code,
            "runtime": model.Runtime,
            "num_benders_callbacks": self.num_callbacks,
            "num_optimality_cuts": self.num_optimality_cuts,
            "num_feasibility_cuts": self.num_feasibility_cuts,
        }

        if model.SolCount <= 0:
            result["objective"] = None
            result["bound"] = (model.ObjBound
                               if hasattr(model, "ObjBound") else None)
            result["gap"] = None
            return result

        result["objective"] = model.ObjVal
        result["bound"] = model.ObjBound
        result["gap"] = model.MIPGap if model.IsMIP else 0.0

        stage1 = sum(
            inst.edge_cost[e] * x_vars[k, e].X
            for k in inst.K for e in range(len(inst.edges))
        )
        result["stage1_cost"] = stage1

        expected_eta = sum(
            inst.scenarios[s]["probability"] * eta_vars[s].X
            for s in range(len(inst.scenarios))
        )
        result["expected_recourse"] = result["objective"] - stage1
        result["expected_eta"] = expected_eta

        routes: Dict[int, List[Dict[str, Any]]] = {k: [] for k in inst.K}
        for k in inst.K:
            for e_idx, e in enumerate(inst.edges):
                if x_vars[k, e_idx].X > 0.5:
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
            if d_vars[p, q].X > 0.5:
                active_pairs.append((p, q))
        result["convoy_flows"] = active_pairs

        result["plan_times"] = {
            tid: tau_vars[tid].X for tid in tau_vars
        }

        final_x_hat: Dict[Tuple[int, int], float] = {
            (k, e): x_vars[k, e].X
            for k in inst.K for e in range(len(inst.edges))
        }
        final_tau_hat: Dict[int, float] = {
            tid: tau_vars[tid].X for tid in tau_vars
        }
        xe_sum_final = _sum_x_over_k(
            x_vars, final_x_hat, inst.K, len(inst.edges)
        )

        scenario_detail: List[Dict[str, Any]] = []
        for s, sp in enumerate(self.subproblems):
            sp.update_rhs(xe_sum_final, final_tau_hat)
            sp.solve()
            if sp.model.Status != GRB.OPTIMAL:
                scenario_detail.append({
                    "scenario_id": s,
                    "probability": inst.scenarios[s]["probability"],
                    "note": f"final subproblem status = "
                            f"{_status_string(sp.model.Status)}",
                })
                continue
            rec = sp.recourse_solution()
            detail = {
                "scenario_id": s,
                "probability": inst.scenarios[s]["probability"],
                "realized_times": rec["T"],
                "wait":  rec["w"],
                "late":  rec["dplus"],
                "early": rec["dminus"],
            }
            detail["recourse_cost"] = sum(
                inst.alpha * rec["w"][i]
                + inst.beta  * rec["dplus"][i]
                + inst.gamma * rec["dminus"][i]
                for i in inst.non_depot_ids
            )
            scenario_detail.append(detail)
        result["scenario_detail"] = scenario_detail

        result["master_objval"] = model.ObjVal
        all_scen_priced = (
            len(scenario_detail) == len(self.subproblems)
            and all("recourse_cost" in sd for sd in scenario_detail)
        )
        if all_scen_priced:
            expected_recourse_true = sum(
                float(sd["probability"]) * float(sd["recourse_cost"])
                for sd in scenario_detail
            )
            result["expected_recourse"] = expected_recourse_true
            result["objective"] = stage1 + expected_recourse_true
            if result.get("bound") is not None and abs(result["objective"]) > 1e-12:
                result["gap"] = max(
                    0.0,
                    (result["objective"] - result["bound"]) / abs(result["objective"]),
                )

        return result


def solve_instance(
    instance: Dict[str, Any],
    time_limit: Optional[float] = None,
    mip_gap: Optional[float] = None,
    threads: Optional[int] = None,
    verbose: bool = True,
    log_file: Optional[str] = None,
    verbose_sub: bool = False,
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

    t0 = time.time()
    solver = BendersSolver(
        inst, gurobi_params=gurobi_params, verbose_sub=verbose_sub,
    )
    build_time = time.time() - t0

    if verbose:
        print(
            f"[Benders] master problem built in {build_time:.2f} s. "
            f"master vars = {solver.master.NumVars}, "
            f"constrs = {solver.master.NumConstrs}; "
            f"num subproblems = {len(solver.subproblems)}, "
            f"vars per subproblem ~ "
            f"{solver.subproblems[0].model.NumVars if solver.subproblems else 0}."
        )

    solver.solve()

    result = solver.extract_result()
    result["build_time"] = build_time
    result["num_vars"] = solver.master.NumVars
    result["num_constrs"] = solver.master.NumConstrs
    result["instance_name"] = instance["metadata"]["name"]
    result["solver"] = "benders"

    return result


def print_summary(result: Dict[str, Any]) -> None:
    print("=" * 70)
    print(f"Instance:             {result['instance_name']}")
    print(f"Solver:           Benders decomposition")
    print(f"Solve status:         {result['status']}")
    print(f"Build time:         {result.get('build_time', 0):.2f} s")
    print(f"Solve time:         {result.get('runtime', 0):.2f} s")
    print(f"Master vars:     {result.get('num_vars', 'N/A')}")
    print(f"Master constrs:     {result.get('num_constrs', 'N/A')}")
    print(f"Callbacks:         {result.get('num_benders_callbacks', 'N/A')}")
    print(f"Optimality cuts:       {result.get('num_optimality_cuts', 'N/A')}")
    print(f"Feasibility cuts:       {result.get('num_feasibility_cuts', 'N/A')}")

    if result.get("objective") is None:
        print("No feasible solution found.")
        print("=" * 70)
        return

    print(f"Objective:           {result['objective']:.4f}")
    print(f"Lower bound:             {result['bound']:.4f}")
    print(f"Relative gap:         {result['gap'] * 100:.4f} %")
    print(f"  - Stage-1 cost:     {result['stage1_cost']:.4f}")
    print(f"  - Expected recourse:    {result['expected_recourse']:.4f}")
    print(f"  - Expected eta (dual):  {result.get('expected_eta', 0):.4f}")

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


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Benders-decomposition solver for S-VRPMS-CC",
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
    parser.add_argument("--verbose_sub", action="store_true",
                        help="print the subproblem LP solve log (for debugging)")
    parser.add_argument("--log_file", type=str, default=None,
                        help="path to the Gurobi master-problem log file")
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
        verbose_sub=args.verbose_sub,
    )

    print_summary(result)

    if args.output is not None:
        out_path = Path(args.output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(_json_safe(result), f, ensure_ascii=False, indent=2)
        print(f"\nResults saved to {out_path}")


if __name__ == "__main__":
    main()
