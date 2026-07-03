import argparse
import copy
import json
import math
import random
import time
from collections import defaultdict, deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Set, Tuple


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

        self.set_st: Dict[int, float] = {}
        for s in self.all_set_ids:
            tids = self.tasks_in_set[s]
            self.set_st[s] = self.st_of_task[tids[0]] if tids else 0.0

        if self.scenarios:
            mean_edge_t: List[float] = [0.0] * len(self.edges)
            for scen in self.scenarios:
                p = scen["probability"]
                tt = scen["travel_times"]
                for eid in range(len(self.edges)):
                    mean_edge_t[eid] += p * tt[eid]
        else:
            mean_edge_t = list(self.nominal_time)

        self.set_pair_mean_travel: Dict[Tuple[int, int], float] = {}
        self.set_pair_mean_cost:   Dict[Tuple[int, int], float] = {}
        for p in self.all_set_ids:
            tasks_p = self.tasks_in_set.get(p, [])
            if not tasks_p:
                continue
            for q in self.all_set_ids:
                if p == q:
                    continue
                tasks_q = self.tasks_in_set.get(q, [])
                if not tasks_q:
                    continue
                eid = self.edge_idx_by_pair.get((tasks_p[0], tasks_q[0]))
                if eid is None:
                    continue
                self.set_pair_mean_travel[(p, q)] = mean_edge_t[eid]
                self.set_pair_mean_cost[(p, q)] = self.edge_cost[eid]


@dataclass
class Solution:
    chain: List[int] = field(default_factory=list)

    platform_routes: Dict[int, List[Tuple[int, int]]] = field(default_factory=dict)
    x_assign: Dict[Tuple[int, int], int] = field(default_factory=dict)
    d_assign: Dict[Tuple[int, int], int] = field(default_factory=dict)
    tau: Dict[int, float] = field(default_factory=dict)

    feasible: bool = False
    cost: float = float("inf")
    stage1_cost: float = 0.0
    expected_recourse_est: float = 0.0
    infeasible_reason: str = ""

    expected_T_set: Dict[int, float] = field(default_factory=dict)
    recourse_per_set: Dict[int, float] = field(default_factory=dict)
    slack_per_set: Dict[int, float] = field(default_factory=dict)

    parent: Dict[int, int] = field(default_factory=dict)

    def clone(self) -> "Solution":
        return Solution(
            chain=list(self.chain),
            platform_routes={k: list(v) for k, v in self.platform_routes.items()},
            x_assign=dict(self.x_assign),
            d_assign=dict(self.d_assign),
            tau=dict(self.tau),
            feasible=self.feasible,
            cost=self.cost,
            stage1_cost=self.stage1_cost,
            expected_recourse_est=self.expected_recourse_est,
            infeasible_reason=self.infeasible_reason,
            expected_T_set=dict(self.expected_T_set),
            recourse_per_set=dict(self.recourse_per_set),
            slack_per_set=dict(self.slack_per_set),
            parent=dict(self.parent),
        )


def _chain_to_platform_routes(
    inst: InstanceData,
    chain: List[int],
) -> Optional[Dict[int, List[Tuple[int, int]]]]:
    K = inst.K
    num_agents = len(K)

    if not inst.depot_start_set_ids or not inst.depot_end_set_ids:
        return None
    d_minus_set = inst.depot_start_set_ids[0]
    d_plus_set = inst.depot_end_set_ids[0]

    seen: Set[int] = set()
    sv_prev_check = num_agents + 1
    for L in chain:
        if L in seen:
            return None
        if L in inst.depot_start_set_ids or L in inst.depot_end_set_ids:
            return None
        sv_L = inst.sv_of_set.get(L)
        if sv_L is None or sv_L > num_agents or sv_L < 1:
            return None
        if sv_L > sv_prev_check:
            return None
        sv_prev_check = sv_L
        seen.add(L)

    if (len(inst.tasks_in_set[d_minus_set]) < num_agents or
            len(inst.tasks_in_set[d_plus_set]) < num_agents):
        return None

    routes: Dict[int, List[Tuple[int, int]]] = {k: [(d_minus_set, k)] for k in K}
    active: List[int] = list(K)
    sv_prev = num_agents

    for L in chain:
        sv_L = inst.sv_of_set[L]
        if sv_L < sv_prev:
            n_leave = sv_prev - sv_L
            leavers = active[-n_leave:]
            active = active[:-n_leave]
            for p in leavers:
                routes[p].append((d_plus_set, p))
        if len(active) != sv_L:
            return None
        for i, p in enumerate(active):
            routes[p].append((L, i))
        sv_prev = sv_L

    for p in active:
        routes[p].append((d_plus_set, p))

    return routes


def _routes_to_x(
    inst: InstanceData,
    routes: Dict[int, List[Tuple[int, int]]],
) -> Optional[Dict[Tuple[int, int], int]]:
    x: Dict[Tuple[int, int], int] = {}
    for k, route in routes.items():
        for i in range(len(route) - 1):
            (set_i, idx_i) = route[i]
            (set_j, idx_j) = route[i + 1]
            tasks_i = inst.tasks_in_set[set_i]
            tasks_j = inst.tasks_in_set[set_j]
            if idx_i >= len(tasks_i) or idx_j >= len(tasks_j):
                return None
            from_task = tasks_i[idx_i]
            to_task = tasks_j[idx_j]
            eid = inst.edge_idx_by_pair.get((from_task, to_task))
            if eid is None:
                return None
            if (set_i in inst.depot_start_set_ids
                    and set_j in inst.depot_end_set_ids):
                continue
            x[(k, eid)] = 1
    return x


def _chain_to_d(
    inst: InstanceData,
    chain: List[int],
) -> Dict[Tuple[int, int], int]:
    d_start: Dict[Tuple[int, int], int] = {(p, q): 0 for (p, q) in inst.pairs_pq}
    if not inst.depot_start_set_ids:
        return d_start
    d_minus_set = inst.depot_start_set_ids[0]

    prev_set = d_minus_set
    for L in chain:
        key = (prev_set, L)
        if key in d_start:
            d_start[key] = 1
        prev_set = L
    return d_start


def _compute_tau_forward_min(
    inst: InstanceData,
    platform_routes: Dict[int, List[Tuple[int, int]]],
) -> Tuple[Dict[int, float], bool]:
    tau: Dict[int, float] = {t["task_id"]: 0.0 for t in inst.tasks}
    for d_id in inst.depot_start_ids:
        tau[d_id] = 0.0

    plan_feasible = True
    eps = 1e-9

    for k, route in platform_routes.items():
        try:
            task_seq = [inst.tasks_in_set[s][i] for (s, i) in route]
        except IndexError:
            return tau, False

        if task_seq:
            d_start_tid = task_seq[0]
            if d_start_tid in inst.depot_start_ids:
                tau[d_start_tid] = 0.0

        for idx in range(len(task_seq) - 1):
            cur = task_seq[idx]
            nxt = task_seq[idx + 1]
            eid = inst.edge_idx_by_pair.get((cur, nxt))
            if eid is None:
                return tau, False
            cand = tau[cur] + inst.st_of_task[cur] + inst.nominal_time[eid]

            a_nxt, b_nxt = inst.tw_of_task[nxt]
            if nxt in inst.depot_start_ids:
                tau[nxt] = 0.0
                if cand > eps:
                    plan_feasible = False
                continue

            new_tau = max(a_nxt, cand)
            if new_tau > b_nxt + eps:
                plan_feasible = False
                tau[nxt] = b_nxt
            else:
                tau[nxt] = new_tau

    return tau, plan_feasible


def _compute_tau_reverse_max(
    inst: InstanceData,
    platform_routes: Dict[int, List[Tuple[int, int]]],
) -> Dict[int, float]:
    tau: Dict[int, float] = {}
    for tid, (a_i, b_i) in inst.tw_of_task.items():
        tau[tid] = b_i
    for d_id in inst.depot_start_ids:
        tau[d_id] = 0.0

    for k, route in platform_routes.items():
        try:
            task_seq = [inst.tasks_in_set[s][i] for (s, i) in route]
        except IndexError:
            continue
        n = len(task_seq)
        if n < 2:
            continue

        for idx in range(n - 2, -1, -1):
            cur = task_seq[idx]
            nxt = task_seq[idx + 1]
            eid = inst.edge_idx_by_pair.get((cur, nxt))
            if eid is None:
                continue
            cap_from_next = tau[nxt] - inst.st_of_task[cur] - inst.nominal_time[eid]
            a_cur, b_cur = inst.tw_of_task[cur]
            new_tau = min(b_cur, cap_from_next)
            if new_tau < a_cur:
                new_tau = a_cur
            if cur in inst.depot_start_ids:
                new_tau = 0.0
            tau[cur] = new_tau

    return tau


class _OTPwl:
    __slots__ = ("left", "kinks")

    def __init__(self, left=0.0, kinks=None):
        self.left = left
        self.kinks = kinks if kinks is not None else []

    def add(self, o):
        return _OTPwl(self.left + o.left, self.kinks + o.kinks)

    def argmin(self):
        ks = sorted(self.kinks)
        s = self.left
        if s >= 0:
            return ks[0][0] if ks else 0.0
        for (x, dd) in ks:
            s += dd
            if s >= 0:
                return x
        return ks[-1][0] if ks else 0.0

    def clamp_left(self):
        ks = sorted(self.kinks)
        cur_old = self.left
        cur_new = cur_old if cur_old > 0.0 else 0.0
        new_left = cur_new
        nk = []
        for (x, dd) in ks:
            old_after = cur_old + dd
            new_after = old_after if old_after > 0.0 else 0.0
            delta = new_after - cur_new
            if delta > 1e-15 or delta < -1e-15:
                nk.append((x, delta))
            cur_old = old_after
            cur_new = new_after
        return _OTPwl(new_left, nk)


def _ot_isotonic(blocks):
    stack = []
    for h in blocks:
        f = h
        lvl = f.argmin()
        cnt = 1
        while stack and stack[-1][1] >= lvl - 1e-12:
            pf, plvl, pcnt = stack.pop()
            f = pf.add(f)
            lvl = f.argmin()
            cnt += pcnt
        stack.append((f, lvl, cnt))
    D = []
    for (f, lvl, cnt) in stack:
        D.extend([lvl] * cnt)
    D = [max(0.0, d) for d in D]
    for i in range(1, len(D)):
        if D[i] < D[i - 1]:
            D[i] = D[i - 1]
    return D


def _ot_spine(inst, x_assign):
    out_set = defaultdict(set)
    if not inst.depot_start_set_ids:
        return []
    ds = inst.depot_start_set_ids[0]
    de = set(inst.depot_end_set_ids)
    for (k, eid) in x_assign:
        e = inst.edges[eid]
        if e["to_set"] in de:
            continue
        out_set[e["from_set"]].add(e["to_set"])
    order = []
    cur = ds
    seen = set()
    while cur in out_set:
        nxts = out_set[cur] - seen
        if not nxts:
            break
        nxt = next(iter(nxts))
        order.append(nxt)
        seen.add(nxt)
        cur = nxt
    return order


def _ot_nominal(inst, p, q):
    tp = inst.tasks_in_set[p][0]
    tq = inst.tasks_in_set[q][0]
    eid = inst.edge_idx_by_pair.get((tp, tq))
    return inst.nominal_time[eid] if eid is not None else None


def _ot_leaving_groups(inst, spine):
    m = len(spine)
    sv = [inst.sv_of_set[L] for L in spine]
    groups = []
    for j in range(1, m + 1):
        sv_next = sv[j] if j < m else 0
        size = sv[j - 1] - sv_next
        if size > 0:
            groups.append((size, j))
    return groups


def _ot_group_tau(inst, spine, plen):
    de = inst.depot_end_set_ids[0]
    mission = inst.tw_of_task[inst.tasks_in_set[de][0]][1]
    tau = {}
    nxt_tau = mission
    nxt = de
    for k in range(plen - 1, -1, -1):
        L = spine[k]
        a, b = inst.tw_of_task[inst.tasks_in_set[L][0]]
        st_L = inst.set_st.get(L, 0.0)
        t_succ = _ot_nominal(inst, L, nxt)
        cap = (nxt_tau - st_L - t_succ) if t_succ is not None else b
        val = min(b, cap)
        if val < a:
            val = a
        tau[L] = val
        nxt_tau = val
        nxt = L
    return tau


def _ot_block(inst, L, E_k, tau_L):
    a, b = inst.tw_of_task[inst.tasks_in_set[L][0]]
    al, be, ga = inst.alpha, inst.beta, inst.gamma
    return _OTPwl(-ga, [(a - E_k, ga), (tau_L - E_k, al), (b - E_k, be)])


def _ot_block_w(inst, L, E_k, tau_L, w):
    a, b = inst.tw_of_task[inst.tasks_in_set[L][0]]
    al, be, ga = inst.alpha, inst.beta, inst.gamma
    return _OTPwl(-ga * w, [(a - E_k, ga * w),
                            (tau_L - E_k, al * w),
                            (b - E_k, be * w)])


def _ot_earliest_T(inst, x_assign, scen_idx):
    out_used = defaultdict(list)
    for (k, eid) in x_assign:
        out_used[inst.edges[eid]["from_task"]].append(eid)
    st = inst.scenarios[scen_idx]["travel_times"]
    T = {t["task_id"]: 0.0 for t in inst.tasks}
    for d_id in inst.depot_start_ids:
        T[d_id] = 0.0
    q = deque(inst.depot_start_ids)
    seen = set(inst.depot_start_ids)
    while q:
        cur = q.popleft()
        for eid in out_used[cur]:
            nxt = inst.edges[eid]["to_task"]
            cand = T[cur] + inst.st_of_task[cur] + st[eid]
            if cand > T[nxt]:
                T[nxt] = cand
            if nxt not in seen:
                seen.add(nxt)
                q.append(nxt)
    return T


def _evaluate_recourse_with_stats(
    inst: "InstanceData",
    x_assign: Dict[Tuple[int, int], int],
    tau: Dict[int, float],
) -> Tuple[float, Dict[int, float], Dict[int, float], Dict[int, float], Dict[int, float]]:
    alpha, beta, gamma = inst.alpha, inst.beta, inst.gamma
    spine = _ot_spine(inst, x_assign)
    if not spine:
        return 0.0, {}, {}, {}, {}

    m = len(spine)
    tau_set = _ot_group_tau(inst, spine, m)
    sv = [inst.sv_of_set[L] for L in spine]

    total = 0.0
    rec_per_set: Dict[int, float] = defaultdict(float)
    sumT_per_set: Dict[int, float] = defaultdict(float)
    cnt_per_set: Dict[int, float] = defaultdict(float)
    slack_per_set: Dict[int, float] = defaultdict(float)

    for s_idx, scen in enumerate(inst.scenarios):
        prob = scen["probability"]
        Ttask = _ot_earliest_T(inst, x_assign, s_idx)
        E = [Ttask[inst.tasks_in_set[L][0]] for L in spine]
        blocks = [_ot_block_w(inst, spine[k], E[k], tau_set[spine[k]], sv[k])
                  for k in range(m)]
        D = _ot_isotonic(blocks)
        for k in range(m):
            L = spine[k]
            Tk = E[k] + D[k]
            a, b = inst.tw_of_task[inst.tasks_in_set[L][0]]
            tau_L = tau_set[L]
            g = (alpha * max(Tk - tau_L, 0.0)
                 + beta * max(Tk - b, 0.0)
                 + gamma * max(a - Tk, 0.0))
            wgt = prob * sv[k]
            total += wgt * g
            rec_per_set[L] += wgt * g
            sumT_per_set[L] += wgt * Tk
            cnt_per_set[L] += wgt
            slack_per_set[L] += wgt * max(b - Tk, 0.0)

    expected_T_set: Dict[int, float] = {
        L: (sumT_per_set[L] / cnt_per_set[L] if cnt_per_set[L] > 0 else 0.0)
        for L in spine
    }
    for s in inst.depot_start_set_ids:
        expected_T_set[s] = 0.0
    return total, expected_T_set, dict(rec_per_set), dict(slack_per_set), tau_set


def evaluate_solution(
    inst: InstanceData,
    chain: List[int],
) -> Solution:
    sol = Solution(chain=list(chain))

    routes = _chain_to_platform_routes(inst, chain)
    if routes is None:
        sol.feasible = False
        sol.cost = float("inf")
        sol.infeasible_reason = "chain violates structural constraints (sv not monotonic / sv > K / not enough depot slots)"
        return sol
    sol.platform_routes = routes

    x_assign = _routes_to_x(inst, routes)
    if x_assign is None:
        sol.feasible = False
        sol.cost = float("inf")
        sol.infeasible_reason = "missing graph edge: cannot map chain onto x"
        return sol
    sol.x_assign = x_assign

    sol.d_assign = _chain_to_d(inst, chain)

    _, plan_feasible = _compute_tau_forward_min(inst, routes)
    if not plan_feasible:
        stage1 = sum(inst.edge_cost[eid] for (_, eid) in x_assign.keys())
        sol.feasible = False
        sol.stage1_cost = stage1
        sol.expected_recourse_est = float("inf")
        sol.cost = float("inf")
        sol.infeasible_reason = "plan_time infeasible under nominal times (time windows too tight)"
        return sol

    tau_opt = _compute_tau_reverse_max(inst, routes)

    recourse, expected_T_set, rec_per_set, slack_per_set, tau_set = \
        _evaluate_recourse_with_stats(inst, x_assign, tau_opt)
    for L, tv in tau_set.items():
        for tid in inst.tasks_in_set.get(L, []):
            tau_opt[tid] = tv
    sol.tau = tau_opt
    stage1 = sum(inst.edge_cost[eid] for (_, eid) in x_assign.keys())

    sol.feasible = True
    sol.stage1_cost = stage1
    sol.expected_recourse_est = recourse
    sol.cost = stage1 + recourse
    sol.expected_T_set = expected_T_set
    sol.recourse_per_set = rec_per_set
    sol.slack_per_set = slack_per_set
    return sol


def _set_to_set_cost(inst: InstanceData, p: int, q: int) -> float:
    val = inst.set_pair_mean_cost.get((p, q))
    if val is not None:
        return val
    tasks_p = inst.tasks_in_set.get(p, [])
    tasks_q = inst.tasks_in_set.get(q, [])
    if not tasks_p or not tasks_q:
        return float("inf")
    eid = inst.edge_idx_by_pair.get((tasks_p[0], tasks_q[0]))
    if eid is None:
        return float("inf")
    return inst.edge_cost[eid]


def _compute_partial_expected_T(
    inst: InstanceData,
    partial_chain: List[int],
) -> Dict[int, float]:
    expected_T: Dict[int, float] = {}
    if not inst.depot_start_set_ids:
        return expected_T
    d_minus = inst.depot_start_set_ids[0]
    expected_T[d_minus] = 0.0

    prev = d_minus
    cur_T = 0.0
    for L in partial_chain:
        mean_t = inst.set_pair_mean_travel.get((prev, L))
        if mean_t is None:
            mean_t = inst.Mt
        st_prev = inst.set_st.get(prev, 0.0)
        T_L = cur_T + st_prev + mean_t
        expected_T[L] = T_L
        prev = L
        cur_T = T_L

    return expected_T


def _proxy_insertion_cost_stage1(
    inst: InstanceData,
    chain: List[int],
    L: int,
    pos: int,
) -> float:
    if not inst.depot_start_set_ids or not inst.depot_end_set_ids:
        return float("inf")
    d_minus = inst.depot_start_set_ids[0]
    d_plus = inst.depot_end_set_ids[0]

    prev = chain[pos - 1] if pos > 0 else d_minus
    nxt = chain[pos] if pos < len(chain) else d_plus

    c_pl = _set_to_set_cost(inst, prev, L)
    c_ln = _set_to_set_cost(inst, L, nxt)
    c_pn = _set_to_set_cost(inst, prev, nxt)
    delta = c_pl + c_ln - c_pn
    return delta * inst.sv_of_set[L]


def _proxy_insertion_cost_stoch(
    inst: InstanceData,
    chain: List[int],
    expected_T: Dict[int, float],
    L: int,
    pos: int,
) -> float:
    if not inst.depot_start_set_ids or not inst.depot_end_set_ids:
        return float("inf")
    d_minus = inst.depot_start_set_ids[0]
    d_plus = inst.depot_end_set_ids[0]

    prev = chain[pos - 1] if pos > 0 else d_minus
    nxt = chain[pos] if pos < len(chain) else d_plus

    c_pl = _set_to_set_cost(inst, prev, L)
    c_ln = _set_to_set_cost(inst, L, nxt)
    c_pn = _set_to_set_cost(inst, prev, nxt)
    delta_1 = (c_pl + c_ln - c_pn) * inst.sv_of_set[L]

    T_prev = expected_T.get(prev, 0.0)
    st_prev = inst.set_st.get(prev, 0.0)
    mean_t_pl = inst.set_pair_mean_travel.get((prev, L))
    if mean_t_pl is None:
        return delta_1

    T_L_expect = T_prev + st_prev + mean_t_pl

    rep_task_L = inst.tasks_in_set[L][0]
    a_L, b_L = inst.tw_of_task[rep_task_L]

    wait_L = max(T_L_expect - b_L, 0.0)
    late_L = max(T_L_expect - b_L, 0.0)
    early_L = max(a_L - T_L_expect, 0.0)

    self_recourse = (inst.alpha * wait_L
                     + inst.beta  * late_L
                     + inst.gamma * early_L) * inst.sv_of_set[L]

    mean_t_ln = inst.set_pair_mean_travel.get((L, nxt))
    mean_t_pn = inst.set_pair_mean_travel.get((prev, nxt))
    if (mean_t_ln is None) or (mean_t_pn is None):
        return delta_1 + self_recourse

    st_L = inst.set_st.get(L, 0.0)
    d_extra = (mean_t_pl + st_L + mean_t_ln) - mean_t_pn
    if d_extra < 0.0:
        d_extra = 0.0

    LAM = 0.3
    downstream_sets = chain[pos:] + [d_plus]
    downstream_weight = 0.0
    for q_set in downstream_sets:
        if q_set in inst.depot_end_set_ids:
            continue
        downstream_weight += inst.sv_of_set.get(q_set, 0)
    downstream_extra = inst.alpha * d_extra * downstream_weight * LAM

    return delta_1 + self_recourse + downstream_extra


def _check_tw_feasibility_quick(
    inst: InstanceData,
    chain: List[int],
    expected_T: Dict[int, float],
    L: int,
    pos: int,
) -> bool:
    if not inst.depot_start_set_ids:
        return True
    d_minus = inst.depot_start_set_ids[0]

    prev = chain[pos - 1] if pos > 0 else d_minus
    T_prev = expected_T.get(prev, 0.0)
    st_prev = inst.set_st.get(prev, 0.0)
    mean_t_pl = inst.set_pair_mean_travel.get((prev, L))
    if mean_t_pl is None:
        return False

    T_L_est = T_prev + st_prev + mean_t_pl
    rep_task_L = inst.tasks_in_set[L][0]
    _, b_L = inst.tw_of_task[rep_task_L]

    BUFFER = 0.5 * mean_t_pl + 5.0
    return T_L_est <= b_L + BUFFER


def _nearest_neighbor_order(
    inst: InstanceData,
    start_set: int,
    candidate_sets: List[int],
) -> List[int]:
    ordered: List[int] = []
    remaining = list(candidate_sets)
    current = start_set
    while remaining:
        nxt = min(remaining, key=lambda s: _set_to_set_cost(inst, current, s))
        ordered.append(nxt)
        remaining.remove(nxt)
        current = nxt
    return ordered


def build_initial_chain(inst: InstanceData) -> List[int]:
    if not inst.depot_start_set_ids or not inst.non_depot_set_ids:
        return []
    d_minus_set = inst.depot_start_set_ids[0]

    svs_desc = sorted(
        {inst.sv_of_set[s] for s in inst.non_depot_set_ids},
        reverse=True,
    )

    chain: List[int] = []
    current = d_minus_set
    for sv in svs_desc:
        at_level = [s for s in inst.non_depot_set_ids if inst.sv_of_set[s] == sv]
        ordered = _nearest_neighbor_order(inst, current, at_level)
        chain.extend(ordered)
        if ordered:
            current = ordered[-1]

    if evaluate_solution(inst, chain).feasible:
        return chain
    return sorted(inst.non_depot_set_ids,
                  key=lambda s: (-inst.sv_of_set[s], s))


def destroy_random(
    inst: InstanceData,
    sol: Solution,
    q: int,
    rng: random.Random,
) -> Tuple[List[int], List[int]]:
    chain = list(sol.chain)
    if not chain:
        return chain, []
    q = min(q, len(chain))
    removed = rng.sample(chain, q)
    removed_set = set(removed)
    new_chain = [s for s in chain if s not in removed_set]
    return new_chain, removed


def destroy_worst(
    inst: InstanceData,
    sol: Solution,
    q: int,
    rng: random.Random,
) -> Tuple[List[int], List[int]]:
    chain = list(sol.chain)
    if not chain:
        return chain, []
    q = min(q, len(chain))
    if q <= 0:
        return chain, []

    if not inst.depot_start_set_ids or not inst.depot_end_set_ids:
        return chain, []
    d_minus = inst.depot_start_set_ids[0]
    d_plus = inst.depot_end_set_ids[0]

    contrib: List[Tuple[int, float]] = []
    for i, L in enumerate(chain):
        prev = chain[i - 1] if i > 0 else d_minus
        nxt = chain[i + 1] if i + 1 < len(chain) else d_plus
        c_in = _set_to_set_cost(inst, prev, L)
        c_out = _set_to_set_cost(inst, L, nxt)
        total = (c_in + c_out) * inst.sv_of_set[L]
        contrib.append((L, total))

    contrib.sort(key=lambda t: -t[1])
    removed: List[int] = []
    candidates = [c[0] for c in contrib]
    p_bias = 5.0
    while len(removed) < q and candidates:
        idx = int(len(candidates) * (rng.random() ** p_bias))
        idx = min(idx, len(candidates) - 1)
        chosen = candidates.pop(idx)
        removed.append(chosen)

    removed_set = set(removed)
    new_chain = [s for s in chain if s not in removed_set]
    return new_chain, removed


def destroy_segment(
    inst: InstanceData,
    sol: Solution,
    q: int,
    rng: random.Random,
) -> Tuple[List[int], List[int]]:
    chain = list(sol.chain)
    if not chain or q <= 0:
        return chain, []
    q = min(q, len(chain))
    start = rng.randint(0, len(chain) - q)
    removed = chain[start:start + q]
    new_chain = chain[:start] + chain[start + q:]
    return new_chain, list(removed)


def destroy_shaw(
    inst: InstanceData,
    sol: Solution,
    q: int,
    rng: random.Random,
) -> Tuple[List[int], List[int]]:
    chain = list(sol.chain)
    if not chain or q <= 0:
        return chain, []
    q = min(q, len(chain))

    seed = rng.choice(chain)
    removed: List[int] = [seed]

    p_bias = 5.0
    while len(removed) < q:
        anchor = rng.choice(removed)
        candidates = [s for s in chain if s not in removed]
        if not candidates:
            break

        def similarity(s: int) -> float:
            d_to = _set_to_set_cost(inst, anchor, s)
            d_from = _set_to_set_cost(inst, s, anchor)
            sv_diff = abs(inst.sv_of_set[s] - inst.sv_of_set[anchor])
            return d_to + d_from + 50.0 * sv_diff

        candidates.sort(key=similarity)
        idx = int(len(candidates) * (rng.random() ** p_bias))
        idx = min(idx, len(candidates) - 1)
        removed.append(candidates[idx])

    removed_set = set(removed)
    new_chain = [s for s in chain if s not in removed_set]
    return new_chain, removed


def destroy_critical(
    inst: InstanceData,
    sol: Solution,
    q: int,
    rng: random.Random,
) -> Tuple[List[int], List[int]]:
    chain = list(sol.chain)
    if not chain or q <= 0:
        return chain, []
    q = min(q, len(chain))

    if not sol.recourse_per_set:
        return destroy_worst(inst, sol, q, rng)

    scored: List[Tuple[int, float]] = []
    eps = 1e-9
    for L in chain:
        sc = sol.recourse_per_set.get(L, 0.0)
        st1 = 0.0
        try:
            idx = chain.index(L)
            d_minus = inst.depot_start_set_ids[0]
            d_plus = inst.depot_end_set_ids[0]
            prev = chain[idx - 1] if idx > 0 else d_minus
            nxt = chain[idx + 1] if idx + 1 < len(chain) else d_plus
            st1 = (_set_to_set_cost(inst, prev, L)
                   + _set_to_set_cost(inst, L, nxt)) * inst.sv_of_set[L]
        except ValueError:
            pass
        scored.append((L, sc + 0.01 * st1 + eps))

    scored.sort(key=lambda t: -t[1])
    candidates = [c[0] for c in scored]
    removed: List[int] = []
    p_bias = 5.0
    while len(removed) < q and candidates:
        idx = int(len(candidates) * (rng.random() ** p_bias))
        idx = min(idx, len(candidates) - 1)
        removed.append(candidates.pop(idx))

    removed_set = set(removed)
    new_chain = [s for s in chain if s not in removed_set]
    return new_chain, removed


def destroy_tw_violation(
    inst: InstanceData,
    sol: Solution,
    q: int,
    rng: random.Random,
) -> Tuple[List[int], List[int]]:
    chain = list(sol.chain)
    if not chain or q <= 0:
        return chain, []
    q = min(q, len(chain))

    if not sol.slack_per_set:
        return destroy_random(inst, sol, q, rng)

    scored: List[Tuple[int, float]] = []
    for L in chain:
        slack = sol.slack_per_set.get(L, 0.0)
        rec = sol.recourse_per_set.get(L, 0.0)
        score = 1.0 / (slack + 1.0) + 0.01 * rec
        scored.append((L, score))

    scored.sort(key=lambda t: -t[1])
    candidates = [c[0] for c in scored]
    removed: List[int] = []
    p_bias = 5.0
    while len(removed) < q and candidates:
        idx = int(len(candidates) * (rng.random() ** p_bias))
        idx = min(idx, len(candidates) - 1)
        removed.append(candidates.pop(idx))

    removed_set = set(removed)
    new_chain = [s for s in chain if s not in removed_set]
    return new_chain, removed


def destroy_layer_block(
    inst: InstanceData,
    sol: Solution,
    q: int,
    rng: random.Random,
) -> Tuple[List[int], List[int]]:
    chain = list(sol.chain)
    if not chain or q <= 0:
        return chain, []

    svs_in_chain = sorted({inst.sv_of_set[L] for L in chain}, reverse=True)
    if not svs_in_chain:
        return chain, []

    sv_pick = rng.choice(svs_in_chain)
    layer_sets = [L for L in chain if inst.sv_of_set[L] == sv_pick]

    if len(layer_sets) > q:
        layer_sets = rng.sample(layer_sets, q)

    removed_set = set(layer_sets)
    new_chain = [s for s in chain if s not in removed_set]
    return new_chain, layer_sets


def destroy_sv_boundary(
    inst: InstanceData,
    sol: Solution,
    q: int,
    rng: random.Random,
) -> Tuple[List[int], List[int]]:
    chain = list(sol.chain)
    if len(chain) < 2 or q <= 0:
        return chain, []

    boundaries: List[int] = []
    for i in range(len(chain) - 1):
        if inst.sv_of_set[chain[i]] > inst.sv_of_set[chain[i + 1]]:
            boundaries.append(i)

    if not boundaries:
        return destroy_random(inst, sol, q, rng)

    removed: List[int] = []
    used: Set[int] = set()
    rng.shuffle(boundaries)
    for bdx in boundaries:
        if len(removed) >= q:
            break
        for offset in (0, 1):
            cand = chain[bdx + offset]
            if cand not in used and len(removed) < q:
                removed.append(cand)
                used.add(cand)

    new_chain = [s for s in chain if s not in used]
    return new_chain, removed


DESTROY_OPERATORS: List[Tuple[str, Any]] = [
    ("random",       destroy_random),
    ("worst",        destroy_worst),
    ("segment",      destroy_segment),
    ("shaw",         destroy_shaw),
    ("critical",     destroy_critical),
    ("tw_violation", destroy_tw_violation),
    ("layer_block",  destroy_layer_block),
    ("sv_boundary",  destroy_sv_boundary),
]


def _feasible_insert_positions(
    chain: List[int],
    sv_of_set: Dict[int, int],
    sv_L: int,
) -> List[int]:
    positions: List[int] = []
    n = len(chain)
    for i in range(n + 1):
        ok_before = (i == 0) or (sv_of_set[chain[i - 1]] >= sv_L)
        ok_after = (i == n) or (sv_of_set[chain[i]] <= sv_L)
        if ok_before and ok_after:
            positions.append(i)
    return positions


def _proxy_insertion_cost(
    inst: InstanceData,
    chain: List[int],
    L: int,
    pos: int,
) -> float:
    return _proxy_insertion_cost_stage1(inst, chain, L, pos)


def _proxy_call(
    inst: InstanceData,
    chain: List[int],
    expected_T: Optional[Dict[int, float]],
    L: int,
    pos: int,
    use_stoch: bool,
) -> float:
    if use_stoch and expected_T is not None:
        return _proxy_insertion_cost_stoch(inst, chain, expected_T, L, pos)
    return _proxy_insertion_cost_stage1(inst, chain, L, pos)


def repair_greedy(
    inst: InstanceData,
    partial_chain: List[int],
    removed: List[int],
    rng: random.Random,
    use_stoch: bool = True,
    use_tw_filter: bool = True,
) -> Optional[List[int]]:
    chain = list(partial_chain)
    pending = list(removed)

    while pending:
        expected_T = _compute_partial_expected_T(inst, chain) if use_stoch else None

        best_set = None
        best_pos = -1
        best_delta = float("inf")

        for L in pending:
            sv_L = inst.sv_of_set[L]
            positions = _feasible_insert_positions(chain, inst.sv_of_set, sv_L)
            if not positions:
                continue
            for pos in positions:
                if use_tw_filter and expected_T is not None:
                    if not _check_tw_feasibility_quick(inst, chain, expected_T, L, pos):
                        continue
                delta = _proxy_call(inst, chain, expected_T, L, pos, use_stoch)
                if delta < best_delta:
                    best_delta = delta
                    best_set = L
                    best_pos = pos

        if best_set is None and use_tw_filter:
            for L in pending:
                sv_L = inst.sv_of_set[L]
                positions = _feasible_insert_positions(chain, inst.sv_of_set, sv_L)
                if not positions:
                    continue
                for pos in positions:
                    delta = _proxy_call(inst, chain, expected_T, L, pos, use_stoch)
                    if delta < best_delta:
                        best_delta = delta
                        best_set = L
                        best_pos = pos

        if best_set is None:
            return None

        chain = chain[:best_pos] + [best_set] + chain[best_pos:]
        pending.remove(best_set)

    return chain


def repair_regret(
    inst: InstanceData,
    partial_chain: List[int],
    removed: List[int],
    rng: random.Random,
    k: int = 2,
    use_stoch: bool = True,
    use_tw_filter: bool = True,
) -> Optional[List[int]]:
    chain = list(partial_chain)
    pending = list(removed)

    while pending:
        expected_T = _compute_partial_expected_T(inst, chain) if use_stoch else None

        best_choice: Optional[Tuple[int, int]] = None
        best_regret = -float("inf")
        tie_breaker_delta = float("inf")

        for L in pending:
            sv_L = inst.sv_of_set[L]
            positions = _feasible_insert_positions(chain, inst.sv_of_set, sv_L)
            if not positions:
                continue
            costs: List[Tuple[float, int]] = []
            for pos in positions:
                if use_tw_filter and expected_T is not None:
                    if not _check_tw_feasibility_quick(inst, chain, expected_T, L, pos):
                        continue
                delta = _proxy_call(inst, chain, expected_T, L, pos, use_stoch)
                costs.append((delta, pos))

            if not costs and use_tw_filter:
                for pos in positions:
                    delta = _proxy_call(inst, chain, expected_T, L, pos, use_stoch)
                    costs.append((delta, pos))

            if not costs:
                continue

            costs.sort()
            best_cost, best_pos = costs[0]
            kth_cost = costs[min(k - 1, len(costs) - 1)][0]
            regret = kth_cost - best_cost

            if (regret > best_regret) or (
                regret == best_regret and best_cost < tie_breaker_delta
            ):
                best_regret = regret
                tie_breaker_delta = best_cost
                best_choice = (L, best_pos)

        if best_choice is None:
            return None

        L_pick, pos_pick = best_choice
        chain = chain[:pos_pick] + [L_pick] + chain[pos_pick:]
        pending.remove(L_pick)

    return chain


def repair_random(
    inst: InstanceData,
    partial_chain: List[int],
    removed: List[int],
    rng: random.Random,
) -> Optional[List[int]]:
    chain = list(partial_chain)
    order = list(removed)
    rng.shuffle(order)

    for L in order:
        sv_L = inst.sv_of_set[L]
        positions = _feasible_insert_positions(chain, inst.sv_of_set, sv_L)
        if not positions:
            return None
        pos = rng.choice(positions)
        chain = chain[:pos] + [L] + chain[pos:]

    return chain


def repair_layer_opt(
    inst: InstanceData,
    partial_chain: List[int],
    removed: List[int],
    rng: random.Random,
) -> Optional[List[int]]:
    buckets: Dict[int, List[int]] = defaultdict(list)
    for L in partial_chain:
        buckets[inst.sv_of_set[L]].append(L)
    for L in removed:
        buckets[inst.sv_of_set[L]].append(L)

    if not inst.depot_start_set_ids:
        return None
    d_minus = inst.depot_start_set_ids[0]

    new_chain: List[int] = []
    prev = d_minus
    for sv in sorted(buckets.keys(), reverse=True):
        bucket = buckets[sv]
        if not bucket:
            continue
        ordered = _nearest_neighbor_order(inst, prev, bucket)
        new_chain.extend(ordered)
        if ordered:
            prev = ordered[-1]

    expected_n = len(partial_chain) + len(removed)
    if len(new_chain) != expected_n:
        return None
    return new_chain


REPAIR_OPERATORS: List[Tuple[str, Any]] = [
    ("greedy",     repair_greedy),
    ("regret2",    repair_regret),
    ("random",     repair_random),
    ("layer_opt",  repair_layer_opt),
]


def _ls_intra_layer_swap_pass(
    inst: InstanceData,
    sol: Solution,
) -> Tuple[Solution, bool]:
    chain = list(sol.chain)
    n = len(chain)
    for i in range(n - 1):
        if inst.sv_of_set[chain[i]] != inst.sv_of_set[chain[i + 1]]:
            continue
        new_chain = list(chain)
        new_chain[i], new_chain[i + 1] = new_chain[i + 1], new_chain[i]
        new_sol = evaluate_solution(inst, new_chain)
        if new_sol.feasible and new_sol.cost < sol.cost - 1e-9:
            return new_sol, True
    return sol, False


def _ls_or_opt_pass(
    inst: InstanceData,
    sol: Solution,
    rng: random.Random,
    max_tries: int = 50,
) -> Tuple[Solution, bool]:
    chain = list(sol.chain)
    n = len(chain)
    if n < 2:
        return sol, False

    indices = list(range(n))
    rng.shuffle(indices)

    tries = 0
    for i in indices:
        L = chain[i]
        sv_L = inst.sv_of_set[L]
        rest = chain[:i] + chain[i + 1:]
        positions = _feasible_insert_positions(rest, inst.sv_of_set, sv_L)
        for pos in positions:
            if pos == i:
                continue
            tries += 1
            if tries > max_tries:
                return sol, False
            new_chain = rest[:pos] + [L] + rest[pos:]
            new_sol = evaluate_solution(inst, new_chain)
            if new_sol.feasible and new_sol.cost < sol.cost - 1e-9:
                return new_sol, True

    return sol, False


def _vnd_descent(
    inst: InstanceData,
    sol: Solution,
    rng: random.Random,
    max_passes: int = 3,
    or_opt_max_tries: int = 50,
) -> Solution:
    cur = sol
    for _ in range(max_passes):
        improved_any = False
        cur, imp1 = _ls_intra_layer_swap_pass(inst, cur)
        if imp1:
            improved_any = True
            continue
        cur, imp2 = _ls_or_opt_pass(inst, cur, rng, max_tries=or_opt_max_tries)
        if imp2:
            improved_any = True
            continue
        if not improved_any:
            break
    return cur


@dataclass
class RGLSParams:
    time_limit: float = 600.0
    max_iterations: int = 5000
    q_min_frac: float = 0.10
    q_max_frac: float = 0.40
    sa_init_temp_frac: float = 0.05
    sa_cooling: float = 0.99975
    segment_size: int = 100
    react_factor: float = 0.10
    sigma1: float = 33.0
    sigma2: float = 13.0
    sigma3: float = 9.0
    sigma4: float = 0.0
    seed: int = 42
    verbose: bool = False
    print_every: int = 200

    use_stoch_proxy: bool = True
    use_tw_filter: bool = True

    use_vnd_on_best: bool = True
    vnd_max_passes: int = 3
    vnd_or_opt_max_tries: int = 50


@dataclass
class RGLSStats:
    iterations: int = 0
    best_iter: int = 0
    init_cost: float = 0.0
    final_cost: float = 0.0
    improvements: int = 0
    sa_accepts: int = 0
    rejects: int = 0
    infeasible_count: int = 0
    op_use_count: Dict[str, int] = field(default_factory=dict)
    op_total_score: Dict[str, float] = field(default_factory=dict)
    elapsed: float = 0.0
    terminated_by_time: bool = False

    vnd_calls: int = 0
    vnd_improvements: int = 0
    vnd_gain: float = 0.0


class RGLSSolver:

    def __init__(self, inst: InstanceData, params: RGLSParams):
        self.inst = inst
        self.params = params
        self.rng = random.Random(params.seed)

        self.destroy_ops = DESTROY_OPERATORS
        self.repair_ops = REPAIR_OPERATORS
        n_d = len(self.destroy_ops)
        n_r = len(self.repair_ops)

        self.w_destroy: List[float] = [1.0] * n_d
        self.w_repair: List[float] = [1.0] * n_r

        self.score_destroy: List[float] = [0.0] * n_d
        self.count_destroy: List[int] = [0] * n_d
        self.score_repair: List[float] = [0.0] * n_r
        self.count_repair: List[int] = [0] * n_r

        self.total_count_destroy: List[int] = [0] * n_d
        self.total_count_repair: List[int] = [0] * n_r
        self.total_score_destroy: List[float] = [0.0] * n_d
        self.total_score_repair: List[float] = [0.0] * n_r

        self.stats = RGLSStats()

    def _roulette(self, weights: List[float]) -> int:
        total = sum(weights)
        if total <= 0:
            return self.rng.randint(0, len(weights) - 1)
        r = self.rng.random() * total
        cum = 0.0
        for idx, w in enumerate(weights):
            cum += w
            if r <= cum:
                return idx
        return len(weights) - 1

    def _select_destroy(self) -> int:
        return self._roulette(self.w_destroy)

    def _select_repair(self) -> int:
        return self._roulette(self.w_repair)

    def _update_weights(self) -> None:
        r = self.params.react_factor
        for i in range(len(self.w_destroy)):
            cnt = self.count_destroy[i]
            if cnt > 0:
                avg = self.score_destroy[i] / cnt
                self.w_destroy[i] = (1.0 - r) * self.w_destroy[i] + r * avg
            if self.w_destroy[i] < 1e-3:
                self.w_destroy[i] = 1e-3
        for i in range(len(self.w_repair)):
            cnt = self.count_repair[i]
            if cnt > 0:
                avg = self.score_repair[i] / cnt
                self.w_repair[i] = (1.0 - r) * self.w_repair[i] + r * avg
            if self.w_repair[i] < 1e-3:
                self.w_repair[i] = 1e-3

        n_d = len(self.destroy_ops)
        n_r = len(self.repair_ops)
        self.score_destroy = [0.0] * n_d
        self.count_destroy = [0] * n_d
        self.score_repair = [0.0] * n_r
        self.count_repair = [0] * n_r

    def _call_repair(
        self,
        r_name: str,
        r_fn: Callable,
        partial_chain: List[int],
        removed: List[int],
    ) -> Optional[List[int]]:
        try:
            if r_name in ("greedy", "regret2"):
                return r_fn(
                    self.inst, partial_chain, removed, self.rng,
                    use_stoch=self.params.use_stoch_proxy,
                    use_tw_filter=self.params.use_tw_filter,
                )
            return r_fn(self.inst, partial_chain, removed, self.rng)
        except TypeError:
            return r_fn(self.inst, partial_chain, removed, self.rng)

    def run(self) -> Solution:
        params = self.params
        inst = self.inst
        t_start = time.time()

        chain0 = build_initial_chain(inst)
        sol_curr = evaluate_solution(inst, chain0)

        if not sol_curr.feasible:
            if params.verbose:
                print(
                    f"[RGLS] warning: initial solution infeasible ({sol_curr.infeasible_reason}), "
                    "retrying with a random shuffle within sv-buckets..."
                )
            for _ in range(20):
                buckets: Dict[int, List[int]] = defaultdict(list)
                for s in inst.non_depot_set_ids:
                    buckets[inst.sv_of_set[s]].append(s)
                chain_try: List[int] = []
                for sv in sorted(buckets.keys(), reverse=True):
                    bucket = list(buckets[sv])
                    self.rng.shuffle(bucket)
                    chain_try.extend(bucket)
                sol_try = evaluate_solution(inst, chain_try)
                if sol_try.feasible:
                    sol_curr = sol_try
                    break

        if not sol_curr.feasible:
            self.stats.init_cost = float("inf")
            self.stats.final_cost = float("inf")
            self.stats.elapsed = time.time() - t_start
            return sol_curr

        if params.use_vnd_on_best:
            pre = sol_curr.cost
            sol_curr = _vnd_descent(
                inst, sol_curr, self.rng,
                max_passes=params.vnd_max_passes,
                or_opt_max_tries=params.vnd_or_opt_max_tries,
            )
            self.stats.vnd_calls += 1
            if sol_curr.cost < pre - 1e-9:
                self.stats.vnd_improvements += 1
                self.stats.vnd_gain += (pre - sol_curr.cost)

        sol_best = sol_curr.clone()
        self.stats.init_cost = sol_curr.cost
        self.stats.best_iter = 0

        delta_init = max(sol_curr.cost * params.sa_init_temp_frac, 1e-6)
        T = -delta_init / math.log(0.5) if params.sa_init_temp_frac > 0 else 0.0

        if params.verbose:
            print(
                f"[RGLS] initial solution cost = {sol_curr.cost:.4f} "
                f"(stage1 = {sol_curr.stage1_cost:.4f}, "
                f"recourse = {sol_curr.expected_recourse_est:.4f}); "
                f"T0 = {T:.4f}"
            )

        non_depot_n = len(inst.non_depot_set_ids)
        q_min = max(1, int(params.q_min_frac * non_depot_n))
        q_max = max(q_min, int(params.q_max_frac * non_depot_n))

        for it in range(1, params.max_iterations + 1):
            if time.time() - t_start > params.time_limit:
                self.stats.terminated_by_time = True
                if params.verbose:
                    print(f"[RGLS] time limit reached; terminated at iteration {it - 1}.")
                break

            d_idx = self._select_destroy()
            r_idx = self._select_repair()
            d_name, d_fn = self.destroy_ops[d_idx]
            r_name, r_fn = self.repair_ops[r_idx]

            q = self.rng.randint(q_min, q_max)

            partial_chain, removed = d_fn(inst, sol_curr, q, self.rng)
            try:
                new_chain = self._call_repair(r_name, r_fn, partial_chain, removed)
            except Exception:
                new_chain = None

            score = params.sigma4
            accepted = False
            triggered_vnd = False
            if new_chain is not None:
                sol_new = evaluate_solution(inst, new_chain)
                if sol_new.feasible:
                    delta = sol_new.cost - sol_curr.cost
                    if sol_new.cost < sol_best.cost - 1e-9:
                        if params.use_vnd_on_best:
                            pre = sol_new.cost
                            sol_new = _vnd_descent(
                                inst, sol_new, self.rng,
                                max_passes=params.vnd_max_passes,
                                or_opt_max_tries=params.vnd_or_opt_max_tries,
                            )
                            self.stats.vnd_calls += 1
                            triggered_vnd = True
                            if sol_new.cost < pre - 1e-9:
                                self.stats.vnd_improvements += 1
                                self.stats.vnd_gain += (pre - sol_new.cost)
                        sol_best = sol_new.clone()
                        sol_curr = sol_new
                        score = params.sigma1
                        accepted = True
                        self.stats.improvements += 1
                        self.stats.best_iter = it
                    elif delta < -1e-9:
                        sol_curr = sol_new
                        score = params.sigma2
                        accepted = True
                        self.stats.improvements += 1
                    else:
                        if T > 1e-12 and self.rng.random() < math.exp(-delta / T):
                            sol_curr = sol_new
                            score = params.sigma3
                            accepted = True
                            self.stats.sa_accepts += 1
                        else:
                            score = params.sigma4
                            self.stats.rejects += 1
                else:
                    self.stats.infeasible_count += 1
                    score = params.sigma4
                    self.stats.rejects += 1
            else:
                self.stats.infeasible_count += 1
                score = params.sigma4
                self.stats.rejects += 1

            self.score_destroy[d_idx] += score
            self.count_destroy[d_idx] += 1
            self.score_repair[r_idx] += score
            self.count_repair[r_idx] += 1
            self.total_score_destroy[d_idx] += score
            self.total_count_destroy[d_idx] += 1
            self.total_score_repair[r_idx] += score
            self.total_count_repair[r_idx] += 1

            if it % params.segment_size == 0:
                self._update_weights()

            T *= params.sa_cooling

            if params.verbose and (it % params.print_every == 0):
                print(
                    f"[RGLS] iter={it:5d}  best={sol_best.cost:.4f}  "
                    f"curr={sol_curr.cost:.4f}  T={T:.4f}  "
                    f"d={d_name}/r={r_name}  q={q}  acc={accepted}"
                    + ("  +VND" if triggered_vnd else "")
                )

            self.stats.iterations = it

        self.stats.final_cost = sol_best.cost
        self.stats.elapsed = time.time() - t_start
        self.stats.op_use_count = {
            f"destroy:{name}": self.total_count_destroy[i]
            for i, (name, _) in enumerate(self.destroy_ops)
        }
        self.stats.op_use_count.update({
            f"repair:{name}": self.total_count_repair[i]
            for i, (name, _) in enumerate(self.repair_ops)
        })
        self.stats.op_total_score = {
            f"destroy:{name}": self.total_score_destroy[i]
            for i, (name, _) in enumerate(self.destroy_ops)
        }
        self.stats.op_total_score.update({
            f"repair:{name}": self.total_score_repair[i]
            for i, (name, _) in enumerate(self.repair_ops)
        })

        if params.verbose:
            print(
                f"[RGLS] done: iter={self.stats.iterations}, "
                f"best={sol_best.cost:.4f} "
                f"(stage1={sol_best.stage1_cost:.4f}, "
                f"recourse={sol_best.expected_recourse_est:.4f}), "
                f"elapsed {self.stats.elapsed:.2f} s, "
                f"improve={self.stats.improvements}, "
                f"sa_accept={self.stats.sa_accepts}, "
                f"reject={self.stats.rejects}, "
                f"infeasible={self.stats.infeasible_count}, "
                f"vnd_calls={self.stats.vnd_calls} "
                f"(+{self.stats.vnd_improvements} improve, "
                f"gain={self.stats.vnd_gain:.4f})."
            )

        return sol_best


def _build_routes_dict(
    inst: InstanceData,
    sol: Solution,
) -> Dict[int, List[Dict[str, Any]]]:
    routes: Dict[int, List[Dict[str, Any]]] = {k: [] for k in inst.K}
    for (k, eid), v in sol.x_assign.items():
        if v < 0.5:
            continue
        e = inst.edges[eid]
        routes[k].append({
            "edge_id":   eid,
            "from_task": e["from_task"],
            "to_task":   e["to_task"],
            "from_set":  e["from_set"],
            "to_set":    e["to_set"],
        })
    return routes


def _build_convoy_flows(
    inst: InstanceData,
    sol: Solution,
) -> List[Tuple[int, int]]:
    return [(p, q) for (p, q), v in sol.d_assign.items() if v >= 0.5]


def _ot_nominal_atom(inst, a, b):
    eid = inst.edge_idx_by_pair.get((a, b))
    return inst.nominal_time[eid] if eid is not None else None


def _ot_scen_atom(inst, a, b, scen_times):
    eid = inst.edge_idx_by_pair.get((a, b))
    return scen_times[eid] if eid is not None else None


def _ot_platform_atom_paths(inst, x_assign):
    succ = defaultdict(dict)
    for (k, eid) in x_assign:
        e = inst.edges[eid]
        succ[k][e["from_task"]] = e["to_task"]
    depot_start = set(inst.depot_start_ids)
    paths = {}
    for k, smap in succ.items():
        froms = set(smap.keys())
        tos = set(smap.values())
        cand = [a for a in froms if a in depot_start and a not in tos] or list(froms - tos)
        if not cand:
            continue
        cur = cand[0]
        seq = [cur]
        seen = {cur}
        while cur in smap and smap[cur] not in seen:
            cur = smap[cur]
            seq.append(cur)
            seen.add(cur)
        paths[k] = seq
    return paths


def _compute_scenario_detail(
    inst: InstanceData,
    sol: Solution,
) -> List[Dict[str, Any]]:
    if not sol.feasible:
        return []

    paths = _ot_platform_atom_paths(inst, sol.x_assign)
    de = inst.depot_end_set_ids[0] if inst.depot_end_set_ids else None
    de_atom = inst.tasks_in_set[de][0] if de is not None else None
    mission = inst.tw_of_task[de_atom][1] if de_atom is not None else 0.0

    plat_nd: Dict[int, List[int]] = {}
    plat_tau: Dict[int, Dict[int, float]] = {}
    plat_start: Dict[int, int] = {}
    for k, seq in paths.items():
        plat_start[k] = seq[0]
        nd_atoms = [a for a in seq
                    if not (inst.tasks[a]["is_depot_start"] or inst.tasks[a]["is_depot_end"])]
        plat_nd[k] = nd_atoms
        tau_a: Dict[int, float] = {}
        nxt_tau = mission
        nxt_atom = de_atom
        for idx in range(len(nd_atoms) - 1, -1, -1):
            a = nd_atoms[idx]
            lo, hi = inst.tw_of_task[a]
            st_a = inst.st_of_task[a]
            t_succ = _ot_nominal_atom(inst, a, nxt_atom) if nxt_atom is not None else None
            cap = (nxt_tau - st_a - t_succ) if t_succ is not None else hi
            val = min(hi, cap)
            if val < lo:
                val = lo
            tau_a[a] = val
            nxt_tau = val
            nxt_atom = a
        plat_tau[k] = tau_a

    al, be, ga = inst.alpha, inst.beta, inst.gamma
    details: List[Dict[str, Any]] = []
    for s_idx, scen in enumerate(inst.scenarios):
        scen_times = scen["travel_times"]
        prob = scen["probability"]

        T: Dict[int, float] = {t["task_id"]: 0.0 for t in inst.tasks}
        for k, nd_atoms in plat_nd.items():
            if not nd_atoms:
                continue
            tau_a = plat_tau[k]
            E: List[float] = []
            cur_t = 0.0
            prev_atom = plat_start[k]
            for a in nd_atoms:
                t_edge = _ot_scen_atom(inst, prev_atom, a, scen_times)
                if t_edge is None:
                    t_edge = 0.0
                cur_t = cur_t + inst.st_of_task[prev_atom] + t_edge
                if cur_t < 0.0:
                    cur_t = 0.0
                E.append(cur_t)
                prev_atom = a
            blocks = [
                _OTPwl(-ga, [(inst.tw_of_task[a][0] - E[idx], ga),
                             (tau_a[a] - E[idx], al),
                             (inst.tw_of_task[a][1] - E[idx], be)])
                for idx, a in enumerate(nd_atoms)
            ]
            D = _ot_isotonic(blocks)
            for idx, a in enumerate(nd_atoms):
                T[a] = E[idx] + D[idx]

        wait: Dict[int, float] = {}
        late: Dict[int, float] = {}
        early: Dict[int, float] = {}
        for k, nd_atoms in plat_nd.items():
            tau_a = plat_tau[k]
            for a in nd_atoms:
                lo, hi = inst.tw_of_task[a]
                T_a = T[a]
                wait[a] = max(T_a - tau_a[a], 0.0)
                late[a] = max(T_a - hi, 0.0)
                early[a] = max(lo - T_a, 0.0)

        recourse_cost = sum(
            inst.alpha * wait[i] + inst.beta * late[i] + inst.gamma * early[i]
            for i in wait
        )

        details.append({
            "scenario_id":     s_idx,
            "probability":     prob,
            "realized_times":  T,
            "wait":            wait,
            "late":            late,
            "early":           early,
            "recourse_cost":   recourse_cost,
        })
    return details


def _build_result_dict(
    inst: InstanceData,
    sol: Solution,
    rgls_stats: RGLSStats,
    runtime: float,
    instance_name: str,
) -> Dict[str, Any]:
    if not sol.feasible:
        return {
            "solver":             "rgls",
            "status":             "INFEASIBLE",
            "objective":          None,
            "bound":              None,
            "gap":                None,
            "runtime":            runtime,
            "build_time":         0.0,
            "stage1_cost":        None,
            "expected_recourse":  None,
            "routes":             {k: [] for k in inst.K},
            "convoy_flows":       [],
            "plan_times":         {},
            "scenario_detail":    [],
            "num_vars":           None,
            "num_constrs":        None,
            "instance_name":      instance_name,

            "rgls_time":          rgls_stats.elapsed,
            "rgls_iterations":    rgls_stats.iterations,
            "rgls_best_iter":     rgls_stats.best_iter,
            "rgls_init_cost":     None,
            "rgls_final_cost":    None,
            "rgls_stage1_est":    None,
            "rgls_feasible":      False,
            "rgls_chain_length":  0,
            "rgls_op_use_count":  rgls_stats.op_use_count,
            "rgls_terminated_by_time": rgls_stats.terminated_by_time,
            "rgls_vnd_calls":        rgls_stats.vnd_calls,
            "rgls_vnd_improvements": rgls_stats.vnd_improvements,
            "rgls_vnd_gain":         rgls_stats.vnd_gain,
        }

    status = "TIME_LIMIT" if rgls_stats.terminated_by_time else "HEURISTIC"

    return {
        "solver":             "rgls",
        "status":             status,
        "objective":          sol.cost,
        "bound":              None,
        "gap":                None,
        "runtime":            runtime,
        "build_time":         0.0,
        "stage1_cost":        sol.stage1_cost,
        "expected_recourse":  sol.expected_recourse_est,
        "routes":             _build_routes_dict(inst, sol),
        "convoy_flows":       _build_convoy_flows(inst, sol),
        "plan_times":         dict(sol.tau),
        "scenario_detail":    _compute_scenario_detail(inst, sol),
        "num_vars":           None,
        "num_constrs":        None,
        "instance_name":      instance_name,

        "rgls_time":          rgls_stats.elapsed,
        "rgls_iterations":    rgls_stats.iterations,
        "rgls_best_iter":     rgls_stats.best_iter,
        "rgls_init_cost":     rgls_stats.init_cost if math.isfinite(rgls_stats.init_cost) else None,
        "rgls_final_cost":    sol.cost,
        "rgls_stage1_est":    sol.stage1_cost,
        "rgls_feasible":      True,
        "rgls_chain_length":  len(sol.chain),
        "rgls_op_use_count":  rgls_stats.op_use_count,
        "rgls_terminated_by_time": rgls_stats.terminated_by_time,
        "rgls_vnd_calls":        rgls_stats.vnd_calls,
        "rgls_vnd_improvements": rgls_stats.vnd_improvements,
        "rgls_vnd_gain":         rgls_stats.vnd_gain,
    }


def solve_instance(
    instance: Dict[str, Any],
    time_limit: Optional[float] = None,
    mip_gap: Optional[float] = None,
    threads: Optional[int] = None,
    verbose: bool = True,
    log_file: Optional[str] = None,
    rgls_max_iterations: int = 5000,
    rgls_seed: int = 42,
    rgls_verbose: Optional[bool] = None,
    use_stoch_proxy: bool = True,
    use_tw_filter: bool = True,
    use_vnd_on_best: bool = True,
    use_branching: bool = True,
    phase1_frac: float = 0.5,
) -> Dict[str, Any]:
    inst = InstanceData(instance)
    budget = 600.0 if time_limit is None else float(time_limit)
    rgls_v = verbose if rgls_verbose is None else rgls_verbose
    rng = random.Random(rgls_seed + 1)
    t0 = time.time()

    p1_budget = max(1.0, budget * phase1_frac) if use_branching else budget
    params = RGLSParams(
        time_limit=p1_budget,
        max_iterations=rgls_max_iterations,
        seed=rgls_seed,
        verbose=rgls_v,
        use_stoch_proxy=use_stoch_proxy,
        use_tw_filter=use_tw_filter,
        use_vnd_on_best=use_vnd_on_best,
    )
    if verbose:
        print(
            f"[RGLS] Phase1 chained RGLS; total budget = {budget:.1f}s "
            f"(Phase1 {p1_budget:.1f}s), iteration limit = {rgls_max_iterations}, "
            f"branching={use_branching}"
        )
    solver = RGLSSolver(inst, params)
    best = solver.run()

    p2_iters = 0
    if use_branching and best.feasible and best.chain:
        seed_parent = chain_to_parent(inst, best.chain)
        seed_eval = evaluate_tree(inst, seed_parent)
        if seed_eval.feasible:
            deadline = t0 + budget
            tree_best, p2_iters = solve_phase2_v2(inst, seed_parent, deadline, rng)
            if tree_best.feasible and tree_best.cost < best.cost + 1e-6:
                best = tree_best
    if verbose:
        print(f"[Branch] Phase2 branch refinement: {p2_iters} perturbations, best = {best.cost:.4f}")

    runtime = time.time() - t0
    solver.stats.final_cost = best.cost if best.feasible else float("inf")
    solver.stats.elapsed = runtime
    result = _build_result_dict(
        inst=inst,
        sol=best,
        rgls_stats=solver.stats,
        runtime=runtime,
        instance_name=instance["metadata"]["name"],
    )

    if verbose:
        if best.feasible:
            print(
                f"[RGLS] done: objective = {best.cost:.4f} "
                f"(stage1 = {best.stage1_cost:.4f}, "
                f"recourse = {best.expected_recourse_est:.4f}), "
                f"elapsed {runtime:.2f} s."
            )
        else:
            print(f"[RGLS] no feasible solution found: {best.infeasible_reason}; elapsed {runtime:.2f} s.")

    return result


def print_summary(result: Dict[str, Any]) -> None:
    print("=" * 70)
    print(f"Instance:           {result['instance_name']}")
    print(f"Solver:         RGLS")
    print(f"Solve status:       {result['status']}")
    print(f"Solve time:       {result.get('runtime', 0):.2f} s")
    print(f"RGLS iterations:      {result.get('rgls_iterations', 'N/A')} (best @ iter {result.get('rgls_best_iter', 'N/A')})")

    if result.get("rgls_init_cost") is not None:
        print(f"RGLS initial cost: {result['rgls_init_cost']:.4f}")
    if result.get("rgls_final_cost") is not None:
        print(f"RGLS final cost: {result['rgls_final_cost']:.4f}")

    print(f"VND calls:   {result.get('rgls_vnd_calls', 0)} "
          f"(+{result.get('rgls_vnd_improvements', 0)} improved, "
          f"cumulative gain={result.get('rgls_vnd_gain', 0.0):.4f})")

    op_uses = result.get("rgls_op_use_count") or {}
    if op_uses:
        print("RGLS operator usage:")
        for name, cnt in op_uses.items():
            print(f"    {name}: {cnt}")

    if result.get("objective") is None:
        print("\nRGLS found no feasible solution.")
        print("=" * 70)
        return

    print(f"\nObjective (closed-form): {result['objective']:.4f}")
    print(f"  - Stage-1 cost:  {result['stage1_cost']:.4f}")
    print(f"  - Expected recourse: {result['expected_recourse']:.4f}")
    print(f"Lower bound:    N/A (not computed by RGLS)")
    print(f"Relative gap:       N/A")

    print("\nActive convoy flows (p -> q):")
    for (p, q) in result["convoy_flows"]:
        print(f"    S_{p} -> S_{q}")

    print("\nPer-platform routes (task sequence):")
    for k, edges in result["routes"].items():
        if not edges:
            print(f"    k={k}: (unused)")
            continue
        seq = _reconstruct_sequence(edges)
        print(f"    k={k}: {' -> '.join(str(t) for t in seq)}")
    print("=" * 70)


def tree_children(inst, parent):
    ch = defaultdict(list)
    for q in inst.non_depot_set_ids:
        ch[parent[q]].append(q)
    return ch


def tree_structure_ok(inst, parent):
    ds = inst.depot_start_set_ids[0]
    nd = set(inst.non_depot_set_ids)
    sv = inst.sv_of_set
    K = len(inst.K)
    for q in nd:
        if q not in parent:
            return False
        p = parent[q]
        if p != ds and p not in nd:
            return False
    for q in nd:
        seen = set()
        cur = q
        steps = 0
        while cur != ds:
            if cur in seen:
                return False
            seen.add(cur)
            cur = parent[cur]
            steps += 1
            if steps > len(nd) + 2:
                return False
    ch = tree_children(inst, parent)
    for node, kids in ch.items():
        cap = K if node == ds else sv[node]
        if sum(sv[c] for c in kids) > cap:
            return False
    for q in nd:
        p = parent[q]
        cap = K if p == ds else sv[p]
        if sv[q] > cap:
            return False
    return True


def tree_to_routes(inst, parent):
    ds = inst.depot_start_set_ids[0]
    de = inst.depot_end_set_ids[0]
    K = len(inst.K)
    nd = inst.non_depot_set_ids
    ch = tree_children(inst, parent)
    for p in ch:
        ch[p].sort()
    routes = {k: [(ds, k)] for k in range(K)}
    present = {ds: list(range(K))}
    q = deque([ds])
    visited = {ds}
    while q:
        node = q.popleft()
        plats = present.get(node, [])
        idx = 0
        for c in ch[node]:
            v_c = inst.sv_of_set[c]
            if idx + v_c > len(plats):
                return None
            assigned = plats[idx:idx + v_c]
            idx += v_c
            if v_c > len(inst.tasks_in_set[c]):
                return None
            present[c] = assigned
            for slot, p in enumerate(assigned):
                routes[p].append((c, slot))
            if c not in visited:
                visited.add(c)
                q.append(c)
        for p in plats[idx:]:
            if node != ds:
                routes[p].append((de, p))
    for s in nd:
        if s not in present:
            return None
    return routes


def tree_to_d(inst, parent):
    d = {(p, q): 0 for (p, q) in inst.pairs_pq}
    for q in inst.non_depot_set_ids:
        key = (parent[q], q)
        if key in d:
            d[key] = 1
    return d


def _path_tau(inst, path):
    de = inst.depot_end_set_ids[0]
    mission = inst.tw_of_task[inst.tasks_in_set[de][0]][1]
    tau = {}
    nxt_tau = mission
    nxt = de
    for k in range(len(path) - 1, -1, -1):
        L = path[k]
        a, b = inst.tw_of_task[inst.tasks_in_set[L][0]]
        st_L = inst.set_st.get(L, 0.0)
        t_succ = _ot_nominal(inst, L, nxt)
        cap = (nxt_tau - st_L - t_succ) if t_succ is not None else b
        val = min(b, cap)
        if val < a:
            val = a
        tau[L] = val
        nxt_tau = val
        nxt = L
    return tau


def _tree_post_order(inst, ch):
    ds = inst.depot_start_set_ids[0]
    post = []
    stack = [(ds, False)]
    while stack:
        u, done = stack.pop()
        if done:
            if u != ds:
                post.append(u)
            continue
        stack.append((u, True))
        for c in ch[u]:
            stack.append((c, False))
    return post


def _tree_pre_order(inst, ch):
    ds = inst.depot_start_set_ids[0]
    pre = []
    stack = list(ch[ds])
    while stack:
        u = stack.pop()
        pre.append(u)
        stack.extend(ch[u])
    return pre


def _tree_tau_reverse_max(inst, parent):
    nd = inst.non_depot_set_ids
    ch = tree_children(inst, parent)
    post = _tree_post_order(inst, ch)
    tau = {}
    for X in post:
        a, b = inst.tw_of_task[inst.tasks_in_set[X][0]]
        st_X = inst.set_st.get(X, 0.0)
        cap = b
        for C in ch[X]:
            tbar = _ot_nominal(inst, X, C)
            if tbar is not None:
                v = tau[C] - st_X - tbar
                if v < cap:
                    cap = v
        val = cap if cap < b else b
        if val < a:
            val = a
        tau[X] = val
    return tau


def _tree_isotonic_D(inst, parent, node_pwl, ch, post, pre):
    ds = inst.depot_start_set_ids[0]
    Phi = {}
    dstar = {}
    for X in post:
        f = node_pwl[X]
        for c in ch[X]:
            f = f.add(Phi[c].clamp_left())
        Phi[X] = f
        dstar[X] = f.argmin()
    D = {}
    for X in pre:
        d0 = dstar[X]
        p = parent[X]
        if p == ds:
            D[X] = d0 if d0 > 0.0 else 0.0
        else:
            dp = D[p]
            D[X] = dp if dp > d0 else d0
    return D


def tree_recourse_stats(inst, parent):
    ds = inst.depot_start_set_ids[0]
    nd = inst.non_depot_set_ids
    sv = inst.sv_of_set
    ch = tree_children(inst, parent)
    al, be, ga = inst.alpha, inst.beta, inst.gamma

    tau_set = _tree_tau_reverse_max(inst, parent)
    post = _tree_post_order(inst, ch)
    pre = _tree_pre_order(inst, ch)

    total = 0.0
    rec_per_set = defaultdict(float)
    sumT = defaultdict(float)
    cnt = defaultdict(float)
    slack = defaultdict(float)
    for s_idx, scen in enumerate(inst.scenarios):
        prob = scen["probability"]
        st = scen["travel_times"]
        E = {}
        for X in pre:
            p = parent[X]
            eid = inst.edge_idx_by_pair[(inst.tasks_in_set[p][0],
                                         inst.tasks_in_set[X][0])]
            base = 0.0 if p == ds else E[p]
            ex = base + inst.st_of_task[inst.tasks_in_set[p][0]] + st[eid]
            E[X] = ex if ex > 0.0 else 0.0
        node_pwl = {}
        for X in nd:
            lo, hi = inst.tw_of_task[inst.tasks_in_set[X][0]]
            node_pwl[X] = _OTPwl(-ga * sv[X],
                                 [(lo - E[X], ga * sv[X]),
                                  (tau_set[X] - E[X], al * sv[X]),
                                  (hi - E[X], be * sv[X])])
        D = _tree_isotonic_D(inst, parent, node_pwl, ch, post, pre)
        for X in nd:
            Tx = E[X] + D[X]
            lo, hi = inst.tw_of_task[inst.tasks_in_set[X][0]]
            g = (al * max(Tx - tau_set[X], 0.0)
                 + be * max(Tx - hi, 0.0)
                 + ga * max(lo - Tx, 0.0))
            wgt = prob * sv[X]
            total += wgt * g
            rec_per_set[X] += wgt * g
            sumT[X] += wgt * Tx
            cnt[X] += wgt
            slack[X] += wgt * max(hi - Tx, 0.0)
    expected_T = {L: (sumT[L] / cnt[L] if cnt[L] > 0 else 0.0) for L in nd}
    for s in inst.depot_start_set_ids:
        expected_T[s] = 0.0
    return total, expected_T, dict(rec_per_set), dict(slack), tau_set


def evaluate_tree(inst, parent):
    sol = Solution()
    sol.parent = dict(parent)
    sol.chain = sorted(inst.non_depot_set_ids, key=lambda s: (-inst.sv_of_set[s], s))
    if not tree_structure_ok(inst, parent):
        sol.feasible = False
        sol.cost = float("inf")
        sol.infeasible_reason = "tree/support not satisfied"
        return sol
    routes = tree_to_routes(inst, parent)
    if routes is None:
        sol.feasible = False
        sol.cost = float("inf")
        sol.infeasible_reason = "decode failed"
        return sol
    sol.platform_routes = routes
    x = _routes_to_x(inst, routes)
    if x is None:
        sol.feasible = False
        sol.cost = float("inf")
        sol.infeasible_reason = "missing edge"
        return sol
    sol.x_assign = x
    sol.d_assign = tree_to_d(inst, parent)
    _, plan_ok = _compute_tau_forward_min(inst, routes)
    if not plan_ok:
        sol.feasible = False
        sol.stage1_cost = sum(inst.edge_cost[eid] for (_, eid) in x.keys())
        sol.cost = float("inf")
        sol.infeasible_reason = "plan_time infeasible"
        return sol
    tau_rev = _compute_tau_reverse_max(inst, routes)
    rec, eT, rps, slk, tau_set = tree_recourse_stats(inst, parent)
    for L, tv in tau_set.items():
        for tid in inst.tasks_in_set.get(L, []):
            tau_rev[tid] = tv
    sol.tau = tau_rev
    stage1 = sum(inst.edge_cost[eid] for (_, eid) in x.keys())
    sol.feasible = True
    sol.stage1_cost = stage1
    sol.expected_recourse_est = rec
    sol.cost = stage1 + rec
    sol.expected_T_set = eT
    sol.recourse_per_set = rps
    sol.slack_per_set = slk
    return sol


def chain_to_parent(inst, chain):
    ds = inst.depot_start_set_ids[0]
    parent = {chain[0]: ds}
    for i in range(1, len(chain)):
        parent[chain[i]] = chain[i - 1]
    return parent


def _descendants(parent, root):
    ch = defaultdict(list)
    for q, p in parent.items():
        ch[p].append(q)
    out = set()
    stack = [root]
    while stack:
        x = stack.pop()
        for c in ch[x]:
            if c not in out:
                out.add(c)
                stack.append(c)
    return out


def _children_of(parent, P):
    return [q for q, p in parent.items() if p == P]


def _feasible_parent(inst, parent, S, P, exclude_S_children=False):
    ds = inst.depot_start_set_ids[0]
    sv = inst.sv_of_set
    cap = len(inst.K) if P == ds else sv[P]
    if sv[S] > cap:
        return False
    cur = sum(sv[c] for c in _children_of(parent, P) if c != S)
    return cur + sv[S] <= cap


def reparent_neighbors(inst, parent):
    ds = inst.depot_start_set_ids[0]
    nd = inst.non_depot_set_ids
    for q in nd:
        desc = _descendants(parent, q) | {q}
        cur_p = parent[q]
        cands = [ds] + [s for s in nd if s not in desc]
        for P in cands:
            if P == cur_p:
                continue
            if not _feasible_parent(inst, parent, q, P):
                continue
            trial = dict(parent)
            trial[q] = P
            yield trial


def subtree_move_neighbors(inst, parent):
    yield from reparent_neighbors(inst, parent)


def tree_remove(parent, ds, R):
    R = set(R)
    new_parent = {}
    for q, p in parent.items():
        if q in R:
            continue
        while p in R:
            p = parent[p]
        new_parent[q] = p
    return new_parent


def tree_repair_greedy(inst, partial_parent, removed, rng, regret=False):
    ds = inst.depot_start_set_ids[0]
    nd = inst.non_depot_set_ids
    parent = dict(partial_parent)
    pending = list(removed)
    while pending:
        present = {ds} | set(parent.keys())
        best = None
        best_regret = None
        for S in pending:
            costs = []
            for P in present:
                desc = _descendants(parent, S) | {S}
                if P in desc:
                    continue
                if not _feasible_parent(inst, parent, S, P):
                    continue
                trial = dict(parent)
                trial[S] = P
                sol = evaluate_tree(inst, trial)
                if sol.feasible:
                    costs.append((sol.cost, P))
            if not costs:
                continue
            costs.sort()
            c0, p0 = costs[0]
            if best is None or c0 < best[0]:
                best = (c0, S, p0)
            r = (costs[1][0] - c0) if len(costs) > 1 else float("inf")
            if best_regret is None or r > best_regret[0] or (r == best_regret[0] and c0 < best_regret[1]):
                best_regret = (r, c0, S, p0)
        pick = None
        if regret and best_regret is not None:
            pick = (best_regret[2], best_regret[3])
        elif best is not None:
            pick = (best[1], best[2])
        if pick is None:
            return None
        parent[pick[0]] = pick[1]
        pending.remove(pick[0])
    return parent


def tree_vnd(inst, sol, deadline, rng):
    import time as _t
    cur = sol
    while _t.time() < deadline:
        improved = False
        best = cur
        for trial in reparent_neighbors(inst, cur.parent):
            s = evaluate_tree(inst, trial)
            if s.feasible and s.cost < best.cost - 1e-9:
                best = s
            if _t.time() > deadline:
                break
        if best.cost < cur.cost - 1e-9:
            cur = best
            improved = True
        if not improved:
            break
    return cur


def solve_phase2_v2(inst, seed_parent, deadline, rng, max_iter=4000, no_improve_limit=300):
    import time as _t
    cur = evaluate_tree(inst, seed_parent)
    cur = tree_vnd(inst, cur, deadline, rng)
    best = cur
    nd = inst.non_depot_set_ids
    ds = inst.depot_start_set_ids[0]
    it = 0
    since = 0
    while _t.time() < deadline and it < max_iter and since < no_improve_limit:
        it += 1
        since += 1
        k = rng.randint(1, max(1, min(4, len(nd) // 2)))
        R = rng.sample(nd, k)
        pp = tree_remove(cur.parent, ds, R)
        npar = tree_repair_greedy(inst, pp, R, rng, regret=(rng.random() < 0.5))
        if npar is None:
            continue
        s = evaluate_tree(inst, npar)
        if not s.feasible:
            continue
        s = tree_vnd(inst, s, deadline, rng)
        if s.cost < best.cost - 1e-9:
            best = s; cur = s; since = 0
        elif s.cost < cur.cost + 0.02 * max(1.0, cur.cost):
            cur = s
    return best, it


def main() -> None:
    parser = argparse.ArgumentParser(
        description="RGLS solver for S-VRPMS-CC",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--instance", type=str, required=True,
                        help="path to the instance JSON file")
    parser.add_argument("--time_limit", type=float, default=600.0,
                        help="RGLS time limit (seconds)")
    parser.add_argument("--rgls_max_iterations", type=int, default=5000,
                        help="RGLS iteration limit")
    parser.add_argument("--rgls_seed", type=int, default=42,
                        help="RGLS random seed")
    parser.add_argument("--rgls_verbose", action="store_true",
                        help="print RGLS main-loop progress")
    parser.add_argument("--quiet", action="store_true",
                        help="do not print any summary")
    parser.add_argument("--output", type=str, default=None,
                        help="output path for the result JSON (not saved by default)")

    parser.add_argument("--no_stoch", action="store_true",
                        help="disable direction 1 (stochastic-aware insertion proxy)")
    parser.add_argument("--no_tw_filter", action="store_true",
                        help="disable direction 4 (fast TW-feasibility filter)")
    parser.add_argument("--no_vnd", action="store_true",
                        help="disable direction 5 (VND local search)")
    args = parser.parse_args()

    with open(args.instance, "r", encoding="utf-8") as f:
        instance = json.load(f)

    result = solve_instance(
        instance,
        time_limit=args.time_limit,
        verbose=not args.quiet,
        rgls_max_iterations=args.rgls_max_iterations,
        rgls_seed=args.rgls_seed,
        rgls_verbose=args.rgls_verbose if args.rgls_verbose else (not args.quiet),
        use_stoch_proxy=(not args.no_stoch),
        use_tw_filter=(not args.no_tw_filter),
        use_vnd_on_best=(not args.no_vnd),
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