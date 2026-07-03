import json
import math
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np


COMMON_CONFIG: Dict[str, Any] = {
    "support_value_min": 2,

    "service_time": 10.0,
    "mission_duration": 3000.0,
    "wide_time_window": False,
    "tight_window_ratio": 0.3,

    "nominal_time_min": 10.0,
    "nominal_time_max": 100.0,

    "lognormal_mu": 0.0,
    "lognormal_sigma": 0.6,
    "pair_correlation": 0.3,

    "penalty_wait":  1.0,
    "penalty_late":  10.0,
    "penalty_early": 5.0,
}

SCALE_SETTINGS: Dict[str, Dict[str, Any]] = {
    "small": {
        "num_platforms": [3, 3, 3, 3, 3],
        "num_task_sets": [3, 3, 3, 3, 3],
        "num_scenarios": 10,
        "seeds": [56,137,149,170,179],
        "overrides": {},
    },
    "medium": {
        "num_platforms": [5, 5, 5, 5, 5],
        "num_task_sets": [5, 5, 5, 5, 5],
        "num_scenarios": 20,
        "seeds": [113,117,136,144,164],
        "overrides": {},
    },
    "large": {
        "num_platforms": [10, 15, 20, 25, 30],
        "num_task_sets": [10, 15, 20, 25, 30],
        "num_scenarios": 30,
        "seeds": [204,205,206,207,208],
        "overrides": {},
    },
}

OUTPUT_ROOT = "./instances"


def sample_support_values(num_task_sets: int, num_platforms: int,
                          sv_min: int, rng: np.random.Generator) -> List[int]:
    if sv_min > num_platforms:
        raise ValueError(
            f"support_value_min={sv_min} is greater than num_platforms={num_platforms}"
        )
    return rng.integers(low=sv_min, high=num_platforms + 1,
                        size=num_task_sets).tolist()


def build_time_windows(support_values: List[int],
                       pair_nominal_times: Dict[Tuple[int, int], float],
                       service_time: float,
                       mission_duration: float,
                       wide: bool, tight_ratio: float,
                       mu: float, sigma: float) -> List[List[float]]:
    num_task_sets = len(support_values)
    if wide:
        return [[0.0, float(mission_duration)] for _ in range(num_task_sets)]

    e_xi = math.exp(mu + 0.5 * sigma * sigma)
    mean_mult = 1.0 + e_xi

    order = sorted(range(1, num_task_sets + 1),
                   key=lambda sid: (-support_values[sid - 1], sid))
    ref_arrival: Dict[int, float] = {}
    t = 0.0
    prev_set = 0
    for sid in order:
        key = (min(prev_set, sid), max(prev_set, sid))
        t_bar = pair_nominal_times[key]
        arrival = t + t_bar * mean_mult
        ref_arrival[sid] = arrival
        t = arrival + float(service_time)
        prev_set = sid

    r = float(tight_ratio)
    tws: List[List[float]] = []
    for i in range(num_task_sets):
        sid = i + 1
        c = ref_arrival[sid]
        a = max(0.0, c * (1.0 - r))
        b = c * (1.0 + r)
        tws.append([round(a, 2), round(b, 2)])
    return tws


def build_tasks_and_sets(
    num_platforms: int,
    support_values: List[int],
    service_time: float,
    time_windows: List[List[float]],
    mission_duration: float,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    tasks: List[Dict[str, Any]] = []
    task_sets: List[Dict[str, Any]] = []
    tid = 0
    num_sets = len(support_values)

    start_ids: List[int] = []
    for _ in range(num_platforms):
        tasks.append({
            "task_id": tid,
            "task_set_id": 0,
            "support_value": num_platforms,
            "service_time": 0.0,
            "time_window": [0.0, float(mission_duration)],
            "is_depot_start": True,
            "is_depot_end": False,
        })
        start_ids.append(tid)
        tid += 1
    task_sets.append({
        "set_id": 0,
        "support_value": num_platforms,
        "task_ids": start_ids,
        "is_depot_start": True,
        "is_depot_end": False,
    })

    for i, (sv, tw) in enumerate(zip(support_values, time_windows)):
        set_id = i + 1
        ids: List[int] = []
        for _ in range(sv):
            tasks.append({
                "task_id": tid,
                "task_set_id": set_id,
                "support_value": int(sv),
                "service_time": float(service_time),
                "time_window": list(tw),
                "is_depot_start": False,
                "is_depot_end": False,
            })
            ids.append(tid)
            tid += 1
        task_sets.append({
            "set_id": set_id,
            "support_value": int(sv),
            "task_ids": ids,
            "is_depot_start": False,
            "is_depot_end": False,
        })

    end_set_id = num_sets + 1
    end_ids: List[int] = []
    for _ in range(num_platforms):
        tasks.append({
            "task_id": tid,
            "task_set_id": end_set_id,
            "support_value": num_platforms,
            "service_time": 0.0,
            "time_window": [0.0, float(mission_duration)],
            "is_depot_start": False,
            "is_depot_end": True,
        })
        end_ids.append(tid)
        tid += 1
    task_sets.append({
        "set_id": end_set_id,
        "support_value": num_platforms,
        "task_ids": end_ids,
        "is_depot_start": False,
        "is_depot_end": True,
    })

    return tasks, task_sets


def sample_pair_nominal_times(
    num_sets_total: int,
    t_min: float, t_max: float,
    rng: np.random.Generator,
) -> Dict[Tuple[int, int], float]:
    pair_times: Dict[Tuple[int, int], float] = {}
    for a in range(num_sets_total):
        for b in range(a + 1, num_sets_total):
            pair_times[(a, b)] = float(rng.uniform(t_min, t_max))
    return pair_times


def build_edges(
    tasks: List[Dict[str, Any]],
    pair_nominal_times: Dict[Tuple[int, int], float],
) -> List[Dict[str, Any]]:
    edges: List[Dict[str, Any]] = []
    eid = 0
    for i in tasks:
        if i["is_depot_end"]:
            continue
        for j in tasks:
            if j["is_depot_start"]:
                continue
            if i["task_set_id"] == j["task_set_id"]:
                continue

            key = (min(i["task_set_id"], j["task_set_id"]),
                   max(i["task_set_id"], j["task_set_id"]))
            t_bar = pair_nominal_times[key]

            edges.append({
                "edge_id": eid,
                "from_task": i["task_id"],
                "to_task":   j["task_id"],
                "from_set":  i["task_set_id"],
                "to_set":    j["task_set_id"],
                "nominal_time": round(t_bar, 4),
                "cost":         round(t_bar, 4),
            })
            eid += 1
    return edges


def sample_pair_xi(
    num_sets_total: int,
    num_scenarios: int,
    mu: float, sigma: float,
    rho: float,
    rng: np.random.Generator,
) -> Dict[Tuple[int, int], np.ndarray]:
    if not (0.0 <= rho <= 1.0):
        raise ValueError(f"pair_correlation must lie in [0, 1], got {rho}")

    pairs: List[Tuple[int, int]] = []
    for a in range(num_sets_total):
        for b in range(a + 1, num_sets_total):
            pairs.append((a, b))
    num_pairs = len(pairs)

    Z0 = rng.standard_normal(size=num_scenarios)
    Zp = rng.standard_normal(size=(num_pairs, num_scenarios))

    Y = mu + sigma * (math.sqrt(rho) * Z0[None, :]
                      + math.sqrt(1.0 - rho) * Zp)
    xi = np.exp(Y)

    return {pairs[p]: xi[p] for p in range(num_pairs)}


def assemble_scenarios(
    edges: List[Dict[str, Any]],
    pair_xi: Dict[Tuple[int, int], np.ndarray],
    num_scenarios: int,
) -> List[Dict[str, Any]]:
    prob = 1.0 / num_scenarios if num_scenarios > 0 else 0.0
    scenarios: List[Dict[str, Any]] = []

    for s in range(num_scenarios):
        tt: List[float] = []
        for e in edges:
            key = (min(e["from_set"], e["to_set"]),
                   max(e["from_set"], e["to_set"]))
            xi_s = float(pair_xi[key][s])
            tt.append(round(e["nominal_time"] * (1.0 + xi_s), 4))
        scenarios.append({
            "scenario_id": s,
            "probability": prob,
            "travel_times": tt,
        })
    return scenarios


def compute_big_M(
    edges: List[Dict[str, Any]],
    scenarios: List[Dict[str, Any]],
    mission_duration: float,
    num_platforms: int,
    support_values: List[int],
) -> Dict[str, float]:
    if scenarios:
        max_t = max(max(s["travel_times"]) for s in scenarios)
    elif edges:
        max_t = max(e["nominal_time"] for e in edges)
    else:
        max_t = 0.0

    M_t = float(mission_duration) + float(max_t) + 1000.0
    max_sv = max(support_values + [num_platforms])
    M_R = float(num_platforms * max_sv)
    return {"Mt": round(M_t, 4), "MR": round(M_R, 4)}


def generate_instance(config: Dict[str, Any]) -> Dict[str, Any]:
    if config["support_value_min"] < 2:
        raise ValueError("support_value_min must be at least 2 to express convoy semantics")
    if config["support_value_min"] > config["num_platforms"]:
        raise ValueError("support_value_min cannot exceed num_platforms")
    if config["nominal_time_min"] > config["nominal_time_max"]:
        raise ValueError("nominal_time_min cannot exceed nominal_time_max")

    rng = np.random.default_rng(config["seed"])

    support_values = sample_support_values(
        config["num_task_sets"], config["num_platforms"],
        config["support_value_min"], rng,
    )

    num_sets_total = config["num_task_sets"] + 2
    pair_nominal = sample_pair_nominal_times(
        num_sets_total,
        config["nominal_time_min"], config["nominal_time_max"], rng,
    )

    time_windows = build_time_windows(
        support_values, pair_nominal, config["service_time"],
        config["mission_duration"], config["wide_time_window"],
        config["tight_window_ratio"],
        config["lognormal_mu"], config["lognormal_sigma"],
    )

    tasks, task_sets = build_tasks_and_sets(
        config["num_platforms"], support_values,
        config["service_time"], time_windows, config["mission_duration"],
    )

    edges = build_edges(tasks, pair_nominal)

    pair_xi = sample_pair_xi(
        num_sets_total, config["num_scenarios"],
        config["lognormal_mu"], config["lognormal_sigma"],
        config["pair_correlation"], rng,
    )
    scenarios = assemble_scenarios(edges, pair_xi, config["num_scenarios"])

    big_M = compute_big_M(edges, scenarios, config["mission_duration"],
                          config["num_platforms"], support_values)

    scale_tag = config.get("scale", "unknown")
    name = f"{scale_tag}_{config['seed']}"
    return {
        "metadata": {
            "name": name,
            "scale": config.get("scale", "unknown"),
            "num_platforms": config["num_platforms"],
            "num_task_sets": config["num_task_sets"],
            "num_scenarios": config["num_scenarios"],
            "num_tasks": len(tasks),
            "num_edges": len(edges),
            "support_values": support_values,
            "seed": config["seed"],
        },
        "config": config,
        "tasks": tasks,
        "task_sets": task_sets,
        "edges": edges,
        "scenarios": scenarios,
        "penalties": {
            "alpha_wait":  float(config["penalty_wait"]),
            "beta_late":   float(config["penalty_late"]),
            "gamma_early": float(config["penalty_early"]),
        },
        "big_M": big_M,
    }


def save_instance(instance: Dict[str, Any], filepath: Path) -> None:
    filepath.parent.mkdir(parents=True, exist_ok=True)
    with open(filepath, "w", encoding="utf-8") as f:
        json.dump(instance, f, ensure_ascii=False, indent=2)


def build_config_for_scale(scale_name: str,
                           scale_cfg: Dict[str, Any],
                           seed: int,
                           idx: int) -> Dict[str, Any]:
    cfg: Dict[str, Any] = dict(COMMON_CONFIG)
    cfg["num_platforms"] = int(scale_cfg["num_platforms"][idx])
    cfg["num_task_sets"] = int(scale_cfg["num_task_sets"][idx])
    cfg["num_scenarios"] = scale_cfg["num_scenarios"]
    cfg.update(scale_cfg.get("overrides", {}))
    cfg["seed"] = seed
    cfg["scale"] = scale_name
    return cfg


def main() -> None:
    output_root = Path(OUTPUT_ROOT)
    total_generated = 0

    print("=" * 70)
    print("S-VRPMS-CC batch instance generation")
    print("=" * 70)

    for scale_name, scale_cfg in SCALE_SETTINGS.items():
        seeds: List[int] = scale_cfg.get("seeds", [])

        print(f"\n[scale: {scale_name}] "
              f"K={scale_cfg['num_platforms']}, "
              f"N={scale_cfg['num_task_sets']}, "
              f"Omega={scale_cfg['num_scenarios']}, "
              f"{len(seeds)} seeds")

        if not seeds:
            print("  (seeds is empty; skipping)")
            continue

        for idx, seed in enumerate(seeds, start=1):
            cfg = build_config_for_scale(scale_name, scale_cfg, seed, idx - 1)
            inst = generate_instance(cfg)
            meta = inst["metadata"]

            filepath = output_root / f"{scale_name}_{seed}.json"
            save_instance(inst, filepath)
            total_generated += 1

            print(f"  [{idx}/{len(seeds)}] seed={seed} -> {filepath}")
            print(f"      num atomic tasks={meta['num_tasks']}, "
                  f"num edges={meta['num_edges']}, "
                  f"support values={meta['support_values']}")
            print(f"      Big-M: Mt={inst['big_M']['Mt']}, "
                  f"MR={inst['big_M']['MR']}")

    print("\n" + "=" * 70)
    print(f"All done; generated {total_generated} instances, "
          f"Output dir: {output_root.resolve()}")
    print("=" * 70)


if __name__ == "__main__":
    main()
