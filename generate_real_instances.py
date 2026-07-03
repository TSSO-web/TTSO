import heapq
import math
import re
from pathlib import Path
from typing import Any, Dict, List, Tuple
import json
import numpy as np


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
def save_instance(instance: Dict[str, Any], filepath: Path) -> None:
    filepath.parent.mkdir(parents=True, exist_ok=True)
    with open(filepath, "w", encoding="utf-8") as f:
        json.dump(instance, f, ensure_ascii=False, indent=2)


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

    "velocity":                1.0,
    "min_location_separation": 5,
    "shared_depot":            True,

    "num_scenarios":           20,
}

INSTANCE_SETTINGS: List[Dict[str, Any]] = [
    {
        "map":              "Berlin_1_256",
        "scen":             None,
        "num_platforms":    5,
        "num_atomic_tasks": 24,
        "seed":             1,
        "overrides":        {},
    },
    {
        "map":              "Boston_0_256",
        "scen":             None,
        "num_platforms":    6,
        "num_atomic_tasks": 22,
        "seed":             2,
        "overrides":        {},
    },
    {
        "map":              "Paris_1_256",
        "scen":             None,
        "num_platforms":    6,
        "num_atomic_tasks": 21,
        "seed":             3,
        "overrides":        {},
    },
    {
        "map":              "maze-32-32-2",
        "scen":             None,
        "num_platforms":    6,
        "num_atomic_tasks": 46,
        "seed":             4,
        "overrides":        {"min_location_separation": 2},
    },
    {
        "map":              "maze-32-32-4",
        "scen":             None,
        "num_platforms":    6,
        "num_atomic_tasks": 50,
        "seed":             5,
        "overrides":        {"min_location_separation": 2},
    },
]

MAP_DIR     = "mapf_maps"
OUTPUT_ROOT = "./instances"


PASSABLE_CHARS = {".", "G"}


def parse_mapf_map(path: Path) -> np.ndarray:
    with open(path, "r", encoding="utf-8") as f:
        lines = [ln.rstrip("\n") for ln in f.readlines()]

    height = width = None
    map_start = None
    for i, ln in enumerate(lines):
        tokens = ln.strip().split()
        if not tokens:
            continue
        if tokens[0] == "height" and len(tokens) > 1:
            height = int(tokens[1])
        elif tokens[0] == "width" and len(tokens) > 1:
            width = int(tokens[1])
        elif tokens[0] == "map":
            map_start = i + 1
            break
    if height is None or width is None or map_start is None:
        raise ValueError(f"failed to parse .map header: {path}")

    grid = np.zeros((height, width), dtype=bool)
    for r in range(height):
        if map_start + r >= len(lines):
            break
        row = lines[map_start + r]
        for c in range(min(width, len(row))):
            grid[r, c] = row[c] in PASSABLE_CHARS
    return grid


def parse_mapf_scen(path: Path) -> List[Tuple[int, int]]:
    positions: set = set()
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            s = line.strip()
            if not s or s.lower().startswith("version"):
                continue
            tokens = s.split()
            if len(tokens) < 9:
                continue
            try:
                sx, sy = int(tokens[4]), int(tokens[5])
                gx, gy = int(tokens[6]), int(tokens[7])
            except ValueError:
                continue
            positions.add((sy, sx))
            positions.add((gy, gx))
    return sorted(positions)


def resolve_scen_paths(map_dir: Path, map_name: str,
                       scen_hint: str = None) -> List[Path]:
    if scen_hint:
        p = map_dir / f"{scen_hint}.scen"
        if not p.is_file():
            raise FileNotFoundError(f"specified scen file does not exist: {p}")
        return [p]

    def _natural_key(p: Path) -> Tuple[int, str]:
        m = re.search(r"-(\d+)$", p.stem)
        return (int(m.group(1)) if m else 0, p.name)

    random_multi = sorted(map_dir.glob(f"{map_name}-random-*.scen"),
                          key=_natural_key)
    if random_multi:
        return random_multi

    even_multi = sorted(map_dir.glob(f"{map_name}-even-*.scen"),
                        key=_natural_key)
    if even_multi:
        return even_multi

    for candidate in [f"{map_name}-random.scen", f"{map_name}-even.scen"]:
        p = map_dir / candidate
        if p.is_file():
            return [p]

    raise FileNotFoundError(
        f"in {map_dir} could not find any {map_name} .scen files for "
        f"(expected {map_name}-random-*.scen or {map_name}-even-*.scen)")


def load_scen_positions(scen_paths: List[Path]) -> List[Tuple[int, int]]:
    merged: set = set()
    for p in scen_paths:
        for rc in parse_mapf_scen(p):
            merged.add(rc)
    return sorted(merged)


def sample_positions_with_separation(
    candidate_positions: List[Tuple[int, int]],
    grid: np.ndarray,
    n: int,
    rng: np.random.Generator,
    min_separation: float = 5.0,
    max_attempts: int = 20000,
) -> List[Tuple[int, int]]:
    seen: set = set()
    valid: List[Tuple[int, int]] = []
    h, w = grid.shape
    for p in candidate_positions:
        r, c = p
        if 0 <= r < h and 0 <= c < w and grid[r, c] and p not in seen:
            seen.add(p)
            valid.append(p)

    if len(valid) < n:
        raise RuntimeError(
            f"only {len(valid)} coordinates in the scen pool fall on passable cells, "
            f"not enough to sample {n}; check that the map/scen match, or use a different scen.")

    valid_arr = np.asarray(valid, dtype=np.int64)
    locations: List[Tuple[int, int]] = []
    attempts = 0
    while len(locations) < n and attempts < max_attempts:
        idx = int(rng.integers(len(valid_arr)))
        pt = (int(valid_arr[idx, 0]), int(valid_arr[idx, 1]))
        if pt in locations:
            attempts += 1
            continue
        if all(math.hypot(pt[0] - p[0], pt[1] - p[1]) >= min_separation
               for p in locations):
            locations.append(pt)
        attempts += 1

    if len(locations) < n:
        raise RuntimeError(
            f"{max_attempts} attempts could not sample from the scen pool (size {len(valid)}) "
            f"to draw {n} positions with separation >= {min_separation}; "
            f"reduce min_location_separation, or use a scen with wider coverage")
    return locations


SQRT2 = math.sqrt(2.0)

_MOVES = [
    (-1,  0, 1.0,   False), (1,  0, 1.0,   False),
    ( 0, -1, 1.0,   False), (0,  1, 1.0,   False),
    (-1, -1, SQRT2, True ), (-1, 1, SQRT2, True ),
    ( 1, -1, SQRT2, True ), ( 1, 1, SQRT2, True ),
]


def dijkstra_sssp(grid: np.ndarray, source: Tuple[int, int]) -> np.ndarray:
    h, w = grid.shape
    dist = np.full(grid.shape, np.inf, dtype=np.float64)
    sr, sc = source
    if not grid[sr, sc]:
        return dist
    dist[sr, sc] = 0.0

    heap: List[Tuple[float, int, int]] = [(0.0, sr, sc)]
    while heap:
        d, r, c = heapq.heappop(heap)
        if d > dist[r, c]:
            continue
        for dr, dc, cost, is_diag in _MOVES:
            nr, nc = r + dr, c + dc
            if not (0 <= nr < h and 0 <= nc < w) or not grid[nr, nc]:
                continue
            if is_diag and not (grid[r + dr, c] and grid[r, c + dc]):
                continue
            nd = d + cost
            if nd < dist[nr, nc]:
                dist[nr, nc] = nd
                heapq.heappush(heap, (nd, nr, nc))
    return dist


def all_pairs_distances(
    grid: np.ndarray,
    locations: List[Tuple[int, int]],
) -> np.ndarray:
    n = len(locations)
    D = np.zeros((n, n), dtype=np.float64)
    for i, src in enumerate(locations):
        dist_grid = dijkstra_sssp(grid, src)
        for j, dst in enumerate(locations):
            d = float(dist_grid[dst])
            if math.isinf(d):
                raise RuntimeError(
                    f"position {i}({src}) and position {j}({dst}) has no passable path; "
                    f"use a different map, or reduce min_location_separation to concentrate sampling")
            D[i, j] = d
    return D


def pick_support_values_with_target_sum(
    K: int,
    target_sum: int,
    rng: np.random.Generator,
    sv_min: int = 2,
    n_hint: int = None,
) -> List[int]:
    if sv_min < 2:
        raise ValueError("sv_min must be >= 2 (required by convoy semantics)")
    if sv_min > K:
        raise ValueError("sv_min cannot exceed K")
    if target_sum < sv_min:
        raise ValueError(f"target_sum={target_sum} is below the lower bound sv_min={sv_min}; no solution")

    N_min = math.ceil(target_sum / K)
    N_max = target_sum // sv_min
    if N_min > N_max:
        raise ValueError(
            f"could not find N such that sum(v)={target_sum} (K={K}, sv_min={sv_min}): "
            f"N_min={N_min}, N_max={N_max}")

    if n_hint is not None:
        if not (N_min <= n_hint <= N_max):
            raise ValueError(
                f"n_hint={n_hint} is outside the valid range [{N_min}, {N_max}]")
        N = int(n_hint)
    else:
        N_upper = max(N_min, (N_min + N_max) // 2)
        N = int(rng.integers(N_min, N_upper + 1))

    v = [sv_min] * N
    remaining = target_sum - sv_min * N
    while remaining > 0:
        eligible = [i for i in range(N) if v[i] < K]
        if not eligible:
            raise RuntimeError(
                "logic error: all buckets are full at K but shares remain (should not happen)")
        i = int(rng.choice(eligible))
        v[i] += 1
        remaining -= 1

    rng.shuffle(v)
    return v


def build_pair_nominal_times_from_map(
    grid: np.ndarray,
    scen_positions: List[Tuple[int, int]],
    num_task_sets: int,
    velocity: float,
    min_separation: float,
    shared_depot: bool,
    rng: np.random.Generator,
) -> Tuple[Dict[Tuple[int, int], float], List[Tuple[int, int]]]:
    num_sets = num_task_sets + 2
    num_phys = num_task_sets + 1 if shared_depot else num_task_sets + 2

    phys_locations = sample_positions_with_separation(
        scen_positions, grid, num_phys, rng, min_separation)
    phys_D = all_pairs_distances(grid, phys_locations)
    phys_T = phys_D / float(velocity)

    if shared_depot:
        set_to_phys = {0: 0, num_task_sets + 1: 0}
        for s in range(1, num_task_sets + 1):
            set_to_phys[s] = s
    else:
        set_to_phys = {s: s for s in range(num_sets)}

    locations = [phys_locations[set_to_phys[s]] for s in range(num_sets)]

    pair_times: Dict[Tuple[int, int], float] = {}
    for a in range(num_sets):
        for b in range(a + 1, num_sets):
            pa, pb = set_to_phys[a], set_to_phys[b]
            pair_times[(a, b)] = 0.0 if pa == pb else float(phys_T[pa, pb])
    return pair_times, locations


def generate_instance_from_map(
    map_path: Path,
    scen_paths: List[Path],
    config: Dict[str, Any],
) -> Dict[str, Any]:
    if config["support_value_min"] < 2:
        raise ValueError("support_value_min must be at least 2")
    if config["support_value_min"] > config["num_platforms"]:
        raise ValueError("support_value_min cannot exceed num_platforms")

    rng = np.random.default_rng(config["seed"])

    grid = parse_mapf_map(map_path)
    scen_positions = load_scen_positions(scen_paths)
    if not scen_positions:
        raise RuntimeError(
            f"scen file has no usable coordinates: {[p.name for p in scen_paths]}")

    support_values = pick_support_values_with_target_sum(
        K=config["num_platforms"],
        target_sum=config["num_atomic_tasks"],
        rng=rng,
        sv_min=config["support_value_min"],
        n_hint=config.get("n_task_sets_hint"),
    )
    num_task_sets = len(support_values)

    pair_nominal, locations = build_pair_nominal_times_from_map(
        grid=grid,
        scen_positions=scen_positions,
        num_task_sets=num_task_sets,
        velocity=config["velocity"],
        min_separation=config["min_location_separation"],
        shared_depot=config["shared_depot"],
        rng=rng,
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
    num_sets_total = len(task_sets)

    edges = build_edges(tasks, pair_nominal)

    pair_xi = sample_pair_xi(
        num_sets_total, config["num_scenarios"],
        config["lognormal_mu"], config["lognormal_sigma"],
        config["pair_correlation"], rng,
    )
    scenarios = assemble_scenarios(edges, pair_xi, config["num_scenarios"])

    big_M = compute_big_M(edges, scenarios, config["mission_duration"],
                          config["num_platforms"], support_values)

    name = map_path.stem
    return {
        "metadata": {
            "name":            name,
            "scale":           name,
            "num_platforms":   config["num_platforms"],
            "num_task_sets":   num_task_sets,
            "num_scenarios":   config["num_scenarios"],
            "num_tasks":       len(tasks),
            "num_edges":       len(edges),
            "num_atomic_tasks_non_depot": sum(support_values),
            "support_values":  support_values,
            "seed":            config["seed"],
            "source_map":      map_path.name,
            "source_scens":    [p.name for p in scen_paths],
            "num_scen_positions": len(scen_positions),
            "map_grid_size":   [int(grid.shape[0]), int(grid.shape[1])],
            "locations":       [list(xy) for xy in locations],
            "velocity":        config["velocity"],
            "shared_depot":    config["shared_depot"],
        },
        "config":     config,
        "tasks":      tasks,
        "task_sets":  task_sets,
        "edges":      edges,
        "scenarios":  scenarios,
        "penalties": {
            "alpha_wait":  float(config["penalty_wait"]),
            "beta_late":   float(config["penalty_late"]),
            "gamma_early": float(config["penalty_early"]),
        },
        "big_M": big_M,
    }


def build_config_for_instance(inst_cfg: Dict[str, Any]) -> Dict[str, Any]:
    cfg = dict(COMMON_CONFIG)
    cfg["num_platforms"]    = inst_cfg["num_platforms"]
    cfg["num_atomic_tasks"] = inst_cfg["num_atomic_tasks"]
    cfg["seed"]             = inst_cfg["seed"]
    cfg.update(inst_cfg.get("overrides", {}))
    return cfg


def main() -> None:
    output_root = Path(OUTPUT_ROOT)
    map_dir     = Path(MAP_DIR)
    total = 0

    print("=" * 70)
    print("S-VRPMS-CC instance generation from real MAPF maps + scen position pools")
    print(f"Maps dir:  {map_dir.resolve()}")
    print(f"Output dir:  {output_root.resolve()}")
    print(f"Num instances:    {len(INSTANCE_SETTINGS)}")
    print("=" * 70)

    for idx, inst_cfg in enumerate(INSTANCE_SETTINGS, start=1):
        map_name = inst_cfg["map"]
        map_path = map_dir / f"{map_name}.map"

        print(f"\n[{idx}/{len(INSTANCE_SETTINGS)}] map={map_name}, "
              f"K={inst_cfg['num_platforms']}, "
              f"T(atomic non-depot tasks)={inst_cfg['num_atomic_tasks']}")

        if not map_path.is_file():
            print(f"  [skip] map file does not exist: {map_path}")
            continue

        try:
            scen_paths = resolve_scen_paths(map_dir, map_name,
                                            inst_cfg.get("scen"))
        except FileNotFoundError as e:
            print(f"  [skip] {e}")
            continue
        if len(scen_paths) == 1:
            print(f"  using scen: {scen_paths[0].name}")
        else:
            print(f"  using scen: {len(scen_paths)} merged "
                  f"({scen_paths[0].name} ... {scen_paths[-1].name})")

        cfg  = build_config_for_instance(inst_cfg)
        inst = generate_instance_from_map(map_path, scen_paths, cfg)
        meta = inst["metadata"]

        filepath = output_root / f"{map_name}.json"
        save_instance(inst, filepath)
        total += 1

        sum_v = sum(meta["support_values"])
        print(f"  -> {filepath}")
        print(f"     N(num positions)={meta['num_task_sets']}, "
              f"support values={meta['support_values']}")
        print(f"     sum(v)={sum_v}  (target {inst_cfg['num_atomic_tasks']}, "
              f"{'match' if sum_v == inst_cfg['num_atomic_tasks'] else 'mismatch'})")
        print(f"     atomic tasks incl. depot={meta['num_tasks']}, "
              f"edges={meta['num_edges']}, scenarios={meta['num_scenarios']}")
        print(f"     scen pool size={meta['num_scen_positions']}, "
              f"Big-M: Mt={inst['big_M']['Mt']}, MR={inst['big_M']['MR']}")

    print("\n" + "=" * 70)
    print(f"Done: {total} instances -> {output_root.resolve()}")
    print("=" * 70)


if __name__ == "__main__":
    main()
