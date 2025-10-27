from dataclasses import dataclass
from typing import Callable, List, Dict, Optional, Tuple
import math
import numpy as np
import pandas as pd

@dataclass
class CustomerRecord:
    id: int
    arrival_time: float
    service_start_time: Optional[float] = None
    service_time: Optional[float] = None
    departure_time: Optional[float] = None
    wait_time: Optional[float] = None
    system_time: Optional[float] = None

def simulate_queue(
    n_departures: int,
    interarrival_sampler: Callable[[], float],
    service_sampler: Callable[[], float],
    seed: Optional[int] = None,
) -> Tuple[pd.DataFrame, Dict[str, float]]:
    if seed is not None:
        np.random.seed(seed)

    t = 0.0
    next_arrival = interarrival_sampler()
    next_departure = math.inf
    server_busy = False
    queue: List[int] = []
    records: Dict[int, CustomerRecord] = {}
    last_event_time = 0.0
    area_num_in_system = 0.0
    area_num_in_queue = 0.0
    busy_time = 0.0
    num_in_system = 0
    num_in_queue = 0
    completed = 0
    next_cust_id = 1
    current_in_service: Optional[int] = None

    while completed < n_departures:
        if next_arrival <= next_departure:
            delta = next_arrival - last_event_time
            area_num_in_system += num_in_system * delta
            area_num_in_queue += num_in_queue * delta
            if server_busy:
                busy_time += delta
            last_event_time = next_arrival
            t = next_arrival
            cid = next_cust_id
            next_cust_id += 1
            records[cid] = CustomerRecord(id=cid, arrival_time=t)
            num_in_system += 1
            if not server_busy:
                server_busy = True
                current_in_service = cid
                st = service_sampler()
                records[cid].service_start_time = t
                records[cid].service_time = st
                records[cid].wait_time = 0.0
                next_departure = t + st
            else:
                queue.append(cid)
                num_in_queue += 1
            next_arrival = t + interarrival_sampler()
        else:
            delta = next_departure - last_event_time
            area_num_in_system += num_in_system * delta
            area_num_in_queue += num_in_queue * delta
            if server_busy:
                busy_time += delta
            last_event_time = next_departure
            t = next_departure
            cid = current_in_service
            rec = records[cid]
            rec.departure_time = t
            rec.system_time = t - rec.arrival_time
            completed += 1
            num_in_system -= 1
            if num_in_queue > 0:
                next_id = queue.pop(0)
                num_in_queue -= 1
                current_in_service = next_id
                st = service_sampler()
                r2 = records[next_id]
                r2.service_start_time = t
                r2.service_time = st
                r2.wait_time = t - r2.arrival_time
                next_departure = t + st
                server_busy = True
            else:
                current_in_service = None
                server_busy = False
                next_departure = math.inf

    df = pd.DataFrame([vars(r) for r in records.values() if r.departure_time is not None])
    df = df.sort_values("id").reset_index(drop=True)
    T = t
    avg_L = area_num_in_system / T if T > 0 else 0.0
    avg_Lq = area_num_in_queue / T if T > 0 else 0.0
    rho = busy_time / T if T > 0 else 0.0
    avg_Wq = float(df["wait_time"].mean()) if not df.empty else 0.0
    avg_S = float(df["service_time"].mean()) if not df.empty else 0.0
    avg_W = float(df["system_time"].mean()) if not df.empty else 0.0
    metrics = {
        "horizon_T": T,
        "avg_num_in_system_L": avg_L,
        "avg_num_in_queue_Lq": avg_Lq,
        "server_utilization_rho": rho,
        "avg_wait_in_queue_Wq": avg_Wq,
        "avg_service_time": avg_S,
        "avg_time_in_system_W": avg_W,
        "departed_n": completed,
    }
    return df, metrics


def _example(n=200, ia_mean=2.0, svc_mean=1.5, seed=42):
    rng = np.random.default_rng(seed)
    def interarrival():
        return float(rng.exponential(scale=ia_mean))
    def service():
        return float(rng.exponential(scale=svc_mean))
    df, metrics = simulate_queue(
        n_departures=n,
        interarrival_sampler=interarrival,
        service_sampler=service,
        seed=seed,
    )
    return df, metrics

if __name__ == "__main__":
    import argparse
    import json
    from pathlib import Path
    p = argparse.ArgumentParser()
    p.add_argument("--n", type=int, default=200)
    p.add_argument("--ia-mean", type=float, default=2.0)
    p.add_argument("--svc-mean", type=float, default=1.5)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--out-csv", type=str, default="")
    args = p.parse_args()
    df, metrics = _example(n=args.n, ia_mean=args.ia_mean, svc_mean=args.svc_mean, seed=args.seed)
    print(json.dumps(metrics, indent=2))
    if args.out_csv:
        out_path = Path(args.out_csv)
        df.to_csv(out_path, index=False)
        print(f"Wrote per-customer results to: {out_path.resolve()}")
