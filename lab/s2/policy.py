"""Section 2 · autoscaling policies.  YOU EDIT THIS FILE (policy_queue).

A policy is called every DECIDE_EVERY seconds with an observation and a dict it may use
as memory. It returns the number of workers it wants (the controller clamps to [MIN, MAX]).

    Obs fields:
      t            seconds since start
      waiting      tasks in the queue, not started
      running      tasks being served right now
      ready        workers that finished cold start and take work
      starting     workers still in cold start (they cost money, serve nothing)
      cpu          mean CPU utilisation of ready workers, 0..1
      cold_s       cold start of one worker, seconds (from your Section 1 result)
      capacity     tasks/s one ready worker can serve
"""
from __future__ import annotations

import math
from dataclasses import dataclass

MIN_WORKERS, MAX_WORKERS = 1, 16
DECIDE_EVERY = 5


@dataclass
class Obs:
    t: float
    waiting: int
    running: int
    ready: int
    starting: int
    cpu: float
    cold_s: float
    capacity: float


def policy_cpu(obs: Obs, mem: dict) -> int:
    """Baseline, shaped like the Kubernetes HPA: desired = ceil(current * metric / target),
    tolerance 10 %, scale-down only after the recommendation has stayed lower for 30 s."""
    target, tol, window = 0.60, 0.10, 30
    current = obs.ready + obs.starting
    ratio = obs.cpu / target
    desired = current if abs(ratio - 1) <= tol else math.ceil(current * ratio)
    hist = mem.setdefault("recs", [])
    hist.append((obs.t, desired))
    mem["recs"] = hist = [(t, d) for t, d in hist if obs.t - t <= window]
    if desired < current:
        desired = max(d for _, d in hist)
    return desired


def policy_queue(obs: Obs, mem: dict) -> int:
    """Scale on queue depth and estimated arrival rate, accounting for cold start and in-flight workers."""
    cap = max(obs.capacity, 1e-6)
    prev_w = mem.get("prev_waiting", 0)
    prev_t = mem.get("prev_t", obs.t - DECIDE_EVERY)
    dt = max(1.0, obs.t - prev_t)

    # Estimate arrival rate (tasks/s): served rate + queue growth rate.
    # When waiting == 0, obs.running reflects current demand; when waiting > 0,
    # ready workers are saturated and queue delta captures excess arrivals.
    if obs.waiting > 0 or prev_w > 0:
        inst_rate = max(0.0, obs.running + (obs.waiting - prev_w) / dt)
    else:
        inst_rate = float(obs.running)

    # Smooth arrival rate (react faster to increases than decreases)
    prev_ema = mem.get("ema_rate", inst_rate)
    alpha = 0.65 if inst_rate >= prev_ema else 0.35
    ema_rate = alpha * inst_rate + (1.0 - alpha) * prev_ema
    mem["ema_rate"] = ema_rate
    mem["prev_waiting"] = obs.waiting
    mem["prev_t"] = obs.t

    # Workers needed to sustain current demand + drain backlog over a cold-start-aware horizon.
    # Because desired = ready + starting, workers already starting are naturally accounted for.
    target_util = 0.85
    steady_workers = ema_rate / (cap * target_util)
    drain_horizon = max(float(DECIDE_EVERY) * 2.0, min(obs.cold_s, 20.0))
    drain_workers = obs.waiting / (cap * drain_horizon)

    raw_desired = math.ceil(steady_workers + drain_workers)
    if obs.waiting > cap * 2.0:
        # Ensure we scale above current ready+starting if backlog is actively growing
        raw_desired = max(raw_desired, math.ceil(inst_rate / cap + obs.waiting / (cap * drain_horizon)))
    raw_desired = max(MIN_WORKERS, min(MAX_WORKERS, raw_desired))

    # Stabilization window before scaling down ready workers to avoid cold-start thrashing
    down_window = max(15.0, min(30.0, obs.cold_s))
    hist = mem.setdefault("recs", [])
    hist.append((obs.t, raw_desired))
    mem["recs"] = hist = [(t, d) for t, d in hist if obs.t - t <= down_window]

    current = obs.ready + obs.starting
    if raw_desired < current:
        # Allow cancelling unneeded starting workers immediately, but stabilize ready workers
        stable_ready = max(d for _, d in hist)
        desired = max(raw_desired, min(obs.ready, stable_ready))
    else:
        desired = raw_desired

    return max(MIN_WORKERS, min(MAX_WORKERS, desired))


POLICIES = {"cpu": policy_cpu, "queue": policy_queue}
