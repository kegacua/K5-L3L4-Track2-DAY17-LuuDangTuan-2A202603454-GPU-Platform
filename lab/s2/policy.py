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
    """Queue-aware autoscaler: sizes workers for backlog + current throughput,
    accounts for in-flight starting workers and cold-start horizon, and uses a
    cooldown window before scaling down ready workers.
    """
    cap = max(1e-6, obs.capacity)
    current = obs.ready + obs.starting

    # Estimate instantaneous demand: active workers + workers needed to drain queue
    # within one decision interval (DECIDE_EVERY seconds).
    active_w = obs.running / cap
    queue_w = obs.waiting / (cap * DECIDE_EVERY)

    # Track queue growth to detect sustained bursts vs draining bursts.
    prev_w = mem.get("prev_waiting", obs.waiting)
    growth_per_s = (obs.waiting - prev_w) / DECIDE_EVERY
    mem["prev_waiting"] = obs.waiting

    # Effective arrival rate estimate when queue is non-empty
    if obs.waiting > 0:
        est_arrival_w = max(0.0, (obs.running + max(0.0, growth_per_s)) / cap)
        # If backlog can be cleared by ready+starting within cold_s and queue isn't growing,
        # avoid spawning extra workers that would arrive too late.
        clear_cap = (obs.ready * obs.cold_s + obs.starting * (obs.cold_s * 0.5)) * cap
        if growth_per_s <= 0 and obs.waiting <= clear_cap * 0.35 and current >= est_arrival_w:
            raw_desired = current
        else:
            raw_desired = math.ceil(max(est_arrival_w, active_w + queue_w))
    else:
        # Queue is empty: target ~75% utilization of current running rate
        raw_desired = max(MIN_WORKERS, math.ceil(active_w / 0.75))

    raw_desired = max(MIN_WORKERS, min(MAX_WORKERS, raw_desired))

    # Cooldown window for scaling down ready workers (avoid paying cold_s twice),
    # while allowing immediate cancellation of unneeded starting workers if queue is empty.
    window = max(20.0, min(40.0, obs.cold_s))
    hist = mem.setdefault("recs", [])
    hist.append((obs.t, raw_desired))
    mem["recs"] = hist = [(t, d) for t, d in hist if obs.t - t <= window]

    if raw_desired < current:
        if obs.waiting == 0 and obs.starting > 0:
            # Cancel excess starting workers immediately, but protect ready workers with cooldown
            held_ready = max(d for _, d in hist)
            return max(MIN_WORKERS, min(obs.ready, held_ready) if held_ready <= obs.ready else held_ready)
        return max(d for _, d in hist)

    return raw_desired


POLICIES = {"cpu": policy_cpu, "queue": policy_queue}
