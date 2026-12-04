# Fleet Scheduling Policy Core & State Store

`fleet` is a lightweight, config-driven **scheduling policy core and atomic file state store**
for sharing a small cluster of workstations and compute nodes across concurrent agents without
starving wide jobs or overheating machines. It intentionally omits host-specific SSH executors
and OS telemetry probes so you can plug in your own transport and monitoring.

## Policies

1. **Priority bands + FIFO**: `high`, `normal`, `low`. `high` is honoured only when a ticket
   requests `Priority.HIGH` **and** its label is in the coordinator-managed `high_labels` set;
   unapproved `high` requests demote to `normal`, and approved labels requesting `normal` or
   `low` keep their requested band. Within each band, jobs dispatch first-in, first-out.
2. **Bounded backfill (per-host starvation guard)**: smaller jobs behind the queue head may
   start on free primary-host slots while the head has waited less than `backfill_max_s`
   (default 1200 s). Once the head reaches `backfill_max_s`, hosts the head could use enforce
   strict FIFO while unrelated hosts remain open. Worst-case head delay under bounded backfill
   is at most `backfill_max_s + longest backfilled job`.
3. **Fail-closed thermal gate**: any host with `maxtemp=<C>` stops admitting *new* jobs when
   its temperature reaches `maxtemp` **or when its temperature reading is missing (`None`)**;
   existing running jobs are never killed.
4. **Untracked-load accounting**: host 1-minute load beyond `tracked_slots + idle_noise`
   reduces free slots so external processes on a shared machine are respected.
5. **Local fallback**: a host marked `fallback=<seconds>` is never used for backfill and is
   only admitted for the queue head after it has waited at least `<seconds>` while below the
   host's thermal gate.
6. **Impossible-ticket protection**: `validate_ticket(ticket, config)` rejects unschedulable
   tickets at enqueue, and `dispatch_ready` skips impossible tickets so they never deadlock the
   queue head.

## Wiring a Dispatcher Loop

```python
import time
from pathlib import Path
from fleet import FileQueueStore, dispatch_ready, load_fleet_config

config = load_fleet_config(Path("hosts.conf"), high_labels_path=Path("high_labels.txt"))
store = FileQueueStore(Path("/var/tmp/fleet-state"))

with store.lock():
    states = probe_hosts(config, store.tracked_by_host())  # your SSH / sensor probe
    for decision in dispatch_ready(store.list_waiting(), config, states, now=time.time()):
        store.mark_running(decision.ticket.ticket_id, decision.host)
        launch_remote(decision.host, decision.ticket, on_done=lambda tid: store.finish(tid))
```

## Configuration

Copy [`hosts.example.conf`](hosts.example.conf) to your local config directory and edit the
host aliases, slot counts, and thermal limits:

```text
idle_noise=1.5
backfill_max_s=1200

worker-alpha 12 maxtemp=85
worker-beta  8  maxtemp=80
workstation  4  maxtemp=72 fallback=600
```
