# Fleet Queue Runner

`fleet` is a lightweight, config-driven job queue scheduler for sharing a small cluster of
workstations and compute nodes across concurrent agents without starving wide jobs or
overheating machines.

## Policies

1. **Priority bands + FIFO**: `high`, `normal`, `low`. `high` is honoured only for labels
   listed in a coordinator-managed `high_labels` file; other `high` requests demote to `normal`.
   Within a band, jobs dispatch first-in, first-out.
2. **Bounded backfill**: smaller jobs behind the queue head may start on free primary-host
   slots while the head has waited less than `backfill_max_s` (default 1200 s). Once the head
   reaches `backfill_max_s`, strict FIFO resumes so wide jobs cannot starve.
3. **Thermal gate**: any host with `maxtemp=<C>` stops admitting *new* jobs once its
   temperature reaches or exceeds `maxtemp` (running jobs are never killed).
4. **Untracked-load accounting**: host 1-minute load beyond `tracked_slots + idle_noise`
   reduces free slots so external processes on a shared machine are respected.
5. **Local fallback**: a host marked `fallback=<seconds>` is never used for backfill and is
   only admitted for the queue head after it has waited at least `<seconds>` while below the
   host's thermal gate.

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
