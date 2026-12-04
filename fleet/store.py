"""Status formatting and local state-file queue store for the fleet runner."""

from __future__ import annotations

import json
import os
import time
from collections.abc import Mapping, Sequence
from pathlib import Path

from fleet.config import FleetConfig
from fleet.scheduler import HostState, JobTicket, Priority, free_slots, sort_queue


class FileQueueStore:
    """Simple JSON-per-ticket state directory storing waiting and running job records."""

    def __init__(self, state_dir: Path) -> None:
        self.state_dir = state_dir
        self.wait_dir = state_dir / "wait"
        self.run_dir = state_dir / "run"
        self.wait_dir.mkdir(parents=True, exist_ok=True)
        self.run_dir.mkdir(parents=True, exist_ok=True)

    def enqueue(self, ticket: JobTicket, *, pid: int | None = None) -> Path:
        payload = {
            "ticket_id": ticket.ticket_id,
            "label": ticket.label,
            "threads": ticket.threads,
            "priority": ticket.priority.name.lower(),
            "submitted_at": ticket.submitted_at,
            "command": list(ticket.command),
            "forced_host": ticket.forced_host,
            "pid": os.getpid() if pid is None else pid,
        }
        path = self.wait_dir / f"{ticket.ticket_id}.json"
        path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        return path

    def list_waiting(self) -> list[JobTicket]:
        tickets: list[JobTicket] = []
        for path in sorted(self.wait_dir.glob("*.json")):
            raw = json.loads(path.read_text(encoding="utf-8"))
            tickets.append(
                JobTicket(
                    ticket_id=str(raw["ticket_id"]),
                    label=str(raw["label"]),
                    threads=int(raw["threads"]),
                    priority=Priority[str(raw["priority"]).upper()],
                    submitted_at=float(raw["submitted_at"]),
                    command=tuple(str(c) for c in raw.get("command", ())),
                    forced_host=raw.get("forced_host"),
                )
            )
        return tickets

    def mark_running(self, ticket_id: str, host: str, *, started_at: float | None = None) -> Path:
        src = self.wait_dir / f"{ticket_id}.json"
        raw = json.loads(src.read_text(encoding="utf-8"))
        raw["host"] = host
        raw["started_at"] = time.time() if started_at is None else started_at
        dst = self.run_dir / f"{ticket_id}.json"
        dst.write_text(json.dumps(raw, indent=2), encoding="utf-8")
        src.unlink(missing_ok=True)
        return dst

    def finish(self, ticket_id: str) -> None:
        (self.wait_dir / f"{ticket_id}.json").unlink(missing_ok=True)
        (self.run_dir / f"{ticket_id}.json").unlink(missing_ok=True)

    def tracked_by_host(self) -> dict[str, int]:
        counts: dict[str, int] = {}
        for path in self.run_dir.glob("*.json"):
            raw = json.loads(path.read_text(encoding="utf-8"))
            host = str(raw["host"])
            counts[host] = counts.get(host, 0) + int(raw["threads"])
        return counts


def format_status(
    config: FleetConfig,
    states: Mapping[str, HostState],
    waiting: Sequence[JobTicket],
    *,
    now: float,
) -> str:
    """Format a human-readable table of host slots, load, temperatures, and waiting queue."""
    lines = [f"{'HOST':<16s} {'SLOTS':>5s} {'USED':>5s} {'LOAD1':>6s} {'FREE':>5s}  NOTE"]
    for host in config.hosts:
        st = states.get(host.name, HostState(name=host.name, reachable=False))
        avail = free_slots(host, st, idle_noise=config.idle_noise)
        if not st.reachable:
            note = "unreachable"
        else:
            parts: list[str] = []
            if st.temp_c is not None:
                temp_str = f"{st.temp_c}C"
                if host.max_temp_c is not None:
                    temp_str += f" (gate>={host.max_temp_c}C)"
                parts.append(temp_str)
            if host.local_fallback:
                parts.append(f"fallback after {host.fallback_after_s}s")
            if host.notes:
                parts.append(host.notes)
            note = "; ".join(parts)
        lines.append(
            f"{host.name:<16s} {host.slots:>5d} {st.tracked_slots:>5d} "
            f"{st.load_1m:>6.2f} {avail:>5d}  {note}"
        )

    ordered = sort_queue(waiting, config.high_labels)
    lines.append("")
    lines.append(f"WAITING ({len(ordered)})")
    for idx, t in enumerate(ordered, start=1):
        waited = max(0, int(now - t.submitted_at))
        cmd = " ".join(t.command)[:50]
        lines.append(
            f"  #{idx:<2d} {t.priority.name.lower():<6s} {t.label:<16s} "
            f"j={t.threads:<2d} {waited:>5d}s  {cmd}"
        )
    return "\n".join(lines)
