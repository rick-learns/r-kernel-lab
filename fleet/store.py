"""Status formatting and atomic local state-file queue store for the fleet scheduler."""

from __future__ import annotations

import fcntl
import json
import os
import tempfile
import threading
import time
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from pathlib import Path

from fleet.config import FleetConfig
from fleet.scheduler import (
    HostState,
    JobTicket,
    Priority,
    effective_priority,
    free_slots,
    sort_queue,
    validate_ticket,
)


def _atomic_write_json(path: Path, payload: object) -> None:
    """Write JSON to a temporary file in ``path.parent`` and atomically replace ``path``."""
    data = json.dumps(payload, indent=2)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(data)
            fh.flush()
        os.replace(tmp_path, path)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise


class FileQueueStore:
    """Atomic JSON-per-ticket state directory storing waiting and running job records."""

    def __init__(self, state_dir: Path) -> None:
        self.state_dir = state_dir
        self.wait_dir = state_dir / "wait"
        self.run_dir = state_dir / "run"
        self.lock_path = state_dir / ".lock"
        self.wait_dir.mkdir(parents=True, exist_ok=True)
        self.run_dir.mkdir(parents=True, exist_ok=True)

    @contextmanager
    def lock(self) -> Iterator[None]:
        """Acquire an exclusive advisory file lock over the queue state directory."""
        fd = os.open(self.lock_path, os.O_CREAT | os.O_RDWR, 0o600)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX)
            yield
        finally:
            try:
                fcntl.flock(fd, fcntl.LOCK_UN)
            finally:
                os.close(fd)

    def enqueue(self, ticket: JobTicket, *, config: FleetConfig | None = None) -> Path:
        """Atomically persist a waiting ticket, validating against ``config`` if supplied."""
        if config is not None:
            validate_ticket(ticket, config)
        payload = {
            "ticket_id": ticket.ticket_id,
            "label": ticket.label,
            "threads": ticket.threads,
            "priority": ticket.priority.name.lower(),
            "submitted_at": ticket.submitted_at,
            "command": list(ticket.command),
            "forced_host": ticket.forced_host,
        }
        path = self.wait_dir / f"{ticket.ticket_id}.json"
        _atomic_write_json(path, payload)
        return path

    def list_waiting(self) -> list[JobTicket]:
        tickets: list[JobTicket] = []
        for path in sorted(self.wait_dir.glob("*.json")):
            try:
                raw = json.loads(path.read_text(encoding="utf-8"))
            except FileNotFoundError:
                # Ticket was claimed concurrently between directory listing and read.
                continue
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
        """Atomically claim ``ticket_id`` from ``wait/`` and publish it under ``run/``.

        Uses ``os.rename`` into a hidden staging path so concurrent dispatchers cannot
        both claim the same ticket (the loser receives ``FileNotFoundError``), followed
        by an atomic temp-file ``os.replace`` into ``run/<ticket_id>.json``.
        """
        src = self.wait_dir / f"{ticket_id}.json"
        claim = self.run_dir / f".{ticket_id}.{os.getpid()}.{threading.get_ident()}.claiming"
        os.rename(src, claim)
        try:
            raw = json.loads(claim.read_text(encoding="utf-8"))
            raw["host"] = host
            raw["started_at"] = time.time() if started_at is None else started_at
            dst = self.run_dir / f"{ticket_id}.json"
            _atomic_write_json(dst, raw)
            return dst
        finally:
            claim.unlink(missing_ok=True)

    def finish(self, ticket_id: str) -> None:
        (self.wait_dir / f"{ticket_id}.json").unlink(missing_ok=True)
        (self.run_dir / f"{ticket_id}.json").unlink(missing_ok=True)

    def tracked_by_host(self) -> dict[str, int]:
        counts: dict[str, int] = {}
        for path in self.run_dir.glob("*.json"):
            try:
                raw = json.loads(path.read_text(encoding="utf-8"))
            except FileNotFoundError:
                continue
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
            elif host.max_temp_c is not None:
                parts.append(f"temp unknown (gated>={host.max_temp_c}C)")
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
        eff = effective_priority(t.priority, t.label, config.high_labels).name.lower()
        cmd = " ".join(t.command)[:50]
        lines.append(
            f"  #{idx:<2d} {eff:<6s} {t.label:<16s} j={t.threads:<2d} {waited:>5d}s  {cmd}"
        )
    return "\n".join(lines)
