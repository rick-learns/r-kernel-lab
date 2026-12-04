"""Fair fleet queue scheduler: priority bands, FIFO, bounded backfill, and thermal gate."""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from enum import IntEnum

from fleet.config import FleetConfig, HostConfig

TICKET_ID_RE = re.compile(r"^[A-Za-z0-9._-]+$")


class Priority(IntEnum):
    """Queue priority band (smaller value dispatches earlier)."""

    HIGH = 0
    NORMAL = 1
    LOW = 2


@dataclass(frozen=True)
class HostState:
    """Live telemetry snapshot for a single host."""

    name: str
    reachable: bool
    load_1m: float = 0.0
    temp_c: int | None = None
    tracked_slots: int = 0


@dataclass(frozen=True)
class JobTicket:
    """Queued compute job awaiting dispatch on a fleet host."""

    ticket_id: str
    label: str
    threads: int
    priority: Priority
    submitted_at: float
    command: tuple[str, ...] = ()
    forced_host: str | None = None

    def __post_init__(self) -> None:
        if (
            not self.ticket_id
            or self.ticket_id in {".", ".."}
            or not TICKET_ID_RE.fullmatch(self.ticket_id)
        ):
            raise ValueError(
                f"invalid ticket_id {self.ticket_id!r}: "
                "must match [A-Za-z0-9._-]+ and not be . or .."
            )
        if self.threads < 1:
            raise ValueError(f"ticket {self.ticket_id!r}: threads must be >= 1, got {self.threads}")


@dataclass(frozen=True)
class DispatchDecision:
    """Single job assignment emitted by a scheduling pass."""

    ticket: JobTicket
    host: str
    was_backfill: bool


def effective_priority(
    requested: Priority,
    label: str,
    high_labels: frozenset[str],
) -> Priority:
    """Resolve effective priority: HIGH is honoured only if requested AND label is approved."""
    if requested is Priority.HIGH:
        return Priority.HIGH if label in high_labels else Priority.NORMAL
    return requested


def eligible_host_names(ticket: JobTicket, config: FleetConfig) -> frozenset[str]:
    """Return all configured host names that could ever satisfy ``ticket``."""
    names: list[str] = []
    for host in config.hosts:
        if ticket.forced_host is not None and ticket.forced_host != host.name:
            continue
        if host.slots >= ticket.threads:
            names.append(host.name)
    return frozenset(names)


def validate_ticket(ticket: JobTicket, config: FleetConfig) -> None:
    """Raise ``ValueError`` if ``ticket`` can never run on any host in ``config``."""
    if not config.hosts:
        raise ValueError(f"ticket {ticket.ticket_id!r}: fleet config has no hosts")
    hosts = config.host_map()
    if ticket.forced_host is not None:
        host = hosts.get(ticket.forced_host)
        if host is None:
            raise ValueError(
                f"ticket {ticket.ticket_id!r}: "
                f"forced_host {ticket.forced_host!r} not in fleet config"
            )
        if ticket.threads > host.slots:
            raise ValueError(
                f"ticket {ticket.ticket_id!r}: requests {ticket.threads} threads, "
                f"exceeding {host.name!r} capacity ({host.slots})"
            )
        return
    max_slots = max(h.slots for h in config.hosts)
    if ticket.threads > max_slots:
        raise ValueError(
            f"ticket {ticket.ticket_id!r}: requests {ticket.threads} threads, "
            f"exceeding largest configured host capacity ({max_slots})"
        )


def free_slots(
    host: HostConfig,
    state: HostState,
    *,
    idle_noise: float = 1.5,
) -> int:
    """Compute currently available slots on ``host``, returning ``-1`` if blocked.

    Rules:
    - Unreachable hosts return ``-1``.
    - Thermal gate (fail-closed): if ``host.max_temp_c`` is configured and either
      ``state.temp_c is None`` (unknown/missing sensor reading) or
      ``state.temp_c >= host.max_temp_c``, the host admits no NEW jobs (returns ``-1``)
      while existing running jobs stay untouched.
    - Untracked load above ``tracked_slots + idle_noise`` reduces available slots so background
      work outside the fleet runner is respected.
    """
    if not state.reachable:
        return -1
    if host.max_temp_c is not None and (state.temp_c is None or state.temp_c >= host.max_temp_c):
        return -1
    untracked_f = max(0.0, state.load_1m - state.tracked_slots - idle_noise)
    untracked = int(untracked_f + 0.5)
    return host.slots - state.tracked_slots - untracked


def sort_queue(
    tickets: Sequence[JobTicket], high_labels: frozenset[str] = frozenset()
) -> list[JobTicket]:
    """Order waiting tickets by effective priority band, then FIFO (submitted_at, ticket_id)."""
    return sorted(
        tickets,
        key=lambda t: (
            int(effective_priority(t.priority, t.label, high_labels)),
            t.submitted_at,
            t.ticket_id,
        ),
    )


def select_host(
    ticket: JobTicket,
    config: FleetConfig,
    states: Mapping[str, HostState],
    *,
    now: float,
    is_head: bool,
    head_wait_s: float,
    blocked_hosts: frozenset[str] | None = None,
    reserved_slots: Mapping[str, int] | None = None,
) -> str | None:
    """Select the best eligible host for ``ticket``, or ``None`` if it must wait.

    Rules:
    - Backfill: a non-head job may start on a non-fallback host if it fits right now AND
      either ``head_wait_s < config.backfill_max_s`` or the target host is not in
      ``blocked_hosts`` (the hosts the waiting head could actually use). Once the head has
      waited at least ``backfill_max_s``, hosts in ``blocked_hosts`` (or all hosts if
      ``blocked_hosts is None``) enforce strict FIFO so wide jobs cannot starve.
    - Placement: among eligible hosts with ``free_slots - reserved >= ticket.threads``, pick
      the host with the most remaining free slots (preferring primary hosts over local-fallback
      hosts).
    - Local fallback: a ``local_fallback=True`` host is never used for backfill and is
      admitted for the queue head only after ``(now - ticket.submitted_at) >= fallback_after_s``
      and only while below its thermal gate.
    """
    starvation_active = not is_head and head_wait_s >= config.backfill_max_s
    if starvation_active and blocked_hosts is None:
        return None
    forbidden = blocked_hosts if (starvation_active and blocked_hosts is not None) else frozenset()

    best_primary: str | None = None
    best_primary_free = -1

    for host in config.hosts:
        if host.local_fallback:
            continue
        if host.name in forbidden:
            continue
        if ticket.forced_host is not None and ticket.forced_host != host.name:
            continue
        st = states.get(host.name)
        if st is None:
            continue
        avail = free_slots(host, st, idle_noise=config.idle_noise)
        if avail >= 0 and reserved_slots is not None:
            avail -= reserved_slots.get(host.name, 0)
        if avail >= ticket.threads and avail > best_primary_free:
            best_primary = host.name
            best_primary_free = avail

    if best_primary is not None:
        return best_primary

    # Local fallback hosts are only considered for the queue head (never backfill).
    if not is_head:
        return None

    waited = max(0.0, now - ticket.submitted_at)
    best_fallback: str | None = None
    best_fallback_free = -1
    for host in config.hosts:
        if not host.local_fallback:
            continue
        if ticket.forced_host is not None and ticket.forced_host != host.name:
            continue
        if waited < host.fallback_after_s:
            continue
        st = states.get(host.name)
        if st is None:
            continue
        avail = free_slots(host, st, idle_noise=config.idle_noise)
        if avail >= 0 and reserved_slots is not None:
            avail -= reserved_slots.get(host.name, 0)
        if avail >= ticket.threads and avail > best_fallback_free:
            best_fallback = host.name
            best_fallback_free = avail

    return best_fallback


def dispatch_ready(
    tickets: Sequence[JobTicket],
    config: FleetConfig,
    states: Mapping[str, HostState],
    *,
    now: float,
) -> list[DispatchDecision]:
    """Run one full dispatch round over the waiting queue, returning all admitted assignments.

    Tickets that can never satisfy any host in ``config`` (e.g. ``threads`` above every host's
    slot count or unknown ``forced_host``) are skipped so an impossible head ticket cannot
    deadlock the queue. In-round reservations are tracked separately from the telemetry
    snapshot so external/untracked load is preserved across all admissions in the round.
    """
    remaining = [
        t for t in sort_queue(tickets, config.high_labels) if eligible_host_names(t, config)
    ]
    reserved_slots: dict[str, int] = {}
    decisions: list[DispatchDecision] = []

    while remaining:
        head = remaining[0]
        head_wait_s = max(0.0, now - head.submitted_at)
        head_hosts = eligible_host_names(head, config)
        dispatched_idx: int | None = None
        chosen_host: str | None = None

        for idx, ticket in enumerate(remaining):
            host = select_host(
                ticket,
                config,
                states,
                now=now,
                is_head=(idx == 0),
                head_wait_s=head_wait_s,
                blocked_hosts=head_hosts,
                reserved_slots=reserved_slots,
            )
            if host is not None:
                dispatched_idx = idx
                chosen_host = host
                break

        if dispatched_idx is None or chosen_host is None:
            break

        ticket = remaining.pop(dispatched_idx)
        decisions.append(
            DispatchDecision(
                ticket=ticket,
                host=chosen_host,
                was_backfill=(dispatched_idx > 0),
            )
        )
        reserved_slots[chosen_host] = reserved_slots.get(chosen_host, 0) + ticket.threads

    return decisions
