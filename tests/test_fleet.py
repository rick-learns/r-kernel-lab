"""Unit tests for the config-driven fleet scheduler, backfill, thermal gate, and store."""

from __future__ import annotations

from pathlib import Path

import pytest

from fleet import (
    FileQueueStore,
    FleetConfig,
    HostConfig,
    HostState,
    JobTicket,
    Priority,
    dispatch_ready,
    effective_priority,
    format_status,
    free_slots,
    load_fleet_config,
    parse_hosts_conf,
    sort_queue,
)

EXAMPLE_CONF = Path(__file__).resolve().parents[1] / "fleet" / "hosts.example.conf"


def _sample_config() -> FleetConfig:
    return parse_hosts_conf(
        """
        idle_noise=1.5
        backfill_max_s=1000
        worker-alpha 8 maxtemp=85
        worker-beta  6 maxtemp=80
        workstation  4 maxtemp=70 fallback=600
        """,
        high_labels=frozenset({"urgent-lane"}),
    )


def test_parse_example_hosts_conf() -> None:
    cfg = load_fleet_config(EXAMPLE_CONF)
    assert [h.name for h in cfg.hosts] == ["worker-alpha", "worker-beta", "workstation"]
    assert cfg.hosts[0].slots == 12
    assert cfg.hosts[0].max_temp_c == 85
    assert cfg.hosts[2].local_fallback is True
    assert cfg.hosts[2].fallback_after_s == 600


def test_config_rejects_duplicates_and_unknown_options() -> None:
    with pytest.raises(ValueError, match="duplicate host"):
        parse_hosts_conf("worker-a 4\nworker-a 8\n")
    with pytest.raises(ValueError, match="unknown host option"):
        parse_hosts_conf("worker-a 4 bogus=1\n")


def test_effective_priority_and_queue_ordering() -> None:
    high = frozenset({"approved"})
    assert effective_priority(Priority.HIGH, "approved", high) is Priority.HIGH
    assert effective_priority(Priority.NORMAL, "approved", high) is Priority.HIGH
    # Unapproved HIGH request demotes to NORMAL.
    assert effective_priority(Priority.HIGH, "unlisted", high) is Priority.NORMAL
    assert effective_priority(Priority.LOW, "unlisted", high) is Priority.LOW

    tickets = [
        JobTicket("t1", "normal-1", 2, Priority.NORMAL, submitted_at=10.0),
        JobTicket("t2", "low-1", 1, Priority.LOW, submitted_at=5.0),
        JobTicket("t3", "approved", 4, Priority.NORMAL, submitted_at=20.0),
        JobTicket("t4", "unlisted", 2, Priority.HIGH, submitted_at=8.0),
    ]
    ordered = sort_queue(tickets, high)
    assert [t.ticket_id for t in ordered] == ["t3", "t4", "t1", "t2"]


def test_free_slots_thermal_gate_and_untracked_load() -> None:
    host = HostConfig(name="worker-a", slots=8, max_temp_c=80)

    # Normal healthy host
    assert (
        free_slots(host, HostState("worker-a", True, load_1m=2.0, temp_c=65, tracked_slots=2)) == 6
    )
    # Untracked load: load=7.0, tracked=2, noise=1.5 -> untracked=round(3.5)=4 -> 8 - 2 - 4 = 2
    assert (
        free_slots(host, HostState("worker-a", True, load_1m=7.0, temp_c=65, tracked_slots=2)) == 2
    )
    # Thermal gate trips at >= 80C
    assert (
        free_slots(host, HostState("worker-a", True, load_1m=0.0, temp_c=80, tracked_slots=0)) == -1
    )
    # Unreachable host blocked
    assert (
        free_slots(host, HostState("worker-a", False, load_1m=0.0, temp_c=40, tracked_slots=0))
        == -1
    )


def test_dispatch_picks_most_free_host_and_backfills_before_starvation_cap() -> None:
    cfg = _sample_config()
    states = {
        "worker-alpha": HostState("worker-alpha", True, load_1m=4.0, temp_c=60, tracked_slots=4),
        "worker-beta": HostState("worker-beta", True, load_1m=0.0, temp_c=60, tracked_slots=0),
        "workstation": HostState("workstation", True, load_1m=0.0, temp_c=50, tracked_slots=0),
    }
    # Head wants 8 slots (blocked: alpha has 4 free, beta has 6 free).
    # Tail job wants 4 slots and fits on beta (6 free > alpha's 4 free).
    head = JobTicket("j1", "big", threads=8, priority=Priority.NORMAL, submitted_at=100.0)
    small = JobTicket("j2", "small", threads=4, priority=Priority.NORMAL, submitted_at=110.0)

    # At now=500 (head waited 400s < backfill_max_s=1000), small backfills onto worker-beta!
    decisions = dispatch_ready([head, small], cfg, states, now=500.0)
    assert len(decisions) == 1
    assert decisions[0].ticket.ticket_id == "j2"
    assert decisions[0].host == "worker-beta"
    assert decisions[0].was_backfill is True

    # At now=1200 (head waited 1100s >= 1000), strict FIFO resumes: NO backfill!
    decisions_fifo = dispatch_ready([head, small], cfg, states, now=1200.0)
    assert decisions_fifo == []


def test_local_fallback_admits_head_only_after_wait_and_below_thermal_gate() -> None:
    cfg = _sample_config()
    states_cool = {
        "worker-alpha": HostState("worker-alpha", True, load_1m=8.0, temp_c=60, tracked_slots=8),
        "worker-beta": HostState("worker-beta", True, load_1m=6.0, temp_c=60, tracked_slots=6),
        "workstation": HostState("workstation", True, load_1m=0.0, temp_c=62, tracked_slots=0),
    }
    head = JobTicket("j1", "head", threads=2, priority=Priority.NORMAL, submitted_at=0.0)
    second = JobTicket("j2", "second", threads=1, priority=Priority.NORMAL, submitted_at=10.0)

    # Before fallback_after_s=600: workstation does not admit
    assert dispatch_ready([head, second], cfg, states_cool, now=300.0) == []

    # At now=700 (head waited >= 600s, cool): workstation admits head (and after head pops,
    # second becomes head and waited 690s >= 600s so it also fits in remaining 2 slots!)
    decisions = dispatch_ready([head, second], cfg, states_cool, now=700.0)
    assert [(d.ticket.ticket_id, d.host, d.was_backfill) for d in decisions] == [
        ("j1", "workstation", False),
        ("j2", "workstation", False),
    ]

    # When workstation is hot (>= 70C), fallback is gated off
    states_hot = dict(states_cool)
    states_hot["workstation"] = HostState(
        "workstation", True, load_1m=0.0, temp_c=71, tracked_slots=0
    )
    assert dispatch_ready([head], cfg, states_hot, now=700.0) == []


def test_file_queue_store_and_status_formatting(tmp_path: Path) -> None:
    cfg = _sample_config()
    store = FileQueueStore(tmp_path / "state")
    t1 = JobTicket(
        "t1", "lane-a", 4, Priority.NORMAL, submitted_at=100.0, command=("python", "a.py")
    )
    t2 = JobTicket(
        "t2", "urgent-lane", 2, Priority.NORMAL, submitted_at=120.0, command=("python", "b.py")
    )
    store.enqueue(t1)
    store.enqueue(t2)

    waiting = store.list_waiting()
    assert len(waiting) == 2

    store.mark_running("t2", "worker-alpha", started_at=125.0)
    assert store.tracked_by_host() == {"worker-alpha": 2}
    assert [t.ticket_id for t in store.list_waiting()] == ["t1"]

    states = {
        "worker-alpha": HostState("worker-alpha", True, load_1m=2.0, temp_c=65, tracked_slots=2),
        "worker-beta": HostState("worker-beta", False),
        "workstation": HostState("workstation", True, load_1m=0.5, temp_c=55, tracked_slots=0),
    }
    table = format_status(cfg, states, store.list_waiting(), now=200.0)
    assert "worker-alpha" in table
    assert "unreachable" in table
    assert "WAITING (1)" in table

    store.finish("t2")
    assert store.tracked_by_host() == {}
