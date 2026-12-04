"""Unit tests for the config-driven fleet scheduler, backfill, thermal gate, and store."""

from __future__ import annotations

import random
from concurrent.futures import ThreadPoolExecutor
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
    validate_ticket,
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


def test_config_rejects_duplicates_unknown_options_and_bad_numbers_with_line() -> None:
    with pytest.raises(ValueError, match="duplicate host"):
        parse_hosts_conf("worker-a 4\nworker-a 8\n")
    with pytest.raises(ValueError, match="unknown host option"):
        parse_hosts_conf("worker-a 4 bogus=1\n")
    with pytest.raises(ValueError, match="line 2: invalid integer for slots"):
        parse_hosts_conf("idle_noise=1.5\nworker-a nope\n")
    with pytest.raises(ValueError, match="line 1: invalid float for idle_noise"):
        parse_hosts_conf("idle_noise=abc\n")
    with pytest.raises(ValueError, match="line 1: invalid integer for maxtemp"):
        parse_hosts_conf("worker-a 4 maxtemp=hot\n")


def test_effective_priority_does_not_force_high_and_demotes_unapproved() -> None:
    high = frozenset({"approved"})
    assert effective_priority(Priority.HIGH, "approved", high) is Priority.HIGH
    # Approved label requesting NORMAL or LOW keeps its requested band (never forced to HIGH).
    assert effective_priority(Priority.NORMAL, "approved", high) is Priority.NORMAL
    assert effective_priority(Priority.LOW, "approved", high) is Priority.LOW
    # Unapproved HIGH request demotes to NORMAL.
    assert effective_priority(Priority.HIGH, "unlisted", high) is Priority.NORMAL
    assert effective_priority(Priority.LOW, "unlisted", high) is Priority.LOW

    tickets = [
        JobTicket("t1", "normal-1", 2, Priority.NORMAL, submitted_at=10.0),
        JobTicket("t2", "approved", 1, Priority.LOW, submitted_at=5.0),
        JobTicket("t3", "approved", 4, Priority.HIGH, submitted_at=20.0),
        JobTicket("t4", "unlisted", 2, Priority.HIGH, submitted_at=8.0),
    ]
    ordered = sort_queue(tickets, high)
    assert [t.ticket_id for t in ordered] == ["t3", "t4", "t1", "t2"]


def test_free_slots_thermal_gate_fails_closed_and_untracked_load_rounding() -> None:
    gated = HostConfig(name="worker-a", slots=8, max_temp_c=80)
    ungated = HostConfig(name="worker-b", slots=8, max_temp_c=None)

    # Normal healthy host
    assert (
        free_slots(gated, HostState("worker-a", True, load_1m=2.0, temp_c=65, tracked_slots=2)) == 6
    )
    # Untracked load rounding:
    # load=4.9, tracked=2, noise=1.5 -> excess=1.4 -> int(1.9)=1 -> 8 - 2 - 1 = 5
    assert (
        free_slots(gated, HostState("worker-a", True, load_1m=4.9, temp_c=65, tracked_slots=2)) == 5
    )
    # load=5.0, tracked=2, noise=1.5 -> excess=1.5 -> int(2.0)=2 -> 8 - 2 - 2 = 4
    assert (
        free_slots(gated, HostState("worker-a", True, load_1m=5.0, temp_c=65, tracked_slots=2)) == 4
    )
    # Thermal gate trips at >= 80C
    assert (
        free_slots(gated, HostState("worker-a", True, load_1m=0.0, temp_c=80, tracked_slots=0))
        == -1
    )
    # Thermal gate fails CLOSED when temperature is unknown (None)
    assert (
        free_slots(gated, HostState("worker-a", True, load_1m=0.0, temp_c=None, tracked_slots=0))
        == -1
    )
    # Ungated host admits normally when temp_c is None
    assert (
        free_slots(ungated, HostState("worker-b", True, load_1m=0.0, temp_c=None, tracked_slots=0))
        == 8
    )
    # Unreachable host blocked
    assert (
        free_slots(gated, HostState("worker-a", False, load_1m=0.0, temp_c=40, tracked_slots=0))
        == -1
    )


def test_impossible_ticket_rejected_by_validate_and_does_not_deadlock_dispatch() -> None:
    cfg = _sample_config()  # max host slots = 8
    too_wide = JobTicket("huge", "lane", threads=16, priority=Priority.NORMAL, submitted_at=0.0)
    bad_host = JobTicket(
        "ghost", "lane", threads=2, priority=Priority.NORMAL, submitted_at=0.0, forced_host="nope"
    )
    narrow_forced = JobTicket(
        "narrow",
        "lane",
        threads=8,
        priority=Priority.NORMAL,
        submitted_at=0.0,
        forced_host="worker-beta",
    )

    with pytest.raises(ValueError, match="exceeding largest configured host capacity"):
        validate_ticket(too_wide, cfg)
    with pytest.raises(ValueError, match="not in fleet config"):
        validate_ticket(bad_host, cfg)
    with pytest.raises(ValueError, match="exceeding 'worker-beta' capacity"):
        validate_ticket(narrow_forced, cfg)

    # Even if an impossible ticket reaches dispatch_ready after backfill_max_s, it must not
    # deadlock runnable tickets behind it.
    runnable = JobTicket("ok", "lane", threads=4, priority=Priority.NORMAL, submitted_at=10.0)
    states = {
        "worker-alpha": HostState("worker-alpha", True, load_1m=0.0, temp_c=60, tracked_slots=0),
        "worker-beta": HostState("worker-beta", True, load_1m=0.0, temp_c=60, tracked_slots=0),
        "workstation": HostState("workstation", True, load_1m=0.0, temp_c=50, tracked_slots=0),
    }
    decisions = dispatch_ready([too_wide, bad_host, runnable], cfg, states, now=5000.0)
    assert [(d.ticket.ticket_id, d.host) for d in decisions] == [("ok", "worker-alpha")]


def test_dispatch_picks_most_free_host_and_backfills_before_starvation_cap() -> None:
    cfg = _sample_config()
    states = {
        "worker-alpha": HostState("worker-alpha", True, load_1m=4.0, temp_c=60, tracked_slots=4),
        "worker-beta": HostState("worker-beta", True, load_1m=0.0, temp_c=60, tracked_slots=0),
        "workstation": HostState("workstation", True, load_1m=0.0, temp_c=50, tracked_slots=0),
    }
    # Head wants 6 slots (fits on alpha or beta once free; alpha has 4 free, beta has 6 free?
    # Make beta busy with 2 tracked so beta has 4 free, so head (6 threads) waits on both!)
    states["worker-beta"] = HostState("worker-beta", True, load_1m=2.0, temp_c=60, tracked_slots=2)
    head = JobTicket("j1", "big", threads=6, priority=Priority.NORMAL, submitted_at=100.0)
    small = JobTicket("j2", "small", threads=4, priority=Priority.NORMAL, submitted_at=110.0)

    # At now=500 (head waited 400s < backfill_max_s=1000), small backfills onto alpha (4 free).
    decisions = dispatch_ready([head, small], cfg, states, now=500.0)
    assert len(decisions) == 1
    assert decisions[0].ticket.ticket_id == "j2"
    assert decisions[0].host == "worker-alpha"
    assert decisions[0].was_backfill is True

    # At now=1200 (head waited 1100s >= 1000), strict FIFO blocks both alpha and beta!
    decisions_fifo = dispatch_ready([head, small], cfg, states, now=1200.0)
    assert decisions_fifo == []


def test_starvation_guard_is_per_host_for_forced_head() -> None:
    cfg = _sample_config()
    states = {
        "worker-alpha": HostState("worker-alpha", True, load_1m=4.0, temp_c=60, tracked_slots=4),
        "worker-beta": HostState("worker-beta", True, load_1m=0.0, temp_c=60, tracked_slots=0),
        "workstation": HostState("workstation", True, load_1m=0.0, temp_c=50, tracked_slots=0),
    }
    # Head is pinned to worker-alpha (needs 8, only 4 free) and has waited past backfill_max_s.
    head = JobTicket(
        "h1",
        "pinned",
        threads=8,
        priority=Priority.NORMAL,
        submitted_at=0.0,
        forced_host="worker-alpha",
    )
    # Job targeting worker-alpha must wait, while job eligible for worker-beta dispatches!
    for_alpha = JobTicket(
        "a1",
        "lane",
        threads=2,
        priority=Priority.NORMAL,
        submitted_at=10.0,
        forced_host="worker-alpha",
    )
    for_any = JobTicket("b1", "lane", threads=4, priority=Priority.NORMAL, submitted_at=20.0)

    decisions = dispatch_ready([head, for_alpha, for_any], cfg, states, now=2000.0)
    assert [(d.ticket.ticket_id, d.host, d.was_backfill) for d in decisions] == [
        ("b1", "worker-beta", True),
    ]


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

    # At now=700 (head waited >= 600s, cool): workstation admits head and then second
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


def test_job_ticket_rejects_unsafe_ticket_ids() -> None:
    for bad_id in ["", ".", "..", "../escape", "a/b", "has space"]:
        with pytest.raises(ValueError, match="invalid ticket_id"):
            JobTicket(bad_id, "lane", 1, Priority.NORMAL, submitted_at=0.0)


def test_file_queue_store_atomic_claim_and_status_effective_priority(tmp_path: Path) -> None:
    cfg = _sample_config()
    store = FileQueueStore(tmp_path / "state")
    t1 = JobTicket(
        "t1", "unlisted", 4, Priority.HIGH, submitted_at=100.0, command=("python", "a.py")
    )
    t2 = JobTicket(
        "t2", "urgent-lane", 2, Priority.HIGH, submitted_at=120.0, command=("python", "b.py")
    )
    store.enqueue(t1, config=cfg)
    store.enqueue(t2, config=cfg)

    with pytest.raises(ValueError, match="exceeding largest configured host capacity"):
        store.enqueue(JobTicket("bad", "lane", 99, Priority.NORMAL, submitted_at=0.0), config=cfg)

    # Concurrent claim of t2: exactly one dispatcher wins; losers get FileNotFoundError.
    def try_claim(_idx: int) -> bool:
        try:
            store.mark_running("t2", "worker-alpha", started_at=125.0)
            return True
        except FileNotFoundError:
            return False

    with ThreadPoolExecutor(max_workers=6) as pool:
        outcomes = list(pool.map(try_claim, range(6)))
    assert outcomes.count(True) == 1
    assert outcomes.count(False) == 5

    assert store.tracked_by_host() == {"worker-alpha": 2}
    assert [t.ticket_id for t in store.list_waiting()] == ["t1"]

    states = {
        "worker-alpha": HostState("worker-alpha", True, load_1m=2.0, temp_c=65, tracked_slots=2),
        "worker-beta": HostState("worker-beta", True, load_1m=0.0, temp_c=None, tracked_slots=0),
        "workstation": HostState("workstation", False),
    }
    table = format_status(cfg, states, store.list_waiting(), now=200.0)
    assert "worker-alpha" in table
    assert "temp unknown (gated>=80C)" in table
    assert "unreachable" in table
    assert "WAITING (1)" in table
    # t1 requested HIGH with unapproved label -> effective band displayed as "normal"
    assert "#1  normal" in table

    with store.lock():
        store.finish("t2")
    assert store.tracked_by_host() == {}


def test_dispatch_ready_preserves_untracked_load_within_round() -> None:
    # Regression: 8-slot host with load_1m=5.0, tracked_slots=0, idle_noise=1.5 has 4
    # untracked load slots -> 4 free slots. One dispatch_ready call must admit at most one
    # 4-thread job, never two.
    cfg = parse_hosts_conf("idle_noise=1.5\nworker-alpha 8 maxtemp=85\n")
    states = {
        "worker-alpha": HostState("worker-alpha", True, load_1m=5.0, temp_c=60, tracked_slots=0),
    }
    assert free_slots(cfg.hosts[0], states["worker-alpha"], idle_noise=cfg.idle_noise) == 4

    j1 = JobTicket("j1", "lane", threads=4, priority=Priority.NORMAL, submitted_at=0.0)
    j2 = JobTicket("j2", "lane", threads=4, priority=Priority.NORMAL, submitted_at=1.0)
    decisions = dispatch_ready([j1, j2], cfg, states, now=10.0)
    assert [(d.ticket.ticket_id, d.host) for d in decisions] == [("j1", "worker-alpha")]

    # Splitting the 4 free slots across smaller jobs stops once all 4 are used.
    s1 = JobTicket("s1", "lane", threads=1, priority=Priority.NORMAL, submitted_at=0.0)
    s2 = JobTicket("s2", "lane", threads=3, priority=Priority.NORMAL, submitted_at=1.0)
    s3 = JobTicket("s3", "lane", threads=1, priority=Priority.NORMAL, submitted_at=2.0)
    decisions_small = dispatch_ready([s1, s2, s3], cfg, states, now=10.0)
    assert [(d.ticket.ticket_id, d.host) for d in decisions_small] == [
        ("s1", "worker-alpha"),
        ("s2", "worker-alpha"),
    ]


def test_dispatch_ready_fuzz_never_over_admits_initial_free_slots() -> None:
    rng = random.Random(1234)
    cfg = _sample_config()
    for trial in range(200):
        states = {
            h.name: HostState(
                name=h.name,
                reachable=rng.random() > 0.1,
                load_1m=round(rng.uniform(0.0, h.slots + 2.0), 2),
                temp_c=None if rng.random() < 0.1 else rng.randint(45, 90),
                tracked_slots=rng.randint(0, h.slots),
            )
            for h in cfg.hosts
        }
        initial_free = {
            h.name: max(0, free_slots(h, states[h.name], idle_noise=cfg.idle_noise))
            for h in cfg.hosts
        }
        tickets = [
            JobTicket(
                ticket_id=f"t{trial}-{i}",
                label=rng.choice(["lane", "urgent-lane"]),
                threads=rng.randint(1, 6),
                priority=rng.choice([Priority.HIGH, Priority.NORMAL, Priority.LOW]),
                submitted_at=rng.uniform(0.0, 2000.0),
            )
            for i in range(rng.randint(1, 8))
        ]
        decisions = dispatch_ready(tickets, cfg, states, now=2100.0)
        admitted_by_host: dict[str, int] = {}
        for d in decisions:
            admitted_by_host[d.host] = admitted_by_host.get(d.host, 0) + d.ticket.threads
        for host_name, used in admitted_by_host.items():
            assert used <= initial_free[host_name]
