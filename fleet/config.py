"""Configuration model and parser for config-driven fleet hosts."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class HostConfig:
    """Static configuration for one compute host in a fleet."""

    name: str
    slots: int
    max_temp_c: int | None = None
    local_fallback: bool = False
    fallback_after_s: int = 600
    notes: str = ""

    def __post_init__(self) -> None:
        if not self.name or any(ch.isspace() for ch in self.name):
            raise ValueError(f"invalid host name {self.name!r}")
        if self.slots < 1:
            raise ValueError(f"host {self.name!r}: slots must be >= 1, got {self.slots}")
        if self.max_temp_c is not None and self.max_temp_c <= 0:
            raise ValueError(
                f"host {self.name!r}: max_temp_c must be positive, got {self.max_temp_c}"
            )
        if self.fallback_after_s < 0:
            raise ValueError(
                f"host {self.name!r}: fallback_after_s must be >= 0, got {self.fallback_after_s}"
            )


@dataclass(frozen=True)
class FleetConfig:
    """Fleet-wide scheduling configuration and host roster."""

    hosts: tuple[HostConfig, ...]
    idle_noise: float = 1.5
    backfill_max_s: float = 1200.0
    high_labels: frozenset[str] = frozenset()

    def __post_init__(self) -> None:
        seen: set[str] = set()
        for host in self.hosts:
            if host.name in seen:
                raise ValueError(f"duplicate host name {host.name!r}")
            seen.add(host.name)
        if self.idle_noise < 0:
            raise ValueError(f"idle_noise must be >= 0, got {self.idle_noise}")
        if self.backfill_max_s < 0:
            raise ValueError(f"backfill_max_s must be >= 0, got {self.backfill_max_s}")

    def host_map(self) -> dict[str, HostConfig]:
        return {h.name: h for h in self.hosts}


def _parse_int(val: str, *, lineno: int, field_name: str) -> int:
    try:
        return int(val)
    except ValueError as exc:
        raise ValueError(f"line {lineno}: invalid integer for {field_name}: {val!r}") from exc


def _parse_float(val: str, *, lineno: int, field_name: str) -> float:
    try:
        return float(val)
    except ValueError as exc:
        raise ValueError(f"line {lineno}: invalid float for {field_name}: {val!r}") from exc


def parse_hosts_conf(
    text: str,
    *,
    high_labels: frozenset[str] = frozenset(),
) -> FleetConfig:
    """Parse a line-oriented ``hosts.conf`` file into a validated ``FleetConfig``.

    Syntax (blank lines and ``#`` comments ignored):
    - Global directives: ``idle_noise=<float>``, ``backfill_max_s=<float>``
    - Host entries: ``<name> <slots> [maxtemp=<C>] [fallback=<seconds>] [# comment]``
    """
    hosts: list[HostConfig] = []
    idle_noise = 1.5
    backfill_max_s = 1200.0

    for lineno, raw_line in enumerate(text.splitlines(), start=1):
        body, _, comment = raw_line.partition("#")
        tokens = body.split()
        if not tokens:
            continue
        if len(tokens) == 1 and "=" in tokens[0]:
            key, val = tokens[0].split("=", 1)
            if key == "idle_noise":
                idle_noise = _parse_float(val, lineno=lineno, field_name="idle_noise")
            elif key == "backfill_max_s":
                backfill_max_s = _parse_float(val, lineno=lineno, field_name="backfill_max_s")
            else:
                raise ValueError(f"line {lineno}: unknown global setting {key!r}")
            continue
        if len(tokens) < 2:
            raise ValueError(f"line {lineno}: expected '<host> <slots> [options]'")

        name = tokens[0]
        slots = _parse_int(tokens[1], lineno=lineno, field_name="slots")
        max_temp_c: int | None = None
        local_fallback = False
        fallback_after_s = 600

        for opt in tokens[2:]:
            if "=" not in opt:
                raise ValueError(f"line {lineno}: malformed option {opt!r}")
            key, val = opt.split("=", 1)
            if key == "maxtemp":
                max_temp_c = _parse_int(val, lineno=lineno, field_name="maxtemp")
            elif key == "fallback":
                local_fallback = True
                fallback_after_s = _parse_int(val, lineno=lineno, field_name="fallback")
            else:
                raise ValueError(f"line {lineno}: unknown host option {key!r}")

        hosts.append(
            HostConfig(
                name=name,
                slots=slots,
                max_temp_c=max_temp_c,
                local_fallback=local_fallback,
                fallback_after_s=fallback_after_s,
                notes=comment.strip(),
            )
        )

    return FleetConfig(
        hosts=tuple(hosts),
        idle_noise=idle_noise,
        backfill_max_s=backfill_max_s,
        high_labels=high_labels,
    )


def load_fleet_config(
    config_path: Path,
    *,
    high_labels_path: Path | None = None,
) -> FleetConfig:
    """Load ``FleetConfig`` from disk, optionally reading coordinator-approved high labels."""
    high_labels: frozenset[str] = frozenset()
    if high_labels_path is not None and high_labels_path.is_file():
        labels = {
            line.strip()
            for line in high_labels_path.read_text(encoding="utf-8").splitlines()
            if line.strip() and not line.strip().startswith("#")
        }
        high_labels = frozenset(labels)
    return parse_hosts_conf(config_path.read_text(encoding="utf-8"), high_labels=high_labels)
