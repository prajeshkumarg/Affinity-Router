"""Routing policies as pure logic over router state (no I/O, unit-testable without a GPU).

Policies (docs/proposal.md):
  static        each domain has a fixed home replica (finance -> 0, coding -> 1)
  least_loaded  replica with the fewest requests in flight; ignores sessions
  affinity      send a session back to the replica that served its previous turn (its prefix is
                cached there), unless that replica has more than `theta` more requests in flight
                than the least-loaded other replica; then move the session there.
                New sessions go to the least-loaded replica.

Load = requests in flight at the router (forwarded, response not finished). The router counts
these itself, so it is exact and immediate, unlike scraped /metrics.
"""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass, field

POLICIES = ("static", "least_loaded", "affinity")
DEFAULT_HOME = {"finance": 0, "coding": 1}


@dataclass
class Decision:
    replica: int
    reason: str  # static | least_loaded | new_session | affinity_hit | rebalance


@dataclass
class RouterState:
    n_replicas: int
    policy: str = "affinity"
    theta: int = 4
    home: dict[str, int] = field(default_factory=lambda: dict(DEFAULT_HOME))
    max_sessions: int = 100_000
    inflight: list[int] = field(default_factory=list)
    sessions: OrderedDict[str, int] = field(default_factory=OrderedDict)
    _rr: int = 0

    def __post_init__(self):
        if self.policy not in POLICIES:
            raise ValueError(f"unknown policy {self.policy!r}; choose from {POLICIES}")
        if not self.inflight:
            self.inflight = [0] * self.n_replicas

    # ---- bookkeeping ----

    def start(self, replica: int) -> None:
        self.inflight[replica] += 1

    def finish(self, replica: int) -> None:
        self.inflight[replica] = max(0, self.inflight[replica] - 1)

    def reset(self) -> None:
        self.sessions.clear()
        self._rr = 0

    def remember(self, session_id: str | None, replica: int) -> None:
        if not session_id:
            return
        self.sessions[session_id] = replica
        self.sessions.move_to_end(session_id)
        while len(self.sessions) > self.max_sessions:
            self.sessions.popitem(last=False)

    # ---- decisions ----

    def least_loaded(self, exclude: int | None = None) -> int:
        """Fewest in flight; ties broken round-robin so equal load does not pile onto replica 0."""
        candidates = [i for i in range(self.n_replicas) if i != exclude]
        low = min(self.inflight[i] for i in candidates)
        tied = [i for i in candidates if self.inflight[i] == low]
        pick = tied[self._rr % len(tied)]
        self._rr += 1
        return pick

    def choose(self, session_id: str | None, domain: str | None) -> Decision:
        if self.policy == "static":
            replica = self.home.get(domain or "", 0) % self.n_replicas
            d = Decision(replica, "static")
        elif self.policy == "least_loaded":
            d = Decision(self.least_loaded(), "least_loaded")
        else:
            d = self._affinity(session_id)
        self.remember(session_id, d.replica)
        return d

    def _affinity(self, session_id: str | None) -> Decision:
        if not session_id or session_id not in self.sessions:
            return Decision(self.least_loaded(), "new_session")
        sticky = self.sessions[session_id]
        if self.n_replicas == 1:
            return Decision(sticky, "affinity_hit")
        other = self.least_loaded(exclude=sticky)
        if self.inflight[sticky] - self.inflight[other] > self.theta:
            return Decision(other, "rebalance")
        return Decision(sticky, "affinity_hit")
