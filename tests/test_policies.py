import pytest

from router.policies import RouterState


def test_static_routes_by_domain():
    s = RouterState(n_replicas=2, policy="static")
    assert s.choose("a", "finance").replica == 0
    assert s.choose("b", "coding").replica == 1
    s.inflight = [50, 0]  # load is ignored
    assert s.choose("c", "finance").replica == 0


def test_least_loaded_picks_lower_and_breaks_ties_round_robin():
    s = RouterState(n_replicas=2, policy="least_loaded")
    s.inflight = [3, 1]
    assert s.choose("a", "finance").replica == 1
    s.inflight = [2, 2]
    picks = {s.choose(f"x{i}", "finance").replica for i in range(4)}
    assert picks == {0, 1}


def test_least_loaded_ignores_sessions():
    s = RouterState(n_replicas=2, policy="least_loaded")
    s.inflight = [0, 5]
    assert s.choose("a", "coding").replica == 0
    s.inflight = [5, 0]
    assert s.choose("a", "coding").replica == 1


def test_affinity_new_session_goes_least_loaded():
    s = RouterState(n_replicas=2, policy="affinity", theta=4)
    s.inflight = [6, 2]
    d = s.choose("a", "finance")
    assert (d.replica, d.reason) == (1, "new_session")


def test_affinity_sticks_within_theta():
    s = RouterState(n_replicas=2, policy="affinity", theta=4)
    s.inflight = [0, 0]
    first = s.choose("a", "finance").replica
    s.inflight = [0, 0]
    s.inflight[first] = 4  # exactly theta more: still sticky
    d = s.choose("a", "finance")
    assert (d.replica, d.reason) == (first, "affinity_hit")


def test_affinity_rebalances_beyond_theta_and_remembers():
    s = RouterState(n_replicas=2, policy="affinity", theta=4)
    s.inflight = [0, 9]
    s.sessions["a"] = 1
    d = s.choose("a", "coding")
    assert (d.replica, d.reason) == (0, "rebalance")
    s.inflight = [0, 0]
    assert s.choose("a", "coding") .replica == 0  # moved session now sticks to its new home


def test_missing_session_id_never_crashes():
    s = RouterState(n_replicas=2, policy="affinity")
    assert s.choose(None, None).reason == "new_session"
    assert len(s.sessions) == 0


def test_finish_never_goes_negative_and_reset_clears_sessions():
    s = RouterState(n_replicas=2, policy="affinity")
    s.start(0)
    s.finish(0)
    s.finish(0)
    assert s.inflight == [0, 0]
    s.choose("a", "finance")
    s.reset()
    assert len(s.sessions) == 0


def test_session_map_is_bounded():
    s = RouterState(n_replicas=2, policy="affinity", max_sessions=3)
    for i in range(10):
        s.choose(f"s{i}", "finance")
    assert list(s.sessions) == ["s7", "s8", "s9"]


def test_unknown_policy_rejected():
    with pytest.raises(ValueError):
        RouterState(n_replicas=2, policy="random")
