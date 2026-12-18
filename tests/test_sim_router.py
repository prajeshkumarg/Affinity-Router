"""The simulator's C router must make the same decisions as router/policies.py."""
import ctypes
import random

import numpy as np
import pytest

from router.policies import RouterState
from sim.engine import POLICIES, _lib

DOMAINS = ("finance", "coding")


def replay(n_gpu, policy, ops):
    lib = _lib()
    op = np.array([o[0] for o in ops], np.int32)
    a = np.array([o[1] for o in ops], np.int32)
    b = np.array([o[2] for o in ops], np.int32)
    out = np.zeros(len(ops), np.int32)
    p = lambda x: x.ctypes.data_as(ctypes.c_void_p)
    lib.route_ops(n_gpu, POLICIES[policy], 4, 1000, len(ops), p(op), p(a), p(b), p(out))
    return out.tolist()


@pytest.mark.parametrize("policy,n_gpu", [("static", 2), ("least_loaded", 2), ("least_loaded", 5),
                                          ("affinity", 2), ("affinity", 3), ("affinity", 8)])
@pytest.mark.parametrize("seed", [0, 1, 2])
def test_same_decisions(policy, n_gpu, seed):
    rng = random.Random(seed)
    state = RouterState(n_replicas=n_gpu, policy=policy, theta=4)
    ops, expected = [], []
    for _ in range(3000):
        if rng.random() < 0.55 or sum(state.inflight) == 0:
            s, d = rng.randrange(1000), rng.randrange(2)
            dec = state.choose(f"s{s}", DOMAINS[d]); state.start(dec.replica)
            ops.append((0, s, d)); expected.append(dec.replica)
        else:
            r = rng.choice([i for i in range(n_gpu) if state.inflight[i] > 0])
            state.finish(r); ops.append((1, r, 0)); expected.append(-1)
    assert replay(n_gpu, policy, ops) == expected
