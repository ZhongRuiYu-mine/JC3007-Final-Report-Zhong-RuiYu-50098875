"""The incremental channel, on the D* Lite engine the released sweep measured.

`bora_planner.Tree` rebuilds a priority queue from an A* g-map, and the repairs that
come out of that seed cost several batched searches: measured on the same instances
and the same change sets, the rebuilt tree expanded 35 to 675 states where a lazily
seeded D* Lite expanded 0 to 21. A comparison whose reuse channel is that expensive
is not measuring the decision this report is about, so every reuse-channel planner
here runs on `exp_standard3.DL`, the implementation the released horizon sweep used.

The planners keep `bora_planner.Planner` for the query loop and the accounting rule,
so a planner still owns its loop, sees only past change, and is charged every
expansion it causes.
"""
from bora_planner import (INF, BoraPlanner, Planner, astar_full,
                          local_repair_probe)
from exp_standard3 import DL


class ReuseChannel:
    """D* Lite wrapped for a planner: setup once, then one repair per change.

    `compute()` returns (value at the start, expansions). The first call is the
    setup and every later call is a repair, so the setup and the repairs are
    charged separately, as one accounting rule requires.
    """

    def __init__(self, obs, start, goal, h):
        self.start, self.goal = start, goal
        self.dl = DL(start, goal, obs.copy(), h)
        self.value, self.setup = self.dl.compute()

    def repair(self, obs, changed):
        self.dl.obs = obs.copy()
        self.dl.changes(changed)
        self.value, E = self.dl.compute()
        return E


class DLExactPlanner(Planner):
    """The exact reuse channel: lambda = 0 throughout."""

    name = 'dlite_exact'

    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        self.ch = None
        self._changed = None

    def observe(self, changed):
        super().observe(changed)
        self._changed = changed

    def query(self, q):
        if self.ch is None:
            self.ch = ReuseChannel(self.obs, self.start, self.goal, self.h)
            E = self.ch.setup
            if E >= INF or self.ch.value >= INF:
                return None
            self.total += E
            self.costs.append(E)
            return self.ch.value
        E = self.ch.repair(self.obs, self._changed)
        if self.ch.value >= INF:
            return None
        self.total += E
        self.costs.append(E)
        return self.ch.value


class DLInflatedPlanner(DLExactPlanner):
    """The AD* family in its simplest form: reuse at the batch weight."""

    name = 'D*_inflated_w1'

    def query(self, q):
        if self.ch is None:
            self.ch = ReuseChannel(self.obs, self.start, self.goal, self.hw)
            E = self.ch.setup
            if E >= INF or self.ch.value >= INF:
                return None
            self.total += E
            self.costs.append(E)
            return self.ch.value
        return DLExactPlanner.query(self, q)


class DLAnytimePlanner(DLInflatedPlanner):
    """The anytime dynamic family: `warm` batched queries, then commit to reuse."""

    def __init__(self, *a, warm=3, **kw):
        super().__init__(*a, **kw)
        self.warm = warm
        self.name = f'anytime_D*_w{warm}'

    def query(self, q):
        if self.ch is None and q + 1 < self.warm:
            ok, c, E, g, closed = astar_full(self.obs, self.start, self.goal,
                                            self.hw)
            if not ok:
                return None
            self.total += E
            self.costs.append(E)
            return c
        return DLInflatedPlanner.query(self, q)


class DLHindsightPlanner(DLInflatedPlanner):
    """The best single commitment point, computed with hindsight.

    Not implementable: it builds the structure after exactly `w` batched queries,
    where `w` minimises the instance's own total cost. It is the reference that says
    what the switching decision is worth on that row.
    """

    name = 'hindsight_switch'

    def __init__(self, *a, w=1, **kw):
        super().__init__(*a, **kw)
        self.w = w

    def query(self, q):
        if self.ch is not None or q + 1 >= self.w:
            return DLInflatedPlanner.query(self, q)
        ok, c, E, g, closed = astar_full(self.obs, self.start, self.goal, self.hw)
        if not ok:
            return None
        self.total += E
        self.costs.append(E)
        return c


class BORAPlanner(Planner):
    """BORA on the D* Lite channel.

    Phase one answers the first query with one batched search and predicts the setup
    ratio from that search's observables. From query two the planner must obtain the
    repair cost: `proxy` estimates it from the change set alone, `exact` pays for a
    real repair on a copy (charged to `overhead`), and `none` drops the term. The
    threshold is re-formed at every query from the remaining horizon.
    """

    def __init__(self, *a, r_mode='proxy', margin=1.16, s_hat=None,
                 predict_fn=None, **kw):
        super().__init__(*a, **kw)
        self.r_mode = r_mode
        self.margin = margin
        self.s_hat = 8.0 if s_hat is None else s_hat
        self.predict_fn = predict_fn
        self.ch = None
        self._changed = None
        self.B = None
        self.name = f'BORA-{r_mode}'

    def observe(self, changed):
        super().observe(changed)
        self._changed = changed

    def _probe_features(self, g, closed):
        # delegate to the reference implementation so the features are identical
        ref = BoraPlanner(self.obs, self.start, self.goal, self.h, self.hw,
                          self.lam, self.Q)
        return ref._probe_features(g, closed)

    def query(self, q):
        if q == 0:
            ok, c, E, g, closed = astar_full(self.obs, self.start, self.goal,
                                            self.hw)
            if not ok:
                return None
            self.total += E
            self.costs.append(E)
            self.B = float(E)
            if self.predict_fn is not None:
                feats = self._probe_features(g, closed)
                feats['detour'] = c / max(self.h(self.start), 1e-9)
                self.s_hat = float(self.predict_fn(feats))
            return c
        if self.ch is not None:
            E = self.ch.repair(self.obs, self._changed)
            if self.ch.value >= INF:
                return None
            self.total += E
            self.costs.append(E)
            return self.ch.value

        ok, c, E, g, closed = astar_full(self.obs, self.start, self.goal, self.hw)
        if not ok:
            return None
        self.total += E
        self.costs.append(E)
        self.B = 0.5 * (self.B + E) if self.B else float(E)

        if self.r_mode == 'none':
            R = None
        elif self.r_mode == 'proxy':
            R = local_repair_probe(self.obs, self._changed, g, self.h, self.goal)
        else:
            ch = ReuseChannel(self.obs, self.start, self.goal, self.h)
            R = ch.repair(self.obs, self._changed)
            self.overhead += R

        if R is None:
            q_hat = self.s_hat + self.margin
        else:
            if R <= 0:
                return c
            r = R / max(self.B, 1.0)
            if r >= 1.0:
                return c
            q_hat = (self.s_hat + self.margin - r) / (1.0 - r)
        if (self.Q - (q + 1)) > q_hat:
            self.ch = ReuseChannel(self.obs, self.start, self.goal, self.h)
        return c
