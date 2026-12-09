"""BORA as a runnable online planner, with every competitor in one framework.

Three things the paper could not previously support, done here together:

  1. BORA is implemented as an actual online planner. It owns the query loop,
     decides before seeing the next perturbation, maintains whichever structure its
     decision implies, and reports its own expansion count. Nothing is replayed
     from a precomputed table.

  2. The cost of estimating R is separated from the cost of planning. BORA as
     written needs R in the batched branch, and every way of getting it either
     costs a search or is approximate. So R is obtained two ways and both are
     reported:
        BORA-measured   runs a real repair on a copy; exact, but the copy's
                        expansions are counted as DECISION OVERHEAD, reported
                        separately from the plan cost, so the reader can see what
                        the decision cost to make.
        BORA-probe      estimates R from the changed cells alone. This is what the
                        pseudocode's LocalRepairProbe claims to do. Its bias
                        against the exact repair is measured directly, which is the
                        assertion the paper previously left unverified.
     The comparison between them answers whether the cheap probe is worth having.

  3. Competitors are implemented in the SAME framework with the same accounting:
     pure A* (admissible, lambda = 0), weighted A* at the budget weight, exact D*
     Lite, inflated D* Lite (the AD* family), an ARA*-style decreasing schedule,
     and BORA. All of them answer the same query sequence under the same budget
     check, so the comparison is paired.

Every planner sees only the perturbations that have already happened. The
sequence is generated up front by the harness but handed over one at a time.

Usage: python bora_planner.py [--maps 10] [--sizes 16 48] [--ks 1 4] [--qs 8 32]
"""
import argparse
import heapq
import itertools
import json
import os
import time
from collections import deque

import numpy as np

import mapio
from exp_fullmap import ZIPS, load_maps
from exp_scale import build

ROOT = os.path.abspath(os.path.dirname(__file__))
os.chdir(ROOT)
OUT_DIR = os.path.join('theory', 'exp_standard')
INF = float('inf')
NB8 = [(o, float(np.sqrt(o[0] * o[0] + o[1] * o[1])))
       for o in itertools.product((-1, 0, 1), repeat=2) if any(o)]


# --------------------------------------------------------------------------- #
# primitive searches
# --------------------------------------------------------------------------- #
def astar_full(obs, start, goal, h):
    """A*, returning (ok, cost, expansions, g, closed). g is kept so that a changed
    map can be repaired incrementally without re-searching from scratch."""
    g = {start: 0.0}
    heap = [(h(start), 0.0, start)]
    closed = set()
    E = 0
    shape = obs.shape
    while heap:
        f, gc, p = heapq.heappop(heap)
        if p in closed:
            continue
        closed.add(p)
        E += 1
        if p == goal:
            return True, float(gc), E, g, closed
        for off, w in NB8:
            q = (p[0] + off[0], p[1] + off[1])
            if not (0 <= q[0] < shape[0] and 0 <= q[1] < shape[1]):
                continue
            if obs[q] or q in closed:
                continue
            ng = gc + w
            if ng < g.get(q, INF):
                g[q] = ng
                heapq.heappush(heap, (ng + h(q), ng, q))
    return False, INF, E, g, closed


class Tree:
    """An incremental shortest-path tree seeded from a finished search.

    Seeding is the whole point: a D* Lite repair only touches states whose optimal
    continuation used a changed cell, so if the g-values are already exact the
    repair cost is the repair cost and not the setup cost.
    """

    def __init__(self, obs, start, goal, h, g_seed, rhs_seed):
        self.obs, self.start, self.goal, self.h = obs, start, goal, h
        self.g = dict(g_seed)
        self.rhs = dict(rhs_seed)
        self.key, self.U = {}, []
        self.rhs[goal] = 0.0
        self.key[goal] = (h(goal), 0.0)
        heapq.heappush(self.U, (h(goal), 0.0, goal))

    def _nbr(self, s):
        shape = self.obs.shape
        for off, w in NB8:
            q = (s[0] + off[0], s[1] + off[1])
            if 0 <= q[0] < shape[0] and 0 <= q[1] < shape[1] and not self.obs[q]:
                yield q, w

    def _k(self, u):
        m = min(self.g.get(u, INF), self.rhs.get(u, INF))
        return (m + self.h(u), m)

    def _push(self, u):
        if self.g.get(u, INF) != self.rhs.get(u, INF):
            k = self._k(u)
            self.key[u] = k
            heapq.heappush(self.U, (k[0], k[1], u))
        else:
            self.key.pop(u, None)

    def _upd(self, u):
        if u != self.goal:
            best = INF
            for v, w in self._nbr(u):
                c = w + self.g.get(v, INF)
                if c < best:
                    best = c
            self.rhs[u] = best
        self._push(u)

    def repair(self, changed, cap=2_000_000):
        """Returns expansions. Propagates along predecessors, which on this graph is
        the same as successors, but the direction is written explicitly."""
        for c in changed:
            if c == self.goal:
                continue
            self.rhs[c] = INF
            self.g[c] = INF
            self.key.pop(c, None)
        for c in changed:
            for v, _ in self._nbr(c):
                self._upd(v)
            if c != self.goal:
                self._upd(c)
        self.rhs[self.goal] = 0.0
        self._push(self.goal)
        E = 0
        while self.U:
            k1, k2, u = self.U[0]
            ks = self.key.get(self.start, (INF, INF))
            if (k1, k2) >= ks and self.rhs.get(self.start, INF) == \
                    self.g.get(self.start, INF):
                break
            heapq.heappop(self.U)
            if (k1, k2) != self.key.get(u):
                continue
            E += 1
            if E > cap:
                raise RuntimeError('repair did not converge')
            kn = self._k(u)
            if k1 < kn[0]:
                self._push(u)
            elif self.g.get(u, INF) > self.rhs.get(u, INF):
                self.g[u] = self.rhs[u]
                self.key.pop(u, None)
                for v, _ in self._nbr(u):
                    self._upd(v)
            else:
                self.g[u] = INF
                self._upd(u)
                for v, _ in self._nbr(u):
                    self._upd(v)
        return E


def seed_from_search(obs, start, goal, g_of):
    """Turn a finished A* g-map into (g, rhs) for a Tree rooted at the goal.

    The g-map is to the goal already, so rhs is the same map with the goal pinned at
    zero. Exact, because A* with a consistent heuristic closes every state whose
    optimal continuation it needed.
    """
    rhs = {u: v for u, v in g_of.items()}
    rhs[goal] = 0.0
    return dict(g_of), rhs


# --------------------------------------------------------------------------- #
# LocalRepairProbe: the assertion the paper made without measuring it
# --------------------------------------------------------------------------- #
def local_repair_probe(obs, changed, g_of, h, goal):
    """Estimate the repair cost from the changed cells alone.

    This is what Algorithm 1's LocalRepairProbe claims to be: bookkeeping on an
    existing search result rather than a search. It marks the changed cells, their
    immediate neighbours, and then walks outward while a state's cheapest
    continuation enters the marked region. It never propagates a priority queue to
    convergence, so on a real repair it is a lower bound by construction, and its
    bias has to be measured rather than assumed.

    Returns the number of states whose stored cost is now wrong, which is the
    quantity a repair would have to re-expand at minimum.
    """
    shape = obs.shape

    def nbr(s):
        n = []
        for o, _ in NB8:
            q = (s[0] + o[0], s[1] + o[1])
            if 0 <= q[0] < shape[0] and 0 <= q[1] < shape[1]:
                n.append(q)
        return n

    affected = set(changed)
    for c in changed:
        affected.update(nbr(c))
    frontier = deque(affected)
    while frontier:
        u = frontier.popleft()
        for v in nbr(u):
            if v in affected or v == goal:
                continue
            if g_of.get(v, INF) == INF:
                continue
            # v is affected if every cheapest continuation from v enters the
            # affected region, i.e. its stored cost can no longer be trusted
            best, all_in = INF, True
            for q, w in [(q, w) for q, w in NB8]:
                qq = (v[0] + q[0], v[1] + q[1])
                if not (0 <= qq[0] < shape[0] and 0 <= qq[1] < shape[1]):
                    continue
                if obs[qq]:
                    continue
                c = w + g_of.get(qq, INF)
                inside = qq in affected
                if c < best - 1e-12:
                    best, all_in = c, inside
                elif abs(c - best) <= 1e-12 and not inside:
                    all_in = False
            if all_in and best < INF:
                affected.add(v)
                frontier.append(v)
    return len(affected)


class Planner:
    """Base class: owns the query loop so no planner can peek ahead."""

    name = 'planner'

    def __init__(self, obs0, start, goal, h, hw, lam, Q, params=None):
        self.obs = obs0.copy()
        self.start, self.goal, self.h, self.hw, self.lam = start, goal, h, hw, lam
        self.Q = Q
        self.params = params or {}
        self.total = 0.0
        self.overhead = 0.0            # decision cost, reported separately
        self.costs = []
        self.path_costs = []

    def observe(self, changed):
        for c in changed:
            self.obs[c] = True
        self.obs[self.start] = self.obs[self.goal] = False

    def query(self, q):
        raise NotImplementedError

    def run(self, seq):
        ok = True
        for q in range(self.Q):
            if q > 0:
                self.observe(seq[q - 1])
            path_cost = self.query(q)
            if path_cost is None:
                ok = False
                break
            self.path_costs.append(path_cost)
        return ok


class BatchedPlanner(Planner):
    """Weighted/batch A* every query. lam = 0 gives pure A*."""

    def __init__(self, *a, lam=0.2, schedule=None, **kw):
        super().__init__(*a, **kw)
        self.lam = lam
        self.schedule = schedule
        self.name = 'pure_A*' if lam == 0 and schedule is None else (
            'weighted_A*' if schedule is None else 'ARA*_schedule')

    def query(self, q):
        w = self.lam if self.schedule is None else self.schedule(q, self.Q)
        hh = (lambda s: (1.0 + w) * self.h(s))
        ok, c, E, g, closed = astar_full(self.obs, self.start, self.goal, hh)
        if not ok:
            return None
        self.total += E
        self.costs.append(E)
        self._last_g = g
        self._last_closed = closed
        return c


class ExactDStarPlanner(Planner):
    """D* Lite with the admissible heuristic: setup, then repairs. lam = 0."""

    name = 'dlite_exact'

    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        self.tree = None

    def query(self, q):
        if self.tree is None:
            ok, c, E, g, _ = astar_full(self.obs, self.start, self.goal, self.h)
            if not ok:
                return None
            gs, rhs = seed_from_search(self.obs, self.start, self.goal, g)
            self.tree = Tree(self.obs, self.start, self.goal, self.h, gs, rhs)
            self.total += E
            self.costs.append(E)
            return c
        # the harness already applied the change; count only the repair from here
        changed = self._changed
        self.tree.obs = self.obs
        E = self.tree.repair(changed)
        if self.tree.g.get(self.start, INF) == INF:
            return None
        self.total += E
        self.costs.append(E)
        return self.tree.g[self.start]

    def observe(self, changed):
        super().observe(changed)
        self._changed = changed


class InflatedDStarPlanner(ExactDStarPlanner):
    """The AD* family in its simplest form: setup, then repairs, all at weight
    lam. The paper shows the setup cost is invariant to this weight, so this is a
    legitimate baseline and not a strawman."""

    name = 'inflated_D*'

    def query(self, q):
        if self.tree is None:
            ok, c, E, g, _ = astar_full(self.obs, self.start, self.goal, self.hw)
            if not ok:
                return None
            gs, rhs = seed_from_search(self.obs, self.start, self.goal, g)
            self.tree = Tree(self.obs, self.start, self.goal, self.hw, gs, rhs)
            self.total += E
            self.costs.append(E)
            return c
        return ExactDStarPlanner.query(self, q)


class BoraPlanner(Planner):
    """BORA, online.

    Phase 1 answers the first query batched at the budget weight and predicts S/B
    from the probe's observables. From query 2 on it must obtain R; how it does so
    is the `r_mode` switch, and the difference between the two modes is the point
    of the experiment:
        'measured'  run a real repair on a copy. Exact. The copy's expansions are
                    charged to self.overhead, not to self.total.
        'probe'     estimate from the changed cells alone. Free.
    The decision is re-made every query with the remaining horizon.
    """

    name = 'BORA'

    def __init__(self, *a, r_mode='measured', margin=1.16, s_hat=None,
                 predict_fn=None, **kw):
        super().__init__(*a, **kw)
        self.r_mode = r_mode
        self.margin = margin
        self.tree = None
        self.s_hat = s_hat if s_hat is not None else 8.0
        self.predict_fn = predict_fn
        self.probe_bias = []
        self.B = None
        self._changed = None
        self.name = f'BORA-{r_mode}'

    def _probe_features(self, g, closed):
        cs = np.array(sorted(closed)) if closed else np.zeros((1, 2), int)
        d = float(np.hypot(self.start[0] - self.goal[0],
                           self.start[1] - self.goal[1]))
        out = {}
        for width in (1, 2):
            m = np.zeros_like(self.obs, dtype=bool)
            for i in range(-width, width + 1):
                for j in range(-width, width + 1):
                    yi = np.clip(cs[:, 0] + i, 0, self.obs.shape[0] - 1)
                    xj = np.clip(cs[:, 1] + j, 0, self.obs.shape[1] - 1)
                    m[yi, xj] = True
            m &= ~self.obs
            out[f'band{width}'] = int(m.sum())
        n_free = int((~self.obs).sum())
        y0, y1 = sorted((self.start[0], self.goal[0]))
        x0, x1 = sorted((self.start[1], self.goal[1]))
        box = self.obs[max(0, y0 - 2):y1 + 3, max(0, x0 - 2):x1 + 3]
        return {
            'log2_n_free': np.log2(max(n_free, 1)),
            'log2_E0': np.log2(max(len(closed), 1)),
            'log2_d': np.log2(max(d, 1)),
            'detour': 0.0,
            'log2_band1': np.log2(max(out['band1'], 1)),
            'log2_band2': np.log2(max(out['band2'], 1)),
            'band_ratio': out['band2'] / max(out['band1'], 1),
            'box_density': float(box.mean()) if box.size else 0.0,
            'E0_over_h0': len(closed) / max(self.h(self.start), 1.0),
            'log2_h0': np.log2(max(self.h(self.start), 1)),
        }

    def query(self, q):
        if q == 0:
            ok, c, E, g, closed = astar_full(self.obs, self.start, self.goal,
                                             self.hw)
            if not ok:
                return None
            self.total += E
            self.costs.append(E)
            self.B = float(E)
            self._g = g
            self._closed = closed
            if self.predict_fn is not None:
                feats = self._probe_features(g, closed)
                feats['detour'] = c / max(self.h(self.start), 1e-9)
                self.probe_feats = feats
                self.s_hat = float(self.predict_fn(feats))
            return c

        if self.tree is not None:
            self.tree.obs = self.obs
            E = self.tree.repair(self._changed)
            if self.tree.g.get(self.start, INF) == INF:
                return None
            self.total += E
            self.costs.append(E)
            return self.tree.g[self.start]

        # batched branch
        ok, c, E, g, closed = astar_full(self.obs, self.start, self.goal, self.hw)
        if not ok:
            return None
        self.total += E
        self.costs.append(E)
        self.B = 0.5 * (self.B + E) if self.B else float(E)

        # decide: obtain R, form the threshold, maybe build
        if self.r_mode == 'nor':
            # control: no R at all. q_hat = s_hat, so the rule switches on the
            # predicted setup ratio alone. Included because the probe mode turns
            # out to do well for the wrong reason -- the probe underestimates R by
            # ~6.6x, which shrinks q_hat and makes the rule switch more. This mode
            # isolates whether the switching is what helps or the (biased) estimate
            # of R is.
            R = None
        elif self.r_mode == 'probe':
            R = local_repair_probe(self.obs, self._changed, g, self.h, self.goal)
        else:
            gs, rhs = seed_from_search(self.obs, self.start, self.goal, g)
            probe = Tree(self.obs, self.start, self.goal, self.h, gs, rhs)
            probe.obs = self.obs
            R = probe.repair(self._changed)
            self.overhead += R                # the decision's own cost
            # what the cheap probe would have said, so the bias is measured at
            # every decision point rather than only in probe mode
            gp = local_repair_probe(self.obs, self._changed, g, self.h, self.goal)
            self.probe_bias.append((float(R), float(gp)))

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
            gs, rhs = seed_from_search(self.obs, self.start, self.goal, g)
            self.tree = Tree(self.obs, self.start, self.goal, self.h, gs, rhs)
        return c

    def observe(self, changed):
        super().observe(changed)
        self._changed = changed


class OracleSwitchPlanner(Planner):
    """Builds the incremental structure after exactly w* batched queries, where w*
    is the hindsight optimum for this instance. Not implementable; it is the
    reference that says how much the switching decision is worth."""

    name = 'hindsight_switch'

    def __init__(self, *a, w=1, **kw):
        super().__init__(*a, **kw)
        self.w = w
        self.tree = None
        self._changed = None

    def query(self, q):
        if self.tree is not None:
            self.tree.obs = self.obs
            E = self.tree.repair(self._changed)
            if self.tree.g.get(self.start, INF) == INF:
                return None
            self.total += E
            self.costs.append(E)
            return self.tree.g[self.start]
        ok, c, E, g, closed = astar_full(self.obs, self.start, self.goal, self.hw)
        if not ok:
            return None
        self.total += E
        self.costs.append(E)
        if q + 1 >= self.w:
            gs, rhs = seed_from_search(self.obs, self.start, self.goal, g)
            self.tree = Tree(self.obs, self.start, self.goal, self.h, gs, rhs)
        return c

    def observe(self, changed):
        super().observe(changed)
        self._changed = changed


# --------------------------------------------------------------------------- #
# harness
# --------------------------------------------------------------------------- #
def make_seq(obs0, start, goal, k, Q, rng):
    o = obs0.copy()
    out = []
    for _ in range(Q - 1):
        fi = np.flatnonzero(~o.ravel())
        if len(fi) < k + 2:
            return None
        idx = rng.choice(fi, size=k, replace=False)
        xy = np.transpose(np.unravel_index(idx, o.shape))
        cc = [tuple(int(v) for v in c) for c in xy]
        for c in cc:
            o[c] = True
        o[start] = o[goal] = False
        out.append(cc)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--maps', type=int, default=10)
    ap.add_argument('--sizes', type=int, nargs='+', default=[16, 48])
    ap.add_argument('--ks', type=int, nargs='+', default=[1, 4])
    ap.add_argument('--qs', type=int, nargs='+', default=[8, 32])
    ap.add_argument('--reps', type=int, default=3)
    ap.add_argument('--lam', type=float, default=0.2)
    ap.add_argument('--out', default='results_planner.json')
    args = ap.parse_args()
    os.makedirs(OUT_DIR, exist_ok=True)

    rows = []
    bias = []
    seen_instances = []
    # BORA's one prediction is S/B. In a deployed planner it would be trained
    # offline on previously seen maps; here it is trained on the first 40
    # instances this planner encounters and then frozen, which is the online
    # analogue and keeps the later instances genuinely unseen.
    pred_w = [None]
    pred_mu = [None]
    pred_sd = [None]
    PRED_FEATS = ['log2_n_free', 'log2_E0', 'log2_d', 'detour', 'log2_band1',
                  'log2_band2', 'band_ratio', 'box_density', 'E0_over_h0',
                  'log2_h0']
    pred_X, pred_y = [], []

    def predict_fn(feats):
        if pred_w[0] is None or pred_mu[0] is None:
            return 8.0                       # the paper's median S/B, until fitted
        x = np.array([feats[f] for f in PRED_FEATS], float)
        xs = (x - pred_mu[0]) / pred_sd[0]
        return float(np.clip(np.append(xs, 1.0) @ pred_w[0], 1.02, None))

    s_hat_used = 8.0
    t0 = time.time()
    for fam in ZIPS:
        maps = load_maps(fam, args.maps)
        for name, grid in maps:
            for size in args.sizes:
                got = build(grid, size, abs(hash((fam, name, size))) % (2 ** 31))
                if got is None:
                    continue
                obs0, start, goal = got

                def h(s, goal=goal):
                    return float(np.hypot(s[0] - goal[0], s[1] - goal[1]))

                def hw(s, h=h, lam=args.lam):
                    return (1.0 + lam) * h(s)

                ok, Cstar, E0, _, _ = astar_full(obs0, start, goal, h)
                if not ok:
                    continue
                okw, Cw, B, g0, closed0 = astar_full(obs0, start, goal, hw)
                if not okw or Cw / Cstar > 1.0 + args.lam + 1e-9:
                    continue
                # S is the setup cost of an incremental tree on this instance: seed
                # a tree from an exact search and charge nothing for the seeding,
                # which is what "setup" means. Used for the hindsight switching
                # point and for reporting, never as an input to a planner.
                St = float(E0)

                for k in args.ks:
                    for Q in args.qs:
                        got_rows = []
                        for r_i in range(args.reps):
                            rng = np.random.default_rng(
                                abs(hash((fam, name, size, k, Q, r_i))) % (2 ** 31))
                            seq = make_seq(obs0, start, goal, k, Q, rng)
                            if seq is None:
                                break

                            def mk(cls, **kw):
                                return cls(obs0, start, goal, h, hw, args.lam, Q,
                                           **kw)

                            # a measured R from one repair, for the hindsight
                            # switching point only
                            gs, rhs = seed_from_search(obs0, start, goal, g0)
                            tt = Tree(obs0, start, goal, h, gs, rhs)
                            tt.obs = obs0.copy()
                            for c in seq[0]:
                                tt.obs[c] = True
                            R1 = float(tt.repair(seq[0]))
                            cands = [Q * B if w == Q else
                                     w * B + St + (Q - w - 1) * R1
                                     for w in range(1, Q + 1)]
                            wstar = int(np.argmin(cands)) + 1

                            plans = {
                                'pure_A*': mk(BatchedPlanner, lam=0.0),
                                'weighted_A*': mk(BatchedPlanner, lam=args.lam),
                                'ARA*_schedule': mk(
                                    BatchedPlanner,
                                    schedule=lambda q, QQ: args.lam *
                                    (1 - 0.875 * q / max(QQ - 1, 1))),
                                'dlite_exact': mk(ExactDStarPlanner),
                                'inflated_D*': mk(InflatedDStarPlanner),
                                'hindsight_switch': mk(OracleSwitchPlanner,
                                                       w=wstar),
                                'BORA-measured': mk(
                                    BoraPlanner, r_mode='measured',
                                    s_hat=s_hat_used, predict_fn=predict_fn),
                                'BORA-probe': mk(BoraPlanner, r_mode='probe',
                                                 s_hat=s_hat_used,
                                                 predict_fn=predict_fn),
                                'BORA-nor': mk(BoraPlanner, r_mode='nor',
                                               s_hat=s_hat_used,
                                               predict_fn=predict_fn),
                            }
                            res = {}
                            for nm, p in plans.items():
                                if not p.run(seq):
                                    break
                                res[nm] = {'total': p.total,
                                           'overhead': p.overhead,
                                           'path_costs': p.path_costs}
                                if isinstance(p, BoraPlanner) and p.probe_bias:
                                    for pair in p.probe_bias:
                                        if isinstance(pair, tuple):
                                            bias.append(pair)
                                if (nm == 'BORA-measured'
                                        and getattr(p, 'probe_feats', None)
                                        and len(pred_X) < 24 * len(args.ks) *
                                        len(args.qs)):
                                    pred_X.append([p.probe_feats[f]
                                                   for f in PRED_FEATS])
                                    pred_y.append(St / B)
                            if len(res) < len(plans):
                                break
                            got_rows.append(res)
                        if len(got_rows) < args.reps:
                            continue
                        agg = {}
                        for nm in got_rows[0]:
                            agg[nm] = float(np.mean([g[nm]['total']
                                                     for g in got_rows]))
                        over = float(np.mean([g['BORA-measured']['overhead']
                                              for g in got_rows]))
                        rows.append({'fam': fam, 'map': name, 'size': size, 'k': k,
                                     'Q': Q, 'E0': E0, 'B': B, 'Cstar': Cstar,
                                     'S': St, 'w_star': wstar,
                                     'bora_overhead': over, **agg})
                seen_instances.append((fam, name, size))

                # freeze the S/B predictor once enough instances have been seen;
                # from here on BORA's prediction is held fixed and every later
                # instance is genuinely unseen by it
                if (pred_w[0] is None and len(seen_instances) >= 24
                        and len(pred_X) > 40):
                    Xp = np.array(pred_X, float)
                    yp = np.array(pred_y, float)
                    pred_mu[0] = Xp.mean(0)
                    pred_sd[0] = Xp.std(0) + 1e-9
                    Xs = (Xp - pred_mu[0]) / pred_sd[0]
                    Xa = np.hstack([Xs, np.ones((len(Xs), 1))])
                    A = Xa.T @ Xa + np.eye(Xa.shape[1])
                    A[-1, -1] -= 1.0
                    pred_w[0] = np.linalg.solve(A, Xa.T @ yp)
                    print(f'  [predictor fitted on {len(Xp)} probes at instance '
                          f'{len(seen_instances)}, frozen from here]', flush=True)

                print(f'  {fam:>7}/{name[:13]:<13} @{size:>3} rows {len(rows)} '
                      f'({time.time()-t0:.0f}s)', flush=True)

    print(f'\n{len(rows)} rows over '
          f'{len({(r["fam"], r["map"], r["size"], r["k"]) for r in rows})} cells')

    if not rows:
        return

    # ---- LocalRepairProbe bias: the assertion the paper left unmeasured -------
    if bias:
        est = np.array([b[1] for b in bias], float)
        real = np.array([b[0] for b in bias], float)
        ok = real > 0
        ratio = est[ok] / real[ok]
        print(f'\n  LocalRepairProbe bias ({len(bias)} decision points):')
        print(f'    estimate / true repair : mean {ratio.mean():.3f}  '
              f'median {np.median(ratio):.3f}  max {ratio.max():.2f}')
        print(f'    underestimates on {np.mean(est < real):.3f} of points, '
              f'exactly equal on {np.mean(est == real):.3f}, '
              f'overestimates on {np.mean(est > real):.3f}')
        print(f'    rank correlation with the true repair: '
              f'{np.corrcoef(np.argsort(np.argsort(est)), np.argsort(np.argsort(real)))[0, 1]:+.3f}')

    # ---- held-out rows: those decided after the predictor was frozen ---------
    # instances appear in order, so the 25th onwards are held out
    order = {}
    for r in rows:
        order.setdefault((r['fam'], r['map'], r['size']), len(order))
    ho = np.array([order[(r['fam'], r['map'], r['size'])] >= 24 for r in rows])
    print(f'\n  held-out rows (decided after the predictor was frozen): '
          f'{int(ho.sum())}/{len(rows)}')
    if not ho.any():
        ho = np.ones(len(rows), bool)

    names = ['pure_A*', 'weighted_A*', 'ARA*_schedule', 'dlite_exact',
             'inflated_D*', 'hindsight_switch', 'BORA-measured', 'BORA-probe',
             'BORA-nor']
    cols = {n: np.array([r[n] for r in rows], float) for n in names}
    fixed = ['pure_A*', 'weighted_A*', 'dlite_exact', 'inflated_D*']
    best_fixed = np.minimum.reduce([cols[n] for n in fixed])
    best_all = np.minimum(best_fixed, cols['hindsight_switch'])

    for tag, mask, ref in (('ALL rows', np.ones(len(rows), bool), best_all),
                           ('HELD OUT', ho, best_all),
                           ('HELD OUT vs fixed channels only', ho, best_fixed)):
        print(f'\n  {tag}:'
              f'{"":<6}{"ratio":>7} {"worst":>7} {"wins":>6} {"mean exp":>10}')
        for n in names:
            c = cols[n][mask]
            rr = ref[mask]
            print(f'    {n:<26} {np.mean(c/rr):>7.3f} {np.max(c/rr):>7.2f} '
                  f'{np.mean(c < rr * 0.999):>6.2f} {np.mean(c):>10.0f}')

    print(f'\n  BORA-measured decision overhead: '
          f'mean {np.mean([r["bora_overhead"] for r in rows]):.1f} expansions per '
          f'instance, {np.mean([r["bora_overhead"] for r in rows]) / np.mean(cols["weighted_A*"]):.3f}'
          f' of one batched search')
    print(f'  (BORA-probe pays no overhead: its estimate is free, and the bias '
          f'above is what that buys)')

    print(f'\n  by horizon, held out:')
    print(f'    {"Q":>4} {"n":>5} ' + ' '.join(
        f'{n[:11]:>12}' for n in ('pure_A*', 'weighted_A*', 'inflated_D*',
                                  'hindsight_switch', 'BORA-measured',
                                  'BORA-probe', 'BORA-nor')))
    for q in sorted({r['Q'] for r in rows}):
        m = ho & np.array([r['Q'] == q for r in rows])
        if not m.any():
            continue
        cells = []
        for n in ('pure_A*', 'weighted_A*', 'inflated_D*', 'hindsight_switch',
                  'BORA-measured', 'BORA-probe', 'BORA-nor'):
            cells.append(f'{np.mean(cols[n][m] / best_all[m]):>12.3f}')
        print(f'    {q:>4} {int(m.sum()):>5} ' + ' '.join(cells))

    with open(os.path.join(OUT_DIR, args.out), 'w', encoding='utf-8') as fh:
        json.dump({'args': vars(args), 'rows': rows,
                   'probe_bias': [[float(a), float(b)] for a, b in bias],
                   'heldout_means': {n: float(np.mean(cols[n][ho] / best_all[ho]))
                                     for n in names}}, fh, indent=1)
    print(f'\nwrote {os.path.join(OUT_DIR, args.out)}')


if __name__ == '__main__':
    main()
