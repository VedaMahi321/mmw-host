import itertools

import numpy as np
import pytest

from mmw_host.track import (Tracker, TrackerConfig, cv_model, measure, measure_jacobian,
                            hungarian, cluster_points, nees, chi2_interval)


def _truth(s0, F, Q, n, rng):
    out = [np.array(s0, float)]
    L = np.linalg.cholesky(Q + 1e-12 * np.eye(4))
    for _ in range(n - 1):
        out.append(F @ out[-1] + L @ rng.standard_normal(4))
    return np.array(out)


def _meas(s, cfg, rng):
    return measure(s) + rng.standard_normal(3) * [cfg.sigma_xy, cfg.sigma_xy, cfg.sigma_vr]


def test_jacobian_matches_finite_difference():
    s = np.array([3.0, 12.0, -1.5, 4.0])
    J = measure_jacobian(s)
    eps = 1e-6
    num = np.column_stack([(measure(s + eps * e) - measure(s - eps * e)) / (2 * eps) for e in np.eye(4)])
    assert np.allclose(J, num, atol=1e-7)


def test_hungarian_matches_brute_force():
    rng = np.random.default_rng(0)
    for n, m in [(3, 3), (3, 5), (5, 3), (4, 4)]:
        for _ in range(20):
            c = rng.random((n, m))
            r, k = hungarian(c)
            got = c[r, k].sum()
            best = min(sum(c[i, p[i]] for i in range(n)) for p in itertools.permutations(range(m), n)) \
                if n <= m else \
                min(sum(c[p[j], j] for j in range(m)) for p in itertools.permutations(range(n), m))
            assert got == pytest.approx(best)
            assert len(set(k)) == len(k) and len(r) == min(n, m)


def test_cluster_points():
    xy = [[0, 0], [0.2, 0], [0.4, 0.1], [5, 5], [5.1, 5], [20, 0]]
    groups = cluster_points(xy, eps=0.5, min_points=2)
    assert sorted(map(len, groups)) == [2, 3]


def test_filter_is_consistent_nees_nis():
    """Monte Carlo consistency: average NEES ~ 4 and NIS ~ 3 inside 95 % intervals."""
    cfg = TrackerConfig(dt=0.1, q=0.5, gate=1e9)   # one target, no clutter: test the filter, not the gate
    F, Q = cv_model(cfg.dt, cfg.q)
    rng = np.random.default_rng(1)
    runs, steps, burn = 60, 60, 15
    nees_t = np.zeros((runs, steps))
    nis_t = np.full((runs, steps), np.nan)
    for k in range(runs):
        truth = _truth([2.0, 20.0, 1.0, -3.0], F, Q, steps, rng)
        tr = Tracker(cfg)
        for n in range(steps):
            tr.step(_meas(truth[n], cfg, rng)[None, :])
            t = tr.tracks[0]
            assert len(tr.tracks) == 1
            nees_t[k, n] = nees(t.s - truth[n], t.P)
            nis_t[k, n] = t.last_nis
    lo4, hi4 = chi2_interval(4, runs)
    lo3, hi3 = chi2_interval(3, runs)
    avg_nees = nees_t[:, burn:].mean(axis=0)
    avg_nis = nis_t[:, burn:].mean(axis=0)
    # allow a few per cent of scans outside the 95 % band
    assert np.mean((avg_nees > lo4) & (avg_nees < hi4)) > 0.85
    assert np.mean((avg_nis > lo3) & (avg_nis < hi3)) > 0.85
    assert 3.4 < avg_nees.mean() < 4.6
    assert 2.6 < avg_nis.mean() < 3.4


def test_two_crossing_targets_keep_identity():
    cfg = TrackerConfig(dt=0.1, q=0.1, sigma_xy=0.15, sigma_vr=0.1)
    rng = np.random.default_rng(2)
    a = np.array([-4.0, 15.0, 2.0, 0.0])
    b = np.array([4.0, 15.5, -2.0, 0.0])
    F, _ = cv_model(cfg.dt, cfg.q)
    tr = Tracker(cfg)
    ids_a, ids_b = [], []
    for n in range(40):
        zs = np.array([_meas(a, cfg, rng), _meas(b, cfg, rng)])
        conf = tr.step(zs[rng.permutation(2)])
        for t in conf:
            (ids_a if np.hypot(*(t.s[:2] - a[:2])) < np.hypot(*(t.s[:2] - b[:2])) else ids_b).append(t.id)
        a, b = F @ a, F @ b
    assert len(set(ids_a)) == 1 and len(set(ids_b)) == 1 and ids_a[0] != ids_b[0]


def test_clutter_does_not_confirm_and_target_does():
    cfg = TrackerConfig()
    rng = np.random.default_rng(3)
    F, _ = cv_model(cfg.dt, cfg.q)
    s = np.array([0.0, 10.0, 0.0, 2.0])
    tr = Tracker(cfg)
    for _ in range(30):
        clutter = np.column_stack([rng.uniform(-20, 20, 4), rng.uniform(1, 40, 4), rng.uniform(-5, 5, 4)])
        conf = tr.step(np.vstack([_meas(s, cfg, rng), clutter]))
        s = F @ s
    assert len(conf) == 1
    assert np.hypot(*(conf[0].s[:2] - s[:2])) < 1.0


def test_track_deleted_after_misses():
    cfg = TrackerConfig(delete_misses=3)
    tr = Tracker(cfg)
    for _ in range(5):
        tr.step([[0.0, 10.0, 0.0]])
    assert tr.tracks and tr.tracks[0].confirmed
    for _ in range(3):
        tr.step(np.zeros((0, 3)))
    assert tr.tracks == []
