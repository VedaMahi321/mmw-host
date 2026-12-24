"""A textbook multi-target tracker for radar point lists.

Model: constant-velocity state s = [x, y, vx, vy] (sensor frame, metres, m/s) with
white-noise acceleration (Bar-Shalom, Li, Kirubarajan, *Estimation with Applications to
Tracking and Navigation*, 2001, sec. 6.3.2). Measurement z = [x, y, v_r] with
v_r = (x*vx + y*vy) / r, the rate of change of range (positive = receding), handled with an
extended Kalman filter. Association is global nearest neighbour: an assignment that
minimises total Mahalanobis distance inside a chi-square gate (Munkres/Hungarian method).
Tracks are confirmed after M hits in N scans and deleted after a run of misses.

What this module does NOT do: it assumes a stationary sensor. It does not estimate the
sensor's own motion, does not separate fixed scenery from moving objects and does not
issue warnings. Points are tracked as given.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import numpy as np

# chi-square 99 % points, 3 and 4 degrees of freedom
CHI2_99_3 = 11.345
CHI2_99_4 = 13.277


def cv_model(dt: float, q: float):
    """Transition matrix F and process noise Q for a 2-D constant-velocity model.

    q is the power spectral density of the white acceleration noise (m^2/s^3)."""
    F = np.eye(4)
    F[0, 2] = F[1, 3] = dt
    q1 = np.array([[dt**3 / 3, dt**2 / 2], [dt**2 / 2, dt]]) * q
    Q = np.zeros((4, 4))
    Q[np.ix_([0, 2], [0, 2])] = q1
    Q[np.ix_([1, 3], [1, 3])] = q1
    return F, Q


def measure(s):
    """h(s) = [x, y, v_r]."""
    x, y, vx, vy = s
    r = np.hypot(x, y)
    return np.array([x, y, (x * vx + y * vy) / r])


def measure_jacobian(s):
    x, y, vx, vy = s
    r = np.hypot(x, y)
    vr = (x * vx + y * vy) / r
    return np.array([
        [1.0, 0.0, 0.0, 0.0],
        [0.0, 1.0, 0.0, 0.0],
        [(vx - vr * x / r) / r, (vy - vr * y / r) / r, x / r, y / r],
    ])


def hungarian(cost):
    """Minimum-cost assignment for a rectangular cost matrix (rows <= cols handled by padding).

    Returns (row, col) index arrays. Entries equal to np.inf are never chosen when a finite
    alternative exists; the caller drops pairs whose cost is inf."""
    cost = np.asarray(cost, float)
    n, m = cost.shape
    if n == 0 or m == 0:
        return np.array([], int), np.array([], int)
    size = max(n, m)
    big = (np.max(cost[np.isfinite(cost)]) if np.isfinite(cost).any() else 0.0) * 10 + 1e6
    a = np.full((size, size), big)
    a[:n, :m] = np.where(np.isfinite(cost), cost, big)
    # e-maxx O(n^3) potentials method, 1-based internally
    u = np.zeros(size + 1)
    v = np.zeros(size + 1)
    p = np.zeros(size + 1, int)
    way = np.zeros(size + 1, int)
    for i in range(1, size + 1):
        p[0] = i
        j0 = 0
        minv = np.full(size + 1, np.inf)
        used = np.zeros(size + 1, bool)
        while True:
            used[j0] = True
            i0 = p[j0]
            delta = np.inf
            j1 = 0
            for j in range(1, size + 1):
                if not used[j]:
                    cur = a[i0 - 1, j - 1] - u[i0] - v[j]
                    if cur < minv[j]:
                        minv[j] = cur
                        way[j] = j0
                    if minv[j] < delta:
                        delta = minv[j]
                        j1 = j
            for j in range(size + 1):
                if used[j]:
                    u[p[j]] += delta
                    v[j] -= delta
                else:
                    minv[j] -= delta
            j0 = j1
            if p[j0] == 0:
                break
        while True:
            j1 = way[j0]
            p[j0] = p[j1]
            j0 = j1
            if j0 == 0:
                break
    rows, cols = [], []
    for j in range(1, size + 1):
        i = p[j]
        if i and i <= n and j <= m:
            rows.append(i - 1)
            cols.append(j - 1)
    order = np.argsort(rows)
    return np.array(rows, int)[order], np.array(cols, int)[order]


def cluster_points(xy, eps: float, min_points: int = 1):
    """Single-linkage grouping: points closer than eps (m) join one cluster.

    Returns a list of index arrays, one per cluster with at least min_points members."""
    xy = np.asarray(xy, float).reshape(-1, 2)
    n = len(xy)
    label = -np.ones(n, int)
    k = 0
    for i in range(n):
        if label[i] >= 0:
            continue
        stack = [i]
        label[i] = k
        while stack:
            j = stack.pop()
            near = np.where((label < 0) & (np.hypot(*(xy - xy[j]).T) < eps))[0]
            label[near] = k
            stack.extend(near.tolist())
        k += 1
    groups = [np.where(label == c)[0] for c in range(k)]
    return [g for g in groups if len(g) >= min_points]


@dataclass
class TrackerConfig:
    dt: float = 0.1                 # frame period (s)
    q: float = 1.0                  # acceleration noise PSD (m^2/s^3)
    sigma_xy: float = 0.3           # position measurement std (m)
    sigma_vr: float = 0.2           # radial-velocity measurement std (m/s)
    gate: float = CHI2_99_3         # NIS gate for association
    confirm_m: int = 3              # confirm after M hits ...
    confirm_n: int = 5              # ... in the last N scans
    delete_misses: int = 5          # delete after this many consecutive misses
    init_speed_std: float = 5.0     # prior std of the unobserved tangential speed (m/s)

    @property
    def R(self):
        return np.diag([self.sigma_xy**2, self.sigma_xy**2, self.sigma_vr**2])


@dataclass
class Track:
    id: int
    s: np.ndarray
    P: np.ndarray
    hits: list = field(default_factory=list)   # 1/0 per scan, newest last
    misses: int = 0
    confirmed: bool = False
    age: int = 0
    last_nis: float = float("nan")


def _initial_state(z, cfg: TrackerConfig):
    """Start a track from one measurement: position from (x, y); velocity along the line of
    sight from v_r, with a wide prior on the unobserved tangential part."""
    x, y, vr = z
    r = np.hypot(x, y)
    u = np.array([x, y]) / r                       # radial unit vector
    t = np.array([-u[1], u[0]])                    # tangential unit vector
    s = np.array([x, y, *(vr * u)])
    Pv = (cfg.sigma_vr**2) * np.outer(u, u) + (cfg.init_speed_std**2) * np.outer(t, t)
    P = np.zeros((4, 4))
    P[:2, :2] = np.eye(2) * cfg.sigma_xy**2
    P[2:, 2:] = Pv
    return s, P


class Tracker:
    """Global-nearest-neighbour EKF tracker over [x, y, v_r] measurements."""

    def __init__(self, cfg: TrackerConfig | None = None):
        self.cfg = cfg or TrackerConfig()
        self.F, self.Q = cv_model(self.cfg.dt, self.cfg.q)
        self.tracks: list[Track] = []
        self._next_id = 1

    def predict(self):
        for t in self.tracks:
            t.s = self.F @ t.s
            t.P = self.F @ t.P @ self.F.T + self.Q
            t.age += 1

    def _innovation(self, t: Track, z):
        H = measure_jacobian(t.s)
        S = H @ t.P @ H.T + self.cfg.R
        nu = z - measure(t.s)
        return H, S, nu

    def step(self, z):
        """Advance one frame. z is an (n, 3) array of [x, y, v_r] detections (cluster
        centroids or raw points). Returns the list of confirmed tracks."""
        z = np.asarray(z, float).reshape(-1, 3)
        self.predict()
        nt, nz = len(self.tracks), len(z)
        cost = np.full((nt, nz), np.inf)
        cache = {}
        for i, t in enumerate(self.tracks):
            for j in range(nz):
                H, S, nu = self._innovation(t, z[j])
                d2 = float(nu @ np.linalg.solve(S, nu))
                if d2 < self.cfg.gate:
                    cost[i, j] = d2
                    cache[i, j] = (H, S, nu, d2)
        rows, cols = hungarian(cost)
        taken_t, taken_z = set(), set()
        for i, j in zip(rows, cols):
            if not np.isfinite(cost[i, j]):
                continue
            H, S, nu, d2 = cache[i, j]
            t = self.tracks[i]
            K = t.P @ H.T @ np.linalg.inv(S)
            t.s = t.s + K @ nu
            I_KH = np.eye(4) - K @ H
            t.P = I_KH @ t.P @ I_KH.T + K @ self.cfg.R @ K.T   # Joseph form
            t.last_nis = d2
            t.hits.append(1)
            t.misses = 0
            taken_t.add(i)
            taken_z.add(j)
        for i, t in enumerate(self.tracks):
            if i not in taken_t:
                t.hits.append(0)
                t.misses += 1
                t.last_nis = float("nan")
            t.hits = t.hits[-self.cfg.confirm_n:]
            if not t.confirmed and sum(t.hits) >= self.cfg.confirm_m:
                t.confirmed = True
        self.tracks = [t for t in self.tracks
                       if t.misses < self.cfg.delete_misses
                       and (t.confirmed or t.misses < self.cfg.confirm_n - self.cfg.confirm_m + 1)]
        for j in range(nz):
            if j not in taken_z:
                s, P = _initial_state(z[j], self.cfg)
                self.tracks.append(Track(self._next_id, s, P, hits=[1]))
                self._next_id += 1
        return [t for t in self.tracks if t.confirmed]


def nees(err, P):
    """Normalised estimation error squared for one estimate (Bar-Shalom sec. 5.4)."""
    err = np.asarray(err, float)
    return float(err @ np.linalg.solve(P, err))


def chi2_interval(dof: int, runs: int, prob: float = 0.95):
    """Two-sided acceptance interval for the average of `runs` chi-square(dof) values,
    using the Wilson-Hilferty normal approximation (no SciPy needed)."""
    from statistics import NormalDist
    k = dof * runs
    zq = NormalDist().inv_cdf(0.5 + prob / 2)

    def q(zz):
        return k * (1 - 2 / (9 * k) + zz * np.sqrt(2 / (9 * k))) ** 3 / runs

    return q(-zq), q(zq)
