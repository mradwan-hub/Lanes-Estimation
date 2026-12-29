"""
lane_from_objects.py
=====================================================================
Reference implementation accompanying the manuscript

  "Robust and Calibrated Lane-Boundary Estimation from Tracked Road Users
   for Lane Keeping during Lane-Marking Outages"

Contents
  1. Closed-form mappings (back-propagation, locally concentric mapping)
     - variant 'doc'        : formulas of the initial two-case design (RD)
     - variant 'atan2_origk': sign-consistent heading, original k-formula
     - variant 'corrected'  : heading via atan2, k = k_t / D^(3/2)
  2. Estimators: B0=EP (ego path), B1=TF (trail fit), DOC-I=RD-I, DOC=RD,
     PROP=P (P-OL), PROP-CL=P-CL, and ablations
  3. Robust information fusion with leave-one-out Mahalanobis gating
  4. Scenario generator (exact parallel-curve ground truth, driver wander,
     lane changes, tracker noise, history / ego-motion drift)
  5. Closed-loop lane-keeping simulation (pure pursuit, kinematic bicycle)
All quantities in SI units; ego frame: x forward, y left; angles in rad.
Boundary model: y(x) = a0 + a1 x + a2 x^2 + a3 x^3, a1=theta, a2=C/2, a3=k/6
=====================================================================
"""
import time
import numpy as np

W_NOM = 3.5          # nominal lane width assumed by all estimators [m]
E0_SD = 0.15         # prior std of ego lateral offset in lane [m]
SIG_DK = 1.0e-5      # std of unmodelled road-sharpness change [1/m^2]
SIG_WIDTH = 0.06     # lane-width uncertainty [m]
SC = np.array([1.0, 1e-2, 1e-4, 1e-6])   # coefficient scaling for numerics


# ------------------------------------------------------------------ 1
def backpropagate(z):
    """Propagate a tracked state z=(xt,yt,th,C,k) along its clothoid to x=0.
    Returns s0=(y0,th0,C0,k0) and the Jacobian ds0/dz (4x5)."""
    xt, yt, th, C, k = z
    y0 = yt - th*xt + C*xt**2/2 - k*xt**3/6
    th0 = th - C*xt + k*xt**2/2
    C0 = C - k*xt
    J = np.array([[-th + C*xt - k*xt**2/2, 1.0, -xt, xt**2/2, -xt**3/6],
                  [-C + k*xt, 0.0, 1.0, -xt, xt**2/2],
                  [-k, 0.0, 0.0, 1.0, -xt],
                  [0.0, 0.0, 0.0, 0.0, 1.0]])
    return np.array([y0, th0, C0, k]), J


def offset_map(delta, th, C, k, variant="corrected"):
    """Locally concentric mapping from a road-user path state (th, C, k), observed at
    lateral distance delta from the boundary on the same cross-section x=0, to the
    boundary state (theta_b, C_b, k_b). Returns values and the Jacobian (3x4) w.r.t.
    (delta, th, C, k)."""
    if variant == "shift":                    # lateral shift only (no concentric correction)
        return np.array([th, C, k]), np.array([[0.0, 1, 0, 0], [0.0, 0, 1, 0], [0.0, 0, 0, 1]])
    s, c = np.sin(th), np.cos(th)
    D = 1.0 + delta**2*C**2 + 2.0*delta*C*c
    D15 = D**1.5
    Cb = C/np.sqrt(D)
    dC = np.array([-C*(delta*C**2 + C*c)/D15, delta*C**2*s/D15, (1 + delta*C*c)/D15, 0.0])
    dth = np.array([-C*s/D, (1 + delta*C*c)/D, -s*delta/D, 0.0])
    if variant == "doc":                      # loses the sign of theta
        thb = np.arccos(np.clip((delta*C + c)/np.sqrt(D), -1.0, 1.0))
    else:                                     # Proposition 1
        thb = np.arctan2(s, c + delta*C)
    if variant == "corrected":                # Proposition 2
        kb = k/D15
        D25 = D**2.5
        dk = np.array([-3*k*C*(delta*C + c)/D25, 3*delta*C*k*s/D25,
                       -3*k*delta*(delta*C + c)/D25, 1.0/D15])
    else:                                     # k-formula of the initial two-case design (RD)
        num = k - C**2*c*s
        kb = num/D**2
        dD = np.array([2*delta*C**2 + 2*C*c, -2*delta*C*s, 2*delta**2*C + 2*delta*c, 0.0])
        dnum = np.array([0.0, -C**2*(c*c - s*s), -2*C*c*s, 1.0])
        dk = dnum/D**2 - 2*num*dD/D**3
    return np.array([thb, Cb, kb]), np.vstack([dth, dC, dk])


# ------------------------------------------------------------------ 3
def _sc(b, S):
    return b/SC, S/np.outer(SC, SC)


def info_fuse(items, prior, gate=None):
    """Information-form (BLUE) fusion of boundary-coefficient estimates with a prior.
    gate: chi-square threshold for leave-one-out Mahalanobis outlier rejection."""
    bp, Sp = _sc(*prior)
    Ip = np.linalg.inv(Sp)
    bs, Is = [], []
    for b, S in items:
        bb, SS = _sc(b, S)
        bs.append(bb)
        Is.append(np.linalg.inv(SS))

    def fuse(sel):
        I = Ip.copy()
        v = Ip @ bp
        for i in sel:
            I = I + Is[i]
            v = v + Is[i] @ bs[i]
        S = np.linalg.inv(I)
        return S @ v, S

    sel = list(range(len(items)))
    if gate is not None:
        while sel:
            dmax, worst = -1.0, None
            for i in sel:
                bo, So = fuse([j for j in sel if j != i])
                r = bs[i] - bo
                d2 = r @ np.linalg.solve(np.linalg.inv(Is[i]) + So, r)
                if d2 > dmax:
                    dmax, worst = d2, i
            if dmax > gate:
                sel.remove(worst)
            else:
                break
    b, S = fuse(sel)
    return b*SC, S*np.outer(SC, SC), sel


# ------------------------------------------------------------------ 2
def _wander_moments(sig_w=0.2, lam=(100.0, 500.0)):
    """m_n = sig_w^2 E[(2 pi / lambda)^(2n)], lambda ~ U(lam)."""
    L = np.linspace(*lam, 2001)
    w = 2*np.pi/L
    return [sig_w**2*np.mean(w**(2*n)) for n in range(4)]


WM = _wander_moments()


Q_FULL = False


def Q_model(l):
    """Model-error covariance of boundary coefficients induced by driver wander and
    lane-width uncertainty for a road user in lane l (ego lane l=0). With Q_FULL the
    negative cross-covariances Cov(a0,a2)=-m1/2 and Cov(a1,a3)=-m2/6 are included."""
    Q = np.diag([WM[0] + ((l - 0.5)*SIG_WIDTH)**2, WM[1], WM[2]/4, WM[3]/36])
    if Q_FULL:
        Q[0, 2] = Q[2, 0] = -WM[1]/2
        Q[1, 3] = Q[3, 1] = -WM[2]/6
    return Q


def prior_prop(w, obs=None):
    """Prior of the proposed estimator. With obs: curvature prior centred on the
    ego-motion curvature (P-OL). Without obs: zero-mean road-design prior (P-CL)."""
    if obs is None:
        return (np.array([w/2, 0, 0, 0.0]),
                np.diag([E0_SD**2, 0.03**2, (1/400/2)**2, (2.5e-5/6)**2]))
    sc2 = obs["ego_curv_sd"]**2 + WM[2]
    return (np.array([w/2, 0.0, obs["ego_curv"]/2, 0.0]),
            np.diag([E0_SD**2, 0.012**2, sc2/4, (2.5e-5/6)**2]))


def prior_flat(w):
    big = (1e3*SC)**2
    return np.array([w/2, 0, 0, 0.0]), np.diag([E0_SD**2, big[1], big[2], big[3]])


def est_B0(obs, w=W_NOM):
    """EP: ego-path baseline, boundary parallel to ego path curvature (yaw rate/speed)."""
    c = obs["ego_curv"]
    b = np.array([w/2, 0.0, c/2, 0.0])
    S = np.diag([E0_SD**2, 0.012**2, obs["ego_curv_sd"]**2/4, (2.5e-5/6)**2])
    return b, S, {"n_used": 0}


def est_B1(obs, w=W_NOM):
    """TF: trail-fitting baseline. Weighted LSQ polynomial fit of each road user's
    position trail, lateral shift by lane assignment, information fusion (no gate)."""
    items = []
    for tg in obs["targets"]:
        x, y, sd = tg["trail"]
        if len(x) < 4:
            continue
        span = x.max() - x.min()
        deg = 3 if span >= 40 else (2 if span >= 20 else 1)
        A = np.vander(x, deg + 1, increasing=True)
        Wt = 1/sd**2
        M = A.T @ (A*Wt[:, None])
        c = np.linalg.solve(M, A.T @ (Wt*y))
        Sc = np.linalg.inv(M)
        res = y - A @ c
        dof = max(len(x) - deg - 1, 1)
        Sc *= max(1.0, (Wt*res**2).sum()/dof)
        b = np.zeros(4)
        S = np.diag([0, 0, (1/400/2)**2, (2e-5/6)**2])
        b[:deg + 1] = c
        S[:deg + 1, :deg + 1] = Sc
        l = int(np.round(b[0]/w))
        b[0] -= (l - 0.5)*w
        S[0, 0] += WM[0]
        items.append((b, S))
    if not items:
        return est_B0(obs, w)
    b, S, sel = info_fuse(items, prior_flat(w))
    return b, S, {"n_used": len(sel)}


def est_DOC(obs, w=W_NOM, use_hist=True):
    """RD: initial two-case reference design exactly as specified. Case 2 (history
    state at x=0, concentric mapping with arccos heading and original k) when a
    history exists, otherwise case 1 (back-extrapolation, lateral shift to w/2).
    Each road user's shape (theta, C, k) receives the scalar variance of its lateral
    prediction at the midpoint xbar = x_t/2 of its current range (Eq. 6), and the
    shapes are fused with inverse-variance weights. Ego assumed centred (a0 = w/2).
    The reported uncertainty is that scalar variance (plus the ego-offset prior),
    applied uniformly over the look-ahead."""
    bs, ws = [], []
    T3 = np.diag([1.0, 0.5, 1/6])
    for tg in obs["targets"]:
        xc = tg["z"][0]                                    # current range x_t
        g = np.array([xc/2, xc**2/8, xc**3/48])            # d y(xbar) / d(theta, C, k)
        if use_hist and tg["hist"] is not None:
            yh, th, C, k = tg["hist"]
            out, J = offset_map(yh - w/2, th, C, k, "doc")
            P3 = J @ np.diag(tg["hist_sd"]**2) @ J.T
            shape = out
        else:
            z = tg["z"]
            if abs(z[3])*z[0] > 1/6:          # validity: |C| <= 1/(6 x_max)
                continue
            s0_, Jbp = backpropagate(z)
            P3 = Jbp[1:] @ np.diag(tg["z_sd"]**2) @ Jbp[1:].T
            shape = s0_[1:]
        var = max(float(g @ P3 @ g), 1e-8)
        bs.append(np.r_[w/2, T3 @ shape]); ws.append(1.0/var)
    if not bs:
        return est_B0(obs, w)
    ws = np.array(ws)
    b = (ws[:, None]*np.array(bs)).sum(0)/ws.sum()
    S = np.zeros((4, 4)); S[0, 0] = E0_SD**2 + 1.0/ws.sum()
    return b, S, {"n_used": len(bs)}


def est_DOCI(obs, w=W_NOM):
    """RD-I: initial two-case design (RD), case 1 only."""
    return est_DOC(obs, w, use_hist=False)


def target_to_boundary(s0, P0, w, variant="corrected", anchor=True, a0_ref=None):
    """Map a road-user path state at x=0 to ego-lane left-boundary coefficients with
    lane assignment (Eq. 11), concentric mapping (Eqs. 6-7) and covariance (Eq. 8)."""
    a0_ref = w/2 if a0_ref is None else a0_ref
    l = int(np.round((s0[0] - a0_ref)/w + 0.5))
    delta = (l - 0.5)*w
    out, Jm = offset_map(delta, s0[1], s0[2], s0[3], variant)
    b = np.array([s0[0] - delta, out[0], out[1]/2, out[2]/6])
    J = np.zeros((4, 4))
    J[0, 0] = 1.0
    J[1, 1:] = Jm[0, 1:]
    J[2, 1:] = Jm[1, 1:]/2
    J[3, 1:] = Jm[2, 1:]/6
    S = J @ P0 @ J.T + Q_model(l)
    if not anchor:
        b[0] = w/2
        S[0, :] = 0
        S[:, 0] = 0
        S[0, 0] = 1e6
    return b, S, l


def trail_state(trail, w=W_NOM):
    """Weighted LSQ polynomial fit of a road user's position trail (ego frame).
    Returns its path state at x=0, (y0, th0, C0, k0), and covariance; coefficients
    that the trail span cannot support are returned as uninformative."""
    x, y, sd = trail
    if len(x) < 4:
        return None
    span = x.max() - x.min()
    deg = 3 if span >= 40 else (2 if span >= 20 else 1)
    A = np.vander(x, deg + 1, increasing=True)
    Wt = 1/sd**2
    M = A.T @ (A*Wt[:, None])
    c = np.linalg.solve(M, A.T @ (Wt*y))
    Sc = np.linalg.inv(M)
    res = y - A @ c
    Sc *= max(1.0, (Wt*res**2).sum()/max(len(x) - deg - 1, 1))
    T = np.diag([1.0, 1.0, 2.0, 6.0])[:deg + 1, :deg + 1]
    s0 = np.zeros(4)
    P0 = np.diag((1e3*SC)**2)
    s0[:deg + 1] = T @ c
    P0[:deg + 1, :deg + 1] = T @ Sc @ T.T
    return s0, P0


def _fuse_states(parts):
    I = np.zeros((4, 4))
    v = np.zeros(4)
    for s, P in parts:
        Ii = np.linalg.inv(P/np.outer(SC, SC))
        I += Ii
        v += Ii @ (s/SC)
    S = np.linalg.inv(I)
    return (S @ v)*SC, S*np.outer(SC, SC)


def prop_items(obs, w=W_NOM, variant="corrected", anchor=True, a0_ref=None,
               use_state=True, use_trail=True):
    """Per-road-user boundary estimates (b_i, S_i) of the proposed method.
    Path state at x=0 from (a) the tracker state (history or back-propagation) and
    (b) the position trail, fused in information form, then mapped once through the
    corrected concentric mapping; driver-wander model error added once per user."""
    items = []
    for ti, tg in enumerate(obs["targets"]):
        parts = []
        if use_state:
            if tg["hist"] is not None:
                parts.append((np.asarray(tg["hist"], float), np.diag(tg["hist_sd"]**2)))
            else:
                z = tg["z"]
                if abs(z[3])*z[0] <= 1/6:
                    s0, J = backpropagate(z)
                    g = J[:, 4]
                    parts.append((s0, J @ np.diag(tg["z_sd"]**2) @ J.T
                                  + SIG_DK**2*np.outer(g, g)))
        if use_trail:
            ts = trail_state(tg["trail"], w)
            if ts is not None:
                parts.append(ts)
        if not parts:
            continue
        s0, P0 = _fuse_states(parts)
        b, S, _ = target_to_boundary(s0, P0, w, variant, anchor, a0_ref)
        items.append((b, S, ti))
    return items


class BoundaryKF:
    """Temporal fusion (reported in Sec. 4.2 as not beneficial): Kalman filter on the
    boundary coefficients with polynomial re-expansion under ego motion, innovation
    gating and inflation gamma of the time-correlated measurement covariance."""

    def __init__(self, w=W_NOM, gamma=4.0, gate=13.28, q_k=2e-6, q_a0=0.005, q_psi=1e-4):
        self.w, self.gamma, self.gate = w, gamma, gate
        self.q_k, self.q_a0, self.q_psi = q_k, q_a0, q_psi
        b, P = prior_prop(w)
        self.b, self.P = b, 4*P

    def predict(self, dx, dpsi):
        F = np.array([[1, dx, dx**2, dx**3], [0, 1, 2*dx, 3*dx**2],
                      [0, 0, 1, 3*dx], [0, 0, 0, 1.0]])
        self.b = F @ self.b
        self.b[0] -= 0.5*dx*dpsi          # lateral ego displacement on its arc
        self.b[1] -= dpsi                 # ego rotation
        Q = np.diag([self.q_a0**2*dx, self.q_psi**2, 0.0, self.q_k**2*dx/36])
        self.P = F @ self.P @ F.T + Q

    def update(self, obs, variant="corrected"):
        items = prop_items(obs, self.w, variant, True, a0_ref=self.b[0])
        n = 0
        for bi, Si, _ in items:
            x, P = self.b/SC, self.P/np.outer(SC, SC)
            z, R = bi/SC, self.gamma*Si/np.outer(SC, SC)
            r = z - x
            Sinn = P + R
            if r @ np.linalg.solve(Sinn, r) > self.gate:
                continue
            K = np.linalg.solve(Sinn, P).T
            IK = np.eye(4) - K
            P = IK @ P @ IK.T + K @ R @ K.T
            x = x + K @ r
            self.b, self.P = x*SC, P*np.outer(SC, SC)
            n += 1
        return self.b.copy(), self.P.copy(), {"n_used": n}


def est_PROP(obs, w=W_NOM, variant="corrected", gate=13.28, anchor=True, ego_prior=True,
             use_state=True, use_trail=True):
    """Proposed snapshot estimator (Algorithm 1): per-road-user path states (tracker
    state and/or trail), corrected concentric mapping, lane-anchored offset, Bayesian
    prior, robust leave-one-out gated information fusion."""
    items = prop_items(obs, w, variant, anchor, None, use_state, use_trail)
    pr = prior_prop(w, obs if ego_prior else None)
    if not items:
        return pr[0], pr[1], {"n_used": 0, "acc": [], "cand": []}
    b, S, sel = info_fuse([(bi, Si) for bi, Si, _ in items], pr, gate)
    return b, S, {"n_used": len(sel), "acc": [items[i][2] for i in sel],
                  "cand": [it[2] for it in items]}


METHODS = {
    "B0 ego-path": est_B0,
    "B1 trail-fit": est_B1,
    "DOC-I": est_DOCI,
    "DOC": est_DOC,
    "PROP": est_PROP,
}
ABLATIONS = {
    "PROP": est_PROP,
    "PROP, doc mapping": lambda o, w=W_NOM: est_PROP(o, w, variant="doc"),
    "PROP, atan2 + orig. k": lambda o, w=W_NOM: est_PROP(o, w, variant="atan2_origk"),
    "PROP, no gating": lambda o, w=W_NOM: est_PROP(o, w, gate=None),
    "PROP, no anchoring": lambda o, w=W_NOM: est_PROP(o, w, anchor=False),
    "PROP, no ego prior": lambda o, w=W_NOM: est_PROP(o, w, ego_prior=False),
    "PROP, no trail": lambda o, w=W_NOM: est_PROP(o, w, use_trail=False),
    "PROP, no tracker state": lambda o, w=W_NOM: est_PROP(o, w, use_state=False),
    "PROP, lateral shift": lambda o, w=W_NOM: est_PROP(o, w, variant="shift"),
    "TF-G": lambda o, w=W_NOM: est_PROP(o, w, use_state=False, variant="shift"),
    "TF-G-CL": lambda o, w=W_NOM: est_PROP(o, w, use_state=False, variant="shift", ego_prior=False),
    # closed-loop configurations (automated steering): the ego-motion prior is
    # replaced by the road-design prior to avoid a self-referential feedback path
    "PROP-CL": lambda o, w=W_NOM: est_PROP(o, w, ego_prior=False),
    "PROP-CL, doc mapping": lambda o, w=W_NOM: est_PROP(o, w, ego_prior=False, variant="doc"),
    "PROP-OL": est_PROP,
}


def poly(b, x):
    return b[0] + b[1]*x + b[2]*x**2 + b[3]*x**3


def poly_sd(S, x):
    G = np.vstack([np.ones_like(x), x, x**2, x**3]).T
    return np.sqrt(np.einsum("ij,jk,ik->i", G, S, G))


# ------------------------------------------------------------------ 4
def integrate_curve(s, c):
    """Integrate curvature profile c(s) to a planar curve with pose 0 at s=0."""
    ds = np.diff(s)
    psi = np.concatenate([[0], np.cumsum(0.5*(c[1:] + c[:-1])*ds)])
    i0 = np.argmin(np.abs(s))
    psi -= psi[i0]
    x = np.concatenate([[0], np.cumsum(0.5*(np.cos(psi[1:]) + np.cos(psi[:-1]))*ds)])
    y = np.concatenate([[0], np.cumsum(0.5*(np.sin(psi[1:]) + np.sin(psi[:-1]))*ds)])
    return x - x[i0], y - y[i0], psi


def offset_curve(x, y, psi, d):
    """Exact parallel curve at signed normal distance d (left positive)."""
    return x - d*np.sin(psi), y + d*np.cos(psi)


def curve_states(X, Y, s):
    dX = np.gradient(X, s)
    dY = np.gradient(Y, s)
    th = np.unwrap(np.arctan2(dY, dX))
    sig = np.hypot(dX, dY)
    C = np.gradient(th, s)/sig
    K = np.gradient(C, s)/sig
    return th, C, K


def to_ego(X, Y, TH, pose):
    xe, ye, pe = pose
    cp, sp = np.cos(pe), np.sin(pe)
    dx, dy = X - xe, Y - ye
    return cp*dx + sp*dy, -sp*dx + cp*dy, TH - pe


def wander(rng, s, sig_w=0.2, lam=(100.0, 500.0), M=6):
    """Smooth zero-mean lateral wander of a competent driver (sum of sinusoids)."""
    L = rng.uniform(*lam, M)
    ph = rng.uniform(0, 2*np.pi, M)
    return (sig_w*np.sqrt(2/M)*np.sin(2*np.pi*s[:, None]/L + ph)).sum(1)


def sig_inst(x, eta=1.0):
    """Tracker std of (x, y, theta, C, k) for a road user at range x."""
    return eta*np.array([0.3 + 0.005*x, 0.1 + 0.004*x, 0.015, 4e-4, 2e-5])


def sig_hist(dist, eta=1.0):
    """History state: measured when the road user was at range ~dist, plus
    ego-motion (odometry) drift accumulated while travelling dist."""
    return eta*np.array([np.hypot(0.1 + 0.004*dist, 0.001*dist),
                         np.hypot(0.015, 5e-5*dist), 4e-4, 2e-5])


def x_crossing(xr, idx_max):
    """Index j such that xr[j] <= 0 < xr[j+1], nearest to the ego, j < idx_max."""
    j = np.where((xr[:idx_max - 1] <= 0) & (xr[1:idx_max] > 0))[0]
    return None if len(j) == 0 else j[-1]


def interp_at(j, xr, *arrs):
    f = -xr[j]/(xr[j + 1] - xr[j])
    return [a[j] + f*(a[j + 1] - a[j]) for a in arrs]


def _noise(rng, n, dist):
    if dist == "t3":                       # heavy-tailed, unit variance
        return rng.standard_t(3, n)/np.sqrt(3.0)
    return rng.standard_normal(n)


def make_static_scenario(rng, eta=1.0, p_hist=0.7, p_lc=0.15, n_targets=None,
                         c_lim=1/250, xgrid=np.arange(0, 61, 1.0), sig_w_gen=0.2,
                         lam_gen=(100.0, 500.0), bias_sd=0.0, noise="gauss",
                         w_range=(3.4, 3.6), no_k=False, th_scale=1.0):
    """Static scenario. Generator options for model-mismatch studies: wander
    std/wavelengths, persistent per-user lateral bias, heavy-tailed tracker noise,
    lane-width range, tracker without curvature rate, inflated heading noise."""
    s = np.arange(-150, 300.01, 0.25)
    c0 = rng.uniform(-1/300, 1/300)
    trans = rng.random() < 0.5
    if trans:                   # curve entry / exit / reversal ahead (clothoid transition)
        c1 = rng.choice([-1, 1])*rng.uniform(1/800, c_lim) if rng.random() < 0.7 else 0.0
        s1 = rng.uniform(0, 60)
        Ls = rng.uniform(60, 150)
        c = np.interp(s, [-1e4, s1, s1 + Ls, 1e4], [c0, c0, c1, c1])
    else:                       # quasi-steady curvature
        c = c0 + rng.uniform(-1e-5, 1e-5)*s
    c = np.clip(c, -c_lim, c_lim)
    X, Y, PSI = integrate_curve(s, c)
    w_true = rng.uniform(*w_range)
    e0 = rng.normal(0, E0_SD)
    dpsi = rng.normal(0, np.deg2rad(0.5))
    i0 = np.argmin(np.abs(s))
    pose = (X[i0] - e0*np.sin(PSI[i0]), Y[i0] + e0*np.cos(PSI[i0]), PSI[i0] + dpsi)
    # ground-truth left boundary of the ego lane (exact parallel curve)
    BX, BY = offset_curve(X, Y, PSI, w_true/2)
    bth, bC, bK = curve_states(BX, BY, s)
    bx, by, bt = to_ego(BX, BY, bth, pose)
    m = (s > -20) & (s < 150)
    y_true = np.interp(xgrid, bx[m], by[m])
    jb = x_crossing(bx, len(bx))
    tb = interp_at(jb, bx, bt, bC, bK)
    nT = rng.integers(1, 5) if n_targets is None else n_targets
    targets, meta = [], []
    for _ in range(nT):
        lane = int(rng.integers(-1, 2))
        si = rng.uniform(15, 90)
        d = lane*w_true + wander(rng, s, sig_w_gen, lam_gen) + bias_sd*rng.standard_normal()
        lc = rng.random() < p_lc
        if lc:
            sgn = rng.choice([-1, 1])
            sc_ = si + rng.uniform(-30, 10)
            d = d + sgn*w_true*0.5*(1 + np.tanh((s - sc_)/12.0))
        TX, TY = offset_curve(X, Y, PSI, d)
        tth, tC, tK = curve_states(TX, TY, s)
        tx, ty, tt = to_ego(TX, TY, tth, pose)
        ii = np.searchsorted(s, si)
        z_true = np.array([tx[ii], ty[ii], tt[ii], tC[ii], tK[ii]])
        zsd = sig_inst(z_true[0], eta)
        zsd[2] *= th_scale
        z = z_true + zsd*_noise(rng, 5, noise)
        hist = hsd = None
        if rng.random() < p_hist:
            jh = x_crossing(tx, ii)
            if jh is not None:
                h_true = np.array(interp_at(jh, tx, ty, tt, tC, tK))
                hsd = sig_hist(z_true[0], eta)
                hsd[1] = np.hypot(hsd[1]*th_scale, 0) if th_scale != 1.0 else hsd[1]
                hist = h_true + hsd*_noise(rng, 4, noise)
        if no_k:                           # tracker without curvature-rate output
            z[4] = 0.0; zsd[4] = 3e-5
            if hist is not None:
                hist[3] = 0.0; hsd[3] = 3e-5
        # position trail (every 2 m) for trail fitting
        if hist is not None:
            jj = np.arange(x_crossing(tx, ii), ii + 1, 8)
        else:
            jj = np.arange(np.searchsorted(s, si - 30), ii + 1, 8)
        trx = tx[jj]
        trsd = np.hypot(0.1 + 0.004*z_true[0], 0.001*(z_true[0] - trx))
        trail = (trx + 0.0, ty[jj] + eta*trsd*_noise(rng, len(jj), noise), eta*trsd)
        targets.append({"z": z, "z_sd": zsd, "hist": hist, "hist_sd": hsd, "trail": trail})
        meta.append({"lane": lane, "lc": lc, "x": z_true[0], "hist": hist is not None})
    ecsd = np.sqrt(2e-4**2 + WM[2])     # yaw-rate noise + ego lane-keeping wander
    obs = {"targets": targets, "ego_curv": c[i0] + rng.normal(0, ecsd), "ego_curv_sd": ecsd}
    truth = {"y": y_true, "theta0": tb[0], "C0": tb[1], "k0": tb[2],
             "cmax": np.abs(c[(s >= 0) & (s <= 90)]).max(), "trans": trans, "meta": meta}
    return obs, truth


def evaluate(b, S, truth, xgrid=np.arange(0, 61, 1.0)):
    e = poly(b, xgrid) - truth["y"]
    sd = poly_sd(S, np.array([30.0]))[0]
    return {"rmse": np.sqrt(np.mean(e**2)), "e0": e[0], "e30": e[30], "e60": e[60],
            "eth": np.arctan(b[1]) - truth["theta0"], "eC": 2*b[2] - truth["C0"],
            "ek": 6*b[3] - truth["k0"], "nees30": (e[30]/sd)**2,
            "cov95": float(abs(e[30]) <= 1.96*sd), "err_curve": e}


def run_static_mc(n=2000, seed=1, methods=METHODS, **kw):
    rng = np.random.default_rng(seed)
    res = {m: [] for m in methods}
    metas = []
    for _ in range(n):
        obs, truth = make_static_scenario(rng, **kw)
        metas.append({"nT": len(obs["targets"]), "cmax": truth["cmax"], "trans": truth["trans"],
                      "lc": any(mm["lc"] for mm in truth["meta"]),
                      "hist": any(mm["hist"] for mm in truth["meta"])})
        for name, f in methods.items():
            b, S, info = f(obs)
            r = evaluate(b, S, truth)
            r["n_used"] = info["n_used"]
            if "acc" in info:
                r["acc"], r["cand"] = info["acc"], info["cand"]
                r["lc_t"] = [mm["lc"] for mm in truth["meta"]]
            res[name].append(r)
    return res, metas


# ------------------------------------------------------------------ 5
def make_road_cl(rng):
    ps, pc = [-400.0, 150.0], [0.0, 0.0]
    s = 150.0
    for _ in range(4):
        cn = rng.choice([-1, 1])*rng.uniform(1/700, 1/280)
        sp, arc = rng.uniform(70, 140), rng.uniform(120, 280)
        ps += [s + sp, s + sp + arc]
        pc += [cn, cn]
        s += sp + arc
    ps += [s + 100, s + 4000]
    pc += [0.0, 0.0]
    sg = np.arange(-400, s + 1500, 0.5)
    c = np.interp(sg, ps, pc)
    X, Y, PSI = integrate_curve(sg, c)
    return sg, c, X, Y, PSI


def ar1(rng, shape, rho):
    xi = rng.standard_normal(shape)
    n = np.empty(shape)
    n[0] = xi[0]
    for k in range(1, shape[0]):
        n[k] = rho*n[k - 1] + np.sqrt(1 - rho**2)*xi[k]
    return n


def run_closed_loop(method, seed, T=60.0, dt=0.05, v=25.0, Ld=25.0, eta=1.0,
                    Lwb=2.8, tau=0.1, rate_max=0.5, gamma=4.0, e_exit=2.0, outage=None,
                    cam_range=80.0):
    """outage=(t_on, t_off): the camera (true geometry, range cam_range) is available
    outside the window; inside, `method` is the fallback ('DR' = dead-reckoned hold of
    the last camera boundary, otherwise an estimator name)."""
    """Closed-loop lane keeping with a pure-pursuit controller driven by the lane
    boundary estimated by `method` ('ORACLE' uses the true lane geometry,
    'PROP-KF' the temporal Kalman filter). Stops when |e| > e_exit (road exit)."""
    rng = np.random.default_rng(seed)
    sg, c, X, Y, PSI = make_road_cl(rng)
    w_true = rng.uniform(3.4, 3.6)
    BX, BY = offset_curve(X, Y, PSI, w_true/2)
    tdefs = [(0, 40.0), (1, 25.0), (-1, 60.0)]
    paths = []
    for i, (lane, g0) in enumerate(tdefs):
        d = lane*w_true + wander(rng, sg)
        if i == 1:   # cut-in: lane +1 -> ego lane at t ~ 25 s
            d = d - w_true*0.5*(1 + np.tanh((sg - (v*25 + g0))/12.0))
        if i == 2:   # lane -1 -> lane -2 at t ~ 45 s
            d = d - w_true*0.5*(1 + np.tanh((sg - (v*45 + g0))/12.0))
        TX, TY = offset_curve(X, Y, PSI, d)
        th, C, K = curve_states(TX, TY, sg)
        paths.append((TX, TY, th, C, K))
    ga, gT, gp = rng.uniform(1, 4, 3), rng.uniform(8, 20, 3), rng.uniform(0, 2*np.pi, 3)
    N = int(round(T/dt))
    tn = ar1(rng, (N, 3, 5), 0.95)                       # correlated tracker errors
    b_gyro, eps_v = rng.normal(0, 0.002), rng.normal(0, 0.005)
    n_gyro = ar1(rng, (N,), 0.9)*0.002
    i0 = np.argmin(np.abs(sg))
    xe, ye, pe, de = X[i0], Y[i0], PSI[i0], 0.0           # true ego pose, steering
    xo, yo, po = xe, ye, pe                               # odometry pose
    se = 0.0
    hist = [[] for _ in range(3)]
    E, DEL, NU = np.zeros(N), np.zeros(N), np.zeros(N)
    t_est = 0.0
    kf = BoundaryKF(gamma=gamma) if method == "PROP-KF" else None
    dr_pts = None
    b_last = np.array([W_NOM/2, 0, 0, 0.0])
    n_done = N
    for kstep in range(N):
        t = kstep*dt
        # --- true lateral error w.r.t. ego-lane centre
        for _ in range(3):
            xc, yc, pc_ = np.interp(se, sg, X), np.interp(se, sg, Y), np.interp(se, sg, PSI)
            se += (xe - xc)*np.cos(pc_) + (ye - yc)*np.sin(pc_)
        E[kstep] = -(xe - xc)*np.sin(pc_) + (ye - yc)*np.cos(pc_)
        if abs(E[kstep]) > e_exit:       # vehicle has left the road: stop
            n_done = kstep + 1
            break
        # --- road-user measurements (ego frame) and history in odometry frame
        targets = []
        for i in range(3):
            si = v*t + tdefs[i][1] + ga[i]*np.sin(2*np.pi*t/gT[i] + gp[i])
            TX, TY, th, C, K = paths[i]
            st = [np.interp(si, sg, a) for a in (TX, TY, th, C, K)]
            xr, yr, tr = to_ego(st[0], st[1], st[2], (xe, ye, pe))
            z_true = np.array([xr, yr, tr, st[3], st[4]])
            zsd = sig_inst(xr, eta)
            z = z_true + zsd*tn[kstep, i]
            cp, sp_ = np.cos(po), np.sin(po)
            hist[i].append((xo + cp*z[0] - sp_*z[1], yo + sp_*z[0] + cp*z[1], z[2] + po,
                            z[3], z[4], zsd[1], zsd[2], t, z_true[0]))
            hist[i] = [h for h in hist[i] if h[7] > t - 6.0]
            H = np.array(hist[i])
            hx, hy, ht = to_ego(H[:, 0], H[:, 1], H[:, 2], (xo, yo, po))
            j = x_crossing(hx, len(hx))
            hst = hsd = None
            if j is not None:
                yh, th_h, Ch, Kh, sdy, sdt = interp_at(j, hx, hy, ht, H[:, 3], H[:, 4],
                                                       H[:, 5], H[:, 6])
                dist = z_true[0]
                hst = np.array([yh, th_h, Ch, Kh])
                hsd = eta*np.array([np.hypot(sdy/eta, 0.001*dist),
                                    np.hypot(sdt/eta, 5e-5*dist), 4e-4, 2e-5])
            m = hx > -2
            sub = np.arange(len(hx))[m][::-4][::-1]
            trail = (hx[sub], hy[sub],
                     np.hypot(H[sub, 5], 0.001*np.maximum(z_true[0] - hx[sub], 0)))
            targets.append({"z": z, "z_sd": zsd, "hist": hst, "hist_sd": hsd, "trail": trail})
        psidot = v*np.tan(de)/Lwb
        ecsd = np.sqrt(2e-4**2 + WM[2])
        obs = {"targets": targets,
               "ego_curv": (psidot + b_gyro + n_gyro[kstep])/(v*(1 + eps_v)),
               "ego_curv_sd": ecsd}
        # --- estimation
        t0 = time.perf_counter()
        cam = method == "ORACLE" or (outage is not None and not (outage[0] <= t < outage[1]))
        if outage is not None and not cam and method == "DR":
            if dr_pts is None:     # store last camera boundary in the odometry frame
                xs_ = np.linspace(0, cam_range, 41)
                ys_ = poly(b_last, xs_)
                cp, sp_ = np.cos(po), np.sin(po)
                dr_pts = (xo + cp*xs_ - sp_*ys_, yo + sp_*xs_ + cp*ys_)
            hx_, hy_, _ = to_ego(dr_pts[0], dr_pts[1], 0*dr_pts[0], (xo, yo, po))
            mm_ = (hx_ >= -20) & (hx_ <= 60)
            if mm_.sum() >= 8 and np.ptp(hx_[mm_]) >= 15:
                b = np.polyfit(hx_[mm_], hy_[mm_], 3 if np.ptp(hx_[mm_]) >= 40 else 2)[::-1]
                b = np.r_[b, np.zeros(4 - len(b))]
            else:
                b = b_last
            nu = 0
        elif cam:
            m = (sg > se - 10) & (sg < se + 90)
            bx, by, _ = to_ego(BX[m], BY[m], 0*BX[m], (xe, ye, pe))
            mm = (bx >= 0) & (bx <= 60)
            b = np.polyfit(bx[mm & (bx <= cam_range)], by[mm & (bx <= cam_range)] - w_true/2 + W_NOM/2, 3)[::-1]
            nu = 3
            dr_pts = None
        elif method == "PROP-KF":
            b, S, info = kf.update(obs)
            nu = info["n_used"]
        else:
            fn = METHODS.get(method) or ABLATIONS.get(method)
            b, S, info = fn(obs)
            nu = info["n_used"]
        t_est += time.perf_counter() - t0
        b_last = b
        NU[kstep] = nu
        # --- pure pursuit on the estimated lane centre
        yc_ = poly(b, Ld) - W_NOM/2
        alpha = np.arctan2(yc_, Ld)
        dcmd = np.clip(np.arctan(2*Lwb*np.sin(alpha)/np.hypot(Ld, yc_)), -0.5, 0.5)
        DEL[kstep] = de
        # --- vehicle (kinematic bicycle, first-order steering actuator)
        de += np.clip((dcmd - de)/tau, -rate_max, rate_max)*dt
        psidot = v*np.tan(de)/Lwb
        xe += v*np.cos(pe)*dt
        ye += v*np.sin(pe)*dt
        pe += psidot*dt
        pom = psidot + b_gyro + n_gyro[kstep]
        xo += v*(1 + eps_v)*np.cos(po)*dt
        yo += v*(1 + eps_v)*np.sin(po)*dt
        po += pom*dt
        if kf is not None:
            t0 = time.perf_counter()
            kf.predict(v*(1 + eps_v)*dt, pom*dt)
            t_est += time.perf_counter() - t0
    n = n_done
    return {"t": np.arange(n)*dt, "e": E[:n], "delta": DEL[:n], "n_used": NU[:n],
            "t_est_us": 1e6*t_est/n, "completed": n/N}
