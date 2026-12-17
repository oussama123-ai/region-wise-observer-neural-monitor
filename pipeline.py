#!/usr/bin/env python3
# %% [markdown]
# # From a region-wise observer to a distilled neural monitor -- full reproducible pipeline
# Single-file version of `notebooks/pipeline.ipynb` (identical code).  Run:  `python pipeline.py`  (about 2.5 min on one CPU core)
# Stages: 1 mathematical model and observer | 2 calibrated detectors and attacks | 3 distillation into an MLP |
#         4 validation on the cloned public HAI 21.03 dataset | 5 export of figures, LaTeX tables and numeric macros.
# Options:  --force  recompute every stage (deletes cache/)      HAI_DIR=<path>  where the dataset is cloned (default data/hai)
# %% [markdown]
# ## Part 1 — Mathematical model, region-wise observer and simulator
import os, json, time, math, warnings, pickle
import numpy as np, scipy.linalg as sla, scipy.stats as sst
warnings.filterwarnings("ignore")

CFG = dict(dt=2e-3, T=5.0, dwell=0.5, atk=(1.0, 4.0), sigma_v=0.05, sigma_w=0.2,
           h=1.0, recentre=0.75, rho_r=1e-3, q=10.0, alpha=0.05, t_excl=0.3,
           x0=(0.1, 0.2, 0.3, 0.1), tau_d=0.0, p_stay=0.3,
           lam_c=0.5, rate_base=0.2, rate_atk=10.0, S_max=5.0,
           sig_eta=0.1, eps_temp=0.8, diverge=1e3)
# mode parameters (sigma_i, delta_i, r_i, b_i): Table of the manuscript
MODES = np.array([[27.5,4,54,5],[30,5,54,5],[40,6,60,5],[40,6,54,7],[40,6,54,6],[32.5,6,54,6],[40,6,60,6]], float)
SIG, DEL, RR, BB = MODES.T
NM = len(MODES)
PI = np.full((NM, NM), (1-CFG['p_stay'])/(NM-1)); np.fill_diagonal(PI, CFG['p_stay'])

def f_batch(x, m):
    """True vector field f_i(x); x:(N,4), m:(N,) mode index."""
    s, d, r, b = SIG[m], DEL[m], RR[m], BB[m]
    x1, x2, x3, x4 = x.T
    return np.stack([s*(x2-x1), -d*x2*x3 + r*x1 - x1*x4, d*x2 - x3, -b*x4 + x1*x2], 1)

def P_batch(x, m, c):
    """Region-wise first-order polynomial approximation P^{(i,c)}(x) of the three bilinear products."""
    s, d, r, b = SIG[m], DEL[m], RR[m], BB[m]
    x1, x2, x3, x4 = x.T; c1, c2, c3, c4 = c.T
    p23 = c3*x2 + c2*x3 - c2*c3
    p14 = c4*x1 + c1*x4 - c1*c4
    p12 = c2*x1 + c1*x2 - c1*c2
    return np.stack([s*(x2-x1), -d*p23 + r*x1 - p14, d*x2 - x3, -b*x4 + p12], 1)

def jac(x, i):
    """Jacobian J_i(x) of f_i."""
    s, d, r, b = SIG[i], DEL[i], RR[i], BB[i]; x1, x2, x3, x4 = x
    return np.array([[-s, s, 0, 0], [r - x4, -d*x3, -d*x2, -x1], [0, d, -1, 0], [x2, x1, 0, -b]], float)

_C = np.array([[1., 0, 0, 0]])
_GAIN = {}
def gain(i, c):
    """Observer gain L_{i,c} = Gamma C^T / rho from the algebraic Riccati equation (cached)."""
    key = (int(i),) + tuple(np.round(c, 6))
    L = _GAIN.get(key)
    if L is None:
        A = jac(np.asarray(c, float), i)
        try:
            G = sla.solve_continuous_are(A.T, _C.T, CFG['q']*np.eye(4), np.array([[CFG['rho_r']]]))
            L = (G @ _C.T / CFG['rho_r']).ravel()
        except Exception:
            L = np.zeros(4)
        _GAIN[key] = L
    return L

def mode_sequence(rng, n):
    seq = np.empty(n, int); seq[0] = rng.integers(NM)
    for k in range(1, n): seq[k] = rng.choice(NM, p=PI[seq[k-1]])
    return seq

def make_noise(seed, steps):
    """Everything random for one run, drawn in a fixed order, so scenarios are paired by seed."""
    rng = np.random.default_rng(seed)
    nseg = int(math.ceil(CFG['T']/CFG['dwell'])) + 2
    modes = mode_sequence(rng, nseg)
    xi = rng.standard_normal((steps, 4)); nu = rng.standard_normal(steps)
    e0 = rng.standard_normal(4)*0.01
    bf = rng.random(steps); eta = rng.standard_normal(steps)*CFG['sig_eta']; U = rng.random()
    return modes, xi, nu, e0, bf, eta, U

def attack_signals(kind, t, U=0.0):
    """Sensor attack a(t), state-matched disturbance b(t); brute-force boost and timing shift flags."""
    t0, t1 = CFG['atk']; w = (t >= t0) & (t < t1)
    a = np.zeros_like(t); b = np.zeros_like(t); bfa = np.zeros_like(t); tsh = np.zeros_like(t)
    if kind == 'sinus':  a = np.where(w, 2.0*np.sin(10*t), 0.0)
    if kind == 'bias':   a = np.where(w, 2.0, 0.0)
    if kind == 'ramp':   a = np.where(w, 0.5*(t-t0), 0.0)
    if kind == 'matched':b = np.where(w, 2.0*np.sin(10*t), 0.0)
    if kind == 'square': a = np.where(w, 1.5*np.sign(np.sin(6*t)), 0.0)
    if kind == 'brute':  bfa = w.astype(float)
    if kind == 'timing': tsh = np.where(w, 1.0, 0.0)   # magnitude (1.5+0.5U) applied per run
    return a, b, bfa, tsh

def jac_batch(x, m):
    s, d, r, b = SIG[m], DEL[m], RR[m], BB[m]; x1, x2, x3, x4 = x.T
    J = np.zeros((len(m), 4, 4))
    J[:, 0, 0] = -s; J[:, 0, 1] = s
    J[:, 1, 0] = r - x4; J[:, 1, 1] = -d*x3; J[:, 1, 2] = -d*x2; J[:, 1, 3] = -x1
    J[:, 2, 1] = d; J[:, 2, 2] = -1
    J[:, 3, 0] = x2; J[:, 3, 1] = x1; J[:, 3, 3] = -b
    return J

def simulate(seeds, kind='nominal', tau_d=None, with_ekf=True, a_extra=None):
    """Batched simulation of N runs (one per seed). Returns per-step statistics, arrays (N, steps).
    eps: observer innovation y - xhat_1; chi2: EKF normalised innovation squared; rbf: leaky counter; rtemp: timing residual."""
    dt = CFG['dt']; steps = int(round(CFG['T']/dt)); N = len(seeds)
    tau_d = CFG['tau_d'] if tau_d is None else tau_d
    noises = [make_noise(s, steps) for s in seeds]
    modes = np.stack([n[0] for n in noises]); XI = np.stack([n[1] for n in noises], 1); NU = np.stack([n[2] for n in noises], 1)
    E0 = np.stack([n[3] for n in noises]); BF = np.stack([n[4] for n in noises], 1); ETA = np.stack([n[5] for n in noises], 1)
    Uu = np.array([n[6] for n in noises])
    tgrid = np.arange(steps)*dt
    a, b, bfa, tsh = attack_signals(kind, tgrid)
    dw = int(round(CFG['dwell']/dt)); dd = int(round(tau_d/dt))
    x = np.tile(np.array(CFG['x0']), (N, 1)); xh = x + E0; xe = xh.copy()
    P = np.tile(np.eye(4)*1e-4, (N, 1, 1)); I4 = np.eye(4)
    c = CFG['h']*np.round(xh/CFG['h']); L = np.zeros((N, 4))
    m_obs = modes[:, 0].copy(); need = np.ones(N, bool); ok = np.ones(N, bool); nrec = np.zeros(N, int)
    sw = np.sqrt(dt)*CFG['sigma_w']; Rm = CFG['sigma_v']**2; Qd = CFG['sigma_w']**2*dt*I4
    out = {k: np.zeros((N, steps), np.float32) for k in ('eps', 'x1', 'x1h', 'rbf', 'rtemp', 'chi2', 'eps_ekf')}
    out['mode'] = np.zeros((N, steps), np.int8)
    Nc = np.zeros(N); lam = CFG['lam_c']
    def rk4(fun, z, m, *extra):
        k1 = fun(z, m, *extra); k2 = fun(z + .5*dt*k1, m, *extra); k3 = fun(z + .5*dt*k2, m, *extra); k4 = fun(z + dt*k3, m, *extra)
        return z + dt/6*(k1 + 2*k2 + 2*k3 + k4)
    obs_f = lambda z, m, cc, LL, yy: P_batch(z, m, cc) + LL*(yy - z[:, 0])[:, None]
    for k in range(steps):
        seg = k//dw; m_true = modes[:, seg]; new_o = modes[:, max(0, k-dd)//dw]
        need |= (new_o != m_obs); m_obs = new_o
        reb = np.abs(xh - c).max(1) > CFG['recentre']*CFG['h']
        c = np.where(reb[:, None], CFG['h']*np.round(xh/CFG['h']), c); need |= reb; nrec += reb
        for j in np.flatnonzero(need & ok): L[j] = gain(m_obs[j], c[j])
        need[:] = False
        y = x[:, 0] + CFG['sigma_v']*NU[k] + a[k] + (0.0 if a_extra is None else a_extra[:, k])
        out['mode'][:, k] = m_obs
        eps = y - xh[:, 0]; out['eps'][:, k] = eps; out['x1'][:, k] = x[:, 0]; out['x1h'][:, k] = xh[:, 0]
        if with_ekf:                                        # extended Kalman filter on the exact model
            S = P[:, 0, 0] + Rm; ee = y - xe[:, 0]; out['chi2'][:, k] = ee**2/S; out['eps_ekf'][:, k] = ee
            K = P[:, :, 0]/S[:, None]; xe = xe + K*ee[:, None]
            P = P - K[:, :, None]*P[:, None, 0, :]
            F = I4 + dt*jac_batch(xe, m_true)
            P = F @ P @ F.transpose(0, 2, 1) + Qd; P = .5*(P + P.transpose(0, 2, 1))
            xe = rk4(f_batch, xe, m_true)
        xh = rk4(obs_f, xh, m_obs, c, L, y)
        x = rk4(f_batch, x, m_true) + sw*XI[k]
        if kind == 'matched': x[:, 0] += dt*b[k]
        fail = BF[k] < (CFG['rate_base'] + CFG['rate_atk']*bfa[k])*dt
        Nc = Nc*(1 - lam*dt) + fail; out['rbf'][:, k] = Nc
        out['rtemp'][:, k] = np.abs(ETA[k] + tsh[k]*(1.5 + 0.5*Uu))
        bad = (np.abs(x).max(1) > CFG['diverge']) | ~np.isfinite(x).all(1) | ~np.isfinite(xh).all(1) | ~np.isfinite(xe).all(1)
        if bad.any():
            ok &= ~bad; x[bad] = 0; xh[bad] = 0; xe[bad] = 0; P[bad] = I4*1e-4
    out['ok'] = ok; out['nrec'] = nrec; out['t'] = tgrid
    return out
# %% [markdown]
# ## Part 2 — Calibrated detectors, attacks and statistics
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score
SCEN = ['sinus', 'bias', 'ramp', 'matched', 'brute', 'timing']
DETS = ['Innovation', 'CUSUM(innov)', 'EKF chi2', 'CUSUM(EKF)', 'Counter', 'Timing']

def wilson(k, n, z=1.96):
    if n == 0: return (np.nan, np.nan)
    p = k/n; den = 1 + z*z/n; ctr = (p + z*z/(2*n))/den; half = z*np.sqrt(p*(1-p)/n + z*z/(4*n*n))/den
    return (max(0, ctr-half), min(1, ctr+half))

def cusum(z, k):
    g = np.zeros_like(z); acc = np.zeros(z.shape[0])
    for j in range(z.shape[1]):
        acc = np.maximum(0, acc + z[:, j] - k); g[:, j] = acc
    return g

def statistics(o, k_cusum=None):
    """Per-step statistic of each monitor (N, steps)."""
    st = {'Innovation': np.abs(o['eps']), 'EKF chi2': o['chi2'], 'Counter': o['rbf'], 'Timing': o['rtemp']}
    if k_cusum is not None:
        t = o['t']; m = t >= CFG['t_excl']
        for name, base in (('CUSUM(innov)', st['Innovation']), ('CUSUM(EKF)', st['EKF chi2'])):
            g = np.zeros_like(base); g[:, m] = cusum(base[:, m], k_cusum[name]); st[name] = g
    return st

def run_max(st, t, lo, hi):
    m = (t >= lo) & (t < hi); return st[:, m].max(1)

def calibrate(o, alpha=None):
    """Thresholds: (1-alpha) quantile of per-run maxima over attack-free calibration runs; CUSUM drift k from calibration."""
    alpha = CFG['alpha'] if alpha is None else alpha
    ok = o['ok']; t = o['t']; m = t >= CFG['t_excl']
    k = {'CUSUM(innov)': float(np.median(np.quantile(np.abs(o['eps'][ok][:, m]), .95, axis=1))),
         'CUSUM(EKF)': float(np.median(np.quantile(o['chi2'][ok][:, m], .95, axis=1)))}
    st = statistics(o, k); th = {}
    for d in DETS: th[d] = float(np.quantile(run_max(st[d], t, CFG['t_excl'], CFG['T']+1)[ok], 1-alpha, method='higher'))
    return th, k

def alarms(o, th, k, window):
    st = statistics(o, k); t = o['t']; lo, hi = window
    return {d: run_max(st[d], t, lo, hi) > th[d] for d in DETS}, st

def first_cross(stat, th, t, t0):
    m = t >= t0; idx = np.argmax(stat[:, m] > th, axis=1); hit = (stat[:, m] > th).any(1)
    return np.where(hit, t[m][idx] - t0, np.nan)

def evaluate(o_nom, o_att, th, k):
    """False alarms on nominal runs; detection rates and delays in the attack window per scenario."""
    res = {'FA': {}, 'DET': {}, 'DELAY': {}, 'n': {}}
    al, _ = alarms(o_nom, th, k, (CFG['t_excl'], CFG['T']+1)); ok = o_nom['ok']
    union_fa = np.zeros(ok.sum(), bool)
    for d in DETS:
        res['FA'][d] = (int(al[d][ok].sum()), int(ok.sum())); union_fa |= al[d][ok]
    res['FA']['Model-based OR'] = (int(union_fa.sum()), int(ok.sum()))
    for s in SCEN:
        o = o_att[s]; a, st = alarms(o, th, k, CFG['atk']); okk = o['ok']; u = np.zeros(okk.sum(), bool)
        res['n'][s] = int(okk.sum())
        for d in DETS:
            res['DET'][(d, s)] = (int(a[d][okk].sum()), int(okk.sum())); u |= a[d][okk]
        res['DET'][('Model-based OR', s)] = (int(u.sum()), int(okk.sum()))
        dl = np.nanmin(np.stack([first_cross(st[d], th[d], o['t'], CFG['atk'][0]) for d in DETS]), 0) if True else None
        res['DELAY'][s] = float(np.nanmedian(dl[okk])) if np.isfinite(dl[okk]).any() else float('nan')
    return res

def lyapunov(mode, T=100.0, trans=10.0, dts=5e-3, seed=0):
    """Benettin algorithm with QR re-orthonormalisation, fixed mode, deterministic dynamics."""
    s, d, r, b = MODES[mode]
    def F(x): return np.array([s*(x[1]-x[0]), -d*x[1]*x[2] + r*x[0] - x[0]*x[3], d*x[1]-x[2], -b*x[3] + x[0]*x[1]])
    def rk(x, Q):
        def G(z): return F(z[:4]), jac(z[:4], mode) @ z[4:].reshape(4, 4)
        def pack(z, dz, dQ): return np.concatenate([dz, dQ.ravel()])
        z = np.concatenate([x, Q.ravel()])
        def fz(z): f, dq = G(z); return np.concatenate([f, dq.ravel()])
        k1 = fz(z); k2 = fz(z + .5*dts*k1); k3 = fz(z + .5*dts*k2); k4 = fz(z + dts*k3)
        z = z + dts/6*(k1 + 2*k2 + 2*k3 + k4); return z[:4], z[4:].reshape(4, 4)
    x = np.array(CFG['x0']) + np.random.default_rng(seed).normal(0, .01, 4); Q = np.eye(4); sums = np.zeros(4); n = 0
    for k in range(int((T+trans)/dts)):
        x, Q = rk(x, Q); Q, R = np.linalg.qr(Q)
        if k*dts >= trans: sums += np.log(np.abs(np.diag(R))); n += 1
        if not np.isfinite(x).all() or np.abs(x).max() > 1e6: return np.full(4, np.nan)
    return sums/(n*dts)
# %% [markdown]
# ### Joint calibration of the OR, learning layer, sensitivity analyses
FIXED = {'Counter': CFG['S_max'], 'Timing': CFG['eps_temp']}   # analytic, conservative thresholds of the manuscript

def thresholds(o_cal, alpha):
    th, k = calibrate(o_cal, alpha); th.update(FIXED); return th, k

def joint_scale(o_cal, th, k, alpha):
    """Common factor s such that the OR 'max_d stat_d/theta_d > s' has false-alarm rate alpha on calibration runs."""
    st = statistics(o_cal, k); t = o_cal['t']; ok = o_cal['ok']
    mx = np.max([run_max(st[d], t, CFG['t_excl'], CFG['T']+1)/th[d] for d in DETS], 0)[ok]
    return float(np.quantile(mx, 1-alpha, method='higher'))

def or_alarm(o, th, k, s, window):
    st = statistics(o, k); t = o['t']
    return np.max([run_max(st[d], t, *window)/th[d] for d in DETS], 0) > s

def features(o, s0, kz, stride=1):
    """Causal, time-free features of the learning layer: z, sliding max (0.1 s), sliding mean (0.5 s), CUSUM(z), r_bf, r_temp."""
    z = np.abs(o['eps'])/s0; N, T = z.shape; dt = CFG['dt']; w1 = int(.1/dt); w2 = int(.5/dt)
    pad = np.concatenate([np.zeros((N, w1-1)), z], 1)
    smax = np.lib.stride_tricks.sliding_window_view(pad, w1, axis=1).max(-1)
    cs = np.cumsum(np.concatenate([np.zeros((N, 1)), z], 1), 1); idx = np.arange(1, T+1)
    lo = np.maximum(0, idx-w2); smean = (cs[:, idx] - cs[:, lo])/(idx-lo)
    cz = cusum(z, kz)
    F = np.stack([z, smax, smean, cz, o['rbf'], o['rtemp']], -1)
    return F[:, ::stride]

def train_learning_layer(o_cal, seeds=range(2000, 2010)):
    s0 = float(np.mean(np.abs(o_cal['eps'][o_cal['ok']][:, o_cal['t'] >= CFG['t_excl']])))
    zc = np.abs(o_cal['eps'][o_cal['ok']][:, o_cal['t'] >= CFG['t_excl']]) / s0
    kz = float(np.median(np.quantile(zc, .95, axis=1)))
    X, Y = [], []
    for kind in ['nominal'] + SCEN:
        o = simulate(list(seeds), kind, with_ekf=False); ok = o['ok']
        F = features(o, s0, kz)[ok]; t = o['t']; lab = (t >= CFG['atk'][0]) & (t < CFG['atk'][1]) & (kind != 'nominal')
        X.append(F[:, 5::5].reshape(-1, F.shape[-1])); Y.append(np.tile(lab[5::5], (F.shape[0], 1)).ravel())
    X = np.concatenate(X); Y = np.concatenate(Y)
    clf = HistGradientBoostingClassifier(max_iter=100, learning_rate=0.1, random_state=0).fit(X, Y)
    return clf, s0, kz, int(len(Y)), float(Y.mean())

def clf_score(clf, o, s0, kz):
    F = features(o, s0, kz); N, T, d = F.shape
    return clf.predict_proba(F.reshape(-1, d))[:, 1].reshape(N, T)

def model_checks():
    """Numerical checks of Lemma 1 (error identity) and Lemma 3 (observability determinant)."""
    rng = np.random.default_rng(0); err_id = 0.0; err_det = 0.0
    for i in range(NM):
        for _ in range(140):
            x = rng.uniform(-12, 12, 4); c = rng.uniform(-12, 12, 4); D = x - c
            lhs = f_batch(x[None], np.array([i])) - P_batch(x[None], np.array([i]), c[None])
            rhs = np.array([0, -DEL[i]*D[1]*D[2] - D[0]*D[3], 0, D[0]*D[1]])
            err_id = max(err_id, np.abs(lhs[0] - rhs).max())
            J = jac(x, i); Cm = _C; O = np.vstack([Cm @ np.linalg.matrix_power(J, p) for p in range(4)])
            err_det = max(err_det, abs(np.linalg.det(O) - (-SIG[i]**3*DEL[i]*x[0]*x[1]*(BB[i]-1)))/max(1, abs(np.linalg.det(O))))
    return dict(max_abs_error_identity=float(err_id), max_rel_error_det=float(err_det))
# %% [markdown]
# ### Run Part 2: calibration, attacks, sensitivity, learning layer (cached)
import pickle
os.makedirs('cache', exist_ok=True)
def part2_run(force=False):
    fn = 'cache/part2.pkl'
    if os.path.exists(fn) and not force: return pickle.load(open(fn, 'rb'))
    R = {}; t0 = time.time(); a = CFG['alpha']
    R['checks'] = model_checks()
    R['lyap'] = np.array([lyapunov(i) for i in range(NM)])
    cal = simulate(list(range(1100, 1300))); nom = simulate(list(range(40, 140)))
    att = {s: simulate(list(range(0, 40)), s) for s in SCEN}
    th, k = thresholds(cal, a); s_j = joint_scale(cal, th, k, a)
    R['div'] = dict(cal=int((~cal['ok']).sum()), nom=int((~nom['ok']).sum()), att={s: int((~att[s]['ok']).sum()) for s in SCEN})
    R['th'], R['k'], R['s_joint'] = th, k, s_j
    ev = evaluate(nom, att, th, k); R['eval'] = ev
    # joint OR
    okn = nom['ok']; R['FA_joint'] = (int(or_alarm(nom, th, k, s_j, (CFG['t_excl'], CFG['T']+1))[okn].sum()), int(okn.sum()))
    R['DET_joint'] = {s: (int(or_alarm(att[s], th, k, s_j, CFG['atk'])[att[s]['ok']].sum()), int(att[s]['ok'].sum())) for s in SCEN}
    # delay sensitivity (innovation threshold calibrated at tau_d = 0)
    R['delay'] = {}
    for td in (0.0, 0.01, 0.02, 0.05):
        o = simulate(list(range(40, 80)), 'nominal', tau_d=td); ok = o['ok']
        mx = run_max(np.abs(o['eps']), o['t'], CFG['t_excl'], CFG['T']+1)[ok]
        R['delay'][td] = (int((mx > th['Innovation']).sum()), int(ok.sum()))
    # calibration-size curve
    rng = np.random.default_rng(0); mxc = run_max(np.abs(cal['eps']), cal['t'], CFG['t_excl'], CFG['T']+1)[cal['ok']]
    mxn = run_max(np.abs(nom['eps']), nom['t'], CFG['t_excl'], CFG['T']+1)[nom['ok']]; R['calib_curve'] = {}
    for n in (6, 12, 20, 40, 80, 120, len(mxc)):
        fa = [float((mxn > np.quantile(rng.choice(mxc, n, replace=False), 1-a, method='higher')).mean()) for _ in range(200)] if n < len(mxc) else [float((mxn > np.quantile(mxc, 1-a, method='higher')).mean())]
        R['calib_curve'][n] = (float(np.median(fa)), float(np.quantile(fa, .05)), float(np.quantile(fa, .95)))
    # learning layer and hybrid
    clf, s0, kz, ntr, frac = train_learning_layer(cal); R['learn'] = dict(n_train=ntr, frac_attacked=frac)
    sc_cal = clf_score(clf, cal, s0, kz); tc = lambda al: float(np.quantile(run_max(sc_cal, cal['t'], CFG['t_excl'], CFG['T']+1)[cal['ok']], 1-al, method='higher'))
    th_h, k_h = thresholds(cal, a/2); s_h = joint_scale(cal, th_h, k_h, a/2); tc_a, tc_h = tc(a), tc(a/2)
    sc_nom = clf_score(clf, nom, s0, kz); okn = nom['ok']; win_all = (CFG['t_excl'], CFG['T']+1)
    cl_nom_a = run_max(sc_nom, nom['t'], *win_all) > tc_a; cl_nom_h = run_max(sc_nom, nom['t'], *win_all) > tc_h
    mod_nom = or_alarm(nom, th, k, s_j, win_all); mod_nom_h = or_alarm(nom, th_h, k_h, s_h, win_all)
    R['hyb_FA'] = dict(learn=(int(cl_nom_a[okn].sum()), int(okn.sum())), hyb_a=(int((cl_nom_a | mod_nom)[okn].sum()), int(okn.sum())), hyb_h=(int((cl_nom_h | mod_nom_h)[okn].sum()), int(okn.sum())))
    R['hyb'] = {}; R['auc'] = {}
    mx_nom = {'Innovation': run_max(np.abs(nom['eps']), nom['t'], *win_all), 'EKF chi2': run_max(nom['chi2'], nom['t'], *win_all), 'Learning': run_max(sc_nom, nom['t'], *win_all)}
    for s in SCEN:
        o = att[s]; ok = o['ok']; sc = clf_score(clf, o, s0, kz)
        cl_a = run_max(sc, o['t'], *CFG['atk']) > tc_a; cl_h = run_max(sc, o['t'], *CFG['atk']) > tc_h
        m_a = or_alarm(o, th, k, s_j, CFG['atk']); m_h = or_alarm(o, th_h, k_h, s_h, CFG['atk'])
        R['hyb'][s] = dict(model=(int(m_a[ok].sum()), int(ok.sum())), learn=(int(cl_a[ok].sum()), int(ok.sum())), hyb_a=(int((cl_a | m_a)[ok].sum()), int(ok.sum())), hyb_h=(int((cl_h | m_h)[ok].sum()), int(ok.sum())))
        R['auc'][s] = {}
        for nm_, v in (('Innovation', run_max(np.abs(o['eps']), o['t'], *CFG['atk'])), ('EKF chi2', run_max(o['chi2'], o['t'], *CFG['atk'])), ('Learning', run_max(sc, o['t'], *CFG['atk']))):
            yv = np.r_[v[ok], mx_nom[nm_][okn]]; lab = np.r_[np.ones(ok.sum()), np.zeros(okn.sum())]
            R['auc'][s][nm_] = float(roc_auc_score(lab, yv))
    # traces for figures
    R['gains'] = (len(_GAIN), int(sum(1 for v in _GAIN.values() if not np.any(v))))
    R['traces'] = {kd: {kk: simulate([0], kd)[kk][0] for kk in ('eps', 'x1', 'x1h', 'rbf', 'rtemp')} for kd in ('nominal', 'sinus')}
    R['traces']['t'] = cal['t']; R['runtime_s'] = time.time() - t0
    pickle.dump(R, open(fn, 'wb')); return R
# %% [markdown]
# ## Part 3 — Conversion of the observer into an AI model (neural surrogate, knowledge distillation)
# The teacher is the region-wise observer; the student is an MLP that receives the last W measurements
# (relative to the current one) and the active mode, and outputs the teacher's innovation.  It never sees an attack.
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler
W = 40
def windows(o):
    y = (o['eps'] + o['x1h']).astype(np.float32); N, T = y.shape
    pad = np.concatenate([np.repeat(y[:, :1], W-1, 1), y], 1)
    win = np.lib.stride_tricks.sliding_window_view(pad, W, axis=1)             # (N, T, W), oldest -> newest
    rel = win[:, :, :-1] - win[:, :, -1:]                                       # differences to the current sample
    oh = np.eye(NM, dtype=np.float32)[o['mode']]
    return np.concatenate([y[:, :, None], rel, oh], -1)                          # (N, T, 1 + (W-1) + NM)

def train_student(seeds=range(3000, 3080), hidden=(64, 64), max_iter=40, stride=3):
    o = simulate(list(seeds), with_ekf=False); ok = o['ok']
    X = windows(o)[ok][:, ::stride].reshape(-1, W + NM); Y = o['eps'][ok][:, ::stride].ravel()
    sc = StandardScaler().fit(X); ys = float(Y.std())
    net = MLPRegressor(hidden_layer_sizes=hidden, activation='relu', solver='adam', learning_rate_init=2e-3, batch_size=256, max_iter=max_iter, early_stopping=True,
                       validation_fraction=0.1, n_iter_no_change=6, random_state=0).fit(sc.transform(X), Y/ys)
    return net, sc, ys, int(len(Y))

def student_eps(model, o):
    net, sc, ys, _ = model; X = windows(o); N, T, d = X.shape
    return (net.predict(sc.transform(X.reshape(-1, d))).reshape(N, T)*ys).astype(np.float32)

def n_macs(net):
    sizes = [net.coefs_[0].shape[0]] + [w.shape[1] for w in net.coefs_]; return int(sum(a*b for a, b in zip(sizes[:-1], sizes[1:]))), int(sum(w.size for w in net.coefs_) + sum(b.size for b in net.intercepts_))

def teacher_macs():
    """Multiply-adds of one observer step (RK4 with 4 evaluations of the polynomial field, plus the innovation term and gain), excluding the Riccati solve."""
    per_eval = 4 + 6 + 2 + 3 + 6 + 4   # sigma(x2-x1); three polynomial products (2 mults + 1 each, shifts); linear terms; gain term L*(y-x1)
    return 4*(per_eval + 4) + 4*4 + 4

def random_attacks(n, seed, steps):
    """Generic sensor perturbations (sinusoid, bias, ramp; random parameters) used only to *query the teacher*; no attack label is used."""
    rng = np.random.default_rng(seed); t = np.arange(steps)*CFG['dt']; A = np.zeros((n, steps))
    for i in range(n):
        t0 = rng.uniform(.5, 2.0); t1 = t0 + rng.uniform(1.0, 2.5); w = (t >= t0) & (t < t1); kind = rng.integers(3)
        if kind == 0: A[i] = np.where(w, rng.uniform(.5, 3)*np.sin(rng.uniform(1, 30)*t + rng.uniform(0, 6.28)), 0)
        elif kind == 1: A[i] = np.where(w, rng.choice([-1, 1])*rng.uniform(.5, 3), 0)
        else: A[i] = np.where(w, rng.choice([-1, 1])*rng.uniform(.2, 1.5)*(t - t0), 0)
    return A

def train_student_aug(n_aug=80, seeds=range(3000, 3080), aug_seeds=range(4000, 4080), hidden=(64, 64), max_iter=40, stride=3):
    steps = int(round(CFG['T']/CFG['dt']))
    o1 = simulate(list(seeds), with_ekf=False); o2 = simulate(list(aug_seeds), with_ekf=False, a_extra=random_attacks(len(aug_seeds), 7, steps))
    X = np.concatenate([windows(o)[o['ok']][:, ::stride].reshape(-1, W+NM) for o in (o1, o2)])
    Y = np.concatenate([o['eps'][o['ok']][:, ::stride].ravel() for o in (o1, o2)])
    sc = StandardScaler().fit(X); ys = float(Y.std())
    net = MLPRegressor(hidden_layer_sizes=hidden, activation='relu', solver='adam', learning_rate_init=2e-3, batch_size=256, max_iter=max_iter, early_stopping=True,
                       validation_fraction=0.1, n_iter_no_change=6, random_state=0).fit(sc.transform(X), Y/ys)
    return net, sc, ys, int(len(Y))
# %% [markdown]
# ### Run Part 3: distil, calibrate and test the neural surrogates (cached)
SC3 = ['sinus', 'bias', 'ramp', 'matched', 'square']
def bench(model, n=3000):
    net = model[0]; rng = np.random.default_rng(0); x = rng.standard_normal(net.coefs_[0].shape[0])
    t0 = time.perf_counter()
    for _ in range(n):
        h = x
        for Wt, b in zip(net.coefs_[:-1], net.intercepts_[:-1]): h = np.maximum(h@Wt + b, 0)
        h@net.coefs_[-1] + net.intercepts_[-1]
    t_st = (time.perf_counter()-t0)/n*1e6
    xh = np.array([1., 2, 3, 4]); c = np.round(xh); L = np.array([100., 50, 20, 10]); i = 2
    def Pf(z): 
        s, d, r, b = MODES[i]; return np.array([s*(z[1]-z[0]), -d*(c[2]*z[1]+c[1]*z[2]-c[1]*c[2]) + r*z[0] - (c[3]*z[0]+c[0]*z[3]-c[0]*c[3]), d*z[1]-z[2], -b*z[3] + (c[1]*z[0]+c[0]*z[1]-c[0]*c[1])])
    t0 = time.perf_counter()
    for _ in range(n):
        g = lambda z: Pf(z) + L*(1.0 - z[0]); dt = CFG['dt']
        k1 = g(xh); k2 = g(xh+.5*dt*k1); k3 = g(xh+.5*dt*k2); k4 = g(xh+dt*k3); xh = xh + dt/6*(k1+2*k2+2*k3+k4)
    t_te = (time.perf_counter()-t0)/n*1e6
    return t_te, t_st

def part3_run(force=False):
    fn = 'cache/part3.pkl'
    if os.path.exists(fn) and not force: return pickle.load(open(fn, 'rb'))
    t0 = time.time(); a = CFG['alpha']; R = {}
    m1 = train_student(); m2 = train_student_aug(); R['train'] = dict(n_nom=m1[3], n_aug=m2[3], it_nom=int(m1[0].n_iter_), it_aug=int(m2[0].n_iter_))
    R['cost'] = dict(macs_student=n_macs(m1[0])[0], params_student=n_macs(m1[0])[1], macs_teacher=teacher_macs()); R['cost']['us_teacher'], R['cost']['us_student'] = bench(m2)
    cal = simulate(list(range(1100, 1300)), with_ekf=False); nom = simulate(list(range(40, 140)), with_ekf=False)
    att = {s: simulate(list(range(0, 40)), s, with_ekf=False) for s in SC3}
    src = {'Observer (teacher)': lambda o: o['eps'], 'Student, nominal data only': lambda o: student_eps(m1, o), 'Student, augmented distillation': lambda o: student_eps(m2, o)}
    R['fid'] = {}; R['res'] = {}
    for name, fe in src.items():
        ec = np.abs(fe(cal)); tt = cal['t']; mk = tt >= CFG['t_excl']; okc = cal['ok']
        kk = float(np.median(np.quantile(ec[okc][:, mk], .95, axis=1)))
        def stats(o):
            z = np.abs(fe(o)); g = np.zeros_like(z); g[:, mk] = cusum(z[:, mk], kk); return {'Innovation': z, 'CUSUM': g}
        sc = stats(cal); th = {d: float(np.quantile(run_max(sc[d], tt, CFG['t_excl'], CFG['T']+1)[okc], 1-a, method='higher')) for d in sc}
        sn = stats(nom); okn = nom['ok']; res = {'FA': {d: (int((run_max(sn[d], tt, CFG['t_excl'], CFG['T']+1)[okn] > th[d]).sum()), int(okn.sum())) for d in sn}, 'DET': {}}
        for s in SC3:
            o = att[s]; sa = stats(o); ok = o['ok']
            for d in sa: res['DET'][(d, s)] = (int((run_max(sa[d], o['t'], *CFG['atk'])[ok] > th[d]).sum()), int(ok.sum()))
            if name != 'Observer (teacher)':
                w = (o['t'] >= 1) & (o['t'] < 4); e_t = o['eps'][ok][:, w]; e_s = fe(o)[ok][:, w]
                R['fid'].setdefault(name, {})[s] = (float(np.sqrt(((e_t-e_s)**2).mean())), float(np.corrcoef(e_t.ravel(), e_s.ravel())[0, 1]))
        if name != 'Observer (teacher)':
            ok = nom['ok']; w = nom['t'] >= CFG['t_excl']; e_t = nom['eps'][ok][:, w]; e_s = fe(nom)[ok][:, w]
            R['fid'][name]['nominal'] = (float(np.sqrt(((e_t-e_s)**2).mean())), float(1 - ((e_t-e_s)**2).sum()/((e_t-e_t.mean())**2).sum()))
        R['res'][name] = res
    R['runtime_s'] = time.time() - t0; pickle.dump(R, open(fn, 'wb')); return R
# %% [markdown]
# ## Part 4 — Validation on a cloned public dataset (HAI 21.03, CC BY-SA 4.0)
# The dataset is cloned from GitHub (sparse checkout of one version).  Four control loops of the boiler process (P1) are used.
import subprocess, pandas as pd
HAI_DIR = os.environ.get('HAI_DIR', 'data/hai'); HAI_VER = 'hai-21.03'
CH = {'pressure':    ('P1_PIT01', ['P1_B2004', 'P1_PCV01D', 'P1_PCV01Z']),
      'level':       ('P1_LIT01', ['P1_B3004', 'P1_LCV01D', 'P1_LCV01Z']),
      'temperature': ('P1_TIT01', ['P1_B4002', 'P1_B4005']),
      'flow':        ('P1_FT03Z', ['P1_B3005', 'P1_FCV03D', 'P1_FCV03Z'])}
FILES = {'train': ['train1', 'train2'], 'calib': ['train3'], 'test': ['test1', 'test2', 'test3', 'test4', 'test5']}

def clone_hai():
    if os.path.isdir(os.path.join(HAI_DIR, HAI_VER)): return
    os.makedirs(os.path.dirname(HAI_DIR) or '.', exist_ok=True)
    subprocess.run(['git', 'clone', '--depth', '1', '--filter=blob:none', '--sparse', 'https://github.com/icsdataset/hai.git', HAI_DIR], check=True)
    subprocess.run(['git', '-C', HAI_DIR, 'sparse-checkout', 'set', HAI_VER], check=True)

def load_hai():
    fn = 'cache/hai_loops.pkl'
    if os.path.exists(fn): return pickle.load(open(fn, 'rb'))
    clone_hai(); tags = sorted({t for y, u in CH.values() for t in [y] + u}); D = {}
    for name in sum(FILES.values(), []):
        df = pd.read_csv(f'{HAI_DIR}/{HAI_VER}/{name}.csv.gz', usecols=['time'] + tags + (['attack', 'attack_P1', 'attack_P2', 'attack_P3'] if name.startswith('test') else []))
        D[name] = {'x': df[tags].to_numpy(np.float32), 'lab': df[['attack', 'attack_P1', 'attack_P2', 'attack_P3']].to_numpy(np.int8) if name.startswith('test') else None}
    D['tags'] = tags; pickle.dump(D, open(fn, 'wb')); return D
# %% [markdown]
# ### Identification: Markov-switching regimes, region-wise polynomial map, Riccati gain, neural surrogates
from sklearn.cluster import KMeans
KMODES = 3; BLOCK = 300; WARM = 30

def poly_feats(s):
    """[1, s_i, s_i s_j (i<=j)] for s of shape (..., d)."""
    d = s.shape[-1]; cols = [np.ones(s.shape[:-1] + (1,)), s]
    for i in range(d):
        for j in range(i, d): cols.append((s[..., i]*s[..., j])[..., None])
    return np.concatenate(cols, -1)

class Loop:
    """One control loop: standardisation, regimes, and the four one-step maps (linear, region-wise polynomial, NN distilled, NN direct)."""
    def __init__(self, name, y, U):
        self.name = name; self.mu = np.r_[y.mean(), U.mean(0)]; self.sd = np.r_[y.std(), U.std(0)] + 1e-9
    def z(self, y, U): return (np.concatenate([y[..., None], U], -1) - self.mu)/self.sd
    def fit(self, y, U, seed=0):
        Z = self.z(y, U); n = len(y)-1; X, T = Z[:-1], Z[1:, 0]
        self.km = KMeans(KMODES, n_init=5, random_state=seed).fit(Z[::7, 1:]); M = self.mode(Z[..., 1:])
        self.M_tr = M[:-1]; self.Pi = np.array([[np.sum((M[:-1] == i) & (M[1:] == j)) for j in range(KMODES)] for i in range(KMODES)], float)
        self.Pi = self.Pi/np.maximum(self.Pi.sum(1, keepdims=True), 1)
        phi = poly_feats(X); self.Wp = np.zeros((KMODES, phi.shape[1])); self.res_var = np.zeros(KMODES)
        for m in range(KMODES):
            idx = M[:-1] == m; A = phi[idx]; self.Wp[m] = np.linalg.solve(A.T@A + 1e-3*idx.sum()*np.eye(A.shape[1]), A.T@T[idx])
            self.res_var[m] = np.var(T[idx] - A@self.Wp[m])
        A = np.c_[np.ones(n), X]; self.Wl = np.linalg.solve(A.T@A + 1e-3*n*np.eye(A.shape[1]), A.T@T); self.res_var_lin = np.var(T - A@self.Wl)
        rng_ = Z.max(0) - Z.min(0); self.lo, self.hi = Z.min(0) - .05*rng_, Z.max(0) + .05*rng_      # validity region of the identified maps
        self.X, self.T, self.M = X, T, M[:-1]; return self
    def mode(self, Zu):
        c = self.km.cluster_centers_; return np.argmin(((Zu[..., None, :] - c)**2).sum(-1), -1)
    # one-step maps, all in standardised units; xh:(nb,), Zu:(nb,m) standardised inputs, M:(nb,)
    def F_lin(self, xh, Zu, M): return self.Wl[0] + xh*self.Wl[1] + Zu@self.Wl[2:]
    def F_poly(self, xh, Zu, M): return np.einsum('nf,nf->n', poly_feats(np.concatenate([xh[:, None], Zu], -1)), self.Wp[M])
    def _nn(self, net, xh, Zu, M):
        h = np.concatenate([xh[:, None], Zu, np.eye(KMODES)[M]], -1)
        for W_, b_ in zip(net.coefs_[:-1], net.intercepts_[:-1]): h = np.maximum(h@W_ + b_, 0)
        return (h@net.coefs_[-1] + net.intercepts_[-1]).ravel()
    def F_nn_direct(self, xh, Zu, M): return self._nn(self.net_direct, xh, Zu, M)
    def F_nn_dist(self, xh, Zu, M): return self._nn(self.net_dist, xh, Zu, M)
    def train_nets(self, hidden=(32, 32), max_iter=30, stride=3, seed=0):
        rng = np.random.default_rng(seed); X, T, M = self.X[::stride], self.T[::stride], self.M[::stride]
        mk = lambda: MLPRegressor(hidden_layer_sizes=hidden, activation='relu', solver='adam', learning_rate_init=2e-3, batch_size=256, max_iter=max_iter, early_stopping=True, n_iter_no_change=5, random_state=seed)
        Xin = np.c_[X, np.eye(KMODES)[M]]; self.net_direct = mk().fit(Xin, T)
        # distillation: teacher labels on inputs whose measured-state coordinate is perturbed (estimate errors), no attack information
        Xa = np.concatenate([X, X + np.c_[rng.normal(0, .5, len(X)), np.zeros((len(X), X.shape[1]-1))], X + np.c_[rng.normal(0, 1.5, len(X)), np.zeros((len(X), X.shape[1]-1))]])
        Ma = np.tile(M, 3); Ya = self.F_poly(Xa[:, 0], Xa[:, 1:], Ma); self.net_dist = mk().fit(np.c_[Xa, np.eye(KMODES)[Ma]], Ya); return self
    def slopes(self, F):
        """Mean local slope dF/dxh in each regime (finite differences) used by the scalar Riccati equation."""
        e = 1e-2; a = np.zeros(KMODES)
        for m in range(KMODES):
            idx = np.flatnonzero(self.M == m)[::50]; X = self.X[idx]; Mm = self.M[idx]
            a[m] = np.mean((F(X[:, 0]+e, X[:, 1:], Mm) - F(X[:, 0]-e, X[:, 1:], Mm))/(2*e)) if len(idx) else 0.0
        return a
    @staticmethod
    def kalman_gain(a, Q, R):
        P = Q
        for _ in range(500): P = a*a*(P - P*P/(P + R)) + Q
        return a*P/(P + R), P

def observe(loop, F, K, y, U, M):
    """Region-wise observer x_{t+1} = F(x_t, u_t) + K_m (y_t - x_t), run on nb blocks in parallel.  y:(nb,T) standardised; returns innovations (nb,T)."""
    nb, T = y.shape; xh = y[:, 0].copy(); inn = np.zeros_like(y)
    for t in range(T):
        inn[:, t] = y[:, t] - xh
        xc = np.clip(xh, loop.lo[0], loop.hi[0]); uc = np.clip(U[:, t], loop.lo[1:], loop.hi[1:])      # stay inside the validity region
        xh = np.clip(F(xc, uc, M[:, t]) + K[M[:, t]]*(y[:, t] - xh), loop.lo[0], loop.hi[0])
    return inn

def blocks(arr, B=BLOCK):
    n = (len(arr)//B)*B; return arr[:n].reshape(-1, B, *arr.shape[1:])
# %% [markdown]
# ### Calibration on held-out normal data, then event-level testing on the labelled attacks
from scipy.ndimage import binary_dilation
MODELS = ['Envelope', 'Linear', 'Region-wise polynomial', 'Student (distilled)', 'Student (direct)']

def episodes(lab, gap=60):
    v = lab.astype(int); ch = np.flatnonzero(np.diff(np.r_[0, v, 0]) != 0); ev = list(zip(ch[::2], ch[1::2]))
    out = []
    for s, e in ev:
        if out and s - out[-1][1] <= gap: out[-1][1] = e
        else: out.append([s, e])
    return out

def prep(loops, D, idx, name):
    out = {}
    for c, (yt, ut) in CH.items():
        x = D[name]['x']; y = x[:, idx[yt]].astype(np.float64); U = x[:, [idx[t] for t in ut]].astype(np.float64)
        Z = loops[c].z(y, U); out[c] = (Z[:, 0], Z[:, 1:], loops[c].mode(Z[:, 1:]))
    return out

def map_of(L, model):
    return {'Envelope': lambda xh, Zu, M: np.zeros_like(xh), 'Linear': L.F_lin, 'Region-wise polynomial': L.F_poly, 'Student (distilled)': L.F_nn_dist, 'Student (direct)': L.F_nn_direct}[model]

def design_gains(L, model, cal_blocks):
    """Scalar Riccati gain per regime; the measurement-to-process noise ratio rho is chosen so that the predicted innovation variance matches the one observed on held-out normal data."""
    F = map_of(L, model)
    if model == 'Envelope': return np.zeros(KMODES), None
    a = np.clip(L.slopes(F), 0, .999); idx = np.arange(0, len(L.M), 5); X = L.X[idx]; M = L.M[idx]
    Q = np.array([np.var((L.T[idx] - F(X[:, 0], X[:, 1:], M))[M == m]) if (M == m).any() else 1e-6 for m in range(KMODES)]) + 1e-9
    y, Zu, Mb = cal_blocks; best = None
    for rho in (0.01, 0.1, 1.0, 10.0, 100.0):
        K = np.zeros(KMODES); pred = np.zeros(KMODES)
        for m in range(KMODES): K[m], P = Loop.kalman_gain(a[m], Q[m], rho*Q[m]); pred[m] = P + rho*Q[m]
        inn = observe(L, F, K, y, Zu, Mb)[:, WARM:]; share = np.array([(Mb[:, WARM:] == m).mean() for m in range(KMODES)])
        crit = abs(np.log(inn.var()/np.sum(share*pred)))
        if best is None or crit < best[0]: best = (crit, rho, K.copy())
    return best[2], best[1]

def run_monitors(innov, sig, k, th, s_scale=None):
    """innovation (nb,T) -> per-block max of normalised innovation and CUSUM over t >= WARM."""
    z = np.abs(innov)/sig; g = np.zeros_like(z); g[:, WARM:] = cusum(z[:, WARM:], k)
    return z, g

def hai_run(force=False):
    fn = 'cache/hai_results.pkl'
    if os.path.exists(fn) and not force: return pickle.load(open(fn, 'rb'))
    t0 = time.time(); a = CFG['alpha']; D = load_hai(); tags = D['tags']; idx = {t: i for i, t in enumerate(tags)}; R = {'models': MODELS}
    # --- identification on train1+train2
    loops = {}
    for c, (yt, ut) in CH.items():
        g = lambda nm: (D[nm]['x'][:, idx[yt]].astype(np.float64), D[nm]['x'][:, [idx[t] for t in ut]].astype(np.float64))
        y = np.concatenate([g('train1')[0], g('train2')[0]]); U = np.concatenate([g('train1')[1], g('train2')[1]])
        loops[c] = Loop(c, y, U).fit(y, U).train_nets()
    R['ident'] = {c: dict(modes_share=(np.bincount(L.M, minlength=KMODES)/len(L.M)).tolist(), Pi_diag=np.diag(L.Pi).tolist(),
                          r2_lin=float(1 - L.res_var_lin/np.var(L.T)), r2_poly=float(1 - np.sum([L.res_var[m]*np.mean(L.M == m) for m in range(KMODES)])/np.var(L.T))) for c, L in loops.items()}
    cal = prep(loops, D, idx, 'train3'); R['n_rows'] = {n: int(len(D[n]['x'])) for n in sum(FILES.values(), [])}
    cb = {c: (blocks(cal[c][0]), blocks(cal[c][1]), blocks(cal[c][2])) for c in CH}
    # --- gains and calibration thresholds (per model, loop)
    G = {}; TH = {}; R['rho'] = {}
    for mdl in MODELS:
        for c, L in loops.items():
            K, rho = design_gains(L, mdl, tuple(x[::4] for x in cb[c])); G[(mdl, c)] = K; R['rho'][(mdl, c)] = rho
            inn = observe(L, map_of(L, mdl), K, *cb[c]); sig = float(inn[:, WARM:].std()); z = np.abs(inn)/sig
            k = float(np.median(np.quantile(z[:, WARM:], .95, axis=1))); g = np.zeros_like(z); g[:, WARM:] = cusum(z[:, WARM:], k)
            TH[(mdl, c)] = dict(sig=sig, k=k, th_i=float(np.quantile(z[:, WARM:].max(1), 1-a, method='higher')), th_c=float(np.quantile(g[:, WARM:].max(1), 1-a, method='higher')),
                                mi=z[:, WARM:].max(1), mc=g[:, WARM:].max(1))
        mx = np.max([np.maximum(TH[(mdl, c)]['mi']/TH[(mdl, c)]['th_i'], TH[(mdl, c)]['mc']/TH[(mdl, c)]['th_c']) for c in CH], 0)
        for c in CH: TH[(mdl, c)]['s'] = float(np.quantile(mx, 1-a, method='higher'))
    R['n_cal_blocks'] = int(cb['pressure'][0].shape[0])
    def monitor(mdl, c, y, Zu, M):
        L = loops[c]; inn = observe(L, map_of(L, mdl), G[(mdl, c)], y, Zu, M); T_ = TH[(mdl, c)]; z = np.abs(inn)/T_['sig']
        g = np.zeros_like(z); g[:, WARM:] = cusum(z[:, WARM:], T_['k']); return np.maximum(z/T_['th_i'], g/T_['th_c'])    # normalised monitor, alarm if > s
    # --- nominal test blocks (no label of any process, 60 s guard)
    nomb = {m: [] for m in MODELS}; ev_rows = []; R['events'] = []
    for name in FILES['test']:
        P_ = prep(loops, D, idx, name); lab = D[name]['lab']; busy = binary_dilation(lab[:, 0] > 0, iterations=60)
        free = np.flatnonzero(~busy); segs = np.split(free, np.flatnonzero(np.diff(free) > 1)+1)
        for sg in segs:
            if len(sg) >= BLOCK:
                sl = slice(sg[0], sg[0] + (len(sg)//BLOCK)*BLOCK)
                for mdl in MODELS:
                    s_ = TH[(mdl, 'pressure')]['s']; v = np.max([monitor(mdl, c, blocks(P_[c][0][sl]), blocks(P_[c][1][sl]), blocks(P_[c][2][sl]))[:, WARM:].max(1) for c in CH], 0)
                    nomb[mdl].append(v)
        for (s, e) in episodes(lab[:, 1]):
            lo = max(0, s-120); hi = min(len(lab), e+45); w = slice(lo, hi)
            row = dict(file=name, start=int(s), dur=int(e-s), other=int(lab[lo:hi, 2:].any()), alarm={}, delay={}, pre={}, loops={}, mx_in={}, mx_pre={})
            for mdl in MODELS:
                s_ = TH[(mdl, 'pressure')]['s']; mons = {c: monitor(mdl, c, P_[c][0][w][None], P_[c][1][w][None], P_[c][2][w][None])[0] for c in CH}
                m_all = np.max(np.stack(list(mons.values())), 0); ts = np.arange(lo, hi)
                inside = (ts >= s) & (ts < e + 15); pre = (ts >= lo + WARM) & (ts < s)
                row['mx_in'][mdl] = float(m_all[inside].max()); row['mx_pre'][mdl] = float(m_all[pre].max()) if pre.any() else 0.0
                hit = np.flatnonzero((m_all > s_) & inside); row['alarm'][mdl] = bool(len(hit)); row['pre'][mdl] = bool(((m_all > s_) & pre).any())
                row['delay'][mdl] = float(ts[hit[0]] - s) if len(hit) else None
                row['loops'][mdl] = [c for c in CH if ((mons[c] > s_) & inside).any()]
            R['events'].append(row)
    R['nom_max'] = {m: np.concatenate(nomb[m]) for m in MODELS}; R['s'] = {m: TH[(m, 'pressure')]['s'] for m in MODELS}
    R['FA_test'] = {m: (int((R['nom_max'][m] > R['s'][m]).sum()), int(len(R['nom_max'][m]))) for m in MODELS}
    R['th'] = {f'{m}|{c}': {k: v for k, v in TH[(m, c)].items() if k not in ('mi', 'mc')} for m in MODELS for c in CH}
    R['cost'] = {'macs_poly': int(sum(poly_feats(np.zeros((1, 1+len(CH[c][1])))).shape[-1] for c in CH)), 'macs_nn': int(sum(sum(w.size for w in L.net_dist.coefs_) for L in loops.values())),
                 'params_nn': int(sum(sum(w.size for w in L.net_dist.coefs_) + sum(b.size for b in L.net_dist.intercepts_) for L in loops.values()))}
    # fidelity of the distilled student to its teacher (one-step map), held-out calibration data
    R['fid'] = {}
    for c, L in loops.items():
        y, Zu, Mb = cal[c]; xt, ut = y[:-1:5], Zu[:-1:5]; mt = Mb[:-1:5]
        tp = L.F_poly(xt, ut, mt); sd_ = L.F_nn_dist(xt, ut, mt); dr = L.F_nn_direct(xt, ut, mt)
        R['fid'][c] = dict(rmse_dist=float(np.sqrt(np.mean((tp - sd_)**2))), rmse_direct_vs_teacher=float(np.sqrt(np.mean((tp - dr)**2))), sd_teacher=float(tp.std()))
    R['runtime_s'] = time.time() - t0; pickle.dump(R, open(fn, 'wb')); return R

def hai_summary(R):
    """Event-level metrics: calibrated operating point, threshold-free AUC (episode maxima vs nominal-block maxima), operating point at 5 % empirical FA, and the subset without overlap with other-process attacks."""
    ev = R['events']; out = {}
    subsets = {'all': [e for e in ev], 'P1-only': [e for e in ev if not e['other']]}
    for m in R['models']:
        nm = R['nom_max'][m]; s = R['s'][m]; thr5 = float(np.quantile(nm, .95, method='higher')); o = {'FA': R['FA_test'][m], 'thr5': thr5}
        for sub, es in subsets.items():
            mi = np.array([e['mx_in'][m] for e in es]); det = int((mi > s).sum()); det5 = int((mi > thr5).sum())
            auc = float(np.mean([(v > nm).mean() + .5*(v == nm).mean() for v in mi]))
            dl = [e['delay'][m] for e in es if e['delay'][m] is not None]
            o[sub] = dict(n=len(es), detected=det, detected_at5=det5, auc=auc, median_delay=float(np.median(dl)) if dl else None, pre=int(sum(e['pre'][m] for e in es)))
        out[m] = o
    return out
# %% [markdown]
# ## Part 5 — Export: figures, LaTeX tables and numeric macros (nothing is typed by hand)
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
plt.rcParams.update({'font.size': 8, 'axes.grid': True, 'grid.alpha': .25, 'figure.dpi': 110, 'savefig.bbox': 'tight'})
os.makedirs('figures', exist_ok=True); os.makedirs('results', exist_ok=True)
MAC = {}
def mac(name, val): MAC[name] = str(val)
def f2(x, d=2): return f'{x:.{d}f}'
def kn(t): return f'{t[0]}/{t[1]}'
def rate(t): return f'{t[0]/t[1]:.2f}' if t[1] else 'n/a'
SCN_L = {'sinus': 'Sinusoid', 'bias': 'Bias', 'ramp': 'Ramp', 'matched': 'State-matched', 'brute': 'Brute force', 'timing': 'Timing', 'square': 'Square wave'}
DET_L = {'Innovation': 'Innovation $|r_1|$', 'CUSUM(innov)': 'CUSUM$(r_1)$', 'EKF chi2': 'EKF $\\chi^2$', 'CUSUM(EKF)': 'CUSUM(EKF)', 'Counter': 'Counter $r_{bf}$', 'Timing': 'Timing $r_{temp}$', 'Model-based OR': 'OR (per-monitor $\\alpha$)'}

def _js(o):
    if isinstance(o, dict): return {('|'.join(map(str, k)) if isinstance(k, tuple) else str(k)): _js(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)): return [_js(v) for v in o]
    if isinstance(o, np.ndarray): return o.tolist()
    if isinstance(o, (np.floating, np.integer)): return o.item()
    return o

def export_all():
    R2, R3, R4 = part2_run(), part3_run(), hai_run(); S4 = hai_summary(R4); ev = R2['eval']
    # ---- macros: Part 1 and 2
    mac('nGainCells', f"{R2['gains'][0]:,}".replace(',', '\\,')); mac('nGainFail', R2['gains'][1])
    mac('chkIdent', f"{R2['checks']['max_abs_error_identity']:.1e}"); mac('chkDet', f"{R2['checks']['max_rel_error_det']:.1e}")
    mac('lyapMax', f2(np.nanmax(R2['lyap']), 2)); mac('lyapMinFirst', f2(np.nanmin(R2['lyap'][:, 0]), 2)); mac('lyapMaxFirst', f2(np.nanmax(R2['lyap'][:, 0]), 2))
    mac('divCal', f"{R2['div']['cal']}/200"); mac('divNom', f"{R2['div']['nom']}/100"); mac('divMatched', f"{R2['div']['att']['matched']}/40")
    mac('thInnov', f2(R2['th']['Innovation'], 3)); mac('sJoint', f2(R2['s_joint'], 3))
    for d in DETS: mac('fa' + d.replace('(', '').replace(')', '').replace(' ', '').replace('chi2', 'Chi'), kn(ev['FA'][d]))
    mac('faOrUnion', kn(ev['FA']['Model-based OR'])); mac('faJoint', kn(R2['FA_joint']))
    lo, hi = wilson(*R2['FA_joint']); mac('faJointCI', f'{lo:.2f}--{hi:.2f}')
    for s in SCEN:
        mac('detJoint' + s.capitalize(), kn(R2['DET_joint'][s])); mac('detInnov' + s.capitalize(), kn(ev['DET'][('Innovation', s)])); mac('detCusum' + s.capitalize(), kn(ev['DET'][('CUSUM(innov)', s)])); mac('detEkf' + s.capitalize(), kn(ev['DET'][('EKF chi2', s)]))
        mac('delay' + s.capitalize(), f2(ev['DELAY'][s], 3) if np.isfinite(ev['DELAY'][s]) else 'n/a')
    for td, v in R2['delay'].items(): mac('faDelay' + {0.0: 'Zero', 0.01: 'Ten', 0.02: 'Twenty', 0.05: 'Fifty'}[td], kn(v)); mac('rateDelay' + {0.0: 'Zero', 0.01: 'Ten', 0.02: 'Twenty', 0.05: 'Fifty'}[td], rate(v))
    cc = R2['calib_curve']; ks = sorted(cc); mac('calSmallN', ks[0]); mac('calSmallMed', f2(cc[ks[0]][0])); mac('calSmallLo', f2(cc[ks[0]][1])); mac('calSmallHi', f2(cc[ks[0]][2])); mac('calBigN', ks[-1]); mac('calBigMed', f2(cc[ks[-1]][0]))
    mac('learnN', f"{R2['learn']['n_train']:,}".replace(',', '\\,')); mac('learnFrac', f"{100*R2['learn']['frac_attacked']:.1f}")
    for k_, v in R2['hyb_FA'].items(): mac('hybFA' + k_.replace('_', '').capitalize(), kn(v))
    for s in SCEN:
        for k_, v in R2['hyb'][s].items(): mac('hyb' + k_.replace('_', '').capitalize() + s.capitalize(), kn(v))
        for k_, v in R2['auc'][s].items(): mac('auc' + k_.replace(' ', '').replace('chi2', 'Chi') + s.capitalize(), f2(v, 2))
    # ---- macros: Part 3
    c3 = R3['cost']; mac('macsStudent', f"{c3['macs_student']:,}".replace(',', '\\,')); mac('macsTeacher', c3['macs_teacher']); mac('macsRatio', f"{c3['macs_student']/c3['macs_teacher']:.0f}")
    mac('usTeacher', f2(c3['us_teacher'], 0)); mac('usStudent', f2(c3['us_student'], 0)); mac('paramsStudent', f"{c3['params_student']:,}".replace(',', '\\,'))
    mac('trainNomN', f"{R3['train']['n_nom']:,}".replace(',', '\\,')); mac('trainAugN', f"{R3['train']['n_aug']:,}".replace(',', '\\,'))
    for name, tag in (('Student, nominal data only', 'Nom'), ('Student, augmented distillation', 'Aug')):
        for k_, v in R3['fid'][name].items(): mac(f'fid{tag}Rmse' + k_.capitalize(), f2(v[0], 3)); mac(f'fid{tag}Corr' + k_.capitalize(), f2(v[1], 2))
        for s in SC3:
            for d in ('Innovation', 'CUSUM'): mac(f'st{tag}{d}' + s.capitalize(), kn(R3['res'][name]['DET'][(d, s)]))
        mac(f'st{tag}FA', kn(R3['res'][name]['FA']['Innovation']))
    for s in SC3:
        for d in ('Innovation', 'CUSUM'): mac(f'te{d}' + s.capitalize(), kn(R3['res']['Observer (teacher)']['DET'][(d, s)]))
    mac('teFA', kn(R3['res']['Observer (teacher)']['FA']['Innovation']))
    # ---- macros: Part 4 (HAI)
    tag4 = {'Envelope': 'Env', 'Linear': 'Lin', 'Region-wise polynomial': 'Poly', 'Student (distilled)': 'Dist', 'Student (direct)': 'Direct'}
    mac('haiRowsTrain', f"{R4['n_rows']['train1'] + R4['n_rows']['train2']:,}".replace(',', '\\,')); mac('haiRowsCal', f"{R4['n_rows']['train3']:,}".replace(',', '\\,')); mac('haiCalBlocks', R4['n_cal_blocks'])
    mac('haiEpisodes', S4['Linear']['all']['n']); mac('haiEpisodesP', S4['Linear']['P1-only']['n']); mac('haiNomBlocks', R4['FA_test']['Linear'][1])
    for m, t in tag4.items():
        o = S4[m]; mac('haiFA' + t, kn(o['FA'])); mac('haiFARate' + t, f"{100*o['FA'][0]/o['FA'][1]:.1f}")
        for sub, sx in (('all', 'All'), ('P1-only', 'P')):
            mac(f'haiDet{sx}' + t, o[sub]['detected']); mac(f'haiAuc{sx}' + t, f2(o[sub]['auc'], 2)); mac(f'haiDetAtFive{sx}' + t, o[sub]['detected_at5'])
            mac(f'haiDelay{sx}' + t, f2(o[sub]['median_delay'], 0) if o[sub]['median_delay'] is not None else 'n/a'); mac(f'haiPre{sx}' + t, o[sub]['pre'])
    fid = R4['fid']; mac('haiFidMax', f2(max(v['rmse_dist']/v['sd_teacher'] for v in fid.values()), 3)); mac('haiFidMin', f2(min(v['rmse_dist']/v['sd_teacher'] for v in fid.values()), 3))
    mac('haiParamsNN', f"{R4['cost']['params_nn']:,}".replace(',', '\\,'))
    open('results/macros.tex', 'w').write('\n'.join(f'\\newcommand{{\\{k}}}{{{v}}}' for k, v in sorted(MAC.items())) + '\n')
    # ---- tables
    T = []
    def tab(fn, header, rows, colfmt):
        s = '\\begin{tabular}{' + colfmt + '}\n\\toprule\n' + header + ' \\\\\n\\midrule\n' + ' \\\\\n'.join(rows) + ' \\\\\n\\bottomrule\n\\end{tabular}\n'; open(f'results/{fn}.tex', 'w').write(s)
    tab('tab_modes', 'Mode & $\\sigma_i$ & $\\delta_i$ & $r_i$ & $b_i$', [f'{i+1} & {MODES[i,0]:g} & {MODES[i,1]:g} & {MODES[i,2]:g} & {MODES[i,3]:g}' for i in range(NM)], 'lcccc')
    tab('tab_lyap', 'Mode & $\\lambda_1$ & $\\lambda_2$ & $\\lambda_3$ & $\\lambda_4$', [f'{i+1} & ' + ' & '.join(f'{v:.2f}' for v in R2['lyap'][i]) for i in range(NM)], 'lcccc')
    rows = []
    for d in DETS + ['Model-based OR']:
        fa = ev['FA'][d] if d in ev['FA'] else ev['FA']['Model-based OR']
        rows.append(DET_L[d] + f' & {rate(fa)} & ' + ' & '.join(rate(ev['DET'][(d, s)]) for s in SCEN))
    rows.append('OR (joint $\\alpha$) & ' + rate(R2['FA_joint']) + ' & ' + ' & '.join(rate(R2['DET_joint'][s]) for s in SCEN))
    tab('tab_detect', 'Detector & FA & ' + ' & '.join(SCN_L[s] for s in SCEN), rows, 'l' + 'c'*7)
    rows = [f'{SCN_L[s]} & {kn(R2["hyb"][s]["model"])} & {kn(R2["hyb"][s]["learn"])} & {kn(R2["hyb"][s]["hyb_a"])} & {kn(R2["hyb"][s]["hyb_h"])} & {R2["auc"][s]["Innovation"]:.2f} / {R2["auc"][s]["EKF chi2"]:.2f} / {R2["auc"][s]["Learning"]:.2f}' for s in SCEN]
    rows.append(f'Nominal (false alarms) & {kn(R2["FA_joint"])} & {kn(R2["hyb_FA"]["learn"])} & {kn(R2["hyb_FA"]["hyb_a"])} & {kn(R2["hyb_FA"]["hyb_h"])} & --')
    tab('tab_hybrid', 'Scenario & Model OR & Learning & Hybrid $\\alpha$ & Hybrid $\\alpha/2$ & AUC (inn./EKF/learn.)', rows, 'lccccc')
    rows = []
    for name, lab_ in (('Observer (teacher)', 'Observer (teacher)'), ('Student, nominal data only', 'Student, nominal only'), ('Student, augmented distillation', 'Student, augmented')):
        r = R3['res'][name]; rows.append(lab_ + f' & {rate(r["FA"]["Innovation"])} & ' + ' & '.join(f'{rate(r["DET"][("Innovation", s)])}' for s in SC3))
    tab('tab_student', 'Monitor (innovation) & FA & ' + ' & '.join(SCN_L[s] for s in SC3), rows, 'l' + 'c'*6)
    rows = [f'{c.capitalize()} & {R4["ident"][c]["Pi_diag"][0]:.3f}/{R4["ident"][c]["Pi_diag"][1]:.3f}/{R4["ident"][c]["Pi_diag"][2]:.3f} & {R4["ident"][c]["r2_lin"]:.3f} & {R4["ident"][c]["r2_poly"]:.3f} & {R4["fid"][c]["rmse_dist"]/R4["fid"][c]["sd_teacher"]:.3f}' for c in CH]
    tab('tab_haiident', 'Loop & Regime persistence $\\pi_{ii}$ & $R^2$ linear & $R^2$ polynomial & Student RMSE / $\\sigma$', rows, 'lcccc')
    rows = [f'{m} & {rate(S4[m]["FA"])} & {S4[m]["all"]["detected"]}/{S4[m]["all"]["n"]} & {S4[m]["P1-only"]["detected"]}/{S4[m]["P1-only"]["n"]} & {S4[m]["all"]["auc"]:.2f} & {S4[m]["all"]["median_delay"]:.0f}' for m in R4['models']]
    tab('tab_hai', 'Model & FA (blocks) & Episodes (all) & Episodes (P1 only) & AUC & Median delay (s)', rows, 'lccccc')
    # ---- figures
    t = R2['traces']['t']; fig, ax = plt.subplots(2, 2, figsize=(7, 3.6), sharex=True)
    for j, kd in enumerate(('nominal', 'sinus')):
        tr = R2['traces'][kd]; ax[0, j].plot(t, tr['x1'], lw=.9, label='$x_1$'); ax[0, j].plot(t, tr['x1h'], '--', lw=.9, label='$\\hat x_1$')
        ax[1, j].plot(t, np.abs(tr['eps']), lw=.5, color='g'); ax[1, j].axhline(R2['th']['Innovation'], color='r', ls='--', lw=.9, label='threshold')
        for a_ in ax[:, j]: a_.axvspan(*CFG['atk'], color='orange', alpha=.12)
        ax[0, j].set_title(('Nominal run' if kd == 'nominal' else 'Sinusoidal sensor attack')); ax[1, j].set_xlabel('time (s)')
    ax[0, 0].set_ylabel('state'); ax[1, 0].set_ylabel('$|r_1|$'); ax[0, 0].legend(frameon=False); ax[1, 1].legend(frameon=False); fig.savefig('figures/fig_traces.pdf'); plt.close(fig)
    fig, a_ = plt.subplots(figsize=(3.4, 2.2)); w = .38; xs = np.arange(NM)
    a_.bar(xs - w/2, R2['lyap'][:, 0], w, label='$\\lambda_1$'); a_.bar(xs + w/2, R2['lyap'][:, 1], w, label='$\\lambda_2$'); a_.set_xticks(xs, [str(i+1) for i in xs]); a_.set_xlabel('mode'); a_.set_ylabel('exponent (s$^{-1}$)'); a_.legend(frameon=False); fig.savefig('figures/fig_lyap.pdf'); plt.close(fig)
    rowsn = DETS + ['Model-based OR']; Mx = np.array([[ev['DET'][(d, s)][0]/max(1, ev['DET'][(d, s)][1]) for s in SCEN] for d in rowsn] + [[R2['DET_joint'][s][0]/max(1, R2['DET_joint'][s][1]) for s in SCEN]])
    labs = [d.replace('chi2', '$\\chi^2$') for d in rowsn] + ['OR (joint)']; fig, a_ = plt.subplots(figsize=(5.2, 2.8)); im = a_.imshow(Mx, cmap='Blues', vmin=0, vmax=1, aspect='auto'); a_.grid(False)
    a_.set_xticks(range(6), [SCN_L[s] for s in SCEN], rotation=20); a_.set_yticks(range(len(labs)), labs)
    for i in range(Mx.shape[0]):
        for j in range(6): a_.text(j, i, f'{Mx[i, j]:.2f}', ha='center', va='center', color='w' if Mx[i, j] > .5 else 'k', fontsize=7)
    fig.colorbar(im, label='detection rate'); fig.savefig('figures/fig_detect.pdf'); plt.close(fig)
    fig, ax = plt.subplots(1, 2, figsize=(7, 2.3)); td = list(R2['delay']); ax[0].plot(td, [R2['delay'][k][0]/R2['delay'][k][1] for k in td], 's-'); ax[0].axhline(CFG['alpha'], color='r', ls='--'); ax[0].set_xlabel('mode identification delay $\\tau_d$ (s)'); ax[0].set_ylabel('false-alarm rate')
    ks = sorted(R2['calib_curve']); ax[1].plot(ks, [R2['calib_curve'][k][0] for k in ks], 'o-'); ax[1].fill_between(ks, [R2['calib_curve'][k][1] for k in ks], [R2['calib_curve'][k][2] for k in ks], alpha=.2); ax[1].axhline(CFG['alpha'], color='r', ls='--'); ax[1].set_xscale('log'); ax[1].set_xlabel('calibration runs'); ax[1].set_ylabel('realised false-alarm rate'); fig.savefig('figures/fig_sensitivity.pdf'); plt.close(fig)
    # student vs teacher traces
    m2 = train_student_aug(); fig, ax = plt.subplots(1, 2, figsize=(7, 2.3), sharey=False)
    for j, kd in enumerate(('sinus', 'square')):
        o = simulate([0], kd, with_ekf=False); es = student_eps(m2, o)[0]; tt = o['t']; msk = (tt > .8) & (tt < 2.2)
        ax[j].plot(tt[msk], o['eps'][0][msk], lw=.8, label='observer'); ax[j].plot(tt[msk], es[msk], lw=.8, label='student'); ax[j].set_title(SCN_L[kd] + ' attack'); ax[j].set_xlabel('time (s)')
    ax[0].set_ylabel('innovation'); ax[0].legend(frameon=False); fig.savefig('figures/fig_student.pdf'); plt.close(fig)
    fig, a_ = plt.subplots(figsize=(3.6, 2.8)); sty = {'Envelope': ':', 'Linear': '--', 'Region-wise polynomial': '-', 'Student (distilled)': '-.', 'Student (direct)': (0, (1, 1))}
    for m in R4['models']:
        nm = R4['nom_max'][m]; mi = np.array([e['mx_in'][m] for e in R4['events']]); thr = np.unique(np.r_[nm, mi]); thr = thr[::max(1, len(thr)//300)]
        a_.plot([(nm > h).mean() for h in thr], [(mi > h).mean() for h in thr], ls=sty[m], lw=1.1, label=m)
    a_.plot([0, 1], [0, 1], color='grey', lw=.6); a_.set_xlabel('false-alarm rate (nominal test blocks)'); a_.set_ylabel('episodes detected'); a_.set_xlim(0, .5); a_.legend(frameon=False, fontsize=6); fig.savefig('figures/fig_hai_roc.pdf'); plt.close(fig)
    json.dump(_js({'part2': {k: v for k, v in R2.items() if k != 'traces'}, 'part3': R3, 'part4': {'summary': S4, 'fid': R4['fid'], 'ident': R4['ident'], 'FA_test': R4['FA_test']}}), open('results/results.json', 'w'), indent=1)
    return MAC


# %% [markdown]
# ## Command-line entry point
if __name__ == '__main__':
    import sys, shutil
    if '--force' in sys.argv and os.path.isdir('cache'): shutil.rmtree('cache')
    MAC = export_all()
    print(f'Done: {len(MAC)} numeric macros written to results/macros.tex; figures in figures/; tables in results/.')
