"""Fast smoke tests (about 20 s, no dataset download).  Run with:  pytest -q"""
import os, sys, importlib
import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)


@pytest.fixture(scope="module")
def P(tmp_path_factory):
    cwd = os.getcwd(); os.chdir(tmp_path_factory.mktemp("work"))      # the module creates figures/ results/ cache/ in the cwd
    try:
        yield importlib.import_module("pipeline")
    finally:
        os.chdir(cwd)


def test_error_identity_and_determinant(P):
    c = P.model_checks()
    assert c["max_abs_error_identity"] < 1e-9
    assert c["max_rel_error_det"] < 1e-9


def test_riccati_gain_is_finite_at_origin_cell(P):
    L = P.gain(0, np.zeros(4))
    assert L.shape == (4,) and np.isfinite(L).all() and np.abs(L).max() > 0


def test_polynomial_features_shape(P):
    assert P.poly_feats(np.zeros((5, 4))).shape == (5, 1 + 4 + 10)


def test_simulation_is_deterministic_and_finite(P):
    a = P.simulate([7, 8], with_ekf=False); b = P.simulate([7, 8], with_ekf=False)
    assert a["eps"].shape == (2, 2500)
    assert np.array_equal(a["eps"], b["eps"])
    assert np.isfinite(a["eps"][a["ok"]]).all()


def test_calibrated_innovation_detects_sinusoidal_attack(P):
    cal = P.simulate(list(range(1100, 1140)), with_ekf=False)
    th, k = P.thresholds(cal, 0.05)
    att = P.simulate(list(range(0, 12)), "sinus", with_ekf=False)
    alarm, _ = P.alarms(att, th, k, P.CFG["atk"])
    ok = att["ok"]
    assert ok.sum() >= 8 and alarm["Innovation"][ok].mean() >= 0.9


def test_wilson_interval_contains_estimate(P):
    lo, hi = P.wilson(3, 91)
    assert lo < 3 / 91 < hi
