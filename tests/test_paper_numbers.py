"""Checks that the package reproduces numbers reported in the manuscript (4410 training runs, 5 inputs).

The Gaussian-process test fits on 4410 runs (about 4 min); set H2SURROGATE_SLOW=1 to run it.
"""
import os
import numpy as np, pandas as pd, pytest
from h2surrogate import SurrogateSet, optimise, station_estimate, load_city, FEATS

DATA = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'data')


@pytest.fixture(scope='module')
def M():
    return SurrogateSet(fit_gp=False)


@pytest.fixture(scope='module')
def test_runs(M):
    return pd.concat([M.val, M.conf], ignore_index=True)       # sets A, B, C: 1373 runs at a soak temperature of 25 degC


def rmse(y, p):
    return float(np.sqrt(np.mean((np.asarray(p) - np.asarray(y)) ** 2)))


def test_data_sizes(M, test_runs):
    assert len(M.train) == 4410 and len(test_runs) == 1373
    assert int((test_runs.T_peak > 85).sum()) == 702


def test_independent_temperature(M, test_runs):
    p = M.svr_T.predict(test_runs[FEATS].values)
    assert rmse(test_runs.T_peak, p) == pytest.approx(0.082, abs=0.005)       # Table 7: SVR
    assert float(np.max(np.abs(p - test_runs.T_peak))) == pytest.approx(0.44, abs=0.05)


def test_independent_soc(M, test_runs):
    # the MLP depends on its random initialisation (0.29-0.55 in the paper's seed study); only a loose bound is checked
    assert rmse(test_runs.SOC_safe, M.mlp_S.predict(test_runs[FEATS].values)) < 1.0


def test_compliance(M, test_runs):
    p = M.svr_T.predict(test_runs[FEATS].values); y = test_runs.T_peak
    assert int(((p <= 85 - 2) & (y > 85)).sum()) == 0                          # Table 10: no unsafe approval at a 2 degC margin
    assert int(((p > 85 - 2) & (y <= 85)).sum()) == pytest.approx(41, abs=2)  # refusals of compliant fills


@pytest.mark.skipif(not os.environ.get('H2SURROGATE_SLOW'), reason='fits a Gaussian process on 4410 runs (about 4 min)')
def test_gp(test_runs):
    G = SurrogateSet(fit_gp=True)
    assert rmse(test_runs.T_peak, G.gp_T.predict(test_runs[FEATS].values)) == pytest.approx(0.029, abs=0.01)   # Sec. 3.11


def test_setpoint_on_25c_tank(M):
    s = optimise(M, 3, 20, 2.0, 240.0, 'carnot', T_soak=25.0); assert (s['Tpre'], s['rate']) == (16.0, 17.5)      # SP01


def test_setpoint_soaked_in_ambient(M):
    s = optimise(M, 4, 35, 2.0, 240.0, 'carnot'); assert (s['Tpre'], s['rate']) == (-25.0, 17.5)                 # V09


def test_verification_runs_V01_V14(M):
    v = pd.read_csv(os.path.join(DATA, 'verification_V01_V14.csv'))
    assert len(v) == 14 and (v.P_end > 69.99).all()
    for _, r in v.iterrows():
        p = M.predict(int(r.tank), r.T_amb, r.T_pre, r.rate, T_soak=r.T_soak)['T_peak_svr']
        assert abs(p - r.T_peak) < 0.8, r.run                                  # Table 12: largest error 0.67 degC (V10)


def test_station_riyadh(M):
    res = station_estimate(M, load_city('Riyadh'), 4, 100.0, (6, 22), 0.074, 'carnot')
    assert res['kWh_per_kg_S0'] == pytest.approx(0.233, abs=0.003)             # Table 15/16
    assert res['kWh_per_kg_S2'] == pytest.approx(0.131, abs=0.003)
    assert res['MWh_yr_S2'] == pytest.approx(4.78, abs=0.05)
