import warnings

import numpy as np
from scipy.sparse import dia_matrix
from tqdm import TqdmWarning

from qm_sim.temporal_solver.crank_nicolson import CrankNicolson
from qm_sim.temporal_solver.leapfrog import Leapfrog
from qm_sim.temporal_solver.scipy_solvers import RungeKutta45


def _assert_no_tqdm_warnings(fn):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        result = fn()
    tqdm_warnings = [w for w in caught if issubclass(w.category, TqdmWarning)]
    assert (
        not tqdm_warnings
    ), f"Unexpected TqdmWarning(s): {[str(w.message) for w in tqdm_warnings]}"
    return result


def test_tqdm_progress_clamps_out_of_range_and_backtracking():
    H = np.array([[1.0, -1j], [-1j, 1.0]], dtype=np.complex128)
    solver = RungeKutta45(lambda _t: H, (2,))

    def run():
        with solver.tqdm(1.0, 2.0, enable=True) as pbar:
            pbar.mininterval = 0
            pbar.progress(0.5)  # before t_start
            assert pbar.n == 0.0
            pbar.progress(1.5)
            assert np.isclose(pbar.n, 0.5)
            pbar.progress(1.2)  # backtracking adaptive step
            assert np.isclose(pbar.n, 0.5)
            pbar.progress(2.5)  # overshoot past t_end
            assert np.isclose(pbar.n, 1.0)
            pbar.refresh()

    _assert_no_tqdm_warnings(run)


def test_scipy_solver_nonzero_t0_no_tqdm_warning():
    H = np.array([[1.0, -1j], [-1j, 1.0]], dtype=np.complex128)
    v0 = np.array([1.0, 0.0], dtype=np.complex128)
    solver = RungeKutta45(lambda _t: H, (2,))

    t, psi = _assert_no_tqdm_warnings(
        lambda: solver.iterate(v0, 1.0, 2.0, 0.1, 0.1, verbose=True)
    )
    assert len(t) > 0
    assert psi.shape[0] == len(t)


def test_crank_nicolson_overshoot_dt_no_tqdm_warning():
    H_dia = dia_matrix(np.array([[1.0, -1j], [-1j, 1.0]], dtype=np.complex128))
    v0 = np.array([1.0, 0.0], dtype=np.complex128)
    solver = CrankNicolson(lambda _t: H_dia, (2,))

    t, psi = _assert_no_tqdm_warnings(
        lambda: solver.iterate(v0, 0.0, 1.0, 0.3, 0.3, verbose=True)
    )
    assert len(t) > 0
    assert psi.shape[0] == len(t)


def test_leapfrog_overshoot_dt_no_tqdm_warning():
    H = np.array([[1.0, -1j], [-1j, 1.0]], dtype=np.complex128)
    v0 = np.array([1.0, 0.0], dtype=np.complex128)
    solver = Leapfrog(lambda _t: H, (2,))

    t, psi = _assert_no_tqdm_warnings(
        lambda: solver.iterate(v0, 0.0, 1.0, 0.4, 0.4, verbose=True)
    )
    assert len(t) > 0
    assert psi.shape[0] == len(t)


def test_crank_nicolson_femtosecond_steps_no_tqdm_warning():
    H_dia = dia_matrix(np.array([[1.0, -1j], [-1j, 1.0]], dtype=np.complex128))
    v0 = np.array([1.0, 0.0], dtype=np.complex128)
    solver = CrankNicolson(lambda _t: H_dia, (2,))

    _assert_no_tqdm_warnings(
        lambda: solver.iterate(v0, 0.0, 10e-15, 1e-17, 1e-15, verbose=True)
    )
