import networkx as nx
import numpy as np
import pytest

from pyising import MissingHamiltonianError, NotExecutedError, Simulation, SpinGlass


def vertex_cover_house():
    sg = SpinGlass()
    sg.fromGraph(nx.house_graph(), 'covering')
    return sg


def test_requires_hamiltonian_and_execution():
    sim = Simulation()
    with pytest.raises(MissingHamiltonianError):
        sim.initialize(SpinGlass())
    with pytest.raises(MissingHamiltonianError):
        sim.execute()
    sim.initialize(vertex_cover_house(), num_steps=5)
    with pytest.raises(NotExecutedError):
        sim.results()


def test_invalid_parameters():
    sim = Simulation()
    with pytest.raises(ValueError):
        sim.initialize(vertex_cover_house(), num_steps=0)
    with pytest.raises(ValueError):
        sim.initialize(vertex_cover_house(), total_time=0)


@pytest.mark.parametrize('num_steps', [1, 7, 60])
def test_evolution_is_unitary(num_steps):
    sim = Simulation()
    sim.initialize(vertex_cover_house(), num_steps=num_steps, total_time=5.0)
    sim.execute(store_states=True)
    res = sim.results()
    assert len(res['simulation_data']) == num_steps
    assert len(res['spectral_gaps']) == num_steps
    for state in res['simulation_data']:
        assert np.linalg.norm(state) == pytest.approx(1.0)
    assert res['probabilities'].sum() == pytest.approx(1.0)


def test_only_final_state_kept_by_default():
    sim = Simulation()
    sim.initialize(vertex_cover_house(), num_steps=10)
    sim.execute(compute_gaps=False)
    res = sim.results()
    assert len(res['simulation_data']) == 1
    assert res['spectral_gaps'] == []
    assert res['final_state'] is res['simulation_data'][-1]


def test_matches_exact_evolution():
    """Trotterised evolution agrees with dense matrix exponentials on a tiny system."""
    from scipy.linalg import expm

    sg = SpinGlass()
    sg.fromGraph(nx.path_graph(3), 'covering')
    steps, total = 400, 4.0
    sim = Simulation()
    sim.initialize(sg, num_steps=steps, total_time=total)
    sim.execute(compute_gaps=False)

    target = sg.hamiltonian.to_matrix()
    transverse = sim.transverse_hamiltonian.toarray()
    state = np.full(8, 1 / np.sqrt(8), dtype=complex)
    dt = total / steps
    for step in range(steps):
        s = (step + 0.5) / steps
        state = expm(-1j * dt * ((1 - s) * transverse + s * target)) @ state
    overlap = abs(np.vdot(state, sim.results()['final_state']))
    assert overlap == pytest.approx(1.0, abs=1e-3)


def test_slow_anneal_finds_ground_states():
    sg = vertex_cover_house()
    _, ground = sg.ground_states()
    sim = Simulation()
    sim.initialize(sg, num_steps=400, total_time=40.0)
    sim.execute(compute_gaps=False)
    res = sim.results()
    success = sum(res['probabilities'][int(bits[::-1], 2)] for bits in ground)
    assert success > 0.9
    assert res['ground_probability'] == pytest.approx(success)


def test_spectral_gap_values():
    sg = SpinGlass()
    sg.fromSet({'num_variables': 2, 'clauses': [[(0, False)], [(1, True)]]}, 'sat')
    sim = Simulation()
    sim.initialize(sg, num_steps=20)
    sim.execute()
    gaps = sim.results()['spectral_gaps']
    assert all(g > 0 for g in gaps)
    # final Hamiltonian: unique ground state at energy 0, first excited at 1
    assert gaps[-1] == pytest.approx(1.0)


def test_sparse_gap_path_agrees_with_dense(monkeypatch):
    import pyising.simulation as module

    sg = SpinGlass()
    sg.fromGraph(nx.petersen_graph(), 'covering')
    sim = Simulation()
    sim.initialize(sg, num_steps=4)
    sparse_gap = sim._gap(0.5)
    monkeypatch.setattr(module, '_DENSE_GAP_QUBITS', 10)
    assert sim._gap(0.5) == pytest.approx(sparse_gap, abs=1e-5)


def test_gap_skips_levels_that_merge_into_the_ground_manifold():
    sg = SpinGlass()
    sg.fromSet([1, 2, 3], 'partition')  # two mirror-image solutions
    sim = Simulation()
    sim.initialize(sg, num_steps=10)
    sim.execute()
    gaps = sim.results()['spectral_gaps']
    assert min(gaps) > 0.1
    assert gaps[-1] == pytest.approx(4.0)  # next level: sums differ by 2


def test_gap_every():
    sim = Simulation()
    sim.initialize(vertex_cover_house(), num_steps=10)
    sim.execute(gap_every=5)
    res = sim.results()
    assert res['gap_s_values'] == [0.5, 1.0]
    assert len(res['spectral_gaps']) == 2
    with pytest.raises(ValueError):
        sim.execute(gap_every=0)
