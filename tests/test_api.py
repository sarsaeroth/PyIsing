import networkx as nx
import numpy as np
import pytest

from pyising import InvalidParameterError, InvalidProblemError, Simulation, SpinGlass


def test_solve_and_decode_vertex_cover():
    sg = SpinGlass()
    sg.from_graph(nx.star_graph(3), 'covering')
    result = sg.solve()
    assert result['energy'] == pytest.approx(1)
    assert result['solution'] == [0]
    assert result['num_optimal'] == 1
    assert sg.decode(result['bitstring']) == [0]
    assert sg.decode(0b0001) == [0]
    assert sg.decode([0, 1, 1, 1]) == [1, 2, 3]


def test_decode_shapes():
    sg = SpinGlass()
    sg.fromGraph(nx.cycle_graph(4), 'coloring', k=2)
    colours = sg.solve()['solution']
    assert set(colours) == {0, 1, 2, 3} and colours[0] != colours[1]
    assert sg.decode('0' * 8) == {0: None, 1: None, 2: None, 3: None}

    labelled = nx.relabel_nodes(nx.cycle_graph(4), dict(enumerate('abcd')))
    sg.fromGraph(labelled, 'hamiltonian')
    tour = sg.solve()['solution']
    assert sorted(tour) == list('abcd')
    assert all(labelled.has_edge(tour[i], tour[(i + 1) % 4]) for i in range(4))

    sg.fromGraph(labelled, 'minimal_maximal_matching')
    assert all(labelled.has_edge(*e) for e in sg.solve()['solution'])

    sg.fromFactoring(15, 2, 3)
    assert sg.solve()['solution'] == (3, 5)

    sg.fromSet({'weights': [2, 3, 4, 5], 'values': [3, 4, 5, 6], 'capacity': 7}, 'knapsack')
    assert sg.solve()['solution'] in ([0, 3], [1, 2])


def test_decode_validation():
    sg = SpinGlass()
    with pytest.raises(InvalidProblemError):
        sg.decode('01')
    sg.fromGraph(nx.path_graph(3), 'covering')
    with pytest.raises(InvalidParameterError):
        sg.decode('01')


def test_gap_is_nan_when_too_many_optima():
    sg = SpinGlass()
    sg.fromIsing([0.0] * 7, {})  # 128 degenerate ground states
    sim = Simulation()
    sim.initialize(sg, num_steps=4)
    sim.execute()
    res = sim.results()
    assert all(np.isnan(g) for g in res['spectral_gaps'])
    assert res['ground_probability'] == pytest.approx(1.0)
