"""Every formulation is checked by exhaustive enumeration on small instances:
the set of ground states (restricted to the problem variables) must equal the
set of optimal solutions found by an independent brute-force search."""

from itertools import combinations, permutations, product

import networkx as nx
import numpy as np
import pytest

from pyising import (
    InvalidGraphError,
    InvalidParameterError,
    InvalidProblemError,
    InvalidSetError,
    SpinGlass,
)


def ground(sg):
    """Ground energy and ground states projected onto the problem variables."""
    energy, states = sg.ground_states()
    k = sg.problem_info['num_variables']
    return energy, {tuple(int(c) for c in s[:k]) for s in states}


def brute(n, cost):
    """All minimisers of cost over {0,1}^n; cost returns None when infeasible."""
    best, argmin = None, set()
    for bits in product((0, 1), repeat=n):
        value = cost(bits)
        if value is None:
            continue
        if best is None or value < best - 1e-9:
            best, argmin = value, {bits}
        elif abs(value - best) <= 1e-9:
            argmin.add(bits)
    return best, argmin


def assert_matches(sg, n, cost):
    _, expected = brute(n, cost)
    assert expected, "test instance has no feasible solution"
    _, found = ground(sg)
    assert found == expected


def one_hot_rows(bits, rows, cols):
    """Decode a rows x cols one-hot matrix; None if any row is not one-hot."""
    out = []
    for r in range(rows):
        ones = [c for c in range(cols) if bits[r * cols + c]]
        if len(ones) != 1:
            return None
        out.append(ones[0])
    return out


# ---------------------------------------------------------------- conventions

def test_variable_i_is_qubit_i():
    sg = SpinGlass()
    sg.fromGraph(nx.path_graph(3), 'covering')
    energies = sg.energies()
    dense = np.real(np.diag(sg.hamiltonian.to_matrix()))
    assert np.allclose(energies, dense)
    # only vertex 1 selected covers both edges: x = (0, 1, 0) -> index 0b010
    assert sg.bitstring(np.argmin(energies)) == '010'
    assert sg.energy('010') == pytest.approx(energies[0b010])


def test_energy_equals_cost():
    sg = SpinGlass()
    sg.fromSet([4, 5, 6, 7, 8], 'partition')
    for bits in product((0, 1), repeat=5):
        diff = sum(v if b else -v for v, b in zip([4, 5, 6, 7, 8], bits))
        assert sg.energy(bits) == pytest.approx(diff ** 2)


# ------------------------------------------------------------- set problems

def test_number_partition():
    S = [1, 2, 3, 4, 5, 6, 7, 8]
    sg = SpinGlass()
    sg.fromSet(S, 'partition')
    assert_matches(sg, len(S), lambda b: abs(sum(v if x else -v for v, x in zip(S, b))))
    assert ground(sg)[0] == pytest.approx(0)


def test_number_partition_allows_duplicates_and_tuples():
    sg = SpinGlass()
    sg.fromSet((3, 3, 2, 2, 2), 'partition')
    assert ground(sg)[0] == pytest.approx(0)


EXACT_COVER = {'universe': [1, 2, 3, 4, 5, 6, 7],
               'subsets': [[1, 4, 7], [1, 4], [4, 5, 7], [3, 5, 6], [2, 3, 6, 7], [2, 7]]}


def sat_cost(inst):
    def cost(b):
        ok = all(any((b[v] == 1) != neg for v, neg in clause) for clause in inst['clauses'])
        return 0 if ok else None
    return cost


@pytest.mark.parametrize('inst', [
    {'num_variables': 2, 'clauses': [[(0, False)], [(1, True)]]},
    {'num_variables': 2, 'clauses': [[(0, False), (1, False)], [(0, True), (1, False)],
                                     [(0, False), (1, True)]]},
    {'num_variables': 4, 'clauses': [[(0, False), (1, False), (2, True)],
                                     [(0, True), (2, False), (3, False)],
                                     [(1, False), (2, False), (3, True)],
                                     [(0, False), (1, True), (3, False)]]},
    # every 3-literal clause except the one ruling out x = (1, 0, 1)
    {'num_variables': 3, 'clauses': [[(0, a), (1, b), (2, c)]
                                     for a, b, c in product((False, True), repeat=3)
                                     if (a, b, c) != (True, False, True)]},
    {'num_variables': 2, 'clauses': [[(0, False), (0, True), (1, False)], [(1, True), (0, False)]]},
])
def test_sat(inst):
    sg = SpinGlass()
    sg.fromSet(inst, 'sat')
    assert_matches(sg, inst['num_variables'], sat_cost(inst))
    assert ground(sg)[0] == pytest.approx(0)


def test_sat_counts_violated_clauses_when_unsatisfiable():
    inst = {'num_variables': 1, 'clauses': [[(0, False)], [(0, True)]]}
    sg = SpinGlass()
    sg.fromSet(inst, 'sat')
    assert ground(sg)[0] == pytest.approx(1)


# ----------------------------------------------------------- graph problems

def tri_tail():
    return nx.Graph([(0, 1), (1, 2), (0, 2), (2, 3), (3, 4)])


@pytest.mark.parametrize('G', [nx.house_graph(), nx.star_graph(4), nx.petersen_graph()])
def test_vertex_cover(G):
    nodes = list(G.nodes())
    sg = SpinGlass()
    sg.fromGraph(G, 'covering')

    def cost(b):
        chosen = dict(zip(nodes, b))
        return sum(b) if all(chosen[u] or chosen[v] for u, v in G.edges()) else None

    assert_matches(sg, len(nodes), cost)


def tour_from(bits, n):
    """Tour (vertex index per position) from x[v, p] at v * n + p, or None."""
    positions = one_hot_rows(bits, n, n)
    if positions is None or len(set(positions)) != n:
        return None
    tour = [None] * n
    for v, p in enumerate(positions):
        tour[p] = v
    return tour


def theta_graph():
    # two triangles sharing an edge plus a pendant path: cycle basis is not enough here
    return nx.Graph([(0, 1), (1, 2), (2, 0), (1, 3), (3, 2), (3, 4)])


def bowtie_digraph():
    return nx.DiGraph([(0, 1), (1, 2), (2, 0), (2, 3), (3, 4), (4, 2)])


def weighted(G, weights):
    for (u, v), w in zip(G.edges(), weights):
        G[u][v]['weight'] = w
    return G


# --------------------------------------------------------------------- BILP

# ----------------------------------------------------------------- schedule

# --------------------------------------------------------------- validation

