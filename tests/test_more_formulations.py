"""Brute-force checks for the Lucas fill-outs, the polynomial-size encodings and
the problems beyond Lucas. Same method as test_formulations.py."""

from itertools import combinations, permutations, product

import networkx as nx
import numpy as np
import pytest

from pyising import InvalidParameterError, SpinGlass
from test_formulations import (
    assert_matches,
    bowtie_digraph,
    brute,
    ground,
    one_hot_rows,
    theta_graph,
    tour_from,
    tri_tail,
    weighted,
)


def derived_ground(sg, decode):
    """Ground energy and the set of decoded solutions over all ground states."""
    energy, states = sg.ground_states()
    return energy, {decode([int(c) for c in s]) for s in states}


def diamond():
    return nx.Graph([(0, 1), (1, 2), (2, 3), (3, 0), (0, 2)])


# ------------------------------------------------------------ Lucas fill-outs

@pytest.mark.parametrize('G', [nx.petersen_graph(), tri_tail(), nx.cycle_graph(5)])
def test_independent_set(G):
    nodes = list(G.nodes())
    sg = SpinGlass()
    sg.fromGraph(G, 'independent_set')

    def cost(b):
        chosen = dict(zip(nodes, b))
        return -sum(b) if not any(chosen[u] and chosen[v] for u, v in G.edges()) else None

    assert_matches(sg, len(nodes), cost)


@pytest.mark.parametrize('G', [nx.path_graph(4), nx.star_graph(2),
                               nx.DiGraph([(0, 1), (1, 2), (0, 2)])])
def test_hamiltonian_path(G):
    n = G.number_of_nodes()
    nodes = list(G.nodes())
    sg = SpinGlass()
    sg.fromGraph(G, 'hamiltonian_path')

    def cost(b):
        tour = tour_from(b, n)
        if tour is None:
            return None
        ok = all(G.has_edge(nodes[tour[i]], nodes[tour[i + 1]]) for i in range(n - 1))
        return 0 if ok else None

    assert_matches(sg, n * n, cost)
    assert ground(sg)[0] == pytest.approx(0)


def test_hamiltonian_path_absent():
    sg = SpinGlass()
    sg.fromGraph(nx.star_graph(3), 'hamiltonian_path')
    assert ground(sg)[0] > 0


@pytest.mark.parametrize('G,K,expected', [(nx.cycle_graph(5), 3, 3), (nx.cycle_graph(4), 3, 2),
                                          (tri_tail(), 3, 3)])
def test_chromatic_number(G, K, expected):
    n = G.number_of_nodes()
    sg = SpinGlass()
    sg.fromGraph(G, 'chromatic_number', max_colors=K)

    def cost(b):
        colors = one_hot_rows(b[:n * K], n, K)
        used = b[n * K:]
        if colors is None or any(colors[u] == colors[v] for u, v in G.edges()):
            return None
        if any(not used[c] for c in colors):
            return None
        return sum(used)

    assert_matches(sg, n * K + K, cost)
    assert ground(sg)[0] == pytest.approx(expected)


@pytest.mark.parametrize('lengths,m', [([3, 2, 2, 1], 2), ([2, 2, 1], 3), ([5, 1, 1, 1], 2)])
def test_job_sequencing_makespan(lengths, m):
    n = len(lengths)
    sg = SpinGlass()
    sg.fromJobs(lengths, m)
    best = min(max(sum(length for length, a in zip(lengths, assign) if a == k) for k in range(m))
               for assign in product(range(m), repeat=n))

    def cost(b):
        machines = one_hot_rows(b, n, m)
        if machines is None:
            return None
        loads = [sum(length for length, a in zip(lengths, machines) if a == k) for k in range(m)]
        return loads[0] if loads[0] == max(loads) else None

    assert_matches(sg, n * m, cost)
    assert ground(sg)[0] == pytest.approx(best)


def test_degree_constrained_mst():
    G = weighted(nx.star_graph(3), [1, 1, 1])
    G.add_edge(1, 2, weight=2)
    G.add_edge(2, 3, weight=2)
    edges = list(G.edges(data='weight'))

    def cost(max_degree):
        def f(b):
            tree = nx.Graph()
            tree.add_nodes_from(G.nodes())
            tree.add_edges_from((u, v) for (u, v, _), x in zip(edges, b) if x)
            if not nx.is_tree(tree) or max(d for _, d in tree.degree()) > max_degree:
                return None
            return sum(w for (_, _, w), x in zip(edges, b) if x)
        return f

    sg = SpinGlass()
    sg.fromGraph(G, 'mst', max_degree=2)
    assert_matches(sg, len(edges), cost(2))
    assert ground(sg)[0] == pytest.approx(4)
    sg.fromGraph(G, 'mst', max_degree=3)
    assert ground(sg)[0] == pytest.approx(3)


# ------------------------------------------------------ polynomial encodings

@pytest.mark.parametrize('G', [
    nx.DiGraph([(0, 1), (1, 2), (2, 0)]),
    nx.DiGraph([(0, 1), (1, 0), (1, 2), (2, 1)]),
    nx.DiGraph([(0, 1), (1, 2), (2, 0), (2, 3), (3, 2)]),
])
def test_dfvs_polynomial(G):
    nodes = list(G.nodes())
    sg = SpinGlass()
    sg.fromGraph(G, 'dfvs', encoding='polynomial')
    assert sg.num_qubits == len(nodes) * (len(nodes) + 1)

    def cost(b):
        rest = G.copy()
        rest.remove_nodes_from(v for v, x in zip(nodes, b) if x)
        return sum(b) if nx.is_directed_acyclic_graph(rest) else None

    assert_matches(sg, len(nodes), cost)


@pytest.mark.parametrize('G', [
    nx.DiGraph([(0, 1), (1, 2), (2, 0)]),
    nx.DiGraph([(0, 1), (1, 0), (1, 2)]),
])
def test_fes_polynomial(G):
    edges = list(G.edges())
    sg = SpinGlass()
    sg.fromGraph(G, 'fes', encoding='polynomial')

    def cost(b):
        rest = nx.DiGraph()
        rest.add_nodes_from(G.nodes())
        rest.add_edges_from(e for e, x in zip(edges, b) if not x)
        return sum(b) if nx.is_directed_acyclic_graph(rest) else None

    assert_matches(sg, len(edges), cost)


def test_fes_polynomial_needs_digraph():
    with pytest.raises(InvalidParameterError):
        SpinGlass().fromGraph(nx.cycle_graph(3), 'fes', encoding='polynomial')


def selected_edges(sg):
    edge_qubits = sg.problem_info['edge_qubits']

    def decode(bits):
        return frozenset(e for e, qubits in edge_qubits.items() if any(bits[q] for q in qubits))
    return decode


@pytest.mark.parametrize('G,depth', [
    (weighted(nx.cycle_graph(3), [1, 2, 3]), 2),
    (weighted(nx.star_graph(3), [2, 1, 3]), 1),
    (weighted(nx.path_graph(4), [1, 1, 1]), 2),
])
def test_mst_polynomial(G, depth):
    edges = list(G.edges(data='weight'))
    sg = SpinGlass()
    sg.fromGraph(G, 'mst', encoding='polynomial', max_depth=depth)
    energy, found = derived_ground(sg, selected_edges(sg))

    def cost(b):
        tree = nx.Graph()
        tree.add_nodes_from(G.nodes())
        tree.add_edges_from((u, v) for (u, v, _), x in zip(edges, b) if x)
        if not nx.is_tree(tree) or nx.radius(tree) > depth:
            return None
        return sum(w for (_, _, w), x in zip(edges, b) if x)

    best, expected = brute(len(edges), cost)
    assert energy == pytest.approx(best)
    assert found == {frozenset(i for i, x in enumerate(b) if x) for b in expected}


def test_mst_polynomial_with_degree_bound():
    G = weighted(nx.cycle_graph(3), [1, 2, 3])
    sg = SpinGlass()
    sg.fromGraph(G, 'mst', encoding='polynomial', max_depth=1, max_degree=2)
    energy, found = derived_ground(sg, selected_edges(sg))
    assert energy == pytest.approx(3)
    assert found == {frozenset({0, 1})}
    # every spanning tree of a triangle has a degree-2 vertex
    sg.fromGraph(G, 'mst', encoding='polynomial', max_depth=1, max_degree=1)
    assert sg.ground_states()[0] > 6


def test_enumeration_refuses_huge_instances():
    sg = SpinGlass()
    sg.fromGraph(nx.complete_graph(7), 'tsp')  # 49 qubits
    with pytest.raises(InvalidParameterError):
        sg.ground_states()


@pytest.mark.parametrize('G,terminals,depth', [
    (nx.path_graph(3), [0, 2], 2),
    (weighted(nx.star_graph(3), [2, 1, 3]), [1, 2], 1),
    (weighted(nx.cycle_graph(4), [1, 1, 1, 5]), [0, 2], 1),
])
def test_steiner_tree_polynomial(G, terminals, depth):
    edges = list(G.edges(data=True))
    sg = SpinGlass()
    sg.fromGraph(G, 'steiner_tree', terminals=terminals, encoding='polynomial', max_depth=depth)
    energy, found = derived_ground(sg, selected_edges(sg))

    def cost(b):
        sub = nx.Graph()
        sub.add_edges_from((u, v) for (u, v, _), x in zip(edges, b) if x)
        if not all(t in sub for t in terminals) or not nx.is_tree(sub) or nx.radius(sub) > depth:
            return None
        return sum(d.get('weight', 1) for (_, _, d), x in zip(edges, b) if x)

    best, expected = brute(len(edges), cost)
    assert energy == pytest.approx(best)
    assert found == {frozenset(i for i, x in enumerate(b) if x) for b in expected}


@pytest.mark.parametrize('G,depth', [(nx.cycle_graph(3), 2), (diamond(), 1), (nx.cycle_graph(4), 1),
                                     (nx.path_graph(3), 2)])
def test_ufvs_polynomial(G, depth):
    nodes = list(G.nodes())
    sg = SpinGlass()
    sg.fromGraph(G, 'ufvs', encoding='polynomial', max_depth=depth)
    vertex_qubits = sg.problem_info['vertex_qubits']

    def decode(bits):
        return tuple(int(not any(bits[q] for q in vertex_qubits[i])) for i in range(len(nodes)))

    energy, found = derived_ground(sg, decode)

    def cost(b):
        rest = G.copy()
        rest.remove_nodes_from(v for v, x in zip(nodes, b) if x)
        if rest.number_of_nodes() and not nx.is_forest(rest):
            return None
        if any(nx.radius(rest.subgraph(c)) > depth for c in nx.connected_components(rest)):
            return None
        return sum(b)

    best, expected = brute(len(nodes), cost)
    assert energy == pytest.approx(best)
    assert found == expected


def test_unknown_encoding():
    with pytest.raises(InvalidParameterError):
        SpinGlass().fromGraph(nx.cycle_graph(3), 'ufvs', encoding='magic')


# ------------------------------------------------------------- beyond Lucas

# ------------------------------------- problems with no published QUBO found

def forces_everything(G, blue, steps):
    blue = set(blue)
    for _ in range(steps):
        new = set()
        for u in blue:
            white = [w for w in G.neighbors(u) if w not in blue]
            if len(white) == 1:
                new.add(white[0])
        blue |= new
    return len(blue) == G.number_of_nodes()


