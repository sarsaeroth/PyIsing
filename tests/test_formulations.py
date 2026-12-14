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


def test_rebuild_does_not_keep_stale_state():
    sg = SpinGlass()
    sg.fromGraph(nx.complete_graph(3), 'clique')
    with pytest.raises(InvalidProblemError):
        sg.fromGraph(nx.complete_graph(3), 'nope')
    assert sg.hamiltonian is None and sg.num_qubits is None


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


def test_exact_cover():
    subsets = EXACT_COVER['subsets']
    sg = SpinGlass()
    sg.fromSet(EXACT_COVER, 'exact_cover')

    def cost(b):
        ok = all(sum(b[i] for i, s in enumerate(subsets) if a in s) == 1
                 for a in EXACT_COVER['universe'])
        return 0 if ok else None

    assert_matches(sg, len(subsets), cost)
    assert ground(sg) == (pytest.approx(0), {(0, 1, 0, 1, 0, 1)})


def test_set_packing():
    subsets = [{1, 2}, {2, 3}, {3, 4}, {4, 5}, {1, 5}, {6}]
    sg = SpinGlass()
    sg.fromSet({'subsets': subsets}, 'set_packing')

    def cost(b):
        chosen = [s for s, x in zip(subsets, b) if x]
        if any(s & t for s, t in combinations(chosen, 2)):
            return None
        return -len(chosen)

    assert_matches(sg, len(subsets), cost)


def test_set_cover():
    inst = {'universe': [1, 2, 3, 4, 5],
            'subsets': [[1, 2, 3], [2, 4], [3, 4], [4, 5], [1, 5]]}
    sg = SpinGlass()
    sg.fromSet(inst, 'set_cover')

    def cost(b):
        covered = set().union(*[set(s) for s, x in zip(inst['subsets'], b) if x], set())
        return sum(b) if covered >= set(inst['universe']) else None

    assert_matches(sg, 5, cost)


def test_set_cover_uncoverable_element():
    with pytest.raises(InvalidSetError):
        SpinGlass().fromSet({'universe': [1, 2], 'subsets': [[1]]}, 'set_cover')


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


@pytest.mark.parametrize('inst', [
    {'weights': [2, 3, 4, 5], 'values': [3, 4, 5, 6], 'capacity': 7},
    {'weights': [1, 2, 3], 'values': [6, 10, 12], 'capacity': 5},
    {'weights': [4, 5], 'values': [1, 1], 'capacity': 3},
])
def test_knapsack(inst):
    sg = SpinGlass()
    sg.fromSet(inst, 'knapsack')

    def cost(b):
        if sum(w * x for w, x in zip(inst['weights'], b)) > inst['capacity']:
            return None
        return -sum(v * x for v, x in zip(inst['values'], b))

    assert_matches(sg, len(inst['weights']), cost)


# ----------------------------------------------------------- graph problems

def tri_tail():
    return nx.Graph([(0, 1), (1, 2), (0, 2), (2, 3), (3, 4)])


@pytest.mark.parametrize('G', [nx.petersen_graph(), tri_tail(), nx.complete_graph(4)])
def test_clique(G):
    nodes = list(G.nodes())
    sg = SpinGlass()
    sg.fromGraph(G, 'clique')

    def cost(b):
        chosen = [v for v, x in zip(nodes, b) if x]
        if any(not G.has_edge(u, v) for u, v in combinations(chosen, 2)):
            return None
        return -len(chosen)

    assert_matches(sg, len(nodes), cost)


@pytest.mark.parametrize('G', [nx.petersen_graph(), nx.cycle_graph(6), tri_tail()])
def test_graph_partition(G):
    nodes = list(G.nodes())
    n = len(nodes)
    sg = SpinGlass()
    sg.fromGraph(G, 'partition')

    def cost(b):
        side = dict(zip(nodes, b))
        if abs(2 * sum(b) - n) > n % 2:
            return None
        return sum(1 for u, v in G.edges() if side[u] != side[v])

    assert_matches(sg, n, cost)


@pytest.mark.parametrize('G', [nx.house_graph(), nx.star_graph(4), nx.petersen_graph()])
def test_vertex_cover(G):
    nodes = list(G.nodes())
    sg = SpinGlass()
    sg.fromGraph(G, 'covering')

    def cost(b):
        chosen = dict(zip(nodes, b))
        return sum(b) if all(chosen[u] or chosen[v] for u, v in G.edges()) else None

    assert_matches(sg, len(nodes), cost)


@pytest.mark.parametrize('G,k', [(nx.cycle_graph(4), 2), (nx.path_graph(3), 3),
                                 (nx.complete_graph(3), 3)])
def test_coloring(G, k):
    n = G.number_of_nodes()
    sg = SpinGlass()
    sg.fromGraph(G, 'coloring', k=k)

    def cost(b):
        colors = one_hot_rows(b, n, k)
        if colors is None or any(colors[u] == colors[v] for u, v in G.edges()):
            return None
        return 0

    assert_matches(sg, n * k, cost)
    assert ground(sg)[0] == pytest.approx(0)


def test_coloring_infeasible_has_positive_energy():
    sg = SpinGlass()
    sg.fromGraph(nx.complete_graph(3), 'coloring', k=2)
    assert ground(sg)[0] > 0


def test_clique_cover():
    G = nx.Graph([(0, 1), (1, 2), (0, 2), (3, 4), (4, 5), (3, 5), (2, 3)])
    sg = SpinGlass()
    sg.fromGraph(G, 'clique_cover', k=2)

    def cost(b):
        groups = one_hot_rows(b, 6, 2)
        if groups is None:
            return None
        ok = all(G.has_edge(u, v) for u, v in combinations(range(6), 2) if groups[u] == groups[v])
        return 0 if ok else None

    assert_matches(sg, 12, cost)


def tour_from(bits, n):
    """Tour (vertex index per position) from x[v, p] at v * n + p, or None."""
    positions = one_hot_rows(bits, n, n)
    if positions is None or len(set(positions)) != n:
        return None
    tour = [None] * n
    for v, p in enumerate(positions):
        tour[p] = v
    return tour


@pytest.mark.parametrize('G', [
    nx.cycle_graph(4),
    nx.DiGraph([(0, 1), (1, 2), (2, 0), (0, 2)]),
])
def test_hamiltonian_cycle(G):
    n = G.number_of_nodes()
    sg = SpinGlass()
    sg.fromGraph(G, 'hamiltonian')

    def cost(b):
        tour = tour_from(b, n)
        if tour is None:
            return None
        return 0 if all(G.has_edge(tour[i], tour[(i + 1) % n]) for i in range(n)) else None

    assert_matches(sg, n * n, cost)
    assert ground(sg)[0] == pytest.approx(0)


def test_hamiltonian_cycle_absent():
    sg = SpinGlass()
    sg.fromGraph(nx.path_graph(3), 'hamiltonian')
    assert ground(sg)[0] > 0


def test_tsp():
    G = nx.complete_graph(4)
    for (u, v), w in zip(G.edges(), [1, 5, 9, 9, 5, 1]):
        G[u][v]['weight'] = w
    G.remove_edge(0, 3)
    sg = SpinGlass()
    sg.fromGraph(G, 'tsp')

    def cost(b):
        tour = tour_from(b, 4)
        if tour is None:
            return None
        if not all(G.has_edge(tour[i], tour[(i + 1) % 4]) for i in range(4)):
            return None
        return sum(G[tour[i]][tour[(i + 1) % 4]]['weight'] for i in range(4))

    assert_matches(sg, 16, cost)
    best = min(c for c in (cost(tuple(int(p == q) for q in perm for p in range(4)))
                           for perm in permutations(range(4))) if c is not None)
    assert ground(sg)[0] == pytest.approx(best)


def test_tsp_directed():
    G = nx.DiGraph()
    G.add_weighted_edges_from([(0, 1, 1), (1, 2, 1), (2, 0, 1), (0, 2, 5), (2, 1, 5), (1, 0, 5)])
    sg = SpinGlass()
    sg.fromGraph(G, 'tsp')
    assert ground(sg)[0] == pytest.approx(3)


@pytest.mark.parametrize('G', [nx.cycle_graph(6), nx.path_graph(5), nx.star_graph(3),
                               tri_tail(), nx.complete_graph(4)])
def test_minimal_maximal_matching(G):
    edges = list(G.edges())
    sg = SpinGlass()
    sg.fromGraph(G, 'minimal_maximal_matching')

    def cost(b):
        chosen = [e for e, x in zip(edges, b) if x]
        used = [v for e in chosen for v in e]
        if len(used) != len(set(used)):
            return None
        if any(u not in used and v not in used for u, v in edges):
            return None
        return len(chosen)

    assert_matches(sg, len(edges), cost)


def theta_graph():
    # two triangles sharing an edge plus a pendant path: cycle basis is not enough here
    return nx.Graph([(0, 1), (1, 2), (2, 0), (1, 3), (3, 2), (3, 4)])


@pytest.mark.parametrize('G', [nx.cycle_graph(3), theta_graph(), nx.complete_graph(4)])
def test_feedback_edge_set_undirected(G):
    edges = list(G.edges())
    sg = SpinGlass()
    sg.fromGraph(G, 'fes')

    def cost(b):
        rest = nx.Graph()
        rest.add_nodes_from(G.nodes())
        rest.add_edges_from(e for e, x in zip(edges, b) if not x)
        return sum(b) if nx.is_forest(rest) else None

    assert_matches(sg, len(edges), cost)


def bowtie_digraph():
    return nx.DiGraph([(0, 1), (1, 2), (2, 0), (2, 3), (3, 4), (4, 2)])


def test_feedback_edge_set_directed():
    G = bowtie_digraph()
    G.add_edge(1, 0)
    edges = list(G.edges())
    sg = SpinGlass()
    sg.fromGraph(G, 'fes')

    def cost(b):
        rest = nx.DiGraph()
        rest.add_nodes_from(G.nodes())
        rest.add_edges_from(e for e, x in zip(edges, b) if not x)
        return sum(b) if nx.is_directed_acyclic_graph(rest) else None

    assert_matches(sg, len(edges), cost)


@pytest.mark.parametrize('G', [nx.cycle_graph(3), theta_graph(), nx.wheel_graph(5)])
def test_undirected_feedback_vertex_set(G):
    nodes = list(G.nodes())
    sg = SpinGlass()
    sg.fromGraph(G, 'ufvs')

    def cost(b):
        rest = G.copy()
        rest.remove_nodes_from(v for v, x in zip(nodes, b) if x)
        return sum(b) if rest.number_of_nodes() == 0 or nx.is_forest(rest) else None

    assert_matches(sg, len(nodes), cost)


def test_directed_feedback_vertex_set():
    G = bowtie_digraph()
    nodes = list(G.nodes())
    sg = SpinGlass()
    sg.fromGraph(G, 'dfvs')

    def cost(b):
        rest = G.copy()
        rest.remove_nodes_from(v for v, x in zip(nodes, b) if x)
        return sum(b) if nx.is_directed_acyclic_graph(rest) else None

    assert_matches(sg, len(nodes), cost)
    assert ground(sg)[1] == {(0, 0, 1, 0, 0)}


def weighted(G, weights):
    for (u, v), w in zip(G.edges(), weights):
        G[u][v]['weight'] = w
    return G


@pytest.mark.parametrize('G', [
    weighted(nx.cycle_graph(3), [1, 2, 3]),
    weighted(theta_graph(), [4, 1, 3, 2, 2, 5]),
    weighted(nx.Graph([(0, 1), (1, 2), (2, 3), (3, 0), (0, 2)]), [3, 1, 4, 1, 2]),
])
def test_minimum_spanning_tree(G):
    edges = list(G.edges(data='weight'))
    sg = SpinGlass()
    sg.fromGraph(G, 'mst')

    def cost(b):
        tree = nx.Graph()
        tree.add_nodes_from(G.nodes())
        tree.add_edges_from((u, v) for (u, v, _), x in zip(edges, b) if x)
        return sum(w for (_, _, w), x in zip(edges, b) if x) if nx.is_tree(tree) else None

    assert_matches(sg, len(edges), cost)
    expected = nx.minimum_spanning_tree(G).size(weight='weight')
    assert ground(sg)[0] == pytest.approx(expected)


@pytest.mark.parametrize('G,terminals', [
    (nx.path_graph(3), [0, 2]),
    (weighted(nx.cycle_graph(5), [1, 1, 1, 1, 1]), [0, 2, 3]),
    (weighted(nx.star_graph(3), [2, 1, 3]), [1, 2, 3]),
    (weighted(nx.Graph([(0, 1), (1, 2), (2, 3), (3, 0), (0, 2)]), [1, 1, 1, 1, 3]), [0, 2]),
])
def test_steiner_tree(G, terminals):
    edges = list(G.edges(data=True))
    sg = SpinGlass()
    sg.fromGraph(G, 'steiner_tree', terminals=terminals)

    def cost(b):
        sub = nx.Graph()
        sub.add_nodes_from(terminals)
        sub.add_edges_from((u, v) for (u, v, _), x in zip(edges, b) if x)
        if not all(nx.has_path(sub, terminals[0], t) for t in terminals[1:]):
            return None
        return sum(d.get('weight', 1) for (_, _, d), x in zip(edges, b) if x)

    assert_matches(sg, len(edges), cost)


def test_isomorphism():
    G1 = nx.path_graph(4)
    G2 = nx.Graph([(2, 0), (0, 3), (3, 1)])
    G2.add_nodes_from(range(4))
    nodes2 = list(G2.nodes())
    sg = SpinGlass()
    sg.fromGraph((G1, G2), 'isomorphism')

    def cost(b):
        image = one_hot_rows(b, 4, 4)
        if image is None or len(set(image)) != 4:
            return None
        ok = all(G1.has_edge(u, v) == G2.has_edge(nodes2[image[u]], nodes2[image[v]])
                 for u, v in combinations(range(4), 2))
        return 0 if ok else None

    assert_matches(sg, 16, cost)
    assert ground(sg)[0] == pytest.approx(0)


def test_isomorphism_rejects_non_isomorphic():
    sg = SpinGlass()
    sg.fromGraph((nx.path_graph(4), nx.star_graph(3)), 'isomorphism')
    assert ground(sg)[0] > 0


def test_non_sortable_node_labels():
    G = nx.Graph([('a', 1), (1, (2, 3)), ((2, 3), 'a')])
    for problem in ('fes', 'ufvs', 'mst', 'minimal_maximal_matching', 'clique'):
        SpinGlass().fromGraph(G, problem)


# --------------------------------------------------------------------- BILP

def test_bilp_equalities():
    c = [3, 2, 5, 4]
    sg = SpinGlass()
    sg.fromBILP(c, A_eq=[[1, 1, 0, 0], [0, 0, 1, 1]], b_eq=[1, 1])
    assert ground(sg) == (pytest.approx(6), {(0, 1, 0, 1)})
    sg.fromBILP(c, A_eq=[[1, 1, 0, 0], [0, 0, 1, 1]], b_eq=[1, 1], maximize=True)
    assert ground(sg) == (pytest.approx(-8), {(1, 0, 1, 0)})


@pytest.mark.parametrize('c,A,rhs', [
    ([-3, -2, -4], [[2, 2, 3]], [4]),
    ([-1, -1, -1], [[1, 1, 1]], [0]),
    ([2, -3, 1], [[1, -2, 1], [-1, -1, 0]], [-1, -1]),
    ([-5, -4, -3], [[2, 3, 1], [4, 1, 2]], [5, 6]),
])
def test_bilp_inequalities(c, A, rhs):
    sg = SpinGlass()
    sg.fromBILP(c, A_ineq=A, b_ineq=rhs)

    def cost(b):
        if any(sum(a * x for a, x in zip(row, b)) > r for row, r in zip(A, rhs)):
            return None
        return sum(ci * x for ci, x in zip(c, b))

    assert_matches(sg, len(c), cost)


def test_bilp_validation():
    with pytest.raises(InvalidParameterError):
        SpinGlass().fromBILP([1, 2], A_eq=[[1, 1, 1]], b_eq=[1])
    with pytest.raises(InvalidParameterError):
        SpinGlass().fromBILP([1, 2], A_eq=[[0.5, 1]], b_eq=[1])
    with pytest.raises(InvalidParameterError):
        SpinGlass().fromBILP([1, 2], A_ineq=[[1, 1]], b_ineq=[-1])


# ----------------------------------------------------------------- schedule

@pytest.mark.parametrize('jobs,deadlines,weights', [
    ([1, 2], [1, 3], [1, 1]),
    ([2, 1, 1], [4, 1, 2], [1, 3, 2]),
    ([2, 2], [2, 2], [1, 5]),
])
def test_schedule(jobs, deadlines, weights):
    n, T = len(jobs), sum(jobs)
    sg = SpinGlass()
    sg.fromSchedule(jobs, deadlines, weights)
    assert sg.num_qubits == n * T

    def cost(b):
        starts = one_hot_rows(b, n, T)
        if starts is None or any(starts[j] + jobs[j] > T for j in range(n)):
            return None
        for j, k in combinations(range(n), 2):
            if starts[j] < starts[k] + jobs[k] and starts[k] < starts[j] + jobs[j]:
                return None
        return sum(weights[j] * max(0, starts[j] + jobs[j] - deadlines[j]) for j in range(n))

    best, expected = brute(n * T, cost)
    energy, found = ground(sg)
    assert found == expected
    assert energy == pytest.approx(best)


# --------------------------------------------------------------- validation

def test_rejects_bad_input():
    sg = SpinGlass()
    with pytest.raises(InvalidGraphError):
        sg.fromGraph("not a graph", 'clique')
    with pytest.raises(InvalidGraphError):
        sg.fromGraph(nx.DiGraph([(0, 1)]), 'clique')
    with pytest.raises(InvalidGraphError):
        sg.fromGraph(nx.Graph([(0, 1)]), 'dfvs')
    with pytest.raises(InvalidGraphError):
        sg.fromGraph(nx.Graph(), 'covering')
    with pytest.raises(InvalidGraphError):
        sg.fromGraph((nx.path_graph(2), nx.path_graph(3)), 'isomorphism')
    with pytest.raises(InvalidProblemError):
        sg.fromSet([1, 2], 'nope')
    with pytest.raises(InvalidParameterError):
        sg.fromGraph(nx.path_graph(3), 'coloring', k=0)
    with pytest.raises(InvalidParameterError):
        sg.fromGraph(nx.path_graph(3), 'coloring', colours=3)
    with pytest.raises(InvalidParameterError):
        sg.fromGraph(nx.complete_graph(6), 'ufvs', max_constraints=5)
    with pytest.raises(InvalidSetError):
        sg.fromSet({'num_variables': 2, 'clauses': [[(0, False), (5, True)]]}, 'sat')
    with pytest.raises(InvalidSetError):
        sg.fromSet({'weights': [1, 2], 'values': [1], 'capacity': 3}, 'knapsack')
    with pytest.raises(InvalidParameterError):
        sg.fromSchedule([1, 2], [1], [1, 1])
