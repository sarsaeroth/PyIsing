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

@pytest.mark.parametrize('G', [nx.petersen_graph(), tri_tail(),
                               weighted(nx.complete_graph(4), [3, 1, 1, 1, 1, 3])])
def test_max_cut(G):
    nodes = list(G.nodes())
    sg = SpinGlass()
    sg.fromGraph(G, 'max_cut')

    def cost(b):
        side = dict(zip(nodes, b))
        return -sum(d.get('weight', 1) for u, v, d in G.edges(data=True) if side[u] != side[v])

    best, _ = brute(len(nodes), cost)
    assert_matches(sg, len(nodes), cost)
    assert ground(sg)[0] == pytest.approx(best)


@pytest.mark.parametrize('G,k', [(nx.complete_graph(4), 3), (nx.cycle_graph(5), 3), (tri_tail(), 2)])
def test_max_k_cut(G, k):
    n = G.number_of_nodes()
    sg = SpinGlass()
    sg.fromGraph(G, 'max_k_cut', k=k)

    def cost(b):
        parts = one_hot_rows(b, n, k)
        if parts is None:
            return None
        return -sum(1 for u, v in G.edges() if parts[u] != parts[v])

    best, _ = brute(n * k, cost)
    assert_matches(sg, n * k, cost)
    assert ground(sg)[0] == pytest.approx(best)


@pytest.mark.parametrize('G', [nx.path_graph(5), nx.cycle_graph(6), nx.star_graph(4), tri_tail()])
def test_dominating_set(G):
    nodes = list(G.nodes())
    sg = SpinGlass()
    sg.fromGraph(G, 'dominating_set')

    def cost(b):
        chosen = {v for v, x in zip(nodes, b) if x}
        return sum(b) if nx.is_dominating_set(G, chosen) else None

    assert_matches(sg, len(nodes), cost)


@pytest.mark.parametrize('G', [nx.path_graph(4), nx.cycle_graph(4), nx.star_graph(3)])
def test_linear_arrangement(G):
    n = G.number_of_nodes()
    sg = SpinGlass()
    sg.fromGraph(G, 'linear_arrangement')

    def cost(b):
        position = one_hot_rows(b, n, n)
        if position is None or len(set(position)) != n:
            return None
        return sum(abs(position[u] - position[v]) for u, v in G.edges())

    assert_matches(sg, n * n, cost)
    best = min(sum(abs(p[u] - p[v]) for u, v in G.edges()) for p in permutations(range(n)))
    assert ground(sg)[0] == pytest.approx(best)


@pytest.mark.parametrize('G,k,burnable', [
    (nx.path_graph(4), 2, True), (nx.path_graph(4), 1, False),
    (nx.path_graph(5), 2, False),
    (nx.star_graph(4), 2, True), (nx.cycle_graph(5), 2, False),
])
def test_graph_burning(G, k, burnable):
    n = G.number_of_nodes()
    dist = dict(nx.all_pairs_shortest_path_length(G))
    sg = SpinGlass()
    sg.fromGraph(G, 'burning', k=k)
    energy, found = ground(sg)
    assert (energy == pytest.approx(0)) == burnable

    def cost(b):
        sources = []
        for i in range(k):
            lit = [v for v in range(n) if b[v * k + i]]
            if len(lit) != 1:
                return None
            sources.append(lit[0])
        ok = all(any(dist[s][v] <= k - 1 - i for i, s in enumerate(sources)) for v in range(n))
        return 0 if ok else None

    if burnable:
        assert found == brute(n * k, cost)[1]


def test_weighted_max_sat():
    inst = {'num_variables': 2,
            'clauses': [[(0, False)], [(0, True)], [(0, False), (1, False)], [(1, True)]],
            'weights': [1, 3, 2, 1]}
    sg = SpinGlass()
    sg.fromSet(inst, 'sat')

    def cost(b):
        return sum(w for clause, w in zip(inst['clauses'], inst['weights'])
                   if not any((b[v] == 1) != neg for v, neg in clause))

    best, _ = brute(2, cost)
    assert_matches(sg, 2, cost)
    assert ground(sg)[0] == pytest.approx(best)


def test_subset_sum():
    sg = SpinGlass()
    sg.fromSet({'values': [3, 34, 4, 12, 5, 2], 'target': 9}, 'subset_sum')
    assert ground(sg) == (pytest.approx(0), {(0, 0, 1, 0, 1, 0), (1, 0, 1, 0, 0, 1)})
    sg.fromSet({'values': [3, 34, 4], 'target': 30}, 'subset_sum')
    assert ground(sg)[0] > 0


@pytest.mark.parametrize('values,k', [([4, 3, 2, 2, 1], 3), ([5, 5, 4, 3, 3], 2), ([1, 1, 1, 7], 3)])
def test_multiway_partition(values, k):
    n = len(values)
    sg = SpinGlass()
    sg.fromSet(values, 'multiway_partition', k=k)
    target = sum(values) / k

    def cost(b):
        parts = one_hot_rows(b, n, k)
        if parts is None:
            return None
        return sum((sum(v for v, p in zip(values, parts) if p == c) - target) ** 2 for c in range(k))

    best, _ = brute(n * k, cost)
    assert_matches(sg, n * k, cost)
    assert ground(sg)[0] == pytest.approx(best)


@pytest.mark.parametrize('weights,capacity,bins,expected', [
    ([2, 2, 3], 5, 2, 2), ([2, 2, 1], 5, 2, 1), ([3, 3, 3], 4, 3, 3),
])
def test_bin_packing(weights, capacity, bins, expected):
    n = len(weights)
    sg = SpinGlass()
    sg.fromSet({'weights': weights, 'capacity': capacity, 'num_bins': bins}, 'bin_packing')

    def cost(b):
        where = one_hot_rows(b[:n * bins], n, bins)
        used = b[n * bins:]
        if where is None:
            return None
        loads = [sum(w for w, j in zip(weights, where) if j == k) for k in range(bins)]
        if any(load > capacity for load in loads):
            return None
        if any(bool(load) != bool(u) for load, u in zip(loads, used)):
            return None
        return sum(used)

    assert_matches(sg, n * bins + bins, cost)
    assert ground(sg)[0] == pytest.approx(expected)


def test_quadratic_assignment():
    flow = [[0, 5, 2], [5, 0, 3], [2, 3, 0]]
    distance = [[0, 8, 15], [8, 0, 13], [15, 13, 0]]
    sg = SpinGlass()
    sg.fromQAP(flow, distance)

    def cost(b):
        loc = one_hot_rows(b, 3, 3)
        if loc is None or len(set(loc)) != 3:
            return None
        return sum(flow[i][j] * distance[loc[i]][loc[j]] for i in range(3) for j in range(3))

    best, _ = brute(9, cost)
    assert_matches(sg, 9, cost)
    assert ground(sg)[0] == pytest.approx(best)


@pytest.mark.parametrize('N,p_bits,q_bits,factors', [
    (15, 2, 3, {(3, 5)}), (21, 2, 3, {(3, 7)}), (9, 2, 2, {(3, 3)}), (6, 2, 2, {(2, 3), (3, 2)}),
])
def test_factoring(N, p_bits, q_bits, factors):
    sg = SpinGlass()
    sg.fromFactoring(N, p_bits, q_bits)
    energy, found = ground(sg)
    assert energy == pytest.approx(0)
    decoded = {(sum(b << i for i, b in enumerate(s[:p_bits])),
                sum(b << i for i, b in enumerate(s[p_bits:]))) for s in found}
    assert decoded == factors


def test_factoring_prime_has_positive_energy():
    sg = SpinGlass()
    sg.fromFactoring(13, 2, 3)
    assert ground(sg)[0] > 0


def test_from_ising_and_sk():
    sg = SpinGlass()
    sg.fromIsing([1.0, 0.0, -0.5], {(0, 1): 2.0, (2, 1): -1.0}, offset=0.25)
    for bits in product((0, 1), repeat=3):
        z = [1 - 2 * x for x in bits]
        expected = 0.25 + z[0] - 0.5 * z[2] + 2 * z[0] * z[1] - z[1] * z[2]
        assert sg.energy(bits) == pytest.approx(expected)
    matrix = np.zeros((3, 3))
    matrix[0, 1] = 2.0
    matrix[2, 1] = -1.0
    other = SpinGlass()
    other.fromIsing([1.0, 0.0, -0.5], matrix, offset=0.25)
    assert np.allclose(other.energies(), sg.energies())

    a, b = SpinGlass(), SpinGlass()
    a.fromSK(6, seed=7)
    b.fromSK(6, seed=7)
    assert np.allclose(a.energies(), b.energies())
    assert np.allclose(a.energies(), a.energies()[::-1])  # global spin-flip symmetry


# ------------------------------------- problems with no published QUBO found

@pytest.mark.parametrize('G,expected', [(nx.path_graph(4), 1), (nx.cycle_graph(4), 2),
                                        (nx.complete_graph(4), 3), (nx.star_graph(3), 2),
                                        (nx.cycle_graph(5), 2), (tri_tail(), 2)])
def test_metric_dimension(G, expected):
    nodes = list(G.nodes())
    dist = dict(nx.all_pairs_shortest_path_length(G))
    sg = SpinGlass()
    sg.fromGraph(G, 'metric_dimension')

    def cost(b):
        chosen = [v for v, x in zip(nodes, b) if x]
        codes = {tuple(dist[s][v] for s in chosen) for v in nodes}
        return sum(b) if len(codes) == len(nodes) else None

    assert_matches(sg, len(nodes), cost)
    assert ground(sg)[0] == pytest.approx(expected)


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


@pytest.mark.parametrize('G,steps,expected', [
    (nx.path_graph(3), 2, 1), (nx.path_graph(3), 1, 2), (nx.cycle_graph(3), 1, 2),
    (nx.cycle_graph(4), 1, 2), (nx.star_graph(3), 1, 3),
])
def test_zero_forcing(G, steps, expected):
    nodes = list(G.nodes())
    sg = SpinGlass()
    sg.fromGraph(G, 'zero_forcing', steps=steps)

    def cost(b):
        blue = [v for v, x in zip(nodes, b) if x]
        return sum(b) if forces_everything(G, blue, steps) else None

    assert_matches(sg, len(nodes), cost)
    assert ground(sg)[0] == pytest.approx(expected)


@pytest.mark.parametrize('G,steps,expected', [
    (nx.path_graph(3), 1, 1), (nx.cycle_graph(3), 1, 1), (nx.path_graph(4), 0, 2),
    (nx.star_graph(3), 0, 1),
])
def test_power_domination(G, steps, expected):
    nodes = list(G.nodes())
    sg = SpinGlass()
    sg.fromGraph(G, 'power_domination', steps=steps)

    def cost(b):
        chosen = [v for v, x in zip(nodes, b) if x]
        observed = set(chosen) | {w for v in chosen for w in G.neighbors(v)}
        return sum(b) if forces_everything(G, observed, steps) else None

    assert_matches(sg, len(nodes), cost)
    assert ground(sg)[0] == pytest.approx(expected)


# ------------------------------------------------------------------ job shop

def job_shop_cost(jobs, T):
    ops = [(j, k, m, d) for j, job in enumerate(jobs) for k, (m, d) in enumerate(job)]

    def cost(b):
        start = one_hot_rows(b, len(ops), T)
        if start is None:
            return None
        for o, (_, _, _, d) in enumerate(ops):
            if start[o] + d > T:
                return None
        for a, c in combinations(range(len(ops)), 2):
            ja, ka, ma, da = ops[a]
            jc, kc, mc, dc = ops[c]
            if ja == jc and kc == ka + 1 and start[c] < start[a] + da:
                return None
            if ma == mc and start[a] < start[c] + dc and start[c] < start[a] + da:
                return None
        return 0
    return cost, len(ops)


@pytest.mark.parametrize('jobs,T,feasible', [
    ([[(0, 1), (1, 1)], [(1, 1), (0, 1)]], 2, True),
    ([[(0, 1), (1, 1)], [(0, 1), (1, 1)]], 2, False),
    ([[(0, 1), (1, 1)], [(0, 1), (1, 1)]], 3, True),
    ([[(0, 2), (1, 1)], [(1, 2)]], 3, True),
    ([[(0, 2), (1, 1)], [(1, 3)]], 3, False),
    ([[(0, 2), (1, 1)], [(1, 3)]], 4, True),
])
def test_job_shop(jobs, T, feasible):
    sg = SpinGlass()
    sg.fromJobShop(jobs, T)
    cost, num_ops = job_shop_cost(jobs, T)
    energy, found = ground(sg)
    _, expected = brute(num_ops * T, cost)
    assert (energy == pytest.approx(0)) == feasible == bool(expected)
    if feasible:
        assert found == expected
        schedule = sg.solve()['solution']
        assert set(schedule) == {(j, k) for j, job in enumerate(jobs) for k in range(len(job))}
