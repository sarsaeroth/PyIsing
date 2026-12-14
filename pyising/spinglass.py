"""Ising spin-glass formulations of NP problems.

Formulations follow (or adapt) A. Lucas, "Ising formulations of many NP
problems", arXiv:1302.5843.

Conventions used everywhere in this package
-------------------------------------------
* Binary variable ``x_i`` lives on qubit ``i`` (Qiskit ordering: qubit 0 is the
  right-most character of a Pauli label and the least significant bit of a
  basis-state index).
* ``x_i = (1 - Z_i) / 2``: measuring bit 1 on qubit ``i`` means ``x_i = 1``.
* Bitstrings returned by :class:`SpinGlass` helpers are written in *variable
  order*: character ``i`` is ``x_i``.
* Problem variables always come first; slack/ancilla qubits follow.
* The Hamiltonian includes its constant term, so the energy of a basis state
  equals the cost function. Feasibility problems have ground energy 0 exactly
  when a solution exists.
"""

from collections import defaultdict
from itertools import combinations
from numbers import Integral, Real

import networkx as nx
import numpy as np
from qiskit.quantum_info import SparsePauliOp


class InvalidGraphError(Exception):
    pass


class InvalidSetError(Exception):
    pass


class InvalidProblemError(Exception):
    pass


class InvalidParameterError(Exception):
    pass


GRAPH_PROBLEMS = (
    'clique', 'coloring', 'covering', 'fes', 'hamiltonian', 'partition', 'tsp',
    'clique_cover', 'minimal_maximal_matching', 'mst', 'steiner_tree', 'dfvs', 'ufvs',
    'isomorphism', 'independent_set', 'hamiltonian_path', 'chromatic_number', 'max_cut',
    'max_k_cut', 'dominating_set', 'linear_arrangement', 'burning', 'metric_dimension',
    'zero_forcing', 'power_domination',
)
SET_PROBLEMS = (
    'partition', 'exact_cover', 'set_packing', 'set_cover', 'sat', 'knapsack',
    'subset_sum', 'multiway_partition', 'bin_packing',
)

_DIRECTED_OK = {'hamiltonian', 'hamiltonian_path', 'tsp', 'fes', 'dfvs'}
_ENCODINGS = ('enumerate', 'polynomial')
_DEFAULT_MAX_CONSTRAINTS = 1000
_MAX_ENUMERATION_QUBITS = 26


class _IsingBuilder:
    """Accumulates a cost function over binary variables as an Ising model.

    Affine expressions are ``(constant, {variable: coefficient})`` pairs.
    """

    def __init__(self):
        self.num_vars = 0
        self.offset = 0.0
        self.h = defaultdict(float)
        self.J = defaultdict(float)

    def new_vars(self, count):
        start = self.num_vars
        self.num_vars += count
        return list(range(start, start + count))

    def add_constant(self, c):
        self.offset += c

    def add_z(self, i, c):
        self.h[i] += c

    def add_zz(self, i, j, c):
        if i == j:
            self.offset += c
        else:
            self.J[(min(i, j), max(i, j))] += c

    def add_x(self, i, c):
        """c * x_i"""
        self.offset += c / 2
        self.h[i] -= c / 2

    def add_xx(self, i, j, c):
        """c * x_i * x_j (x_i^2 = x_i)"""
        if i == j:
            self.add_x(i, c)
            return
        self.offset += c / 4
        self.h[i] -= c / 4
        self.h[j] -= c / 4
        self.J[(min(i, j), max(i, j))] += c / 4

    def add_product(self, e1, e2, weight=1.0):
        """weight * (c1 + sum a_i x_i) * (c2 + sum b_j x_j)"""
        c1, t1 = e1
        c2, t2 = e2
        self.offset += weight * c1 * c2
        for j, b in t2.items():
            self.add_x(j, weight * c1 * b)
        for i, a in t1.items():
            self.add_x(i, weight * a * c2)
            for j, b in t2.items():
                self.add_xx(i, j, weight * a * b)

    def add_square(self, e, weight=1.0):
        self.add_product(e, e, weight)

    def slack(self, max_value):
        """Allocate qubits encoding an integer in [0, max_value]; returns {var: coeff}."""
        max_value = int(max_value)
        if max_value <= 0:
            return {}
        bits = max_value.bit_length()
        coeffs = [2 ** k for k in range(bits - 1)]
        coeffs.append(max_value - (2 ** (bits - 1) - 1))
        return dict(zip(self.new_vars(bits), coeffs))

    def one_hot(self, variables, weight):
        """weight * (1 - sum x)^2"""
        self.add_square((1.0, {v: -1.0 for v in variables}), weight)

    def at_most_one(self, variables, weight):
        for i, j in combinations(variables, 2):
            self.add_xx(i, j, weight)

    def at_least_one(self, variables, weight, max_total=None):
        """weight * (sum x - 1 - slack)^2, slack in [0, max_total - 1].

        ``max_total`` is the largest value the sum can take in a feasible
        state (default: the number of variables).
        """
        terms = {v: 1.0 for v in variables}
        if not terms:
            self.add_constant(weight)
            return
        if max_total is None:
            max_total = len(terms)
        for s, coeff in self.slack(min(max_total, len(terms)) - 1).items():
            terms[s] = -float(coeff)
        self.add_square((-1.0, terms), weight)


def _minimal_sets(sets):
    """Drop duplicates and any set that strictly contains another."""
    kept = []
    for s in sorted(set(sets), key=len):
        if not any(k <= s for k in kept):
            kept.append(s)
    return kept


def _positive(name, value):
    if not isinstance(value, Real) or isinstance(value, bool) or value <= 0:
        raise InvalidParameterError(f"{name} must be a positive number, got {value!r}.")
    return value


def _positive_int(name, value):
    if not isinstance(value, Integral) or isinstance(value, bool) or value < 1:
        raise InvalidParameterError(f"{name} must be a positive integer, got {value!r}.")
    return int(value)


def _nonneg_ints(name, values, exc):
    out = []
    for v in values:
        if isinstance(v, bool) or not isinstance(v, (Integral, np.integer)) and not (
                isinstance(v, (float, np.floating)) and float(v).is_integer()):
            raise exc(f"{name} must be non-negative integers, got {v!r}.")
        if v < 0:
            raise exc(f"{name} must be non-negative integers, got {v!r}.")
        out.append(int(v))
    return out


def _pick(items):
    return lambda bits: [item for item, bit in zip(items, bits) if bit]


def _assign(rows, columns):
    """Rows of a one-hot matrix -> {row: column}; None where a row is not one-hot."""
    k = len(columns)

    def decode(bits):
        out = {}
        for r, row in enumerate(rows):
            ones = [columns[c] for c in range(k) if bits[r * k + c]]
            out[row] = ones[0] if len(ones) == 1 else None
        return out
    return decode


def _order(nodes):
    """x[v, p] at v * n + p -> list of nodes by position (None for an empty slot)."""
    n = len(nodes)

    def decode(bits):
        tour = [None] * n
        for v in range(n):
            for p in range(n):
                if bits[v * n + p]:
                    tour[p] = nodes[v]
        return tour
    return decode


def _two_sides(items):
    return lambda bits: ([it for it, bit in zip(items, bits) if not bit],
                         [it for it, bit in zip(items, bits) if bit])


class SpinGlass:
    """Ising Hamiltonian for one problem instance.

    Attributes
    ----------
    hamiltonian : SparsePauliOp or None
        Diagonal (I/Z only) Hamiltonian, constant term included.
    num_qubits : int or None
    problem_info : dict
        ``problem`` name, ``num_variables`` (problem variables, which occupy the
        first qubits), ``num_ancilla`` (slack/ancilla qubits) and the penalty
        weights used.
    """

    def __init__(self):
        self._reset()

    def _reset(self):
        self.hamiltonian = None
        self.num_qubits = None
        self.problem_info = {}
        self._offset = 0.0
        self._h = {}
        self._J = {}
        self._decode = None

    def _finalize(self, b, problem, num_variables, decode=None, **info):
        if b.num_vars == 0:
            raise InvalidProblemError(f"Problem '{problem}' instance has no variables.")
        self.num_qubits = b.num_vars
        self._offset = float(b.offset)
        self._h = {i: float(c) for i, c in b.h.items() if c != 0}
        self._J = {ij: float(c) for ij, c in b.J.items() if c != 0}
        terms = [("", [], self._offset)]
        terms += [("Z", [i], c) for i, c in sorted(self._h.items())]
        terms += [("ZZ", [i, j], c) for (i, j), c in sorted(self._J.items())]
        self.hamiltonian = SparsePauliOp.from_sparse_list(terms, num_qubits=self.num_qubits)
        self._decode = decode
        self.problem_info = {
            'problem': problem,
            'num_variables': num_variables,
            'num_ancilla': b.num_vars - num_variables,
            **info,
        }

    # ------------------------------------------------------------------
    # Classical helpers
    # ------------------------------------------------------------------

    def _require_hamiltonian(self):
        if self.hamiltonian is None:
            raise InvalidProblemError("No Hamiltonian has been built yet.")

    def energies(self):
        """Energy of every computational basis state (index k has x_i = bit i of k)."""
        self._require_hamiltonian()
        if self.num_qubits > _MAX_ENUMERATION_QUBITS:
            raise InvalidParameterError(
                f"Enumerating 2^{self.num_qubits} states is not feasible "
                f"(limit: {_MAX_ENUMERATION_QUBITS} qubits).")
        idx = np.arange(2 ** self.num_qubits, dtype=np.int64)
        energy = np.full(idx.shape, self._offset, dtype=np.float64)
        # x_i XOR x_j decides the sign of Z_i Z_j; spins are not cached so the
        # working memory stays at a few arrays of length 2^n.
        for i, c in self._h.items():
            energy += c * (1 - 2 * ((idx >> i) & 1))
        for (i, j), c in self._J.items():
            energy += c * (1 - 2 * (((idx >> i) ^ (idx >> j)) & 1))
        return energy

    def bitstring(self, index):
        """Basis-state index -> bitstring in variable order (character i is x_i)."""
        self._require_hamiltonian()
        return format(int(index), f'0{self.num_qubits}b')[::-1]

    def energy(self, bits):
        """Energy of an assignment given as a bitstring / sequence in variable order."""
        self._require_hamiltonian()
        bits = [int(b) for b in bits]
        if len(bits) != self.num_qubits:
            raise InvalidParameterError(f"Expected {self.num_qubits} bits, got {len(bits)}.")
        z = [1 - 2 * b for b in bits]
        total = self._offset
        total += sum(c * z[i] for i, c in self._h.items())
        total += sum(c * z[i] * z[j] for (i, j), c in self._J.items())
        return total

    def decode(self, bits):
        """Translate an assignment into the problem's own terms.

        ``bits`` is a bitstring / sequence in variable order, or a basis-state
        index. The result depends on the problem: chosen vertices, edges or
        subset indices; a ``{vertex: colour}`` or ``{job: start}`` mapping; a
        tour as a list of vertices; ``(p, q)`` for factoring; and so on. The
        assignment is decoded as given - check ``energy(bits)`` (or compare
        with ``ground_states()``) to know whether it is feasible.
        """
        self._require_hamiltonian()
        if isinstance(bits, (Integral, np.integer)):
            bits = self.bitstring(bits)
        bits = [int(x) for x in bits]
        if len(bits) != self.num_qubits:
            raise InvalidParameterError(f"Expected {self.num_qubits} bits, got {len(bits)}.")
        if self._decode is None:
            return bits
        return self._decode(bits)

    def solve(self):
        """Exact solution by enumeration (small instances only).

        Returns a dict with the ground ``energy``, one optimal ``bitstring``,
        its decoded ``solution`` and ``num_optimal`` (count of ground states,
        slack/ancilla configurations included).
        """
        energy, states = self.ground_states()
        return {'energy': energy, 'bitstring': states[0],
                'solution': self.decode(states[0]), 'num_optimal': len(states)}

    def ground_states(self, tol=1e-9):
        """Return ``(ground_energy, [bitstrings])`` by exhaustive enumeration."""
        energies = self.energies()
        ground = energies.min()
        indices = np.flatnonzero(energies <= ground + tol)
        return float(ground), [self.bitstring(k) for k in indices]

    # ------------------------------------------------------------------
    # Graph problems
    # ------------------------------------------------------------------

    def fromGraph(self, G, problem, **kwargs):
        """Build the Hamiltonian for a graph problem.

        ``problem`` is one of :data:`GRAPH_PROBLEMS`. Common keyword arguments:
        ``penalty_A`` (constraint weight), ``k`` (coloring / clique_cover),
        ``terminals`` (steiner_tree), ``max_constraints`` (cycle/cut
        enumeration cap for fes, ufvs, dfvs, mst, steiner_tree).
        """
        self._reset()
        if problem not in GRAPH_PROBLEMS:
            raise InvalidProblemError(f"Problem '{problem}' not supported.")

        graphs = G if problem == 'isomorphism' else (G,)
        if problem == 'isomorphism' and (not isinstance(G, tuple) or len(G) != 2):
            raise InvalidGraphError("Isomorphism requires tuple of two graphs (G1, G2).")
        for g in graphs:
            if not isinstance(g, nx.Graph):
                raise InvalidGraphError("Input is not a valid NetworkX graph.")
            if g.is_multigraph():
                raise InvalidGraphError("Multigraphs are not supported.")
            if nx.number_of_selfloops(g):
                raise InvalidGraphError("Graphs with self-loops are not supported.")
            if g.number_of_nodes() == 0:
                raise InvalidGraphError("Graph has no nodes.")
            if g.is_directed() and problem not in _DIRECTED_OK:
                raise InvalidGraphError(f"Problem '{problem}' requires an undirected graph.")
        if problem == 'dfvs' and not G.is_directed():
            raise InvalidGraphError("DFVS requires a directed graph (DiGraph).")

        b = _IsingBuilder()
        num_variables, info = getattr(self, f'_graph_{problem}')(b, G, kwargs)
        decode = info.pop('decode', None)
        if kwargs:
            raise InvalidParameterError(
                f"Unexpected parameter(s) for '{problem}': {sorted(kwargs)}.")
        self._finalize(b, problem, num_variables, decode=decode, **info)

    @staticmethod
    def _weight(data):
        return data.get('weight', 1)

    def _graph_clique(self, b, G, kw):
        # Maximum clique: -B sum x_v + A sum_{non-edges} x_u x_v, A > B.
        A = _positive('penalty_A', kw.pop('penalty_A', 2.0))
        B = 1.0
        nodes = list(G.nodes())
        b.new_vars(len(nodes))
        for i in range(len(nodes)):
            b.add_x(i, -B)
        for i, j in combinations(range(len(nodes)), 2):
            if not G.has_edge(nodes[i], nodes[j]):
                b.add_xx(i, j, A)
        return len(nodes), {'penalty_A': A, 'decode': _pick(nodes)}

    def _graph_coloring(self, b, G, kw):
        k = _positive_int('k', kw.pop('k', 3))
        A = _positive('penalty_A', kw.pop('penalty_A', 2.0))
        nodes = list(G.nodes())
        idx = {v: i for i, v in enumerate(nodes)}
        n = len(nodes)
        b.new_vars(n * k)
        for v in range(n):
            b.one_hot([v * k + c for c in range(k)], A)
        for u, v in G.edges():
            for c in range(k):
                b.add_xx(idx[u] * k + c, idx[v] * k + c, A)
        return n * k, {'penalty_A': A, 'k': k, 'decode': _assign(nodes, list(range(k)))}

    def _graph_covering(self, b, G, kw):
        # Minimum vertex cover: B sum x_v + A sum_{uv} (1 - x_u)(1 - x_v), A > B.
        A = _positive('penalty_A', kw.pop('penalty_A', 2.0))
        B = 1.0
        nodes = list(G.nodes())
        idx = {v: i for i, v in enumerate(nodes)}
        b.new_vars(len(nodes))
        for i in range(len(nodes)):
            b.add_x(i, B)
        for u, v in G.edges():
            b.add_product((1.0, {idx[u]: -1.0}), (1.0, {idx[v]: -1.0}), A)
        return len(nodes), {'penalty_A': A, 'decode': _pick(nodes)}

    def _graph_partition(self, b, G, kw):
        # Lucas 2.2: A (sum s_v)^2 + B sum_{uv} (1 - s_u s_v) / 2.
        nodes = list(G.nodes())
        idx = {v: i for i, v in enumerate(nodes)}
        n = len(nodes)
        B = 1.0
        max_degree = max((d for _, d in G.degree()), default=0)
        A = _positive('penalty_A', kw.pop('penalty_A', B * min(2 * max_degree, n) / 8 + 1))
        b.new_vars(n)
        for i in range(n):
            for j in range(n):
                b.add_zz(i, j, A)
        for u, v in G.edges():
            b.add_constant(B / 2)
            b.add_zz(idx[u], idx[v], -B / 2)
        return n, {'penalty_A': A, 'decode': _two_sides(nodes)}

    def _tour_constraints(self, b, G, A, cyclic=True):
        nodes = list(G.nodes())
        n = len(nodes)
        b.new_vars(n * n)
        for v in range(n):
            b.one_hot([v * n + p for p in range(n)], A)
        for p in range(n):
            b.one_hot([v * n + p for v in range(n)], A)
        for p in range(n if cyclic else n - 1):
            p_next = (p + 1) % n
            for u in range(n):
                for v in range(n):
                    if u != v and not G.has_edge(nodes[u], nodes[v]):
                        b.add_xx(u * n + p, v * n + p_next, A)
        return nodes, n

    def _graph_hamiltonian_path(self, b, G, kw):
        # As the cycle, without the edge from the last position back to the first.
        A = _positive('penalty_A', kw.pop('penalty_A', 1.0))
        nodes, n = self._tour_constraints(b, G, A, cyclic=False)
        return n * n, {'penalty_A': A, 'decode': _order(nodes)}

    def _graph_hamiltonian(self, b, G, kw):
        # x[v, p] at qubit v * n + p: vertex v is visited at position p.
        A = _positive('penalty_A', kw.pop('penalty_A', 1.0))
        nodes, n = self._tour_constraints(b, G, A)
        return n * n, {'penalty_A': A, 'decode': _order(nodes)}

    def _graph_tsp(self, b, G, kw):
        weights = [self._weight(d) for _, _, d in G.edges(data=True)]
        if any(w < 0 for w in weights):
            raise InvalidGraphError("TSP requires non-negative edge weights.")
        n = G.number_of_nodes()
        B = 1.0
        A = _positive('penalty_A', kw.pop('penalty_A', B * max(weights, default=1) * n + 1))
        nodes, n = self._tour_constraints(b, G, A)
        idx = {v: i for i, v in enumerate(nodes)}
        for u, v, data in G.edges(data=True):
            w = B * self._weight(data)
            for p in range(n):
                p_next = (p + 1) % n
                b.add_xx(idx[u] * n + p, idx[v] * n + p_next, w)
                if not G.is_directed() and n > 2:
                    b.add_xx(idx[v] * n + p, idx[u] * n + p_next, w)
        return n * n, {'penalty_A': A, 'decode': _order(nodes)}

    def _graph_clique_cover(self, b, G, kw):
        k = _positive_int('k', kw.pop('k', 2))
        A = _positive('penalty_A', kw.pop('penalty_A', 2.0))
        nodes = list(G.nodes())
        n = len(nodes)
        b.new_vars(n * k)
        for v in range(n):
            b.one_hot([v * k + c for c in range(k)], A)
        for i, j in combinations(range(n), 2):
            if not G.has_edge(nodes[i], nodes[j]):
                for c in range(k):
                    b.add_xx(i * k + c, j * k + c, A)
        return n * k, {'penalty_A': A, 'k': k, 'decode': _assign(nodes, list(range(k)))}

    def _graph_minimal_maximal_matching(self, b, G, kw):
        # Lucas 4.5: A (two chosen edges share a vertex)
        #          + B sum_{uv} (1 - y_u)(1 - y_v), y_v = number of chosen edges at v
        #          + C sum x_e,  with A > (max_degree - 2) B and B > C.
        edges = list(G.edges())
        if not edges:
            raise InvalidGraphError("Graph has no edges.")
        incident = defaultdict(list)
        for e, (u, v) in enumerate(edges):
            incident[u].append(e)
            incident[v].append(e)
        max_degree = max(len(es) for es in incident.values())
        C = 1.0
        B = 2.0
        A = _positive('penalty_A', kw.pop('penalty_A', B * max_degree + 1))
        b.new_vars(len(edges))
        for e in range(len(edges)):
            b.add_x(e, C)
        for es in incident.values():
            for e1, e2 in combinations(es, 2):
                b.add_xx(e1, e2, A)
        for u, v in edges:
            b.add_product((1.0, {e: -1.0 for e in incident[u]}),
                          (1.0, {e: -1.0 for e in incident[v]}), B)
        return len(edges), {'penalty_A': A, 'penalty_B': B, 'decode': _pick(edges)}

    @staticmethod
    def _edge_index(G):
        edges = list(G.edges(data=True))
        index = {}
        for e, (u, v, _) in enumerate(edges):
            index[(u, v)] = e
            if not G.is_directed():
                index[(v, u)] = e
        return edges, index

    @staticmethod
    def _cycles(G, limit):
        cycles = []
        for cycle in nx.simple_cycles(G):
            cycles.append(cycle)
            if len(cycles) > limit:
                raise InvalidParameterError(
                    f"Graph has more than max_constraints={limit} simple cycles; "
                    "use a smaller instance or raise max_constraints.")
        return cycles

    def _graph_fes(self, b, G, kw):
        # Minimum feedback edge set: every cycle must lose at least one edge.
        if self._encoding(kw) == 'polynomial':
            return self._fes_heights(b, G, kw)
        A = _positive('penalty_A', kw.pop('penalty_A', 2.0))
        limit = _positive_int('max_constraints', kw.pop('max_constraints', _DEFAULT_MAX_CONSTRAINTS))
        B = 1.0
        edges, index = self._edge_index(G)
        if not edges:
            raise InvalidGraphError("Graph has no edges.")
        b.new_vars(len(edges))
        for e in range(len(edges)):
            b.add_x(e, B)
        cycle_sets = [
            frozenset(index[(c[i], c[(i + 1) % len(c)])] for i in range(len(c)))
            for c in self._cycles(G, limit)
        ]
        for cycle in _minimal_sets(cycle_sets):
            b.at_least_one(sorted(cycle), A)
        return len(edges), {'penalty_A': A, 'decode': _pick([(u, v) for u, v, _ in edges])}

    def _feedback_vertex_set(self, b, G, kw):
        A = _positive('penalty_A', kw.pop('penalty_A', 2.0))
        limit = _positive_int('max_constraints', kw.pop('max_constraints', _DEFAULT_MAX_CONSTRAINTS))
        B = 1.0
        nodes = list(G.nodes())
        idx = {v: i for i, v in enumerate(nodes)}
        b.new_vars(len(nodes))
        for i in range(len(nodes)):
            b.add_x(i, B)
        cycle_sets = [frozenset(idx[v] for v in c) for c in self._cycles(G, limit)]
        for cycle in _minimal_sets(cycle_sets):
            b.at_least_one(sorted(cycle), A)
        return len(nodes), {'penalty_A': A, 'decode': _pick(nodes)}

    @staticmethod
    def _encoding(kw):
        encoding = kw.pop('encoding', 'enumerate')
        if encoding not in _ENCODINGS:
            raise InvalidParameterError(f"encoding must be one of {_ENCODINGS}, got {encoding!r}.")
        return encoding

    def _graph_dfvs(self, b, G, kw):
        if self._encoding(kw) == 'enumerate':
            return self._feedback_vertex_set(b, G, kw)
        # Lucas 8.3: y_v = vertex removed, h[v, i] = kept vertex v has height i.
        #   A sum_v (1 - y_v - sum_i h[v, i])^2 + A sum_{u->v} sum_{i >= j} h[u, i] h[v, j]
        #   + B sum_v y_v,  A > B.  n + n * num_heights qubits.
        A = _positive('penalty_A', kw.pop('penalty_A', 2.0))
        B = 1.0
        nodes = list(G.nodes())
        idx = {v: i for i, v in enumerate(nodes)}
        n = len(nodes)
        levels = _positive_int('num_heights', kw.pop('num_heights', n))
        b.new_vars(n)
        height = [b.new_vars(levels) for _ in range(n)]
        for v in range(n):
            b.add_x(v, B)
            b.add_square((1.0, {v: -1.0, **{q: -1.0 for q in height[v]}}), A)
        for u, v in G.edges():
            for i in range(levels):
                for j in range(i + 1):
                    b.add_xx(height[idx[u]][i], height[idx[v]][j], A)
        return n, {'penalty_A': A, 'encoding': 'polynomial', 'decode': _pick(nodes)}

    def _fes_heights(self, b, G, kw):
        # Directed feedback edge set in polynomial size (after Lucas 8.5):
        # y_e = edge removed, h[v, i] = vertex v has height i,
        # z[e, i] = edge e = (u -> v) is kept and u has height i.
        #   A sum_v (1 - sum_i h[v, i])^2 + A sum_e (1 - y_e - sum_i z[e, i])^2
        #   + A sum_{e, i} z[e, i] (1 - h[u, i]) + A sum_{e, i} sum_{j <= i} z[e, i] h[v, j]
        #   + B sum_e y_e,  A > B.
        if not G.is_directed():
            raise InvalidParameterError(
                "The polynomial FES encoding is for directed graphs; an undirected "
                "feedback edge set is just the complement of a spanning forest.")
        A = _positive('penalty_A', kw.pop('penalty_A', 2.0))
        B = 1.0
        nodes = list(G.nodes())
        idx = {v: i for i, v in enumerate(nodes)}
        edges = list(G.edges())
        if not edges:
            raise InvalidGraphError("Graph has no edges.")
        n = len(nodes)
        levels = _positive_int('num_heights', kw.pop('num_heights', n))
        b.new_vars(len(edges))
        height = [b.new_vars(levels) for _ in range(n)]
        for v in range(n):
            b.one_hot(height[v], A)
        for e, (u, v) in enumerate(edges):
            z = b.new_vars(levels)
            b.add_x(e, B)
            b.add_square((1.0, {e: -1.0, **{q: -1.0 for q in z}}), A)
            for i in range(levels):
                b.add_product((0.0, {z[i]: 1.0}), (1.0, {height[idx[u]][i]: -1.0}), A)
                for j in range(i + 1):
                    b.add_xx(z[i], height[idx[v]][j], A)
        return len(edges), {'penalty_A': A, 'encoding': 'polynomial', 'decode': _pick(edges)}

    def _depth_structure(self, b, G, A, levels, required, single_root):
        """Rooted forest via depths. x[v][d] = v is in the forest at depth d;
        z[(u, v, d)] = v sits at depth d with parent u. All penalties are
        non-negative and vanish exactly on rooted forests (one tree if
        ``single_root``) that contain every vertex in ``required``."""
        nodes = list(G.nodes())
        x = {v: b.new_vars(levels + 1) for v in nodes}
        z = {}
        for u, v in G.edges():
            for d in range(1, levels + 1):
                z[(u, v, d)] = b.new_vars(1)[0]
                z[(v, u, d)] = b.new_vars(1)[0]
        for v in nodes:
            if v in required:
                b.one_hot(x[v], A)
            else:
                b.at_most_one(x[v], A)
        if single_root:
            b.one_hot([x[v][0] for v in nodes], A)
        for v in nodes:
            for d in range(1, levels + 1):
                terms = {x[v][d]: 1.0}
                for u in G.neighbors(v):
                    terms[z[(u, v, d)]] = -1.0
                b.add_square((0.0, terms), A)
        for (u, v, d), var in z.items():
            b.add_product((0.0, {var: 1.0}), (1.0, {x[u][d - 1]: -1.0}), A)
        return x, z

    def _max_depth(self, G, kw):
        return _positive_int('max_depth', kw.pop('max_depth', max(G.number_of_nodes() - 1, 1)))

    def _tree_polynomial(self, b, G, kw, required, problem_info):
        """Minimum weight tree containing ``required`` (Lucas 8.1 / 8.2 style)."""
        edges, index = self._edge_index(G)
        if not edges:
            raise InvalidGraphError("Graph has no edges.")
        if any(self._weight(d) <= 0 for _, _, d in edges):
            raise InvalidGraphError("The polynomial tree encoding requires positive edge weights.")
        B = 1.0
        total = sum(self._weight(d) for _, _, d in edges)
        A = _positive('penalty_A', kw.pop('penalty_A', B * total + 1))
        max_degree = kw.pop('max_degree', None)
        levels = self._max_depth(G, kw)
        _, z = self._depth_structure(b, G, A, levels, set(required), single_root=True)
        edge_qubits = defaultdict(list)
        at_vertex = defaultdict(list)
        for (u, v, _), var in z.items():
            b.add_x(var, B * self._weight(G[u][v]))
            edge_qubits[index[(u, v)]].append(var)
            at_vertex[u].append(var)
            at_vertex[v].append(var)
        num_variables = b.num_vars
        if max_degree is not None:
            max_degree = _positive_int('max_degree', max_degree)
            for v in G.nodes():
                terms = {var: 1.0 for var in at_vertex[v]}
                for s, coeff in b.slack(max_degree).items():
                    terms[s] = float(coeff)
                b.add_square((-float(max_degree), terms), A)
        return num_variables, {'penalty_A': A, 'encoding': 'polynomial',
                               'edge_qubits': dict(edge_qubits), **problem_info, 'decode': lambda bits: [edges[e][:2] for e in sorted(edge_qubits) if any(bits[q] for q in edge_qubits[e])]}

    def _graph_ufvs(self, b, G, kw):
        if self._encoding(kw) == 'enumerate':
            return self._feedback_vertex_set(b, G, kw)
        # Maximum induced forest via depths (in the spirit of Lucas 8.4). With
        # kept_v = sum_d x[v][d] and link_e = sum of parent variables on edge e:
        #   B sum_v (1 - kept_v)                      vertices removed
        #   + C sum_{uv in E} (kept_u kept_v - link_uv)  every surviving edge is a tree edge
        #   + A * (depth structure),  A >> C > B.
        C = _positive('penalty_A', kw.pop('penalty_A', 2.0))
        B = 1.0
        max_degree = max((d for _, d in G.degree()), default=0)
        A = 2 * C * (max_degree + 1)
        levels = self._max_depth(G, kw)
        nodes = list(G.nodes())
        x, z = self._depth_structure(b, G, A, levels, set(), single_root=False)
        for v in nodes:
            b.add_constant(B)
            for q in x[v]:
                b.add_x(q, -B)
        for u, v in G.edges():
            b.add_product((0.0, {q: 1.0 for q in x[u]}), (0.0, {q: 1.0 for q in x[v]}), C)
        for var in z.values():
            b.add_x(var, -C)
        return b.num_vars, {'penalty_A': C, 'encoding': 'polynomial',
                            'vertex_qubits': {i: list(x[v]) for i, v in enumerate(nodes)}, 'decode': lambda bits: [v for v in nodes if not any(bits[q] for q in x[v])]}

    def _graph_mst(self, b, G, kw):
        # B sum w_e x_e + A (sum x_e - (n - 1))^2
        #   + A sum_cycles (sum_{e in C} x_e + slack - (|C| - 1))^2
        # Optional max_degree adds A (sum_{e at v} x_e + slack - max_degree)^2 per
        # vertex (Lucas 8.1, the NP-hard degree-constrained variant).
        if not nx.is_connected(G):
            raise InvalidGraphError("MST requires a connected graph.")
        if self._encoding(kw) == 'polynomial':
            return self._tree_polynomial(b, G, kw, G.nodes(), {})
        limit = _positive_int('max_constraints', kw.pop('max_constraints', _DEFAULT_MAX_CONSTRAINTS))
        max_degree = kw.pop('max_degree', None)
        edges, index = self._edge_index(G)
        if not edges:
            raise InvalidGraphError("Graph has no edges.")
        B = 1.0
        total = sum(abs(self._weight(d)) for _, _, d in edges)
        A = _positive('penalty_A', kw.pop('penalty_A', B * total + 1))
        n = G.number_of_nodes()
        b.new_vars(len(edges))
        for e, (_, _, data) in enumerate(edges):
            b.add_x(e, B * self._weight(data))
        b.add_square((-(n - 1.0), {e: 1.0 for e in range(len(edges))}), A)
        for c in self._cycles(G, limit):
            cycle = sorted({index[(c[i], c[(i + 1) % len(c)])] for i in range(len(c))})
            terms = {e: 1.0 for e in cycle}
            for s, coeff in b.slack(len(cycle) - 1).items():
                terms[s] = float(coeff)
            b.add_square((-(len(cycle) - 1.0), terms), A)
        if max_degree is not None:
            max_degree = _positive_int('max_degree', max_degree)
            for v in G.nodes():
                terms = {index[(v, u)]: 1.0 for u in G.neighbors(v)}
                for s, coeff in b.slack(max_degree).items():
                    terms[s] = float(coeff)
                b.add_square((-float(max_degree), terms), A)
        return len(edges), {'penalty_A': A, 'decode': _pick([(u, v) for u, v, _ in edges])}

    def _graph_steiner_tree(self, b, G, kw):
        # B sum w_e x_e + A sum_cuts (sum_{e in cut} x_e - 1 - slack)^2 over every
        # minimal edge cut separating two terminals. Positive weights make the
        # optimum a tree.
        nodes = list(G.nodes())
        terminals = list(dict.fromkeys(kw.pop('terminals', nodes)))
        if not terminals or any(t not in G for t in terminals):
            raise InvalidParameterError("terminals must be a non-empty list of graph nodes.")
        edges, _ = self._edge_index(G)
        if not edges:
            raise InvalidGraphError("Graph has no edges.")
        if any(self._weight(d) <= 0 for _, _, d in edges):
            raise InvalidGraphError("Steiner tree requires positive edge weights.")
        component = nx.node_connected_component(G, terminals[0])
        if any(t not in component for t in terminals):
            raise InvalidGraphError("Terminals are not all in one connected component.")
        if self._encoding(kw) == 'polynomial':
            return self._tree_polynomial(b, G, kw, terminals, {'terminals': terminals})
        limit = _positive_int('max_constraints', kw.pop('max_constraints', _DEFAULT_MAX_CONSTRAINTS))
        B = 1.0
        total = sum(self._weight(d) for _, _, d in edges)
        A = _positive('penalty_A', kw.pop('penalty_A', B * total + 1))
        b.new_vars(len(edges))
        for e, (_, _, data) in enumerate(edges):
            b.add_x(e, B * self._weight(data))

        root = terminals[0]
        other_terminals = set(terminals[1:])
        free = [v for v in component if v != root]
        cuts = set()
        if other_terminals:
            for size in range(len(free)):
                for extra in combinations(free, size):
                    side = {root, *extra}
                    if other_terminals <= side:
                        continue
                    rest = component - side
                    if not nx.is_connected(G.subgraph(side)) or not nx.is_connected(G.subgraph(rest)):
                        continue
                    cuts.add(frozenset(e for e, (u, v, _) in enumerate(edges)
                                       if (u in side) != (v in side)))
                    if len(cuts) > limit:
                        raise InvalidParameterError(
                            f"More than max_constraints={limit} terminal cuts; "
                            "use a smaller instance or raise max_constraints.")
        for cut in sorted(cuts, key=sorted):
            b.at_least_one(sorted(cut), A)
        return len(edges), {'penalty_A': A, 'terminals': terminals, 'decode': _pick([(u, v) for u, v, _ in edges])}

    def _graph_isomorphism(self, b, G, kw):
        # x[u, v] at qubit u * n + v: vertex u of G1 maps to vertex v of G2.
        G1, G2 = G
        A = _positive('penalty_A', kw.pop('penalty_A', 1.0))
        n = G1.number_of_nodes()
        if n != G2.number_of_nodes():
            raise InvalidGraphError("Graphs must have same number of vertices.")
        nodes1 = list(G1.nodes())
        nodes2 = list(G2.nodes())
        b.new_vars(n * n)
        for u in range(n):
            b.one_hot([u * n + v for v in range(n)], A)
        for v in range(n):
            b.one_hot([u * n + v for u in range(n)], A)
        for u1, u2 in combinations(range(n), 2):
            edge1 = G1.has_edge(nodes1[u1], nodes1[u2])
            for v1 in range(n):
                for v2 in range(n):
                    if v1 != v2 and edge1 != G2.has_edge(nodes2[v1], nodes2[v2]):
                        b.add_xx(u1 * n + v1, u2 * n + v2, A)
        return n * n, {'penalty_A': A, 'decode': _assign(nodes1, nodes2)}


    # -- additional graph problems ------------------------------------------

    def _graph_independent_set(self, b, G, kw):
        # Maximum independent set: -B sum x_v + A sum_{uv in E} x_u x_v, A > B.
        A = _positive('penalty_A', kw.pop('penalty_A', 2.0))
        B = 1.0
        nodes = list(G.nodes())
        idx = {v: i for i, v in enumerate(nodes)}
        b.new_vars(len(nodes))
        for i in range(len(nodes)):
            b.add_x(i, -B)
        for u, v in G.edges():
            b.add_xx(idx[u], idx[v], A)
        return len(nodes), {'penalty_A': A, 'decode': _pick(nodes)}

    def _graph_chromatic_number(self, b, G, kw):
        # x[v, c] at v * K + c, then u_c = "colour c is used".
        #   A (one colour per vertex) + A (adjacent vertices differ)
        #   + A sum x[v, c] (1 - u_c) + B sum_c u_c,  A > B.
        nodes = list(G.nodes())
        idx = {v: i for i, v in enumerate(nodes)}
        n = len(nodes)
        max_degree = max((d for _, d in G.degree()), default=0)
        K = _positive_int('max_colors', kw.pop('max_colors', max_degree + 1))
        A = _positive('penalty_A', kw.pop('penalty_A', 2.0))
        B = 1.0
        b.new_vars(n * K)
        used = b.new_vars(K)
        for v in range(n):
            b.one_hot([v * K + c for c in range(K)], A)
            for c in range(K):
                b.add_product((0.0, {v * K + c: 1.0}), (1.0, {used[c]: -1.0}), A)
        for u, v in G.edges():
            for c in range(K):
                b.add_xx(idx[u] * K + c, idx[v] * K + c, A)
        for c in range(K):
            b.add_x(used[c], B)
        return n * K + K, {'penalty_A': A, 'max_colors': K, 'decode': _assign(nodes, list(range(K)))}

    def _graph_max_cut(self, b, G, kw):
        # Energy = -(weight of cut edges); no constraints.
        nodes = list(G.nodes())
        idx = {v: i for i, v in enumerate(nodes)}
        b.new_vars(len(nodes))
        for u, v, data in G.edges(data=True):
            w = self._weight(data)
            b.add_constant(-w / 2)
            b.add_zz(idx[u], idx[v], w / 2)
        return len(nodes), {'decode': _two_sides(nodes)}

    def _graph_max_k_cut(self, b, G, kw):
        # x[v, c] at v * k + c. Energy = -(weight of edges between different parts).
        k = _positive_int('k', kw.pop('k', 3))
        nodes = list(G.nodes())
        idx = {v: i for i, v in enumerate(nodes)}
        n = len(nodes)
        if any(self._weight(d) < 0 for _, _, d in G.edges(data=True)):
            raise InvalidGraphError("max_k_cut requires non-negative edge weights.")
        heaviest = max((d for _, d in G.degree(weight='weight')), default=0)
        A = _positive('penalty_A', kw.pop('penalty_A', heaviest + 1))
        b.new_vars(n * k)
        for v in range(n):
            b.one_hot([v * k + c for c in range(k)], A)
        for u, v, data in G.edges(data=True):
            w = self._weight(data)
            b.add_constant(-w)
            for c in range(k):
                b.add_xx(idx[u] * k + c, idx[v] * k + c, w)
        return n * k, {'penalty_A': A, 'k': k, 'decode': _assign(nodes, list(range(k)))}

    def _graph_dominating_set(self, b, G, kw):
        # B sum x_v + A sum_v (sum_{u in N[v]} x_u - 1 - slack)^2, A > B.
        A = _positive('penalty_A', kw.pop('penalty_A', 2.0))
        B = 1.0
        nodes = list(G.nodes())
        idx = {v: i for i, v in enumerate(nodes)}
        b.new_vars(len(nodes))
        for i in range(len(nodes)):
            b.add_x(i, B)
        closed = [frozenset([idx[v], *(idx[u] for u in G.neighbors(v))]) for v in nodes]
        for group in _minimal_sets(closed):
            b.at_least_one(sorted(group), A)
        return len(nodes), {'penalty_A': A, 'decode': _pick(nodes)}

    def _graph_linear_arrangement(self, b, G, kw):
        # Minimum linear arrangement: x[v, p] at v * n + p, a permutation matrix;
        # objective sum_{uv in E} |p - q| x[u, p] x[v, q].
        nodes = list(G.nodes())
        idx = {v: i for i, v in enumerate(nodes)}
        n = len(nodes)
        max_degree = max((d for _, d in G.degree()), default=0)
        A = _positive('penalty_A', kw.pop('penalty_A', max_degree * (n - 1) + 1))
        b.new_vars(n * n)
        for v in range(n):
            b.one_hot([v * n + p for p in range(n)], A)
        for p in range(n):
            b.one_hot([v * n + p for v in range(n)], A)
        for u, v in G.edges():
            for p in range(n):
                for q in range(n):
                    if p != q:
                        b.add_xx(idx[u] * n + p, idx[v] * n + q, abs(p - q))
        return n * n, {'penalty_A': A, 'decode': _assign(nodes, list(range(n)))}

    def _graph_burning(self, b, G, kw):
        # Can the graph be burned in k rounds? x[v, i] at v * k + i: the fire
        # lit in round i starts at v. Round i reaches distance k - 1 - i, so
        # each vertex needs a source within reach (ground energy 0 iff yes).
        nodes = list(G.nodes())
        idx = {v: i for i, v in enumerate(nodes)}
        n = len(nodes)
        k = _positive_int('k', kw.pop('k', 2))
        A = _positive('penalty_A', kw.pop('penalty_A', 1.0))
        dist = dict(nx.all_pairs_shortest_path_length(G))
        b.new_vars(n * k)
        for i in range(k):
            b.one_hot([v * k + i for v in range(n)], A)
        for v in nodes:
            reach = [idx[u] * k + i for i in range(k) for u in nodes
                     if dist[u].get(v, n) <= k - 1 - i]
            b.at_least_one(reach, A, max_total=k)
        return n * k, {'penalty_A': A, 'k': k, 'decode': lambda bits: [[v for i_v, v in enumerate(nodes) if bits[i_v * k + i]] for i in range(k)]}

    def _graph_metric_dimension(self, b, G, kw):
        # Smallest resolving set: for every pair u != v some chosen s has
        # d(s, u) != d(s, v).  B sum x_s + A sum_pairs (sum_{s resolves} x_s - 1 - slack)^2.
        if not nx.is_connected(G):
            raise InvalidGraphError("metric_dimension requires a connected graph.")
        A = _positive('penalty_A', kw.pop('penalty_A', 2.0))
        B = 1.0
        nodes = list(G.nodes())
        dist = dict(nx.all_pairs_shortest_path_length(G))
        b.new_vars(len(nodes))
        for i in range(len(nodes)):
            b.add_x(i, B)
        groups = [frozenset(i for i, s in enumerate(nodes) if dist[s][u] != dist[s][v])
                  for u, v in combinations(nodes, 2)]
        for group in _minimal_sets(groups):
            b.at_least_one(sorted(group), A)
        return len(nodes), {'penalty_A': A, 'decode': _pick(nodes)}

    def _forcing_layers(self, b, G, A, initial, steps):
        """Colour-change (zero forcing) rule over ``steps`` synchronous rounds.

        blue[v][t] = v is blue after t rounds (blue[v][0] = initial[v]);
        f[(u, v, t)] = u forces v in round t + 1, allowed only when u and all
        its other neighbours are blue after round t. Every vertex must be blue
        at the end. All penalties are non-negative.
        """
        nodes = list(G.nodes())
        blue = {v: [initial[v]] + b.new_vars(steps) for v in nodes}
        for t in range(steps):
            force = {}
            for u in nodes:
                for v in G.neighbors(u):
                    f = b.new_vars(1)[0]
                    force[(u, v)] = f
                    for w in [u, *(w for w in G.neighbors(u) if w != v)]:
                        b.add_product((0.0, {f: 1.0}), (1.0, {blue[w][t]: -1.0}), A)
            for v in nodes:
                terms = {blue[v][t + 1]: 1.0, blue[v][t]: -1.0}
                for u in G.neighbors(v):
                    terms[force[(u, v)]] = -1.0
                b.add_square((0.0, terms), A)
        for v in nodes:
            b.add_product((1.0, {blue[v][steps]: -1.0}), (1.0, {}), A)

    def _graph_zero_forcing(self, b, G, kw):
        # Minimum zero forcing set that colours the graph within `steps` rounds:
        # B sum_v blue[v][0] + A * (forcing rules), A > B.
        A = _positive('penalty_A', kw.pop('penalty_A', 2.0))
        B = 1.0
        nodes = list(G.nodes())
        steps = _positive_int('steps', kw.pop('steps', max(len(nodes) - 1, 1)))
        start = b.new_vars(len(nodes))
        for q in start:
            b.add_x(q, B)
        self._forcing_layers(b, G, A, dict(zip(nodes, start)), steps)
        return len(nodes), {'penalty_A': A, 'steps': steps, 'decode': _pick(nodes)}

    def _graph_power_domination(self, b, G, kw):
        # Minimum power dominating set (PMU placement): chosen vertices observe
        # their closed neighbourhoods, then the zero forcing rule propagates for
        # `steps` rounds.  B sum_v s_v + A sum_v (sum_{u in N[v]} s_u - blue[v][0] - slack)^2
        # + A * (forcing rules), A > B.
        A = _positive('penalty_A', kw.pop('penalty_A', 2.0))
        B = 1.0
        nodes = list(G.nodes())
        idx = {v: i for i, v in enumerate(nodes)}
        steps = kw.pop('steps', max(len(nodes) - 1, 1))
        if not isinstance(steps, Integral) or isinstance(steps, bool) or steps < 0:
            raise InvalidParameterError(f"steps must be a non-negative integer, got {steps!r}.")
        chosen = b.new_vars(len(nodes))
        for q in chosen:
            b.add_x(q, B)
        observed = dict(zip(nodes, b.new_vars(len(nodes))))
        for v in nodes:
            terms = {chosen[idx[u]]: 1.0 for u in [v, *G.neighbors(v)]}
            size = len(terms)
            terms[observed[v]] = -1.0
            for s, coeff in b.slack(size).items():
                terms[s] = -float(coeff)
            b.add_square((0.0, terms), A)
        self._forcing_layers(b, G, A, observed, int(steps))
        return len(nodes), {'penalty_A': A, 'steps': int(steps), 'decode': _pick(nodes)}

    # ------------------------------------------------------------------
    # Set / number problems
    # ------------------------------------------------------------------

    def fromSet(self, S, problem, **kwargs):
        """Build the Hamiltonian for a set problem (one of :data:`SET_PROBLEMS`).

        * ``partition``: sequence of numbers (duplicates allowed).
        * ``exact_cover`` / ``set_packing`` / ``set_cover``: dict with
          ``subsets`` and optionally ``universe`` (defaults to their union).
        * ``sat``: dict with ``num_variables`` and ``clauses``; a clause is a
          list of 1-3 ``(variable, negated)`` literals.
        * ``knapsack``: dict with integer ``weights``, ``values``, ``capacity``.
        """
        self._reset()
        if problem not in SET_PROBLEMS:
            raise InvalidProblemError(f"Problem '{problem}' not supported.")
        b = _IsingBuilder()
        num_variables, info = getattr(self, f'_set_{problem}')(b, S, kwargs)
        decode = info.pop('decode', None)
        if kwargs:
            raise InvalidParameterError(
                f"Unexpected parameter(s) for '{problem}': {sorted(kwargs)}.")
        self._finalize(b, problem, num_variables, decode=decode, **info)

    def _set_partition(self, b, S, kw):
        # (sum_i n_i s_i)^2: energy is the squared difference of the two sums.
        if isinstance(S, dict):
            S = S.get('elements', [])
        if isinstance(S, (str, bytes)) or not hasattr(S, '__iter__'):
            raise InvalidSetError("Input is not a valid collection of numbers.")
        values = list(S)
        if not values:
            raise InvalidSetError("Partition requires at least one number.")
        if any(isinstance(v, bool) or not isinstance(v, (Real, np.number)) for v in values):
            raise InvalidSetError("Partition elements must be numbers.")
        n = len(values)
        b.new_vars(n)
        for i in range(n):
            for j in range(n):
                b.add_zz(i, j, values[i] * values[j])
        return n, {'decode': _two_sides(values)}

    @staticmethod
    def _subset_instance(S, name):
        if not isinstance(S, dict) or 'subsets' not in S:
            raise InvalidSetError(f"{name} requires dict with 'universe' and 'subsets'.")
        subsets = [set(s) for s in S['subsets']]
        if not subsets:
            raise InvalidSetError(f"{name} requires at least one subset.")
        universe = list(dict.fromkeys(S.get('universe') or sorted(set().union(*subsets), key=repr)))
        return universe, subsets

    def _set_exact_cover(self, b, S, kw):
        universe, subsets = self._subset_instance(S, "Exact cover")
        A = _positive('penalty_A', kw.pop('penalty_A', 1.0))
        b.new_vars(len(subsets))
        for alpha in universe:
            b.one_hot([i for i, s in enumerate(subsets) if alpha in s], A)
        return len(subsets), {'penalty_A': A, 'decode': _pick(range(len(subsets)))}

    def _set_set_packing(self, b, S, kw):
        # Maximum set packing: -B sum x_i + A sum_{overlapping pairs} x_i x_j, A > B.
        _, subsets = self._subset_instance(S, "Set packing")
        A = _positive('penalty_A', kw.pop('penalty_A', 2.0))
        B = 1.0
        b.new_vars(len(subsets))
        for i in range(len(subsets)):
            b.add_x(i, -B)
        for i, j in combinations(range(len(subsets)), 2):
            if subsets[i] & subsets[j]:
                b.add_xx(i, j, A)
        return len(subsets), {'penalty_A': A, 'decode': _pick(range(len(subsets)))}

    def _set_set_cover(self, b, S, kw):
        # Minimum set cover: B sum x_i + A sum_alpha (sum_{i ni alpha} x_i - 1 - slack)^2.
        universe, subsets = self._subset_instance(S, "Set cover")
        A = _positive('penalty_A', kw.pop('penalty_A', 2.0))
        B = 1.0
        b.new_vars(len(subsets))
        for i in range(len(subsets)):
            b.add_x(i, B)
        groups = []
        for alpha in universe:
            containing = frozenset(i for i, s in enumerate(subsets) if alpha in s)
            if not containing:
                raise InvalidSetError(f"Element {alpha!r} is not in any subset.")
            groups.append(containing)
        for group in _minimal_sets(groups):
            b.at_least_one(sorted(group), A)
        return len(subsets), {'penalty_A': A, 'decode': _pick(range(len(subsets)))}

    def _set_sat(self, b, S, kw):
        # Weighted MAX-SAT: A * weight per violated clause ('weights' is optional,
        # default 1 each, so the ground energy counts violated clauses); 3-literal clauses use one
        # ancilla w = y1 * y2 (Rosenberg reduction), y_i = "literal i is false".
        if not isinstance(S, dict):
            raise InvalidSetError("SAT requires dict with 'num_variables' and 'clauses'.")
        n = S.get('num_variables', 0)
        clauses = [list(c) for c in S.get('clauses', [])]
        if not isinstance(n, Integral) or n < 1:
            raise InvalidSetError("SAT requires a positive 'num_variables'.")
        A0 = _positive('penalty_A', kw.pop('penalty_A', 1.0))
        clause_weights = list(S.get('weights') or [1.0] * len(clauses))
        if len(clause_weights) != len(clauses) or any(w <= 0 for w in clause_weights):
            raise InvalidSetError("SAT 'weights' must be one positive number per clause.")
        b.new_vars(n)
        for clause, clause_weight in zip(clauses, clause_weights):
            A = A0 * clause_weight
            P = 2 * A
            if not 1 <= len(clause) <= 3:
                raise InvalidSetError("SAT clauses must have 1 to 3 literals.")
            false = []
            for var, negated in clause:
                if not isinstance(var, Integral) or not 0 <= var < n:
                    raise InvalidSetError(f"SAT variable index {var!r} out of range.")
                false.append((0.0, {var: 1.0}) if negated else (1.0, {var: -1.0}))
            if len(false) == 1:
                b.add_product(false[0], (1.0, {}), A)
            elif len(false) == 2:
                b.add_product(false[0], false[1], A)
            else:
                w = (0.0, {b.new_vars(1)[0]: 1.0})
                b.add_product(w, false[2], A)
                b.add_product(false[0], false[1], P)
                b.add_product(false[0], w, -2 * P)
                b.add_product(false[1], w, -2 * P)
                b.add_product(w, (1.0, {}), 3 * P)
        return n, {'penalty_A': A0, 'decode': lambda bits: [bool(x) for x in bits[:n]]}

    def _set_knapsack(self, b, S, kw):
        # -B sum v_i x_i + A (sum w_i x_i + slack - capacity)^2, A > B max(v).
        if not isinstance(S, dict):
            raise InvalidSetError("Knapsack requires dict with 'weights', 'values', 'capacity'.")
        weights = _nonneg_ints('weights', S.get('weights', []), InvalidSetError)
        values = list(S.get('values', []))
        capacity = _nonneg_ints('capacity', [S.get('capacity', 0)], InvalidSetError)[0]
        if not weights or len(weights) != len(values):
            raise InvalidSetError("Knapsack 'weights' and 'values' must be non-empty and equal length.")
        if any(w == 0 for w in weights) or any(v < 0 for v in values):
            raise InvalidSetError("Knapsack needs positive weights and non-negative values.")
        B = 1.0
        A = _positive('penalty_A', kw.pop('penalty_A', B * max(values) + 1))
        n = len(weights)
        b.new_vars(n)
        for i in range(n):
            b.add_x(i, -B * values[i])
        terms = {i: float(w) for i, w in enumerate(weights)}
        for s, coeff in b.slack(capacity).items():
            terms[s] = float(coeff)
        b.add_square((-float(capacity), terms), A)
        return n, {'penalty_A': A, 'decode': _pick(range(n))}


    def _set_subset_sum(self, b, S, kw):
        # (sum v_i x_i - target)^2: ground energy 0 iff some subset hits the target.
        if not isinstance(S, dict) or 'values' not in S or 'target' not in S:
            raise InvalidSetError("Subset sum requires dict with 'values' and 'target'.")
        values = list(S['values'])
        if not values:
            raise InvalidSetError("Subset sum requires at least one value.")
        b.new_vars(len(values))
        b.add_square((-float(S['target']), {i: float(v) for i, v in enumerate(values)}))
        return len(values), {'decode': _pick(range(len(values)))}

    def _set_multiway_partition(self, b, S, kw):
        # x[i, c] at i * k + c.  A (one part per item) + sum_c (load_c - total / k)^2.
        if isinstance(S, dict):
            S = S.get('elements', [])
        values = list(S)
        if not values or any(v < 0 for v in values):
            raise InvalidSetError("Multiway partition requires non-negative numbers.")
        k = _positive_int('k', kw.pop('k', 3))
        total = float(sum(values))
        A = _positive('penalty_A', kw.pop('penalty_A', total ** 2 + 1))
        n = len(values)
        b.new_vars(n * k)
        for i in range(n):
            b.one_hot([i * k + c for c in range(k)], A)
        for c in range(k):
            b.add_square((-total / k, {i * k + c: float(values[i]) for i in range(n)}))
        return n * k, {'penalty_A': A, 'k': k, 'decode': _assign(range(n), list(range(k)))}

    def _set_bin_packing(self, b, S, kw):
        # x[i, j] at i * m + j (item i in bin j), then y_j = "bin j is used".
        #   A (one bin per item) + A sum_j (sum_i w_i x[i, j] + slack_j - capacity y_j)^2
        #   + B sum_j y_j,  A > B.
        if not isinstance(S, dict):
            raise InvalidSetError("Bin packing requires dict with 'weights' and 'capacity'.")
        weights = _nonneg_ints('weights', S.get('weights', []), InvalidSetError)
        capacity = _nonneg_ints('capacity', [S.get('capacity', 0)], InvalidSetError)[0]
        if not weights or any(w == 0 or w > capacity for w in weights):
            raise InvalidSetError("Bin packing needs positive weights no larger than the capacity.")
        n = len(weights)
        m = _positive_int('num_bins', S.get('num_bins', n))
        A = _positive('penalty_A', kw.pop('penalty_A', 2.0))
        B = 1.0
        b.new_vars(n * m)
        used = b.new_vars(m)
        for i in range(n):
            b.one_hot([i * m + j for j in range(m)], A)
        for j in range(m):
            b.add_x(used[j], B)
            terms = {i * m + j: float(weights[i]) for i in range(n)}
            terms[used[j]] = -float(capacity)
            for s, coeff in b.slack(capacity).items():
                terms[s] = float(coeff)
            b.add_square((0.0, terms), A)
        return n * m + m, {'penalty_A': A, 'num_bins': m, 'decode': _assign(range(n), list(range(m)))}

    # ------------------------------------------------------------------
    # Binary integer linear programming
    # ------------------------------------------------------------------

    def fromBILP(self, c, A_eq=None, b_eq=None, A_ineq=None, b_ineq=None,
                 penalty_A=None, maximize=False):
        """Minimise (or maximise) ``c . x`` over binary ``x``.

        Subject to ``A_eq x = b_eq`` and ``A_ineq x <= b_ineq``. Constraint
        coefficients must be integers (needed for exact slack variables and for
        the default penalty to dominate the objective).
        """
        self._reset()
        c = np.asarray(c, dtype=float).ravel()
        n = len(c)
        if n == 0:
            raise InvalidParameterError("c must be non-empty.")
        if penalty_A is None:
            penalty_A = float(np.abs(c).sum() + 1)
        _positive('penalty_A', penalty_A)

        def constraint(matrix, rhs, name):
            if (matrix is None) != (rhs is None):
                raise InvalidParameterError(f"A_{name} and b_{name} must be given together.")
            if matrix is None:
                return np.zeros((0, n), dtype=int), np.zeros(0, dtype=int)
            matrix = np.atleast_2d(np.asarray(matrix, dtype=float))
            rhs = np.asarray(rhs, dtype=float).ravel()
            if matrix.shape != (len(rhs), n):
                raise InvalidParameterError(
                    f"A_{name} must have shape ({len(rhs)}, {n}), got {matrix.shape}.")
            if not (np.all(matrix == np.round(matrix)) and np.all(rhs == np.round(rhs))):
                raise InvalidParameterError(f"A_{name} and b_{name} must be integer valued.")
            return matrix.astype(int), rhs.astype(int)

        A_eq, b_eq = constraint(A_eq, b_eq, 'eq')
        A_ineq, b_ineq = constraint(A_ineq, b_ineq, 'ineq')

        b = _IsingBuilder()
        b.new_vars(n)
        sign = -1.0 if maximize else 1.0
        for i in range(n):
            b.add_x(i, sign * c[i])
        for row, rhs in zip(A_eq, b_eq):
            terms = {i: float(a) for i, a in enumerate(row) if a}
            b.add_square((-float(rhs), terms), penalty_A)
        for row, rhs in zip(A_ineq, b_ineq):
            lowest = int(row[row < 0].sum())
            if rhs < lowest:
                raise InvalidParameterError("An inequality constraint cannot be satisfied.")
            terms = {i: float(a) for i, a in enumerate(row) if a}
            for s, coeff in b.slack(rhs - lowest).items():
                terms[s] = float(coeff)
            b.add_square((-float(rhs), terms), penalty_A)
        self._finalize(b, 'bilp', n, decode=lambda bits: bits[:n],
                       penalty_A=penalty_A, maximize=bool(maximize))

    # ------------------------------------------------------------------
    # Job sequencing
    # ------------------------------------------------------------------

    def fromSchedule(self, jobs, deadlines, weights, penalty_A=None):
        """Single-machine scheduling minimising total weighted tardiness.

        ``jobs`` are integer processing times. ``x[j, t]`` at qubit
        ``j * T + t`` (``T = sum(jobs)``) means job ``j`` starts at time ``t``.
        """
        self._reset()
        jobs = _nonneg_ints('jobs', jobs, InvalidParameterError)
        deadlines = list(deadlines)
        weights = list(weights)
        n = len(jobs)
        if n == 0 or any(p == 0 for p in jobs):
            raise InvalidParameterError("jobs must be a non-empty list of positive integers.")
        if len(deadlines) != n or len(weights) != n:
            raise InvalidParameterError("jobs, deadlines and weights must have equal length.")
        if any(w < 0 for w in weights):
            raise InvalidParameterError("weights must be non-negative.")
        T = sum(jobs)

        def tardiness(j, t):
            return max(0, t + jobs[j] - deadlines[j])

        if penalty_A is None:
            penalty_A = sum(weights[j] * tardiness(j, T - jobs[j]) for j in range(n)) + 1
        _positive('penalty_A', penalty_A)

        b = _IsingBuilder()
        b.new_vars(n * T)
        starts = [range(T - jobs[j] + 1) for j in range(n)]
        for j in range(n):
            b.one_hot([j * T + t for t in starts[j]], penalty_A)
            for t in range(T - jobs[j] + 1, T):
                b.add_x(j * T + t, penalty_A)
            for t in starts[j]:
                b.add_x(j * T + t, weights[j] * tardiness(j, t))
        for j, k in combinations(range(n), 2):
            for t1 in starts[j]:
                for t2 in starts[k]:
                    if t1 < t2 + jobs[k] and t2 < t1 + jobs[j]:
                        b.add_xx(j * T + t1, k * T + t2, penalty_A)
        self._finalize(b, 'schedule', n * T, decode=_assign(range(n), list(range(T))),
                       penalty_A=penalty_A, horizon=T)

    def fromJobs(self, lengths, num_machines, penalty_A=None):
        """Lucas 6.3: assign jobs to machines minimising the longest machine.

        ``x[i, a]`` at qubit ``i * num_machines + a`` means job ``i`` runs on
        machine ``a``. Machine 0 is forced to be the longest, so the energy is
        the makespan:  B sum_i L_i x[i, 0] + A (one machine per job)
        + A sum_{a > 0} (load_0 - load_a - slack_a)^2,  A > B sum(L).
        """
        self._reset()
        lengths = _nonneg_ints('lengths', lengths, InvalidParameterError)
        m = _positive_int('num_machines', num_machines)
        n = len(lengths)
        if n == 0 or any(length == 0 for length in lengths):
            raise InvalidParameterError("lengths must be a non-empty list of positive integers.")
        total = sum(lengths)
        if penalty_A is None:
            penalty_A = total + 1
        _positive('penalty_A', penalty_A)
        b = _IsingBuilder()
        b.new_vars(n * m)
        for i in range(n):
            b.one_hot([i * m + a for a in range(m)], penalty_A)
            b.add_x(i * m, lengths[i])
        for a in range(1, m):
            terms = defaultdict(float)
            for i in range(n):
                terms[i * m] += lengths[i]
                terms[i * m + a] -= lengths[i]
            for s, coeff in b.slack(total).items():
                terms[s] = -float(coeff)
            b.add_square((0.0, dict(terms)), penalty_A)
        self._finalize(b, 'job_sequencing', n * m, decode=_assign(range(n), list(range(m))),
                       penalty_A=penalty_A, num_machines=m)

    def fromJobShop(self, jobs, horizon, penalty_A=1.0):
        """Job-shop scheduling feasibility (Venturelli et al., arXiv:1506.08479).

        ``jobs`` is a list of jobs, each a list of ``(machine, duration)``
        operations that must run in order; a machine runs one operation at a
        time. ``x[o, t]`` at qubit ``o * horizon + t`` means operation ``o``
        (numbered job by job) starts at time ``t``. The ground energy is 0
        exactly when everything can finish by ``horizon``; search over
        ``horizon`` for the minimum makespan. ``decode`` returns
        ``{(job, operation): start}``.
        """
        self._reset()
        T = _positive_int('horizon', horizon)
        _positive('penalty_A', penalty_A)
        ops = []
        for j, job in enumerate(jobs):
            if not job:
                raise InvalidParameterError("Every job needs at least one operation.")
            for k, (machine, duration) in enumerate(job):
                duration = _nonneg_ints('duration', [duration], InvalidParameterError)[0]
                if duration == 0:
                    raise InvalidParameterError("Operation durations must be positive.")
                ops.append((j, k, machine, duration))
        if not ops:
            raise InvalidParameterError("jobs must be non-empty.")
        b = _IsingBuilder()
        b.new_vars(len(ops) * T)
        starts = [range(max(T - d + 1, 0)) for _, _, _, d in ops]
        for o, (_, _, _, d) in enumerate(ops):
            b.one_hot([o * T + t for t in starts[o]], penalty_A)
            for t in range(len(starts[o]), T):
                b.add_x(o * T + t, penalty_A)
        for o1, o2 in combinations(range(len(ops)), 2):
            j1, k1, m1, d1 = ops[o1]
            j2, k2, m2, d2 = ops[o2]
            for t1 in starts[o1]:
                for t2 in starts[o2]:
                    # consecutive operations of one job must not start early
                    out_of_order = j1 == j2 and k2 == k1 + 1 and t2 < t1 + d1
                    overlap = m1 == m2 and t1 < t2 + d2 and t2 < t1 + d1
                    if out_of_order or overlap:
                        b.add_xx(o1 * T + t1, o2 * T + t2, penalty_A)
        labels = [(j, k) for j, k, _, _ in ops]
        self._finalize(b, 'job_shop', len(ops) * T, decode=_assign(labels, list(range(T))),
                       penalty_A=penalty_A, horizon=T)

    def fromQAP(self, flow, distance, penalty_A=None):
        """Quadratic assignment: place facility ``i`` at location ``p``
        (``x[i, p]`` at qubit ``i * n + p``) minimising
        ``sum_{i != j} flow[i][j] * distance[loc(i)][loc(j)]``."""
        self._reset()
        flow = np.asarray(flow, dtype=float)
        distance = np.asarray(distance, dtype=float)
        n = len(flow)
        if n == 0 or flow.shape != (n, n) or distance.shape != (n, n):
            raise InvalidParameterError("flow and distance must be square matrices of equal size.")
        if (flow < 0).any() or (distance < 0).any():
            raise InvalidParameterError("flow and distance must be non-negative.")
        if penalty_A is None:
            penalty_A = float(flow.sum() * distance.max() + 1)
        _positive('penalty_A', penalty_A)
        b = _IsingBuilder()
        b.new_vars(n * n)
        for i in range(n):
            b.one_hot([i * n + p for p in range(n)], penalty_A)
        for p in range(n):
            b.one_hot([i * n + p for i in range(n)], penalty_A)
        for i in range(n):
            for j in range(n):
                if i == j or flow[i, j] == 0:
                    continue
                for p in range(n):
                    for q in range(n):
                        if p != q and distance[p, q]:
                            b.add_xx(i * n + p, j * n + q, flow[i, j] * distance[p, q])
        self._finalize(b, 'qap', n * n, decode=_assign(range(n), list(range(n))),
                       penalty_A=penalty_A)

    def fromFactoring(self, N, p_bits, q_bits, penalty_A=None):
        """Find ``p * q = N`` with ``p < 2**p_bits`` and ``q < 2**q_bits``.

        Qubits: bits of ``p`` (least significant first), bits of ``q``, then one
        ancilla ``w[i, j] = p_i q_j`` per bit pair. Energy is
        ``(N - sum 2^(i+j) w[i, j])^2`` plus a Rosenberg penalty tying each
        ancilla to its product; ground energy 0 iff such a factorisation exists.
        """
        self._reset()
        N = _positive_int('N', N)
        p_bits = _positive_int('p_bits', p_bits)
        q_bits = _positive_int('q_bits', q_bits)
        largest = max(N, (2 ** p_bits - 1) * (2 ** q_bits - 1))
        if penalty_A is None:
            penalty_A = float(largest) ** 2 + 1
        _positive('penalty_A', penalty_A)
        b = _IsingBuilder()
        p = b.new_vars(p_bits)
        q = b.new_vars(q_bits)
        terms = {}
        for i in range(p_bits):
            for j in range(q_bits):
                w = b.new_vars(1)[0]
                terms[w] = float(2 ** (i + j))
                pi, qj, wv = (0.0, {p[i]: 1.0}), (0.0, {q[j]: 1.0}), (0.0, {w: 1.0})
                b.add_product(pi, qj, penalty_A)
                b.add_product(pi, wv, -2 * penalty_A)
                b.add_product(qj, wv, -2 * penalty_A)
                b.add_x(w, 3 * penalty_A)
        b.add_square((-float(N), terms))
        def decode(bits):
            return (sum(x << i for i, x in enumerate(bits[:p_bits])),
                    sum(x << i for i, x in enumerate(bits[p_bits:p_bits + q_bits])))

        self._finalize(b, 'factoring', p_bits + q_bits, decode=decode, penalty_A=penalty_A,
                       p_bits=p_bits, q_bits=q_bits)

    def fromIsing(self, h, J, offset=0.0):
        """Use an explicit Ising model ``offset + sum h_i Z_i + sum J_ij Z_i Z_j``.

        ``h`` is a sequence (its length sets the qubit count); ``J`` is a dict
        ``{(i, j): value}`` or a square matrix whose (i, j) and (j, i) entries
        are summed.
        """
        self._reset()
        h = [float(v) for v in h]
        n = len(h)
        if n == 0:
            raise InvalidParameterError("h must be non-empty.")
        if not isinstance(J, dict):
            matrix = np.asarray(J, dtype=float)
            if matrix.shape != (n, n):
                raise InvalidParameterError(f"J must be a dict or an {n} x {n} matrix.")
            J = {(i, j): matrix[i, j] for i in range(n) for j in range(n) if matrix[i, j]}
        b = _IsingBuilder()
        b.new_vars(n)
        b.add_constant(float(offset))
        for i, value in enumerate(h):
            b.add_z(i, value)
        for (i, j), value in J.items():
            if not (0 <= i < n and 0 <= j < n):
                raise InvalidParameterError(f"J index {(i, j)} out of range.")
            b.add_zz(i, j, float(value))
        self._finalize(b, 'ising', n, decode=lambda bits: [1 - 2 * x for x in bits])

    def fromSK(self, n, seed=None):
        """Random Sherrington-Kirkpatrick instance: J_ij ~ N(0, 1/n), no field."""
        n = _positive_int('n', n)
        rng = np.random.default_rng(seed)
        J = {(i, j): rng.normal(scale=1 / np.sqrt(n)) for i, j in combinations(range(n), 2)}
        self.fromIsing([0.0] * n, J)
        self.problem_info['problem'] = 'sk'

    # snake_case aliases
    from_graph = fromGraph
    from_set = fromSet
    from_bilp = fromBILP
    from_schedule = fromSchedule
    from_jobs = fromJobs
    from_job_shop = fromJobShop
    from_qap = fromQAP
    from_factoring = fromFactoring
    from_ising = fromIsing
    from_sk = fromSK
