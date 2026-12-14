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
    'covering',
)
SET_PROBLEMS = (
    'partition', 'sat',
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

    def _finalize(self, b, problem, num_variables, **info):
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
        if kwargs:
            raise InvalidParameterError(
                f"Unexpected parameter(s) for '{problem}': {sorted(kwargs)}.")
        self._finalize(b, problem, num_variables, **info)

    @staticmethod
    def _weight(data):
        return data.get('weight', 1)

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
        return len(nodes), {'penalty_A': A}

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

    @staticmethod
    def _encoding(kw):
        encoding = kw.pop('encoding', 'enumerate')
        if encoding not in _ENCODINGS:
            raise InvalidParameterError(f"encoding must be one of {_ENCODINGS}, got {encoding!r}.")
        return encoding

    # -- additional graph problems ------------------------------------------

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
        if kwargs:
            raise InvalidParameterError(
                f"Unexpected parameter(s) for '{problem}': {sorted(kwargs)}.")
        self._finalize(b, problem, num_variables, **info)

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
        return n, {}

    @staticmethod
    def _subset_instance(S, name):
        if not isinstance(S, dict) or 'subsets' not in S:
            raise InvalidSetError(f"{name} requires dict with 'universe' and 'subsets'.")
        subsets = [set(s) for s in S['subsets']]
        if not subsets:
            raise InvalidSetError(f"{name} requires at least one subset.")
        universe = list(dict.fromkeys(S.get('universe') or sorted(set().union(*subsets), key=repr)))
        return universe, subsets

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
        return n, {'penalty_A': A0}

    # ------------------------------------------------------------------
    # Binary integer linear programming
    # ------------------------------------------------------------------

    # ------------------------------------------------------------------
    # Job sequencing
    # ------------------------------------------------------------------

