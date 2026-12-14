"""State-vector simulation of adiabatic evolution for a :class:`SpinGlass`.

The schedule is ``H(s) = (1 - s) H_X + s H_P`` with ``H_X = -sum_i X_i`` and
``H_P`` the (diagonal) problem Hamiltonian, ``s`` running linearly from 0 to 1
over ``total_time``. Each step applies a second-order Trotter split, which is
exactly unitary and needs only O(2^n) memory.
"""

import numpy as np
from scipy.sparse import csr_matrix, diags
from scipy.sparse.linalg import ArpackError, eigsh
from threadpoolctl import threadpool_limits


class MissingHamiltonianError(Exception):
    pass


class NotExecutedError(Exception):
    pass


# Dense eigendecomposition up to this size (robust to any degeneracy), sparse
# Lanczos above it.
_DENSE_GAP_QUBITS = 10
# Eigensolves here are small. Left to use every core, BLAS threads spend their
# time contending with each other (and with anything else on the machine):
# measured 15-35 s per gap at 16 threads against 0.4-0.8 s at 4.
_GAP_BLAS_THREADS = 4
_MAX_GAP_LEVELS = 64
_GAP_MAX_ITERATIONS = 2000


class Simulation:

    def __init__(self):
        self.num_qubits = None
        self.num_steps = None
        self.total_time = None
        self.target_hamiltonian = None
        self.spectral_gaps = []
        self.gap_s_values = []
        self.simulation_results = None
        self._diagonal = None
        self._gap_level = 1
        self._transverse_matrix = None

    def initialize(self, spinglass, num_steps=100, total_time=10.0):
        """Prepare a run of ``num_steps`` Trotter steps over ``total_time``.

        Larger ``total_time`` is more adiabatic; keep ``total_time / num_steps``
        small compared with the inverse energy scale for an accurate split.
        """
        if spinglass.hamiltonian is None:
            raise MissingHamiltonianError("SpinGlass object does not contain a valid Hamiltonian.")
        if not isinstance(num_steps, (int, np.integer)) or num_steps < 1:
            raise ValueError("num_steps must be a positive integer.")
        if total_time <= 0:
            raise ValueError("total_time must be positive.")

        n = spinglass.num_qubits
        self.target_hamiltonian = spinglass.hamiltonian
        self.num_qubits = n
        self.num_steps = int(num_steps)
        self.total_time = float(total_time)
        self._diagonal = spinglass.energies()
        degeneracy = int(np.count_nonzero(self._diagonal <= self._diagonal.min() + 1e-9))
        # None: too many degenerate optima to track, gaps are reported as nan.
        self._gap_level = min(degeneracy, 2 ** n - 1) if degeneracy <= _MAX_GAP_LEVELS else None
        self._ground_indices = np.flatnonzero(self._diagonal <= self._diagonal.min() + 1e-9)

        self._transverse_matrix = None
        self.spectral_gaps = []
        self.gap_s_values = []
        self.simulation_results = None

    @property
    def transverse_hamiltonian(self):
        """-sum_i X_i as a sparse matrix (built on first use)."""
        if self._transverse_matrix is None and self.num_qubits is not None:
            n = self.num_qubits
            dim = 2 ** n
            cols = np.arange(dim, dtype=np.int64)
            rows = np.concatenate([cols ^ (1 << i) for i in range(n)])
            self._transverse_matrix = csr_matrix(
                (-np.ones(n * dim), (rows, np.tile(cols, n))), shape=(dim, dim))
        return self._transverse_matrix

    def _apply_transverse(self, state, angle):
        """Apply exp(+i * angle * sum_i X_i), i.e. exp(-i * angle * H_X)."""
        n = self.num_qubits
        cos, sin = np.cos(angle), 1j * np.sin(angle)
        psi = state.reshape([2] * n)
        for axis in range(n):
            psi = cos * psi + sin * np.flip(psi, axis=axis)
        return psi.reshape(-1)

    def _gap(self, s):
        """Gap of H(s) between the ground level and the first level that does
        not end up in the ground manifold at s = 1.

        With g degenerate solutions, the g lowest levels merge as s -> 1 and
        their mutual splitting says nothing about adiabaticity, so the gap is
        E_g(s) - E_0(s). Beyond ``_MAX_GAP_LEVELS`` degenerate optima the gap
        is not computed and nan is returned.
        """
        level = self._gap_level
        if level is None:
            return float('nan')
        if s == 1:
            values = np.sort(np.partition(self._diagonal, level)[:level + 1])
            return float(values[level] - values[0])
        hamiltonian = (1 - s) * self.transverse_hamiltonian + s * diags(self._diagonal)
        with threadpool_limits(limits=_GAP_BLAS_THREADS):
            return self._gap_from(hamiltonian, level)

    def _gap_from(self, hamiltonian, level):
        if self.num_qubits <= _DENSE_GAP_QUBITS:
            values = np.linalg.eigvalsh(hamiltonian.toarray())
        else:
            try:
                values = np.sort(eigsh(hamiltonian, k=level + 1, which='SA',
                                       ncv=max(4 * level + 4, 32), tol=1e-9,
                                       maxiter=_GAP_MAX_ITERATIONS,
                                       return_eigenvectors=False))
            except ArpackError:
                return float('nan')
        return float(values[level] - values[0])

    def execute(self, compute_gaps=True, store_states=False, gap_every=1):
        """Run the evolution.

        ``compute_gaps`` records the spectral gap of H(s) (see ``_gap``) after every
        ``gap_every``-th step (the dominant cost for larger systems); the
        matching ``s`` values are in ``results()['gap_s_values']``.
        ``store_states`` keeps the state after every step instead of only the
        final one.
        """
        if not isinstance(gap_every, (int, np.integer)) or gap_every < 1:
            raise ValueError("gap_every must be a positive integer.")
        if self._diagonal is None:
            raise MissingHamiltonianError("Hamiltonians are not properly initialized.")

        dim = 2 ** self.num_qubits
        dt = self.total_time / self.num_steps
        state = np.full(dim, 1 / np.sqrt(dim), dtype=np.complex128)
        states = []
        gaps = []
        gap_s_values = []

        for step in range(self.num_steps):
            s = (step + 0.5) / self.num_steps
            half_phase = np.exp(-0.5j * dt * s * self._diagonal)
            state = half_phase * state
            state = self._apply_transverse(state, dt * (1 - s))
            state = half_phase * state
            if store_states:
                states.append(state.copy())
            if compute_gaps and (step + 1) % gap_every == 0:
                gap_s_values.append((step + 1) / self.num_steps)
                gaps.append(self._gap(gap_s_values[-1]))

        if not store_states:
            states = [state]
        self.spectral_gaps = gaps
        self.gap_s_values = gap_s_values
        self.simulation_results = states

    def results(self):
        """Return gaps, states, the final state and its measurement probabilities.

        ``probabilities[k]`` belongs to basis state ``k`` whose bit ``i`` is
        variable ``x_i`` (see ``SpinGlass.bitstring``). ``ground_probability``
        is the chance of measuring any optimal state.
        """
        if self.simulation_results is None:
            raise NotExecutedError("Simulation has not been executed yet.")
        final_state = self.simulation_results[-1]
        probabilities = np.abs(final_state) ** 2
        return {
            "spectral_gaps": self.spectral_gaps,
            "gap_s_values": self.gap_s_values,
            "simulation_data": self.simulation_results,
            "final_state": final_state,
            "probabilities": probabilities,
            "ground_probability": float(probabilities[self._ground_indices].sum()),
        }
