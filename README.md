# PyIsing

PyIsing is a Python library for converting NP-hard problems into an Ising spin glass Hamiltonian for adiabatic simulation. This repository was created as part of a term project for COMS 5340, Quantum Complexity and Information, at Iowa State University.

Formulations follow or adapt A. Lucas, ["Ising formulations of many NP problems"](https://arxiv.org/abs/1302.5843).

## Install

```bash
pip install -e .            # library
pip install -e ".[test]"    # + pytest
pip install -e ".[notebook]"  # + matplotlib, jupyter for examples/
```

Requires Python 3.10+.

## Usage

```python
import networkx as nx
from pyising import SpinGlass, Simulation

sg = SpinGlass()
sg.from_graph(nx.house_graph(), 'covering')    # minimum vertex cover
print(sg.num_qubits, sg.hamiltonian)            # qiskit SparsePauliOp (I/Z only)

result = sg.solve()                             # exact, by enumeration (small instances)
print(result['energy'], result['solution'])     # 3.0 [0, 2, 3]

sim = Simulation()
sim.initialize(sg, num_steps=200, total_time=20.0)
sim.execute()
res = sim.results()
print(res['ground_probability'])                # chance of measuring an optimum
best = res['probabilities'].argmax()
print(sg.decode(best), sg.energy(sg.bitstring(best)))
```

`decode` turns a bitstring or basis-state index into the problem's own terms (chosen vertices or edges, a `{vertex: colour}` map, a tour, `(p, q)` for factoring, ...). `fromGraph` etc. are also available as `from_graph`, `from_set`, ...

### Problems

| Entry point | Problems |
| --- | --- |
| `fromGraph(G, problem, **kw)` | **Lucas:** `clique`, `independent_set`, `coloring` (`k`), `chromatic_number` (`max_colors`), `covering`, `partition`, `hamiltonian`, `hamiltonian_path`, `tsp`, `clique_cover` (`k`), `minimal_maximal_matching`, `mst` (`max_degree`), `steiner_tree` (`terminals`), `fes`, `ufvs`, `dfvs`, `isomorphism` (pass `(G1, G2)`) |
| | **Beyond Lucas:** `max_cut`, `max_k_cut` (`k`), `dominating_set`, `linear_arrangement`, `burning` (`k` rounds, decision) |
| | **No published QUBO found (see below):** `metric_dimension`, `zero_forcing` (`steps`), `power_domination` (`steps`) |
| `fromSet(S, problem, **kw)` | `partition`, `exact_cover`, `set_packing`, `set_cover`, `sat` (optional clause `weights` gives weighted MAX-SAT), `knapsack`, `subset_sum`, `multiway_partition` (`k`), `bin_packing` |
| `fromBILP(c, A_eq, b_eq, A_ineq, b_ineq, maximize=False)` | binary integer linear programming |
| `fromSchedule(jobs, deadlines, weights)` | single-machine weighted tardiness |
| `fromJobs(lengths, num_machines)` | Lucas 6.3 job sequencing (minimise the longest machine) |
| `fromJobShop(jobs, horizon)` | job-shop scheduling feasibility within a horizon (Venturelli et al.) |
| `fromQAP(flow, distance)` | quadratic assignment |
| `fromFactoring(N, p_bits, q_bits)` | integer factoring |
| `fromIsing(h, J)`, `fromSK(n, seed)` | explicit Ising model; random Sherrington-Kirkpatrick instance |

Most problems accept `penalty_A` to override the constraint weight.

### Encodings

`mst`, `steiner_tree`, `ufvs`, `dfvs` and `fes` take `encoding='enumerate'` (default) or `encoding='polynomial'`.

- `enumerate` adds one constraint per simple cycle (or per terminal-separating cut for `steiner_tree`). Few qubits on small sparse graphs, exponential in general; `max_constraints` (default 1000) aborts oversized instances.
- `polynomial` uses depth/height variables as in Lucas section 8: O(n^2 + n m) qubits regardless of cycle count. `max_depth` (trees, `ufvs`) or `num_heights` (`dfvs`, `fes`) can shrink it when a bound is known; trees deeper than `max_depth` from their root are then excluded. `fes` supports it for directed graphs only.

### Formulations that appear to be new

A quick literature search (not a systematic review) found no published QUBO/Ising formulation for these three, so treat them as this project's own:

- `metric_dimension`: one variable per vertex; for each vertex pair, at least one chosen vertex must have different distances to the two.
- `zero_forcing`: time-layered. `blue[v, t]` plus a force variable per directed edge and round; a force is allowed only when the forcing vertex and all its other neighbours are already blue. Finds the smallest set that colours the graph within `steps` synchronous rounds.
- `power_domination` (PMU placement): chosen vertices observe their closed neighbourhoods, then the same forcing layers propagate.

Graph burning already has published QUBOs ([arXiv:2511.18292](https://arxiv.org/abs/2511.18292)); the one here is an independent formulation of the same decision problem.

## Conventions

- Variable `x_i` is qubit `i` (Qiskit ordering) and `x_i = (1 - Z_i) / 2`, so measuring `1` means "selected".
- Bitstrings from `SpinGlass.bitstring()` / `ground_states()` are in variable order: character `i` is `x_i`. Basis-state index `k` has `x_i = (k >> i) & 1`.
- Problem variables come first; slack and ancilla qubits follow (`sg.problem_info` has the counts).
- The constant term is kept, so a state's energy equals the cost function. Feasibility problems have ground energy 0 exactly when a solution exists.

## Scaling caveats

- `solve()`, `ground_states()` and `energies()` enumerate all 2^n states and refuse beyond 26 qubits.
- `Simulation` is a state-vector simulator: memory is O(2^n). Spectral-gap tracking dominates the run time; use `execute(compute_gaps=False)` or `gap_every=k` to cut it. Gap eigensolves are capped at 4 BLAS threads, which is much faster than letting them oversubscribe a busy machine.
- The reported gap is between the ground level and the first level that does not merge into the ground manifold at the end of the sweep, so degenerate optima do not show up as a zero gap. With more than 64 degenerate optima it is reported as `nan`.
- The evolution is a second-order Trotter split. Keep `total_time / num_steps` small relative to the problem's energy scale (large penalties or edge weights hurt) if you need it to track continuous-time evolution closely.

## Development

```bash
pytest
```

Tests brute-force every formulation on small instances and require the ground states to equal the true optima. See `examples/pyising_tutorial.ipynb` for a walkthrough.
