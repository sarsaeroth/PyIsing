# Project Instructions for AI Agents

This file provides instructions and context for AI coding agents working on this project.

<!-- BEGIN BEADS INTEGRATION v:1 profile:minimal hash:1105d646 -->
## Beads Issue Tracker

This project uses **bd (beads)** for issue tracking. Run `bd prime` to see full workflow context and commands.

### Quick Reference

```bash
bd ready              # Find available work
bd show <id>          # View issue details
bd update <id> --claim  # Claim work
bd close <id>         # Complete work
```

### Rules

- Use `bd` for ALL task tracking — do NOT use TodoWrite, TaskCreate, or markdown TODO lists
- Run `bd prime` for detailed command reference and session close protocol
- Use `bd remember` for persistent knowledge — do NOT use MEMORY.md files

**Architecture in one line:** issues live in a local Dolt DB; sync uses `refs/dolt/data` on your git remote; `.beads/issues.jsonl` is a passive export. See https://github.com/gastownhall/beads/blob/main/docs/core-concepts/sync-concepts.md for details and anti-patterns.

## Agent Context Profiles

The managed Beads block is task-tracking guidance, not permission to override repository, user, or orchestrator instructions.

- **Conservative (default)**: Use `bd` for task tracking. Do not run git commits, git pushes, or Dolt remote sync unless explicitly asked. At handoff, report changed files, validation, and suggested next commands.
- **Minimal**: Keep tool instruction files as pointers to `bd prime`; use the same conservative git policy unless active instructions say otherwise.
- **Team-maintainer**: Only when the repository explicitly opts in, agents may close beads, run quality gates, commit, and push as part of session close. A current "do not commit" or "do not push" instruction still wins.

## Session Completion

This protocol applies when ending a Beads implementation workflow. It is subordinate to explicit user, repository, and orchestrator instructions.

1. **File issues for remaining work** - Create beads for anything that needs follow-up
2. **Run quality gates** (if code changed) - Tests, linters, builds
3. **Update issue status** - Close finished work, update in-progress items
4. **Handle git/sync by active profile**:
   ```bash
   # Conservative/minimal/default: report status and proposed commands; wait for approval.
   git status

   # Team-maintainer opt-in only, unless current instructions forbid it:
   git pull --rebase
   git push
   git status
   ```
5. **Hand off** - Summarize changes, validation, issue status, and any blocked sync/commit/push step

**Critical rules:**
- Explicit user or orchestrator instructions override this Beads block.
- Do not commit or push without clear authority from the active profile or the current user request.
- If a required sync or push is blocked, stop and report the exact command and error.
<!-- END BEADS INTEGRATION -->


## Build & Test

```bash
pip install -e ".[test]"        # Python 3.10+; add ".[notebook]" for the tutorial
pytest                          # full suite, ~20 s
pytest tests/test_formulations.py -k knapsack
jupyter nbconvert --to notebook --execute --inplace examples/pyising_tutorial.ipynb  # several minutes
```

No linter or CI is configured.

## Architecture Overview

- `pyising/spinglass.py` - `SpinGlass` turns a problem instance into a diagonal Ising Hamiltonian (`qiskit.quantum_info.SparsePauliOp`). Public builders: `fromGraph`, `fromSet`, `fromBILP`, `fromSchedule`, `fromJobs`, `fromJobShop`, `fromQAP`, `fromFactoring`, `fromIsing`, `fromSK` (camelCase is the original public API; keep it, snake_case aliases sit at the bottom of the class). Each problem is a `_graph_<name>` / `_set_<name>` method that writes its cost function into an `_IsingBuilder`.
- `_IsingBuilder` is the only place binary-variable algebra is converted to Z / ZZ terms (`add_x`, `add_xx`, `add_product`, `add_square`, `slack`, `one_hot`, `at_least_one`). Never hand-expand a penalty into Pauli coefficients; that was the source of nearly every historical bug here.
- `pyising/simulation.py` - `Simulation` runs a Trotterised adiabatic sweep on a state vector and tracks the spectral gap. It relies on the problem Hamiltonian being diagonal (`SpinGlass.energies()`).
- Each formulation returns `(num_variables, info)`; an optional `info['decode']` callable powers `SpinGlass.decode()` / `solve()`.
- `tests/` - brute-force verification (`test_formulations.py` original set, `test_more_formulations.py` additions and polynomial encodings, `test_api.py`, `test_simulation.py`). `examples/pyising_tutorial.ipynb` - executed walkthrough.

## Conventions & Patterns

- Variable `x_i` is qubit `i` (Qiskit little-endian) with `x_i = (1 - Z_i) / 2`. Bitstrings exposed to users are in variable order (character `i` is `x_i`), i.e. the reverse of a Qiskit label.
- Problem variables occupy the first qubits; slack/ancilla qubits are allocated afterwards. `_finalize` records the split in `problem_info`.
- The Hamiltonian keeps its constant term so energy equals cost; tests rely on feasibility problems having ground energy 0.
- Every new or changed formulation needs a test in `tests/test_formulations.py` that compares the full set of ground states with an independent brute-force optimum (`assert_matches`). Keep test instances at or below ~21 qubits (count them before running: 2^n enumeration is refused past 26 and gets killed for memory well before that under pytest). When the solution is not the leading qubits, decode through `problem_info` (see `derived_ground`).
- Penalty weights must provably dominate the objective (state the condition in a comment above the formulation, as the existing ones do).
- Node labels may be arbitrary hashables: index edges/nodes through dicts, never `min(u, v)` / sorting labels.
- Validate inputs with the package exceptions (`InvalidGraphError`, `InvalidSetError`, `InvalidProblemError`, `InvalidParameterError`); unknown keyword arguments must raise.
- Spectral gaps: dense `eigvalsh` up to 10 qubits, sparse `eigsh` above with `tol=1e-9` (looser tolerances silently miss degenerate levels). Both run under `threadpool_limits(4)`: with all 16 BLAS threads on a loaded machine the same calls were 20-40x slower. If linear algebra looks absurdly slow here, check thread count before blaming the algorithm.
- Formulation reference: A. Lucas, arXiv:1302.5843. Where the code departs from the paper (cycle/cut enumeration for fes, ufvs, dfvs, mst, steiner_tree; binary slack for knapsack) the README "Scaling caveats" section says so.
