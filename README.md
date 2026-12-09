# pqblocks-digital-anneal

> Digital Annealer-style parallel-trial heuristic solver for Ising and QUBO optimization problems with dynamic plateau-escape mechanisms.

[![CI](https://github.com/PQBlocks/digital-annealing/actions/workflows/ci.yml/badge.svg)](https://github.com/PQBlocks/digital-annealing/actions/workflows/ci.yml)
[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![Python 3.11+](https://img.shields.io/badge/python-3.11+-blue.svg)](https://www.python.org/downloads/)
[![PyPI version](https://img.shields.io/pypi/v/pqblocks-digital-anneal.svg)](https://pypi.org/project/pqblocks-digital-anneal/)
[![Docs](https://img.shields.io/badge/docs-pqblocks.github.io-059669.svg)](https://pqblocks.github.io/packages/digital-anneal/)

---

> [!NOTE]
> **Domain Classification**: Quantum-inspired classical optimisation: not cryptography, no security claim.

---

## Overview

`pqblocks-digital-anneal` is a classical quantum-inspired optimization algorithm modeled on the Fujitsu Digital Annealer architecture.

It implements a parallel-trial Monte Carlo method with dynamic energy offset plateau-escape mechanisms to solve fully-connected Quadratic Unconstrained Binary Optimization (QUBO) and Ising problems. By evaluating candidate spin-flip transitions in parallel and dynamically applying energy offsets ($E_{\text{off}}$) when rejected transitions accumulate, the algorithm avoids getting trapped in flat energy plateaus and shallow local minima.

### Key Highlights

- **Parallel-Trial Monte Carlo**: Evaluates multiple spin-flip candidates simultaneously across fully connected graphs.
- **Dynamic Plateau Escape**: Progressively boosts acceptance probabilities via an offset parameter $E_{\text{off}}$ when candidate transitions stagnate on energy plateaus.
- **Incremental Energy Updates**: Tracks local fields $h_i^{\text{eff}} = h_i + \sum_j J_{ij} s_j$ to update $\Delta E$ in $O(N)$ operations per accepted flip instead of $O(N^2)$ recomputation.
- **Numba JIT Acceleration**: Critical inner loops compiled to native machine instructions for high throughput.

---

## Installation

```bash
pip install pqblocks-digital-anneal
```

Package & documentation: [PyPI (`pqblocks-digital-anneal`)](https://pypi.org/project/pqblocks-digital-anneal/) · [PQBlocks Docs](https://pqblocks.github.io/packages/digital-anneal/)

### Dependencies

Requires Python 3.11+, `numpy`, and `numba`.

---

## Quickstart

```python
import numpy as np
from pqblocks_digital_anneal import DigitalAnnealerSampler

# 1. Define 4-spin Ising problem
N = 4
J = np.zeros((N, N))
J[0, 1] = J[1, 0] = 1.0
J[1, 2] = J[2, 1] = -1.0
J[2, 3] = J[3, 2] = 1.0
h = np.array([1.0, -1.0, 0.0, 0.0])

# 2. Sample with Digital Annealer
sampler = DigitalAnnealerSampler(seed=42)
results = sampler.sample(J, h, num_sweeps=1000, num_reads=1)

# 3. Retrieve optimal solution
best = min(results, key=lambda x: x["energy"])
print(f"Best energy: {best['energy']:.6f}")
print("Spin State:", best["sample"].tolist())
```

---

## Architecture

```mermaid
flowchart TD
    IN["Ising Inputs (J, h, num_sweeps, num_reads, seed)"] --> VAL["validation.validate_input + validate_parameters"]
    VAL --> SCHED["validation.compute_schedule_parameters (beta_0, beta_f, delta)"]
    SCHED --> SAMP["DigitalAnnealerSampler.sample -> _sample_single_read"]
    SAMP --> INIT["Sweep 0: numba_kernel.parallel_trial_mc_step_numba (init delta_E)"]
    INIT --> PROB["numba_kernel.compute_acceptance_probabilities_numba (exp(-beta * (delta_E - E_off)))"]
    PROB --> TRIAL["numba_kernel.xorshift32 parallel trial over N spins"]
    TRIAL --> BRANCH{"Any candidate flip accepted?"}
    BRANCH -->|"No"| ESC["Plateau escape: E_off += delta"]
    BRANCH -->|"Yes"| FLIP["Select 1 accepted spin, update_delta_energies_after_flip_numba, flip, E_off = 0.0"]
    ESC --> LOOP["Next sweep in geometric beta_schedule"]
    FLIP --> LOOP
    LOOP --> OUT["numba_kernel.ising_energy_numba -> list of {sample, energy}"]
```

```mermaid
sequenceDiagram
    participant Caller as "Python Caller"
    participant Sampler as "DigitalAnnealerSampler"
    participant Val as "validation"
    participant Kernel as "numba_kernel (@njit)"

    Caller->>Sampler: sample(J, h, num_sweeps, num_reads)
    Sampler->>Val: validate_input(J, h) & validate_parameters(num_sweeps, num_reads)
    Sampler->>Val: compute_schedule_parameters(J, h)
    Val-->>Sampler: beta_0, beta_f, delta
    loop read_index in range(num_reads)
        Sampler->>Kernel: Sweep 0: parallel_trial_mc_step_numba(s, J, h, beta, E_off, delta)
        loop remaining sweeps along geometric beta_schedule
            Sampler->>Kernel: compute_acceptance_probabilities_numba(delta_E, beta, E_off)
            Kernel-->>Sampler: acceptance probabilities P
            Sampler->>Kernel: xorshift32 trial over N spins
            alt accepted_indices is empty
                Sampler->>Sampler: E_off += delta
            else accepted_indices non-empty
                Sampler->>Kernel: update_delta_energies_after_flip_numba(delta_E, s, J, selected_index)
                Sampler->>Sampler: flip spin & reset E_off = 0.0
            end
        end
        Sampler->>Kernel: ising_energy_numba(s, J, h)
    end
    Sampler-->>Caller: results list of {sample, energy}
```

1. **Local Field Maintenance**: Maintains effective local fields $h_i^{\text{eff}}$ such that the candidate spin-flip energy jump $\Delta E_i = 2 s_i h_i^{\text{eff}}$.
2. **Acceptance Probability with Offset**: Transitions are accepted with probability $P(\Delta E_i) = \min(1, \exp(-\beta (\Delta E_i - E_{\text{off}})))$.
3. **Offset Dynamics**: If no candidate flips are accepted in a trial step, $E_{\text{off}}$ increases incrementally by $\Delta E_{\text{off}}$, enabling escape from flat plateaus; upon accepting a transition, $E_{\text{off}}$ resets to zero.

---

## Fair Benchmarking Disclaimer

When benchmarking the Digital Annealer against classical simulated annealing (D-Wave Neal) and exact solvers (Google OR-Tools CP-SAT):
- **Landscape Dependence**: Digital Annealer parallel trials excel on fully-connected spin glasses where random parallel trials navigate unstructured landscapes efficiently.
- **Losing Cases Disclosed**: On highly degenerate landscapes with deep narrow minima and small gradient differences (such as `golden_04`), exact branch-and-cut solvers (CP-SAT) find verified global optima faster than stochastic parallel trials.

---

## Verification & Testing

Tested across Python 3.11, 3.12, 3.13, and 3.14.

```bash
pytest
```

---

## License

Licensed under the Apache License, Version 2.0. See [LICENSE](LICENSE) and [NOTICE](NOTICE).
