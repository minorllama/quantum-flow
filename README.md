# Quantum Flow

<p>
<a href="#wip"><img src="https://img.shields.io/badge/status-work_in_progress-ea7233?style=flat&labelColor=555555" alt="Work in progress"></a>
</p>

This is a library applying flow matching to finding Hamiltonian ground states and
Euclidean path-integral sampling. 

## Installation

Clone and intsall with:

```bash
uv venv
uv pip install -e '.[notebook]'
uv run jupyter lab
```

To run tests:

```bash
uv run python -m unittest discover -s tests -v
```

For small matrix operations, setting OPENBLAS_NUM_THREADS=1 before starting
Python can improve CPU runtime.

## Notebooks

1. ground_state.ipynb: Feynman–Kac particle methods, conditional
   flow matching, MPS imaginary-time TEBD, and flow distillation of MPS Born samples.
2. mps_guided_dmc.ipynb: MPS-guided importance-sampled DMC,
   derivatives via tensor contractions and local-energy variance reduction.
3. euclidean_path_integrals.ipynb: periodic imaginary-time path
   sampling, Fourier-preconditioned HMC, CNF density and importance weighting,
   and quadrature transfer-matrix comparisons.

