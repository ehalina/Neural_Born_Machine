# Discussion: Neural Born Machine and quantum foundations

## What the model learns

- **Target**: Classical distribution P(x) = |ψ(x)|² (Born rule).
- **Input**: Only samples x ~ P(x); no ψ, no phase.
- **Output**: Generative model P_θ(x) ≈ P(x).

So we learn the **classical probability shadow** of a quantum state in one measurement basis, not the full quantum state.

## What we do *not* do

- No reconstruction of ψ or complex amplitudes.
- No access to phase; no prediction of statistics in other bases (e.g. momentum).
- Not a full quantum simulator.

## Interpretation

- The model is a **classical generative model** of one marginal (position) of the quantum state.
- It can be viewed as learning an approximation to the Born distribution in that basis.
- It is a “Born machine” in the sense that it is trained to mimic Born-rule statistics from data.

## Research questions (from the prompt)

- **Generative modeling vs quantum complexity**: Does learning P(x) from samples capture any notion of quantum complexity? Only in a very limited way (one basis, no phase).
- **Simulating limited quantum systems**: Only for observables that depend only on that single-basis distribution; not for full quantum dynamics or other bases.
- **Classical Gibbs analogy**: One can view P(x) as a classical distribution; the model then approximates that distribution. Whether it is “equivalent” to a Gibbs distribution depends on the system (e.g. ground state of a classical Hamiltonian vs generic ψ).

## Optional extension

To approach phase or multiple bases: train on **several measurement bases** (e.g. position and momentum), learn conditional or joint distributions, and check if the model can distinguish states with the same |ψ|² but different phases. Not implemented here; the current code is single-basis Born distribution learning.
