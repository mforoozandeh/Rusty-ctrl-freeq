# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.3.0] - 2026-12-02

Four derivative-free optimisers, among them `dfo-ls` for the fidelity's least-squares form, a Rabi map, and an
interface in SI units.

### Added

- `dfo-ls`, a derivative-free Gauss–Newton trust-region optimiser for least squares after Cartis, Fiala, Marteau
  and Roberts (2019), implemented from the published papers.  It models the residual vector of the fidelity,
  which for Hilbert-space problems is exact: `1 − F = ‖Ψ − T·M‖²/k + ‖M − (Tr M/k)·I‖²/(k + 1)`, with the
  amplitude penalty's square root appended.  An optional `optimization.optimizer_options.ndirs_initial` starts it
  from fewer than `n + 1` points.  Liouville and dissipative problems are refused.
- `Objective::residuals`, `Derivatives::Residuals`, `Monitor::evaluate_residuals` and `residual_difference`, the
  least-squares form of an objective and its bookkeeping; `CostModel` implements it.
- `OptimizerOptions` and `optimizer_with`, for optimiser settings from a configuration; `optimizer` keeps its
  signature and uses the defaults.
- An "Initial directions" row in the interface when `dfo-ls` is selected.
- Three derivative-free optimisers: `nelder-mead`, the downhill simplex method; `spsa`, simultaneous
  perturbation stochastic approximation with step-size calibration and blocking; and `cma-es`, the covariance
  matrix adaptation evolution strategy.  All six derivative-free optimisers now share one box on the
  parameters and one per-evaluation progress report.
- `Analysis::rabi_maps` and a Rabi map tab in the interface, for runs with a Rabi spread and more than one Rabi
  snapshot: the final `<X>`, `<Y>` or `<Z>` per qubit over offset and Rabi frequency, on a blue-white-red scale,
  boxed by the sweep width and the Rabi frequencies drawn for the optimisation.  Qubits with a spread are scaled
  together; those without keep their maximum Rabi frequency.
- A "three qubit toffoli" preset in the interface: a Toffoli on a chain of three XY-coupled spins, with 400 ns
  pulses of 32 parameters per qubit, which reaches 0.999 in under a second.

### Changed

- The interface's coefficient field is bounded by the pulse's points instead of a fixed 64: up to the most
  coefficients whose basis functions the QR can orthonormalise, one point (row) per function (column), per basis
  and waveform mode.  A count left over the limit by fewer points is kept and reported, not cut.
- The interface's envelope order and band-selective profile order fields go up to 32 instead of 8.
- The interface takes, shows and plots quantities in SI units, Hz and s, as the JSON file stores them, instead of
  MHz, ns and µs.  Numbers from 0.001 to 99999 are written out and others in scientific notation (`2e-7 s`,
  `4e7 Hz`), either form can be typed, and a field drags by half a percent of its value, so nanosecond and
  millisecond pulses are set up alike.  The CSV and JSON exports are unchanged.
- The mouse wheel over a plot in the interface scrolls the results instead of panning the plot, which left the plot
  showing a window that no longer fitted its data, and kept it when the data changed.  Dragging still pans and a
  double click fits the plot again.
- A run that stops on the optimiser's own convergence test now reports "converged short of the target fidelity"
  rather than "converged", so the interface no longer announces a stalled run as a success.  A best point that
  meets the target is reported as target reached even when the optimiser stopped on its convergence test: the
  point can come from a line-search trial that no reported iteration saw.
- `RunControl` carries the run's `seed`, which `spsa` and `cma-es` draw from so that a seeded run repeats
  exactly.  Deterministic optimisers ignore it.  This is a breaking change for anything constructing
  `RunControl` directly.
- `Optimization` has an `optimizer_options` field, which holds `dfo-ls`'s `ndirs_initial`.  This is a breaking
  change for anything constructing `Optimization` directly, which now has to set it, usually to `None`.
  Configurations without the key read as before, and one without options is written without it.
- `Analysis` has a `rabi_maps` field and `Derivatives` a `Residuals` variant.  These are breaking changes for
  anything constructing `Analysis` directly or matching on `Derivatives` exhaustively.  An analysis saved without
  `rabi_maps` reads as having none.

### Removed

- The four-qubit example from the interface's presets.  It is still bundled with the library.

### Fixed

- A number typed into the interface is taken on Enter or when the field is left, not at every key.  Typing 200
  time steps no longer sets 2 on the way, which drew a "fix before running" warning mid-number.  Escape abandons
  the edit; dragging still changes the value as it moves.

## [0.2.0] - 2026-09-21

Corrections to the physics, and the reporting that goes with them.  What still differs from the Python package is
listed in [DEVIATIONS.md](DEVIATIONS.md).

### Added

- `Dynamics::leakage`, with its spread over the batch snapshots, and a trace in the interface: the population
  outside the computational subspace over time.
- `RunResult::peak_amplitude` per qubit, and a notice when a pulse exceeds its maximum Rabi frequency, which is
  penalised in the cost rather than enforced.

### Changed

- A gate target named for every initial state is scored by the average gate fidelity over the computational basis,
  leakage and relaxation included, rather than state by state.  Different gates for different initial states still
  mean state transfer.
- Two-level transmons share the three-level model's conventions: qubit frequency `+δ`, exchange hopping `g`, and a
  Stark coefficient that adds to `δ`.  The ZZ estimate from the anharmonicities has the right sign and includes the
  detuning, and is refused above a mixing ratio of 0.1 with `|20⟩` and `|02⟩` - a small-mixing heuristic, not an
  accuracy bound.
- Waveform samples sit at the middle of each time step, and `Analysis::state_times_ns` times the dynamics at the
  step boundaries, starting from the initial state.
- `pulse_bandwidth` is the band-selective profile's full width at half maximum, for every super-Gaussian order; it
  was the width at a quarter of the maximum for order 1, and narrower above.  `band_selective` coverage now needs a
  positive bandwidth and an order of at least 1.
- `band_selective` coverage requires rotation targets; selective axis targets apply qubit by qubit, and gates only
  where every qubit is in its band.

### Fixed

- Lindblad relaxation uses the dissipator's exact channel in Strang splitting, so states stay physical, fidelities
  are at most 1, and the error is second order in the time step.
- Gate names are compared canonically, so `CNOT` and `CX` together still ask for the gate.
- A coupling spread with fixed offsets gets every drift snapshot, not one.
- Selective offsets are shuffled per qubit, so qubits fall in and out of their bands independently.
- Leaked three-level population no longer reads +1 on every Pauli axis.
- Linearly dependent basis functions are refused instead of completed arbitrarily, and two-point pulses no longer
  produce NaN envelopes.
- `LindbladOps::new` rejects a negative or non-finite step, which is not a channel.

## [0.1.0] - 2026-09-19

First release of the Rust port of ctrl-freeq 0.3.0.

### Added

- Reads and writes the Python package's JSON configurations; optional `"seed"` for reproducible runs.
- Physics: Hilbert and Liouville spaces, Lindblad T1/T2 relaxation; spin chains (Z, XY, XYZ coupling), two-level
  transmons (XY and ZZ coupling, Stark shift), three-level transmons; single, broadband, selective and
  band-selective coverage; axis, gate and rotation targets; drift and Rabi snapshots; carrier modulation.
- Waveforms: `cart`, `polar`, `polar_phase` over Chebyshev, Legendre, Fourier, polynomial, Hermite, Gegenbauer,
  chirp and random bases, with `gn`, `hs` and `quad` envelopes.
- Automatic differentiation: a reverse-mode tape over real and complex matrices, with exact Hessian-vector
  products from dual numbers.
- Optimisers: L-BFGS, Newton-CG, trust-region Newton, COBYLA, BOBYQA, behind one interface with progress
  reporting, cancellation and a target-fidelity stop.
- Parallel batch evaluation on rayon, bit-for-bit identical on any number of threads; builds for wasm32.
- Plot data: pulses, state dynamics and excitation profiles.
- Interface (`gui/`), native and in the browser: every configuration field, presets, JSON load and save, live
  convergence, pulse, dynamics and excitation-profile plots, results JSON and waveform CSV export.  The browser
  build runs the optimisation in a Web Worker.

[unreleased]: https://github.com/mforoozandeh/Rusty-ctrl-freeq/compare/v0.3.0...HEAD
[0.3.0]: https://github.com/mforoozandeh/Rusty-ctrl-freeq/compare/v0.2.0...v0.3.0
[0.2.0]: https://github.com/mforoozandeh/Rusty-ctrl-freeq/compare/v0.1.0...v0.2.0
[0.1.0]: https://github.com/mforoozandeh/Rusty-ctrl-freeq/releases/tag/v0.1.0
