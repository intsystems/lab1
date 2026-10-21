# Acoustic scattering maze

Reusable modules for a Functional Data Analysis lab. `lab1.ipynb` contains the
equations, computational graph, dataset plots, numerical solve, and comparison.

## Running

Use Python 3.10+ with NumPy, Matplotlib, NetworkX, `the_well`, and Clawpack
(including its compiled variable-coefficient 2D Riemann solvers). The existing
`venv` is a Linux environment and must be used from WSL, not Windows Python.
Clawpack installation may require a Fortran compiler; follow its installation
documentation. No dependencies are installed or changed by this cleanup.

```bash
source venv/bin/activate
python -m unittest discover -s tests -v
jupyter notebook lab1.ipynb
python load_and_solve.py --sample 0 --split train --out result.npz
```

Loading a remote sample requires network access. Use `--base-path` for a local
Well dataset collection. The loader requests all output frames; a full solve
and stored trajectories can consume substantial memory.

## Module responsibilities

- `graph_builder.py`: DAG construction and figure creation.
- `acoustic_scattering_maze_graph.py`: the equations' computational DAG.
- `load_and_solve.py`: named-channel decoding, geometry, times, and CLI.
- `solver.py`: validated PyClaw inputs and repeatable numerical solves.
- `metrics.py`: strict timestamp matching and per-frame relative L2 errors.
- `visualization.py`: figures without implicit display or diagnostic printing.
- `plotting_setup.py`: prefer Matplotlib's matching toolkit in mixed environments.
- `anisotropy.py`: constant diagonal density anisotropy and a sample solver.
- `anisotropic_acoustic_graph.py`: DAG for the anisotropic equations.
- `compressibility.py`: time-modulated material coefficients and pressure source.
- `modulated_acoustic_graph.py`: DAG for time-modulated compressibility.

Arrays have shape `(nx, ny)` or `(time, nx, ny)`. Plotting helpers transpose
spatial axes so horizontal is x and vertical is y. Axis tick values currently
show cell indices, not physical coordinates. Solver bounds are cell edges
taken from the maze generator's physical domain `[-1,1]^2`; the exported
0-to-1 coordinate labels are not physical cell centers. Generic `decode_sample`
still supports genuine cell-center coordinates. Output times exclude
the initial input frame unless explicitly requested.

## Correctness fixes

- The maze loader uses the generator's physical domain `[-1,1]^2` and cell
  widths `2/nx`, `2/ny`. Treating the inclusive exported 0-to-1 coordinates as
  physical centers previously made the domain about half as wide.
- The generator and file both use lower-wall/upper-open conditions on each
  axis (`[[0,1],[0,1]]`), despite different wording in the dataset overview.
  Scalar material arrays mirror at walls; velocity reflections negate only
  the normal velocity component.
- The classic unsplit MC integrator uses target/max CFL `0.9/1.0`, matching
  the generation code's defaults. The former `0.24/0.25` settings introduced
  a substantial numerical mismatch. Modulation uses the same target with its
  maximum-speed and steps-per-cycle timestep restrictions.
- Boundary codes were misread as 0 = periodic. The Well uses 0 = wall,
  1 = open, 2 = periodic. Codes now pass through to PyClaw.
- Initial state time is set from the input timestamp. PyClaw's initial output
  slot is handled explicitly, so the first reference output is actually
  integrated instead of relabeling the initial state.
- `dt_max` caps adaptive steps instead of only setting the initial step.
- Full-trajectory loading no longer retains the default 100-frame rollout cap.
- Channels are decoded by name; `K = rho*c**2` uses the stored coefficients.
- Comparisons reject unmatched timestamps instead of silently choosing nearby
  frames. Plots use the correct physical axis orientation.
- Each solve uses a fresh integrator, and controller file output is disabled.
- Library imports no longer change logging; the notebook preserves root handlers.
- Stale notebook results were cleared because the corrected calculation differs.

The existing auxiliary fields `(density, sound_speed)` were correct for
`vc_acoustics_2D`; they were retained. Its misleading constant-coefficient
`problem_data` description and unused assignments were removed.

## Remaining lab work

The notebook includes two literature-motivated equation variations and now
uses both the maze data and the independent CNO/RPB wave test set. A full
discussion of the baseline equation's journal source remains. The
selected dataset is spatially 2D despite the document's 3D requirement;
clarify that with the instructor. Three dependent fields do not make the
domain spatially 3D.

## Sources

- [The Well maze description](https://polymathic-ai.org/the_well/datasets/acoustic_scattering_maze/)
- [The Well dataset implementation](https://github.com/PolymathicAI/the_well/blob/master/the_well/data/datasets.py)
- [Variable-coefficient Riemann solver](https://github.com/clawpack/riemann/blob/master/src/rpn2_vc_acoustics.f90)
- [PyClaw controller](https://github.com/clawpack/pyclaw/blob/master/src/pyclaw/controller.py)

See `AI_ASSISTANCE.md` for the cleanup request and AI contribution record.

## Anisotropic experiment

The notebook's anisotropy section uses the same sample with
`rho_x = a*rho`, `rho_y = rho/a`, and `a = 0.5` and `a = 2`. This changes
directional sound speeds to `c_x = c/sqrt(a)` and `c_y = c*sqrt(a)`.
The final field comparison shows dataset reference, a=2 pressure, and their
difference. One shared plot compares pressure relative L2 errors for the
isotropic model, both anisotropic variants, and both time-modulated variants against that same reference at
matching timestamps. The reference data describe isotropic physics; these
errors measure dataset agreement, not validation of the modified physics.

`AnisotropicAcousticSolver` supports any finite positive **global scalar** a.
It uses the exact change of variables `X=sqrt(a)*x`, `Y=y/sqrt(a)`,
`U=sqrt(a)*u`, `V=v/sqrt(a)` to solve with the existing PyClaw integrator.
Only domain bounds and velocity components are scaled; material arrays retain
their indices and values. Returned velocities are transformed back to physical
components. The transformed cell widths also enforce the directional CFL bound.
At a=1, the transformation is the identity and all results match the baseline.
Spatially varying anisotropy, off-diagonal tensors, and rotated axes are not
supported by this transformation.

The density-tensor variation is motivated by
[Cummer et al., Physical Review Letters 100, 024301 (2008)](https://doi.org/10.1103/PhysRevLett.100.024301).
Our constant diagonal tensor is a simplified model, not the paper's spherical
cloak. The new tests check both directional wave speeds, oblique propagation,
material-interface pressure and velocity, and the isotropic limit.

## Time-modulated compressibility

The section after anisotropy uses `beta(x,y,t) = b(t)/K0(x,y)`, with
`b(t) = 1 + epsilon*sin(2*pi*f*t + phase)`. Density stays fixed. The equation
is `p_t = -(K0/b)*div(v) - (b_dot/b)*p`; both velocity equations are unchanged.
The additional pressure term is essential: replacing K with K(t) alone would
solve a different equation. The example uses epsilon=0.1 and 0.2, f=1 cycle
per dataset time unit, and phase=0, with the original grid, initial fields,
boundaries, and all reference timestamps. Epsilon=0 exactly recovers the
baseline. Only global sinusoidal modulation with abs(epsilon)<1 is supported.

The existing PyClaw integrator uses midpoint sound speed `sqrt(K0/rho/b)` and
exact source half steps `p *= b(t_start)/b(t_end)` in a Strang split. A solver
extension hook configures the dynamic model without duplicating the baseline
controller. The timestep cap uses the maximum possible sound speed and at
least 80 steps per modulation cycle. Source stages reset before every step
attempt, including CFL retries, and use the actual clipped timestep.

The notebook contains the equations, computational graph,
reference comparison, shared relative-error curves, and general adequacy
metrics. These compare a changed physical model against the original static
reference, not against time-modulated ground truth. Parameters are chosen for
controlled experiments; parameter optimization and its notebook section,
module, and tests have been removed. Generic R2, concordance, and contrast
metrics remain available for quality assessment without fitting.

The variation is based on [Fleury et al., Nature Communications (2016),
equations (3)-(4)](https://www.nature.com/articles/ncomms11744); the global sine
modulation is a simplified experiment rather than their resonator lattice.
Tests cover the zero-amplitude limit, exact uniform-pressure invariant,
nonzero start times and reuse, source-stage retries, and convergence against
an independent Fourier-mode ODE solved by RK4.

## Validation

The baseline matches the maze generation code’s equations, physical domain,
boundary conditions, and classic PyClaw CFL settings.
The full notebook was rerun on train sample 0 over all 201 output times through
`t=4`. The offline suite includes physical-grid and wall-material regression
checks alongside wave convergence, anisotropy, and modulation checks.

The notebook calls `configure_matplotlib()` before importing plotting modules,
resolving the mixed WSL toolkit conflict without changing dependency versions.
Figures display once via `plt.show()`. The final comparison includes all five
relative-error curves, final errors, and whole-trajectory R2 values. Snapshot
plotting and parameter optimization have been removed.

After the solver audit, baseline trajectory R2 is 0.999070 and final pressure
relative L2 error is 0.04748. The baseline now agrees best with the isotropic
reference. Time-modulated R2 values are 0.875087 and 0.625184; anisotropic
values remain -0.714540 (a=0.5) and -0.659289 (a=2). All 31 tests pass.


## Independent reference: CNO/RPB wave test set

`cno_wave.py` loads published cases 0, 1, and 2 from the out-of-distribution
wave subset of [Representative PDE Benchmarks](https://zenodo.org/records/10406879)
(CNO, NeurIPS 2023). `load_cno_wave` checks each stored t=5 endpoint against
Appendix C.3.2's exact sine-series solution. The actual file stores speed=0.1,
32 modes, sampling resolution 64, and mode-decay exponent 0.85. The data are
raw signed fields; training normalization is applied only by the original ML
loader and is not applied here. The nodal grid includes x,y=0 and 1. The exact
cosine time dependence establishes zero initial time derivative; the sine basis
establishes zero-pressure edges. Density is fixed to 1 and K to 0.01, which
recasts the scalar benchmark as our pressure/velocity system with zero initial
particle velocities.

The file contains initial fields and final fields at t=5, not full trajectories.
The notebook explicitly labels its 50 intermediate reference frames as analytic
evaluations of the published formula, not additional stored data. Mode
coefficients are recovered by a linear sine-basis transform of the initial
field; the final stored field is used only to verify this reconstruction.
There is no equation-parameter fitting. All three checked endpoints agree to
relative error below 4e-15. Exact cell averages are used on the common 128-by-128
finite-volume grid, avoiding point-value/cell-average confusion.

The existing PyClaw solvers run on a doubled periodic square with an odd
pressure extension. Restricting to the original square implements p=0 at its
edges, including for anisotropy and uniform time modulation. This differs from
the maze's zero-normal-velocity wall. No existing maze solver or BC code is
changed. All five variants share reference times, error/R2 definitions, and
whole-field CCC/correlation/contrast diagnostics. The same controlled values
are used: a=0.5,2; modulation amplitudes=0.1,0.2, frequency=1, phase=0.

First use extracts only `data/WaveData_64x64_OUT.h5` (about 16 MB compressed,
17 MB extracted) from the 2.4 GB archive via validated HTTP range reads and
checks its ZIP member CRC. The cached HDF5 file lives in `data/cno_wave/`, ignored
by Git; subsequent notebook runs use it offline. `remote_archive.py` rejects
servers that ignore Range instead of silently downloading the entire archive.
It uses existing requests/h5py/NumPy dependencies; nothing was installed.

```python
from cno_wave import load_cno_wave, solve_cno_models
sample = load_cno_wave(0)
models = solve_cno_models(sample)
```

Wave-Gauss has been removed. Wave-Layer was inspected directly: its release
contains 21 frames and placeholder coordinate/time dimensions, with no initial
derivative or absorber specification. PDEArena's published catalogue contains
Navier-Stokes, shallow-water, Maxwell, and Kuramoto-Sivashinsky data, not a direct
acoustic reference. DynaBench's wave export standardizes each frame without
retaining its amplitude factors, so it was not used for physical pressure-error
comparisons.

Sources: [exact wave benchmark](https://arxiv.org/html/2302.01178v2),
[official loader](https://github.com/camlab-ethz/ConvolutionalNeuralOperator/blob/main/CNO2d_classic/Problems/CNOBenchmarks.py),
[PDEArena catalogue](https://pdearena.github.io/pdearena/datadownload/),
[DynaBench export](https://github.com/badulion/dynabench/blob/5d176f4e032a1cd1054a8114b24265899a20c480/src/dynabench/generator/postprocessing/__init__.py).

Validation: all 37 offline tests pass. Three CNO cases and all five variants
were executed; baseline trajectory R2 values are 0.996292, 0.997387, and
0.997541, with final errors 0.08896, 0.07783, and 0.06898. Reference-error,
whole-field adequacy, and final pressure comparisons are saved in the notebook.
