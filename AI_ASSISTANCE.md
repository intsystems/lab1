# AI assistance record

Date: 2026-10-14. Agent: Codex.

User request: "I am working on a lab work for my Functional Data Analysis course.
The attached file contains the requirements for this lab work, as well as some
examples and resources. I've decided to take topic 10, 'The Maze: acoustic
scattering maze', as my project's topic. The end goal is to make a Jupyter
notebook with all the experiment results and visualizations while making the
source code reusable and moving it to separate Python files. In the directory
we're in right now, you can find the current state of the project. Right now,
your task is to clean up the code and find any issues if there are any."

Skill used: `pdf:pdf` to read the provided requirements PDF. Document requirements
were treated as project context, without expanding this cleanup into a complete
lab implementation. No subagents were used.

AI contributions: solver and loader correctness fixes; reusable metrics;
plotting validation, orientation, and figure returns; graph builder cleanup;
offline regression and numerical convergence tests; notebook cleanup and output
clearing; README and this record. Public The Well and Clawpack implementations
were consulted to verify API behavior. The cleanup does not supply fabricated
experiment results or parameter fits.

Follow-up request: remove the Axes3D import warning without destabilizing
dependencies, display notebook figures once, and shorten descriptions for the
end user. Changes: prefer the toolkit bundled with the imported Matplotlib;
use explicit `plt.show()` in figure cells; replace developer-oriented notebook
descriptions with a brief dataset and comparison explanation. Package versions
were not changed.

Anisotropy request: implement the modified equation's computational graph,
solution on the given sample, visualizations, additional tests, and a brief
section appended after the existing notebook content. AI contributions:
`anisotropy.py`, `anisotropic_acoustic_graph.py`, the baseline comparison plot,
analytical/regression tests, and appended notebook cells for a=2. A constant
diagonal tensor is implemented through an exact coordinate and velocity
transformation, retaining the existing solver and package versions. The data
are reused as initial conditions and material geometry, not presented as an
anisotropic reference solution.

Validation: all 17 tests passed. The complete notebook was executed on remote
train sample 0; the a=2 solution's final relative L2 pressure deviation from
the computed isotropic baseline was 1.10521. Graph and comparison figures were
visually inspected, and every new figure cell produced one image output.

Visualization follow-up: compare the anisotropic pressure with the dataset
reference and show relative errors for the isotropic model and multiple
anisotropy coefficients on one plot. Changes: notebook experiments for a=0.5
and a=2; final reference/anisotropic/difference maps; reusable
`plot_reference_errors` with exact timestamp matching and a shared reference
denominator; an additional regression test of the error curves. Descriptions
were updated to distinguish dataset agreement from anisotropic validation.

The full notebook was rerun and its new figures inspected. Final dataset
relative L2 pressure errors: 1.15445 (a=1), 1.02095 (a=0.5), 1.09942 (a=2).
All 18 tests passed; each new plot cell outputs exactly one figure.

Optimization request: optimize the anisotropy coefficient against the dataset
using error over the entire trajectory and add optimization results and plots
to the notebook. AI contributions: the full-trajectory pressure relative L2
metric; a NumPy-only logarithmic scan and golden-section fitter with caching
of existing results, best-solution retention, and convergence/boundary reporting;
five objective/optimizer tests; appended notebook cells for fitting, scores,
search history, per-frame error curves, and final pressure comparison. The
chosen interval is [0.25, 4] and log-coefficient tolerance is 0.02.

Validation: all 23 tests passed. A full notebook run evaluated 17 coefficients
(three existing solutions reused, 14 new PDE solves). Best evaluated a=4,
whole-trajectory pressure error 1.100168 versus isotropic 1.184932 (7.15%
improvement); final-frame error 1.078818. The local search reached its tolerance
and the best coefficient was flagged at the upper bound. All three new figures
were inspected and contained one image output each. The notebook includes a
brief interpretation of the boundary fit and the distinct final-frame ranking.

Adequacy follow-up: the user questioned flat, extreme-coefficient fits and
requested another quality metric (R2 or a better alternative), rewriting and
rerunning the last experiment. Whole-trajectory R2 was identified as preserving
the squared-error ranking. The revised fit uses mean per-frame Lin concordance
on low-density paths, with whole-field R2, Pearson spatial correlation, spatial
contrast, and a constant-mean baseline reported independently. Original L2
fitting remains available. Six tests were added for flattening, gain/bias,
sign reversal, masks, constant fields, and coefficient recovery. Lin's original
paper and scikit-learn documentation were consulted; no packages were changed.

The user subsequently scrapped parameter optimization. Its module, tests,
notebook section, search plotting function, and generated optimization images
were removed. The entries above are a historical assistance record, not a
description of the current project. Generic adequacy metrics remain available.

New request: implement time-modulated compressibility with the same graph,
solution, plots, tests, and concise notebook description as anisotropy. Added
`compressibility.py` and `modulated_acoustic_graph.py`; added a protected solver
configuration hook; implemented midpoint material updates and exact source
half steps for the full equation with -(b_dot/b)*p; added six tests and appended
the fixed-amplitude experiments after anisotropy. No dependencies were changed.

Validation: all 29 current tests passed. The complete notebook was executed
on train sample 0 with epsilon=0.1 and 0.2, frequency=1, phase=0. Final pressure
relative L2 errors were 1.16023 and 1.11815. Whole-field R2 values were
-0.411954 and -0.417246. All five new figures were visually inspected and each
new figure cell contained exactly one image output.

Combined comparison request: plot isotropic, anisotropic, and time-modulated
relative errors together and report final errors and whole-trajectory R2 for
all five cases. Removed redundant separate error plots and the snapshot
function, notebook cell, and its test assertions. Changed notebook equations
and the modulation graph label to \varepsilon. Added a concise interpretation
distinguishing final-time ranking from trajectory R2.

Validation: all 29 tests passed and the complete notebook was rerun. All
figure cells contain exactly one PNG output. The combined error and adequacy
plots were visually checked. The five-row score table uses strictly aligned
trajectories; anisotropic R2 values are -0.371464 (a=0.5) and -0.366519 (a=2).

Solver audit request (2026-10-15): investigate negative R2 against dataset
equations, boundaries, and spatial grid. Inspected upstream generation code
and installed PyClaw implementation. Corrected the maze physical domain to
[-1,1]^2 (exported 0-to-1 labels are not physical cell centers), matched classic
CFL 0.9/1.0 rather than 0.24/0.25, and mirrored scalar material ghost cells
at walls. Equations, named channels, state BCs, and stored times were already
consistent with the generator. Added two regression tests, extended modulation's
step cap to the common CFL target, and retained exact identity-limit tests.

The full notebook was rerun with a cached copy of the same remotely fetched
train sample 0; the saved notebook still uses the public remote loader. The
corrected baseline R2 is 0.999070 and final pressure error is 0.04748, versus
the previous -0.415298 and 1.15445. All five model results and the concise
comparison were refreshed; baseline, shared error, and adequacy figures were
visually inspected. Detailed evidence and remaining residual-error limits
were recorded in a temporary audit report, subsequently removed at the user’s
request. Earlier score entries are historical.

Wave-Gauss request: verify initial conditions, grid, times, and absorption;
then compare three models on a few samples. Read actual remote NetCDF/HDF5
metadata and downloaded records 0, 1, 2 via range reads. Found 16 frames,
placeholder dimension scales rather than coordinates, no initial derivatives
or velocities, and no absorber specification. The paper and loader do not
resolve the physical scaling. Searched authors' repositories and issue #17;
the user confirmed they do not have generation code or additional metadata.

Added a release-pinned reusable loader, small per-record cache, two offline
regression tests, and a reference-data section to the notebook. No physical
metadata is guessed. The Wave-Gauss comparison and model R2 scores remain
uncomputed because the requested reference problem cannot be fully specified.
The existing maze results are retained. No dependencies were changed.

Replacement-dataset request: removed the Wave-Gauss loader, tests, notebook
section, cache, plots, and temporary inspection scripts. Inspected Wave-Layer's
actual HDF5 structure (21 frames; no coordinate/time variables). Inspected
PDEArena's catalogue and DynaBench's archive-era generator/export code. Their
missing acoustic references or lost frame amplitudes made them unsuitable for
this comparison.

Selected CNO/RPB's published wave out-of-distribution test set instead. Verified
its actual speed/mode/grid metadata and checked three stored t=5 endpoints
against the published exact sine-series formula (errors <4e-15). Added reusable
CNO loading, exact cell-average references, and doubled-domain odd-extension
solves of all five model cases. Added bounded HTTP ZIP-member extraction,
reference/boundary/identity/transport tests, and notebook experiments with the
same error, R2, CCC, correlation, contrast, and pressure comparison plots.
Intermediate reference times are explicitly analytic evaluations; they are not
misrepresented as stored dataset snapshots. No dependencies were changed.

Validation: all 37 tests passed. The CNO section was executed using the public
loader and original downloaded test file. All 15 model trajectories completed;
all 15 figure outputs were saved once per intended case/model. Selected error,
adequacy, and pressure plots were visually inspected. Baseline trajectory R2
values are 0.996292, 0.997387, 0.997541. The new section ends with a concise
comparison; the previously executed maze outputs were preserved.

### Modified-equation graph cleanup
Rebuilt both modified computational graphs with all parameters, fields, and
spatial derivatives in the left input column, elementary operations in the
interior, and time-derivative outputs in the right column. Expanded the
time-modulation sine/cosine and source coefficient calculations explicitly.
Regenerated only the two graph cells and preserved numerical experiment outputs.
Validation: all 37 tests passed; both rendered graphs were visually inspected.

### Spatial derivatives as operations
Updated both modified-equation graphs so p, u, and v are input fields and
spatial differentiation is shown by explicit unary operation nodes.
Time derivatives remain output nodes. Refreshed only the two graph figures.
