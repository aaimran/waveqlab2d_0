# PINO Plan: Elastic Waves from a Gaussian Point Source

## Objective

Build a Physics-Informed Neural Operator (PINO) for the same Gaussian
point-source, free-surface, and PML problem used by the FNO pilot. The central
test is whether physics losses improve data efficiency, long-rollout stability,
and OOD behavior relative to an otherwise matched supervised FNO.

Use the dataset specification and fixed splits in `FNO/pilot.md`. The first
PINO should use the source-only sweep over `x0`, `y0`, and `T`; add material
variation only after the equations and loss terms have been verified.

## Scope of the physics

For velocity-stress isotropic elasticity in the physical domain, impose:

\[
\rho\,\partial_t v_x = \partial_x\sigma_{xx}+\partial_y\sigma_{xy}+f_x,
\]

\[
\rho\,\partial_t v_y = \partial_x\sigma_{xy}+\partial_y\sigma_{yy}+f_y,
\]

and the compatible first-order stress-rate equations using

\[
\mu=\rho c_s^2,\qquad \lambda=\rho(c_p^2-2c_s^2).
\]

Match the solver's precise coordinate convention, source tensor/components,
sign convention, units, and Mode II equations before implementing any residual.
The solver implementation is the authority; do not rely only on generic
textbook signs.

Physics terms for the pilot:

- momentum-balance residual
- stress-rate/constitutive residual
- initial-condition residual
- free-surface traction residual
- optional source-consistency residual

## PML treatment

The baseline output window approximately excludes the PML strips. Therefore a
PINO trained only on the saved interior fields cannot directly enforce the
solver's PML equations.

Use this two-stage approach:

1. **Pilot:** apply PDE residuals only within the physical output interior,
   excluding boundary stencils and a small source neighborhood. Use supervised
   field loss to communicate the effect of the solver's PML boundary.
2. **PML-aware extension:** save the complete domain, damping profiles, and all
   auxiliary PML variables. Reproduce the exact PML evolution equations in the
   residual before claiming a fully physics-informed PML treatment.

Do not impose a zero-field boundary condition at the cropped PML-facing edges;
that boundary condition is physically incorrect.

## Dataset strategy

Use the same simulation IDs and splits as the FNO. This permits three controlled
comparisons:

- FNO trained on 100% of the training simulations
- PINO trained on the same 100%
- PINO trained on reduced subsets, initially 25% and 50%

Preserve consecutive frames because temporal derivatives require adjacent
states. Store exact saved times and solver timestep metadata. If `iplot=4` or
`5` is used, verify that finite-difference residuals at the saved cadence remain
accurate enough for the shortest pulse. If not, either retain denser frames for
PINO or compute physics residuals at internal model time points.

## Model

Begin with the same recurrent 2-D FNO architecture, inputs, width, modes, and
rollout protocol as the frozen FNO baseline. Only the training objective should
change in the first comparison.

The model predicts:

\[
u=[v_x,v_y,\sigma_{xx},\sigma_{yy},\sigma_{xy}].
\]

Use spatial source and time-dependent forcing channels. The source must appear
explicitly in the momentum residual; otherwise the residual incorrectly
penalizes the true forced solution.

## Residual discretization

Implement two residual paths for verification:

- a straightforward centered finite-difference residual on uniform output
  coordinates;
- a residual using derivative operators consistent with the solver where
  practical.

Use one only after both agree on saved solver trajectories away from source and
boundaries. Residuals evaluated on ground-truth solver output should converge
downward with finer temporal/spatial sampling; this is a required unit test.

Define masks for:

- interior PDE points
- free-surface points
- source-support points
- cropped lateral/depth boundaries
- optional PML points in the later extension

Exclude sufficient points for each derivative stencil. Around the numerical
point source, either include the exact discrete forcing in the residual or mask
the source-support stencil. Prefer explicit forcing once verified.

## Loss function

Start from:

\[
L = w_dL_{data}+w_mL_{momentum}+w_cL_{constitutive}
    +w_sL_{surface}+w_iL_{initial}+w_rL_{rollout}.
\]

Components:

- `L_data`: normalized error in all five predicted fields
- `L_momentum`: residual of the two momentum equations
- `L_constitutive`: residual of the three stress-rate equations
- `L_surface`: top-boundary traction residual, normally `syy=0` and `sxy=0`
  after confirming solver coordinates/signs
- `L_initial`: zero pre-source state or the solver's actual initial state
- `L_rollout`: supervised error accumulated across a short autoregressive rollout

Non-dimensionalize every residual before weighting. Scale coordinates, time,
velocity, stress, density, and elastic moduli consistently. Raw SI or mixed
kilometer-based residual magnitudes should not be added directly.

Initial weighting procedure:

1. Train briefly with `L_data + L_rollout` until predictions contain wave
   structure.
2. Turn on physics terms with small weights.
3. Log every unweighted and weighted loss separately.
4. Adjust weights so no single residual dominates gradient norms.
5. Compare fixed weights with one adaptive method only after the fixed baseline
   works.

Avoid claiming PINO improvement based solely on a smaller training objective;
all comparisons must use physical validation metrics.

## Verification before training

Create tests that evaluate residual code on:

- the zero state with zero forcing;
- a manufactured smooth elastic solution;
- saved WaveQLab2D trajectories;
- the free-surface boundary of a baseline trajectory;
- source-on and source-off regions separately.

Check units and array-axis ordering explicitly. Plot residual maps; large values
should be explainable at the source, boundary stencils, coarse saved-time
sampling, or PML transition—not silently averaged away.

## Training experiments

Run experiments in this order:

1. Frozen supervised FNO baseline.
2. Data plus initial and free-surface losses.
3. Add momentum residual.
4. Add constitutive residual.
5. Full PINO with short-rollout training.
6. Full PINO with 50% of training simulations.
7. Full PINO with 25% of training simulations.

Use at least three training seeds for the final FNO and PINO configurations.
Keep data splits, architecture capacity, optimizer budget, preprocessing, and
evaluation code fixed.

## Evaluation

Use all FNO metrics plus:

- dimensional and nondimensional PDE residual norms
- residual maps versus space and time
- free-surface traction error
- momentum and constitutive residuals reported separately
- error growth during long rollouts
- training-data efficiency curves
- physical energy growth/decay after source termination
- performance near source, free surface, and PML-facing crop boundaries

Compare FNO and PINO on in-distribution and OOD simulations. Report mean,
median, worst case, and variation across training seeds.

## Success criteria

The PINO proof of concept succeeds if, relative to the matched FNO, it achieves
at least one of these without materially degrading the others:

- lower test field error using the same training data;
- comparable test error using no more than 50% of the simulations;
- lower long-rollout error growth;
- lower OOD error;
- substantially lower PDE and free-surface residuals.

It must also remain bounded for the complete rollout and preserve wave arrival
times and amplitudes within the FNO pilot tolerances.

## Deliverables

- residual equations and nondimensionalization note
- reusable residual masks and derivative tests
- training configuration for each ablation
- fixed FNO/PINO comparison table
- representative field, receiver-trace, spectrum, and residual plots
- documented limitation that the first PINO enforces interior elasticity but
  not the hidden PML auxiliary equations
- recommendation on whether a full-domain PML-aware PINO is justified

## Execution order

1. Freeze the FNO dataset, splits, preprocessing, and baseline model.
2. Confirm exact solver equations, units, source forcing, and axes.
3. Implement nondimensional residuals and masks.
4. Validate residuals on manufactured and solver-generated solutions.
5. Run incremental physics-loss ablations.
6. Run matched FNO/PINO comparisons with three seeds.
7. Run 50% and 25% data-efficiency experiments.
8. Evaluate OOD and long-rollout behavior.
9. Decide whether to extend solver output for fully PML-aware PINO training.

