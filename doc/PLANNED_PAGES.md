# Documentation pages still to write

Outlines only. Sphinx reads `.rst`, so this file is not part of the build.

## Using turbigen from Python (user manual)

For a notebook or a script that reads or makes designs without the CLI.

- Loading a case: `turbigen.case.read(path)` gives the `Config` and, for a
  finished run, the `Result`; `Config.from_dict` for a config built in code.
- Designing: `config.design()` returns a `Machine`.
- The `Machine`: `mean_line`, `annulus`, `rows[i].blade`, `rows[i].pitch`,
  `spanwise`.
- Blade geometry for export or plotting: `evaluate_section` at a span
  fraction, the points at `Blade.M_EVAL`, suction surface first;
  `evaluate_camber`, `evaluate_chi`, chords and lengths; worked example writing
  sections to a CSV.
- The annulus: `evaluate_xr`, `evaluate_span`, `evaluate_Am`, hub and casing
  radii.
- The mean line: stations, `inlet`/`outlet`, efficiencies, `to_string`.
- A finished run's `Result`: `mixed_out`, `error`, `converged`, `history`, and
  what `output.yaml` holds under `result:`.
- Many runs at once: `turbigen.runs.find`, `Run`, `Status`, `runs.varying`
  to tabulate a batch.
- Writing a config back out: `config.to_file`, `case.write`.

## Writing a plugin (methods)

The tutorial covers a mean line. Still to decide: document every family base
below, or say only mean lines are a supported plugin point for now and drop
the other bases from `turbigen.__all__`.

- How a plugin is found: the `turbigen_plugins` directory, `type:` lookup,
  `Node` rules (frozen dataclass, field docstrings, reserved names).
- One short section per family base, each with the methods to implement
  (abstract in the base) and a minimal example:
  - `MeanLineDesign`: `forward`, `backward` (link to the tutorial).
  - `AnnulusDesign` / `PchipAnnulus`: `forward`, or `segment_lengths` only.
  - `SpanwiseDesign`: `Vm`, `rVt`.
  - `CamberDesign`: `dydm`.
  - `ThicknessDesign`: `thick`, `scaled`; optionally `ramp_TE`,
    `thick_both`.
  - `BladeCount`: `count`.
  - `Mesher`: `forward(machine, spacing)`.
  - `Iterator`: `unknowns`, `with_unknowns`, `paths`, `error`.
  - `Post` / `DataPost`: `report`, or `extract` plus `draw`.
  - `Job`: `forward(tasks, verb, options)`.
  - `InletProfile`: `column`.

## Meshing (methods)

- What a mesher is handed and returns: a `Machine` in, an ember grid out;
  what `Mesher.mesh` does for every mesher (wall spacing from `yplus`,
  reference length, volume check, wall distance).
- The H mesher: topology, cusp, tip gap pinched or gridded, endwall stretches.
- The OHP mesher: O block round the blade, H blocks in the passage, swept rows,
  tip gap; what the `tune:` numbers control.
- Choosing between them; checking a mesh with the `mesh` plot.

## Boundary conditions and the operating point (methods)

- What is applied to a meshed grid: inlet stagnation state and angles from
  the design, exit pressure, rotation of each row and the stationary walls.
- `operating_point:`: `DP_adjust`, `mdot_adjust` and the throttle, `speed`,
  the choked exit nozzle.
- `inlet_profile:`: sampled, Legendre and POD profiles, as perturbations about
  the mean line.

## The design loop (methods)

- Why a design is not consistent with its own CFD, and what `iterate` does
  about it: measure, step, solve again.
- The iterators, grouped: mean line (`mean_line`, `Re_surf`, `throttle`),
  blade rows (`deviation`, `incidence`, `clark_profile`), spanwise
  (`spanwise_inflow`, `spanwise_work`, `spanwise_swirl`), repeating stage
  (`repeat`).
- How a step is taken: gains, clips, tolerances; design-only iterators settled
  inside each pass; when the loop stops; reading the iteration table and the
  iteration plots.
- Warm starts from a `database:` of earlier runs.

## Characteristics (methods)

- What `chic` sweeps: back pressure in coarse then fine steps to the last
  converged point, towards choke, a choked nozzle instead of the exit
  pressure, other speedlines.
- Why where a steady solver stops converging is not the surge line.
- Reading the results.

## Post-processing and the run browser (user manual)

- The standard report, what each plot shows, and how a `post_process:` entry
  tunes or adds one.
- `post.pdf` and `post.json.gz`, and redrawing a report with `turbigen report`.
- `turbigen serve`: browsing runs, exporting a static page, embedding runs in
  documentation.
