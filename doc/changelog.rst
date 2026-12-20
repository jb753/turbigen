Changelog
=========

v4.0.0
^^^^^^

* Add a mean line for an axial compressor stage, ``type: axial_compressor``, a
  rotor and a stator set by flow coefficient, the rotor's de Haller number and
  reaction, the stage loading an outcome. ``examples/axial_compressor.yaml``
  designs one with C4 blades on circular-arc camber lines
* Add a passage mesher, ``type: ohp``: an O block round each blade and a passage
  block between neighbours, smoothed on sections up the span together, with
  the blade's nodes drawn to its edges. It meshes axial and radial rows and
  stages, with a tip gap matched node for node all round where the grid allows
  it. Cells along the blade, ``ds``, ``ds_LE`` and ``ds_TE``, are fractions of
  true chord. Block counts are multiples of four
* The H mesher's cells grow back from a cusped trailing edge over its blunt end,
  where they were all as fine as the cusp's first
* Isentropic Mach number is referred to one rothalpy, the row's inlet on the
  mean line, as ember's ``get_Mas_rel`` means it to be, where it held the
  stagnation enthalpy at the highest pressure on the blade. On a radial
  compressor that pressure is near the trailing edge, which the surface plot
  then took for the stagnation point. Radial rotors change altogether; axial
  blades by a hundredth or so at peak, ``clark_profile`` targets with them
* The contour plots are named for what they cut: ``type: span_contour``, at
  constant span between the blades, was ``contour``, and ``type:
  traverse_contour``, across the flow at a station, was ``station_contour``.
  The old names are refused, so a config with one, an old run's included,
  needs it changed
* The run browser draws both, and says which of a report's plots it does not.
  A ``post.json.gz`` holds each grid's nodes once, the contours on it adding
  only their values
* ``python -m turbigen.serve DIR --export OUT --embed`` puts the runs inside the
  page, which then opens from disk with no web host. The documentation's
  examples are exported so
* ``python -m turbigen.serve DIR --export OUT --rst`` writes each run's results as a
  snippet of reStructuredText for a page of documentation: its design against the
  CFD, its plots, drawn by the browser's own script, and its log. Each of the
  documentation's examples has a page with its own
* The run browser's table gives each run's iterations, solve time and finish.
  Among runs of different mean lines it shows only those, with a menu to
  choose one mean line and see its design and results
* The ``ember`` solver's defaults are ember's own, where turbigen had changed
  several to a slow single-grid march. A config that set none of them now
  marches by four-stage Runge--Kutta at ``cfl`` 4 with three levels of multigrid,
  and needs these to run as before: ``n_stage`` 0, ``cfl`` 0.4, ``n_levels`` 0,
  ``fac_mgrid`` 0, ``sf_resid`` 0, ``dampin`` 0, ``adaptive_smoothing`` off, ``sf2`` 0.002,
  ``sf4`` 0.008, ``rf_mix`` 0.01 and ``rf_exchange`` 0.01
* The ``ember`` solver no longer has ``sensor_mgrid``, ``sf2_max``, ``damp_shared``,
  ``mix_reflective``, ``mix_endwall_span`` or ``mix_endwall_rf``, and refuses a config that names one:
  delete those lines. The smoother's local factor is always kept to what is stable
* The ``ohp`` mesher no longer refuses sound tip gaps for how near the joints of the
  camber line some nodes lie, its gap's O block has as many cells across as growing
  gently from the wall takes, where it had eight however fine the wall, and a mesh at another
  ``resolution_factor`` has its gap's corners where resampling keeps its spacing
* A row's surface Reynolds number is taken at whichever end it is higher, where it
  was the end with the higher relative velocity, and the mesh's wall spacing with it.
  Across a de Haller number of one the old choice jumped by the ratio of densities,
  so a radial compressor held to a Reynolds number could have either of two
  viscosities 44% apart. Rows that slow the flow by less than the density rises now
  have their number at the exit, and so a higher viscosity for the same target
* The inlet boundary's swirl angle is the design flow's at the domain inlet,
  carried back along the inlet duct from the first leading edge, where it was
  the leading edge's own. The two differ where the duct's area or radius
  changes, as ahead of a radial turbine's rotor
* A radial row's mixed-out mean line is at the design stations' radii, the
  cuts' angular momentum held on the way, where it was left at the radii of
  the cuts, a little off the blade. Relative angles at a station whose radius
  varies along the flow change, and with them the trailing edge the
  ``deviation`` iterator settles on
* A ``radial_turbine`` mean line: a radial-inflow turbine rotor alone, its
  inlet swirl set by the inlet boundary condition, from pressure ratio, exit
  flow coefficient, exit relative Mach number, exit hub-to-tip ratio,
  relative velocity ratio, inlet relative flow angle and exit swirl, the
  radial compressor's variables with the ends exchanged, so no radius ratio
  is asked for. An ``impeller`` annulus takes a radial inlet and an axial
  exit as well as the reverse, and ``examples/radial_turbine.yaml`` runs one
* An impeller annulus no longer makes its outlet duct's hub stand still by
  default. A vaneless diffuser's stationary hub is set in the mesh, as
  ``mesh.endwalls.outlet.hub: {type: stationary, m: 2.0}``, as the radial
  compressor example now does; an older impeller input file needs that line
  to mesh as before. An endwall stretch whose ``m`` is at the edge of the row
  its duct meets covers all of that duct, and one inside the row is refused
* The documentation uses pydata-sphinx-theme, and shares its colours and
  fonts with the run browser through ``turbigen-brand.css``: the system's own
  interface font for text, links in the logo's blue darkened to read on white,
  and the same top bar. Figures stay in FreeSans, with Helvetica clones as
  fallbacks, in ``post.pdf`` and in the browser alike
* A report saves what it drew each figure from as ``post.json.gz`` in place
  of ``post.npz``: gzipped JSON lines, a header with the design stamp, then
  one line per plot with its key, type, settings and data, floats to six
  significant figures. The run browser hands the file to the page as it is,
  and draws every plot saved rather than the first of each type. An older
  ``post.npz`` is converted by ``bin/convert_post_npz.py``, or drawn again by
  ``turbigen report``
* The sections, camber and thickness plots draw 201 points along the chord
  rather than 501, clustered towards both edges; camber and thickness were
  evenly spaced
* The annulus plot keeps each line's axial and radial coordinates apart,
  rather than as pairs
* The thickness plot draws a distribution that differs between the
  surfaces as its two halves, doubled, in the same style, without the total
* The camber plot is one of the standard plots, drawn in every report as
  the thickness plot is
* ``turbigen report`` draws a finished design loop's iteration pages again,
  from the ``output.yaml`` each ``iter_NNNN`` recorded, where before a
  report drawn after the run left them out. A record that will not read
  leaves them out with a warning
* The convergence plot draws the size of each integral error as a fraction,
  from 1e-4 to 1, on its default log scale, rather than in percent; the
  linear scale still reads in percent. The saved plot data keeps the
  errors as fractions
* ``cuts.spf`` is the one choice of span fractions for a run: the sections,
  camber, thickness and surface plots lose their own ``spf`` and draw at the
  cuts' like every other plot of a row, so all of a report's plots show the
  same sections. A plot given ``spf`` is refused with a message saying to move
  it to ``cuts.spf``. A designed section on an endwall is no longer left out of
  the cuts but held just off the wall, as a listed one already was, so hub and
  tip sections are drawn. A row iterator measuring at a span fraction not cut,
  or outside 0 to 1, is refused as the config loads
* A run's ``result:`` says what it achieved in the design's own terms, as
  ``actual``: the mean-line design's ``backward`` of the mixed-out mean line,
  its design variables and diagnostics under the names ``mean_line:`` uses,
  written as plain numbers. The mixed-out mean line it comes from, which was
  ``actual``, is now ``mixed_out``, in the file and as ``Result.mixed_out``,
  and an ``output.yaml`` that still has it under the old name is refused
* Every ``input.yaml`` turbigen writes has every default spelled out, so it
  repeats its run after a default changes. The copy ``-o`` makes used to be
  only what was asked for. ``run``, ``iterate`` and ``chic`` in place now
  write one beside the config too, and refuse to replace a different one
  without ``-f``. The name is turbigen's: keep your own config under another,
  such as ``case.yaml``
* A report saves what it drew each figure from as ``post.npz`` beside
  ``post.pdf``: per plot, its arrays and the settings it was configured
  with, keyed by its type and a digest of the settings that change what it
  extracts, and stamped with the design as ``cuts.npz`` is. Every plot but
  the mesh plot computes its data and then draws from that alone, so figures
  drawn from the file are exactly those in ``post.pdf``
* Cut a solved grid once, into the blade and endwall surfaces, the traverse
  planes at each station and blade-to-blade sections at the designed span
  fractions, where a new ``cuts:`` key places them. The mix-out, the
  iterators and every plot read these cuts, and a run saves them as
  ``cuts.npz``, so a report of a finished run meshes nothing. Plots no longer
  choose their own cuts: ``spf`` goes from the contour, mesh, y+ and shape
  factor plots, which draw the saved sections, ``offset`` from the surface and
  station contour plots, ``m_cut`` from the spanwise plot, which takes
  ``station`` instead, and ``offset`` from the ``repeat`` iterator, which now
  reads the exit plane every other consumer does
* Remove the ``metrics:`` key and every metric. A config that still has the
  key is refused
* Breaking: thickness is laid out along the camber line. A distribution is
  evaluated against normalised arc length along the camber line rather than
  meridional distance, and its lengths are fractions of the camber line's
  length, so ``R_LE`` is the true nose radius and ``tanwedge`` the true wedge,
  and a restaggered section changes only through its camber line's length.
  Every blade's geometry changes: noses grow by ``1 / cos chi_LE`` and wedges
  by ``1 / cos chi_TE``, and chordwise features move. The aerofoil is now
  fitted onto its row exactly, its tangential offsets shrunk with the rest
  where before they were not, so thicknesses are the metres written. At high
  stagger a long camber line can make a ``taylor`` nose rise past ``t_max``,
  which is refused as an invalid section
* Breaking: thickness positions are renamed for arc length: ``taylor``'s
  ``m_tmax`` is ``s_tmax`` and ``impeller``'s ``m_taper`` is ``s_taper``;
  ``ClarkThickness.m_ctl`` is ``s_ctl`` and ``Impeller.m_nose`` is
  ``s_nose``. Old configs with ``m_tmax`` or ``m_taper`` are refused, so
  rename the key in any to be rerun
* ``Blade.evaluate_camber_length``, ``Blade.evaluate_s`` and
  ``Blade.evaluate_m_of_s``
* ``util.resample`` keeps at least the two ends of what it resamples, where a
  single interval scaled below a half used to fail an assertion, as the H
  mesher's trailing edge cells of a knife-edged blade could
* Breaking: the pressure-side circumferential thickness blend is opt-in,
  ``blend_circum: true`` on a thickness distribution, and off by default, so
  both surfaces are perpendicular offsets of the camber line and turn with
  it when a section is restaggered. Pressure surfaces of existing blades
  thicken over mid-chord. A perpendicular offset that folds, where the
  thickness times the camber curvature reaches one, is refused with a
  ``ValueError``; thick, highly turned sections that relied on the blend
  set ``blend_circum: true``
* Add an ``intrinsic`` camber line: the camber angle linear in arc length
  between the end angles plus a Bernstein perturbation in degrees, so the
  same coefficients give the same curve, rotated, when both end angles move
  together. All-zero coefficients are a circular arc
* Breaking: the ``Bernstein`` camber class is renamed ``BernsteinCamber``;
  its config ``type`` is still ``bernstein``
* Breaking: the ``upsample`` option of the ``bernstein`` camber line is
  removed. Raise a lower-order curve with
  ``shapespace.elevate_bernstein`` instead. Configs written before this
  carry ``upsample: false``, which is now refused as an unknown key, so
  delete it from any old config to be rerun
* Replace ``annulus.m_inviscid`` with ``mesh.endwalls``, inviscid or
  stationary stretches of the inlet and outlet duct walls
* Add a radial compressor mean-line design and example, with an impeller
  thickness distribution
* One-dimensional initial guesses can use annulus data to make them
  conserve mass better
* Set the outlet duct area along its length, and add an ``impeller`` annulus
  for a radial impeller: area linear in radius through the row, and a
  straight, stationary diffuser hub
* Unify blade tip clearance and thickness scaling
* Simplify the cusp to work at any pitch angle, switched by a single ``cusp``
  flag, replacing the ``dm_TE`` and ``ni_TE`` options: ``ni_cusp`` cells
  along it, eight by default and more for a long one, set the trailing edge
  spacing, and ``frac_TE`` sets it without a cusp; every stretch of an H
  row between its patches is a multiple of eight cells
* H mesh tip gap uniform in metres along the chord, and blade wall cell sized
  normal to the surface rather than circumferentially
* Faster and more robust initial guess near walls and leading edges
* Replace the ``--restart`` flag with a ``restart:`` key in the config file, to
  keep reproducible
* Add TS3 solver back again
* Run characteristics into stall using a choked exit nozzle
* Sweep one speedline per ``chic`` run at ``chic.speed``, solving only points
  on the characteristic
* ``chic.solve_datum: false`` takes the design point from a converged
  ``restart:`` field instead of solving it again
* Throttled runs start from the exit pressure the last iteration settled at,
  or that the run beside ``restart:`` reached
* Chain queued jobs with ``--after``, and print each submitted job's id and
  run directory with ``--parsable``
* Free-text ``notes:`` on a case, carried into every config written from it
* Each result records the versions, host and timings of the solve
* Optionally keep the whole grid of every solve with ``--grid``, not only one
  that diverged
* Plotters for yplus, shape factor, mesh, blade thickness, pitch-averaged
  profiles, traverse contours
* Add rounded trailing edge option, only compatible with OH meshes
* Factor out spanwise flow as a separate object, defaulting to old vortex
  exponent but also allowing iteration of spanwise work and swirl
* Add per-section ``dm_LE``, ``dm_TE`` and ``dtheta`` to sweep and lean blades,
  dropping ``theta_offset``
* Blades extrapolate beyond their outermost sections held, linear or cubic,
  by ``extrapolate_section``, and their sweep and lean separately by
  ``extrapolate_sweep``
* Cut planes belong to the machine and clear swept LE or TE
* Initial guess turns the flow between a blade's swept edges at each span
* Evaluate every blade section at one fixed set of chordwise points, so caller
  cannot specify different ones
* Share pressure-side thickness between the camber normal and the
  circumferential directions to prevent folding
* Drop Broyden updates and keep Jacobian diagonal with assumed gain
* Improve H-meshing in pinched tips, and add gridded tip
* Add H-mesh setting to control aspect ratio at mixing planes
* Add Bernstein and circular-arc camber lines
* Add Clark camber and thickness distributions with inverse design iterator
* Repeating inlet profiles now support a proper orthogonal basis
* Add ``metrics:`` key for extra measurements of the 3D flow field
* Record mixing loss with the mixed-out mean line data
* Allow for soft starts, and retrying a diverged run with soft settings
* Fix incidence iterator to recamber all sections
* Fix bug with restart file paths on Windows

v3.0.0
^^^^^^

* A complete from-scratch rewrite. Assume nothing.

v2.6.0
^^^^^^

* Allow hub gaps in OH meshing by setting negative tip values
* Scale blade thickness on chord/span/absolute value
* Fix broken TS3 to TS4 conversion script on Wilkes
* More TS4 configuration options and better restart settings
* OH meshing data now saves correctly into the config file
* Bug fix where incidence was calculated on uncambered blades
* Additional TaylorQuadratic camber line setting metal angle directly instead of metal angle tangent
* Fix sections were always stacked at LE irrespective of mstack value


v2.5.0
^^^^^^

* Allow scaling tip gap on chord, span, or absolute value
* Implement trailing-edge cusps in ember
* Print out area-averaged yplus in ember
* Add post processing for inlet profile plot and streamtube loss breakdown
* Bugfix for overly generous block equality
* Speed improvement for matching patches
* Add function to initialise a grid from TS3 hdf5
* Low-level utility function for grid warping
* Scripts to automate rebuilding the compiled Fortran code
* Save config to iteration directories before running the solver
* Split long Fortran routines into smaller subroutines
* Write out metadata for TS3 probes into a yaml file
* Allow per block overrides of block variables in TS3
* Implement general unsteady inlet boundary condition
* Functions for post-processing TS3 unsteady probes and wave separation
* Much internal restructuring and tidying up

v2.4.0
^^^^^^

* Add exit throttling to ember solver
* Allow profiling the code speed by exporting LINE_PROFILE=1
* Bug fix for Lieblein diffusion factor
* Bug fix for rotor-only mean-line check
* Finish tutorial

v2.3.0
^^^^^^

* Improve AutoGrid meshing robustness, error messages, and locate ssh-agent on via host host automatically
* Enable operating point change in new configuration format
* Fix exit PID controller
* Log full error message and exit if we fail to import a plugin

v2.2.2
^^^^^^

* Error if trying to set viscosity from Reynolds with real working fluid
* Show mean-line table limits in the log when running real gas
* Add solver documentation page

v2.2.0
^^^^^^

* Allow partial configuration files, exiting at first blank required key
* Faster compiler flags for Fortran
* Turbostream solvers with new base class
* Generate meanline documentation from the docstrings
* Catch post-processing errors and continue
* Submit jobs to a local queue, implement worker script
* Check for nans in ember
* Allow invocation with `python -m turbigen`
* Implement design space sampling
* Bug fix for repeating stage iterator if spanwise points unequal
* General tidying up

v2.1.0
^^^^^^

* Add generic job configuration, and implement SLURM submission
* Add description and README to PyPI
* Add changelog, license, command-line options to docs
* Clean up some dead code and unused imports

v2.0.0
^^^^^^

* Comprehensive internal refactoring of the code for better maintainability
* Finish the built-in CFD solver
* Plugin system now uses abstract base classes and reads all modules from a directory, rather than importing a single file by path
* AutoGrid server supports parallel workers, more settings, better robustnees checks
* Automate running examples to include results in docs
* Numerous bug fixes, improved error messages, etc.
* Use meson to compile the Fortran during installation, upload built linux
  wheels to PyPI -- allows pip install

v1.10.1
^^^^^^^

* Bugfix for AutoGrid server not reading the delete switch
* Bugfix for scalar mean-line iterate variables

v1.10.0
^^^^^^^

* Use rotation-corrected static pressure to find stagnation points
* Add mixed-flow mean-line with mixed and pure radial examples
* Script to read polynomial coefficients and evaluate a previously-fitted design space
* Allow unbladed first row in H-mesh
* Add a syntax check for TS4 body force template
* Generalise to multi-stage machines
* Wrap the incidence angle with respect to camber angle
* Bugfix for TS4 throttle config
* Add -m command-line switch to debug the mean-line
* Take CFD inlet pitch angle from the mesh, not mean-line design
* Implement command-line options for AutoGrid server
* Bugfix to allow incidence correction on only one section
* Reduce LE recamber when incidence is close to tolerance


v1.9.1
^^^^^^

* Add retry for AutoGrid connections
* Use unstructured spanwise cuts to calculate incidence
* More robust tip H-meshing
* Incidence correction bugfix for unbladed cases
* Only reduce proportional part of PID controller gain on restart
* Clean up the hypercube running code
* Turbostream 3 SA helicity correction
* Better Turbostream 4 application variable defaults
* Use turbulent viscosity from old solution on restart
* Fix error in docs iterate config


v1.9.0
^^^^^^

* Add post-processing functions for unstructured cuts at constant span fraction
* Put rotational speeds in AutoGrid geomTurbo file when OH meshing
* Support TS3 cooling patches
* Method to allow trimming of grid blocks in pre-processing
* Compatibility fixes for numpy 2 and pin dependency versions
* Add TS4 halo_implementation setting
* Fix bug with zero wall distance on non-matching patches
* Check patch indices are consistent with block size before writing TS3 input


v1.8.0
^^^^^^

* Fit blade sections to coordinates read from a file
* Overhaul post processing with separate functions for all plots
* Rewrite LE incidence calculation to work generally for axial and radial
* Allow off-design operation with rpm_adjust and mass_adjust settings
* Setting for inviscid boundary condition on zero-radius rod
* When running installed turbomachine, reuse installed initial guess
* Allow install function to return inverse design variables to mean line
* Add rounded trailing edge and fillet options to autogrid meshing
* Check for membership of the turbostream group before running TS3
* Error if we cannot locate the specified TS4 throttle tag
* Allow arbitrary setting of perfect gas internal energy datum
* Handle errors in cluster jobs and hold the node for debugging
* Allow unbladed rows in OH meshes
* Close off the tip of unshrouded rotor blades in STL export
* Make the coordinate check optional for debugging
* Fix bounds error on annulus interpolation due to floating point error


v1.7.0
^^^^^^

* Fix bug with noisy TS4 console logging
* Allow labels on TS4 point probes with different file names
* Implement unsteady boundary conditions into pre-processing framework
* Add tutorial to documentation

v1.6.1
^^^^^^

* Fix bug where zero-valued configuration options are not written out

v1.6.0
^^^^^^

* General grid refinement by subdivision of cells
* Allow halting iterations by creating a stopit file in working directory
* Check for two-phase flow at the end of the calculation
* Incidence correction for splitters
* Improve robustness and simplify AutoGrid meshing script
* Use improved clustering functions for H-meshing
* Plot pressure distributions
* Implement loading mean-line, annulus, and installation modules from file
* Allow arbitrary external monitoring scripts in TS4 simulations (e.g. to
  change body force)
* Configuration option for maximum H-mesh free stream skew
* Fix AutoGrid patch matching bug
* Fix bug with TS4 cfl_ramp_en not set


v1.5.1
^^^^^^

* Minor corrections for open release

v1.5.0
^^^^^^


* General tidying up of the code
* Incidence correction only when mass flow is on target
* Rework configuration and command-line options
* Improve documentation
* Automatic numbering of working directories

v1.4.0
^^^^^^

* Implement sweep by changing meridional locations of LE/TE
* Add splitter capability
* Allow preconditioning in TS4
* Yet more AutoGrid meshing options
* Record Exceptions in the turbigen log file, in addition to STDERR.

v1.3.4
^^^^^^

* More robust unstructured cutting by Marching Cubes algorithm.
* Allow prescribing body force in TS 4.2.82
* Find stagnation point by sign change of surface velocity
* Implement NaN check for TS4
* Write out a design space fit to json for web interface
* More AutoGrid options including untwist outlet

v1.3.3
^^^^^^

* Update radial turbine to set stator LE diameter ratio

v1.3.2
^^^^^^

* Allow custom TS3->TS4 conversion pipelines
* True Taylor camberline (quartic in chi, not tan chi)
* Generalise incidence correction to radial inflows and outflows

v1.3.1
^^^^^^

* Add rotor-only fan mean line

v1.3.0
^^^^^^

* Improved H-mesh tip-gap grid
* Add installation effects module
* Add write coordinates solver
* Allow running in parallel

v1.2.0
^^^^^^

* Implement polynomial design-space fitting.
* Add option to run a hypercube of designs.
* Improve characteristic running.
* Fix bugs with mixing of supersonic flows and area signage.
* Fix bug with setting shroud rpm.
* Generalise to select a type of thickness distribution.
* Clean up the log file outputs.
* Skew H-mesh in flow direction outside of blade rows.
* Added unstructured cutting for post-processing the mixed-out flow.
* Added throttling options to target mass flow for TS3 and TS4.
* Added radial turbine mean-line design functions and example.
* Internal rewrite of data structures to be CFD-solver agnostic.
* ... plus other miscellaneous enhancements and tidying.

v1.1.0
^^^^^^

* Added H-meshing option, with pinched tips.
* `Config` object for programmatic creation and validation of input files.
* Automated post processing to get a `MeanLine` object from mixed-out CFD cuts.
* Use inlet velocity as reference for compressor circulation coefficient.
* Mixed-out averaging generalised for any meridional cut (not just constant axial coordinate).
* Iteration to correct for incidence, deviation, and mean-line guesses.
* Options to set blade number directly or Lieblein diffusion factor.
* Running characteristics for compressor designs.
* Generate real gas tables for TS4 on demand.
* Let TS3 grid object use arbitrary equation of state for post-processing.
* Post-processing TS4 simulations by reading the flow field into a structured TS3 grid.
* Config file options to submit a job to the SLURM queue.

v1.0.0
^^^^^^

* First Whittle Laboratory internal release.
