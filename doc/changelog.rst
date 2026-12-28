Changelog
=========

v4.0.0
^^^^^^

Configs written for v3.0.0 need editing. Most of the keys below are refused
under their old names; those listed first are still accepted, and mean something
else.

**Same config, different blade or run**

* ``t_max`` of a ``taylor`` thickness is the full thickness of the blade, as
  ``t_TE`` already was, where it was the thickness of each side. Double it to keep
  the same blade: an old value is accepted, and gives a blade half as thick
* Every section's thickness is a fraction of one length, the mid-span meridional
  chord by default, where it was of the section's own chord
* Thickness is laid out along the camber line in arc length, not meridional chord,
  so a restaggered section changes only through its camber line's length
* Blades hold their outermost sections beyond them, where they extrapolated
  linearly: ``extrapolate_section: linear`` restores it
* ``merge_weight`` of the ``fixed_axial_chord`` and ``aspect_ratio`` annuli is 1 by
  default, was 0, so the hub and casing run smoothly in the inter-row gap
* The ``ember`` solver takes ember's own defaults for ``cfl``, ``n_stage``,
  ``n_levels``, ``fac_mgrid`` and ``sf_resid``, where turbigen set its own
* The H mesh has a trailing edge cusp by default, ``cusp: false`` for none
* The default gains, clips and tolerances of the ``deviation``, ``incidence``,
  ``mean_line`` and ``repeat`` iterators have changed
* A relative ``path`` of ``database:`` is relative to the file that names it, where
  it was relative to the directory of the run: with ``-o`` it looked for runs in
  the wrong place

**Renamed or removed**

* The ``turbine_cascade`` mean line is replaced by ``axial_row``, one rotor or
  stator row of a repeating stage, which takes stage design variables
* ``zeta`` of the ``axial_turbine`` mean line is replaced by ``dzeta``, the change
  of axial velocity through the stage
* ``m_tmax`` of a ``taylor`` thickness is ``s_tmax``, a fraction of camber line length
* ``tip_span``, ``tip_chord`` and ``tip_metre`` of a blade are one ``tip``, a
  fraction of the length named by ``reference_length.tip``
* ``vortex_exponent`` of a blade is ``n`` of the new ``spanwise:`` section
* ``theta_offset`` of a blade is dropped for ``dtheta`` on each of its sections
* ``ni_TE``, ``dm_TE`` and ``AR_cusp`` of the ``h`` mesher are dropped for a single
  ``cusp`` flag, ``ni_cusp`` cells along it, and ``frac_TE`` for the spacing
  without a cusp
* The ``--restart`` flag is replaced by a ``restart:`` key in the config, to keep a
  run reproducible
* ``step`` and ``step_min`` of ``chic:`` are ``step_coarse`` and ``step_fine``
* ``spf`` and ``upstream`` of the ``incidence`` iterator, and ``offset`` of the
  ``repeat`` iterator, are dropped
* The ``contour`` plot is ``span_contour``
* ``spf`` of the ``sections`` and ``surface`` plots is dropped for ``cuts.spf``, the
  one choice of span fractions for every plot of a row. ``offset`` of the
  ``surface`` plot is dropped too
* ``P_dtm`` and ``T_dtm`` of a ``real`` fluid are dropped, the design setting its datum
* ``slots`` of a ``tsp`` job is dropped
* ``actual`` in the ``result:`` of an ``output.yaml`` is now what the run achieved in
  the design's own terms, under the names ``mean_line:`` uses. The mixed-out mean
  line it used to be is ``mixed_out``. An old ``output.yaml`` is refused

**Design**

* Add mean lines for an axial compressor stage, a radial compressor and a radial
  turbine
* Add an ``impeller`` annulus, area linear in radius through the row, and an
  ``impeller`` thickness distribution
* Set the outlet duct area along its length
* Add ``spanwise:``, the variation of the flow over the span as an object of its
  own, by vortex exponent or by velocities that can be iterated
* Add ``bernstein``, ``circular_arc``, ``intrinsic`` and ``clark`` camber lines, and a
  ``clark`` thickness distribution. The ``intrinsic`` camber angle is linear in arc
  length plus a Bernstein perturbation, so the same coefficients give a rotation
  when restaggered
* Add ``dm_LE``, ``dm_TE`` and ``dtheta`` on each section, to sweep and lean a blade
* Choose how blades extrapolate beyond their outermost sections, held, linear or
  cubic, by ``extrapolate_section``, and their sweep and lean separately by
  ``extrapolate_sweep``
* Add ``spline`` to the ``clark`` thickness, for a cubic B-spline whose coefficients
  each move only their own part of the surface, off by default
* Add ``round_TE`` for a rounded trailing edge, only compatible with the ``ohp`` mesher
* Add ``blend_circum`` to share pressure-side thickness between the camber normal
  and circumferential directions, off by default
* A row's surface Reynolds number is taken at whichever end it is higher

**Meshing**

* Add ``ohp``, a smoothed mesher with an O mesh round each blade, which smooths
  ``OMP_NUM_THREADS`` sections at a time, one if it is unset
* Add ``wall_TE`` to the ``ohp`` mesher, false to leave a round trailing edge out of
  the wall distance that sets the mixing length, as an H mesh cusp is
* Add ``iterate.warp_mesh``, to warp one ``ohp`` grid from iteration to iteration in
  place of meshing each, and ``mesh.warp_from`` to warp the grid of another design
* The ``ohp`` mesher no longer fails on a row with a tip gap whose nodes slide far
  round the blade as it is smoothed
* Add ``mesh.endwalls``, inviscid or stationary stretches of the inlet and outlet
  duct walls
* H mesh cusps work at any pitch angle, with non-uniform cells along them
* H mesh tip gaps are uniform in metres along the chord, pinch better, and can be
  gridded
* H mesh wall cells are sized normal to the surface rather than circumferentially
* Make the H mesher faster, by setting up each blade section once
* Fix rounding deciding the number of streamwise points of an H mesh, which could
  have eight more than it needed
* Fix ``clark_profile`` measuring a blade's loading from the mesh node nearest its
  nose, so that its errors jumped as the nose passed between nodes, and a design
  could swing between the two without converging
* Add ``AR_mix`` to control the aspect ratio of an H mesh at mixing planes
* Fix a blade section at a span fraction with a mesh line on it being lost to
  rounding

**Solving**

* Add the TS3 solver back again
* Allow for soft starts, and retrying a diverged run with soft settings
* Initial guesses are faster and more robust near walls and leading edges, turn
  the flow between a blade's swept edges at each span, and can use the annulus to
  conserve mass better
* The inlet boundary's swirl angle is the design flow's at the domain inlet,
  accounting for radius change
* Inlet profiles can be given on a proper orthogonal basis, as ``pod``, which
  ``repeat`` can use
* The ``repeat`` iterator can pass the exit profile back during each solve too, with
  ``in_solver``, for the ``implicit`` solver
* Throttled runs start from the exit pressure the last iteration settled at, or
  that the run beside ``restart:`` reached
* Skip the initial guess when starting from a stored flow field, which overwrites it
* Mesh once for every point of a ``chic`` run, and for the retry of a diverged one
* Fix restart file paths on Windows

**Iteration and characteristics**

* Add ``solver.n_step_restart``, to march the iterations of a design after the first
  for fewer steps
* A design started from a ``database`` follows a quadratic trend of the finished runs
  once there are three to each of its terms, and a linear one as before with fewer
* Add ``weighted`` to the ``clark_profile`` iterator, to judge each coefficient over
  all the surface it moves in place of at one point, off by default
* Add iterators for ``clark`` profiles by inverse design, for the throttle, and for
  spanwise inflow, work and swirl
* The ``incidence`` iterator recambers every section, each to its own incidence
* Drop Broyden updates, for a diagonal Jacobian with an assumed gain
* The ``incidence``, ``deviation`` and ``mean_line`` iterators adjust their gains to
  how each error has answered, and ``gain`` is where they start. ``learn_gain:
  false`` holds them, and ``true`` adjusts those of any other iterator
* Run characteristics into stall using a choked exit nozzle
* Sweep one speedline per ``chic`` run at ``chic.speed``, solving only points on the
  characteristic
* ``chic.solve_datum: false`` takes the design point from a converged ``restart:``
  field instead of solving it again

**Results and post-processing**

* Add plots of y-plus, shape factor, mesh, camber, blade thickness, pitch-averaged
  spanwise profiles and traverse contours
* Isentropic Mach number is referred to one rothalpy, the row's inlet on the mean
  line
* Cut planes belong to the machine and clear a swept leading or trailing edge
* A radial row's mixed-out mean line is moved to the design stations' radii,
  conserving angular momentum
* Record the mixing loss with the mixed-out mean line
* The convergence plot draws the size of each integral error as a fraction, on a
  log scale by default, rather than in percent
* ``turbigen report`` draws a finished design loop's iteration pages again, from the
  ``output.yaml`` each ``iter_NNNN`` recorded
* Each result records the versions, host and timings of the solve

**Command line**

* Add ``turbigen serve``, to browse the runs under a directory in a web browser
* Every ``input.yaml`` turbigen writes has every default spelled out, so it repeats
  its run after a default changes. ``run``, ``iterate`` and ``chic`` in place now
  write one beside the config too, and refuse to replace a different one without
  ``-f``
* Add free-text ``notes:`` on a case, carried into every config written from it
* Add ``--no-report`` to skip drawing the report; what it would plot is still saved,
  for ``report`` to draw later
* Add ``--grid`` to keep the whole grid of every solve, not only one that diverged
* Add ``--after`` to chain queued jobs, and ``--parsable`` to print each submitted
  job's id and run directory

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
