.. _kw_plumed:
.. index::
   single: plumed (keyword in run.in)

``plumed``
===================

Invoke the `PLUMED <https://www.plumed.org/>`_ plugin during a MD run.

Syntax
------

This keyword has the following format::

  plumed <plumed_file> <interval> <if_restart>

Parameters
----------

The ``plumed_file`` parameter is the name of the PLUMED input file.
The ``interval`` parameter is the interval (number of steps) of calling the PLUMED subroutines.
The ``if_restart`` parameter determines if the PLUMED plugin should restart its calculations, which includes appending to its output files, reading the previous biases, etc.

Output
------

PLUMED writes the files requested by its input script. ``if_restart`` controls its restart and append behavior.

Examples
--------

Example 1
^^^^^^^^^

To calculate the distance between atoms, one can add::

  plumed plumed.dat 1000 0

before the :ref:`run command <kw_run>`. The plumed.dat file, for example, may look like::

  UNITS LENGTH=A TIME=fs ENERGY=eV
  FLUSH STRIDE=1
  DISTANCE ATOMS=1,2 LABEL=d1
  PRINT FILE=colvar ARG=d1

The output file created by PLUMED (the colvar file) will be updated every 1000 steps.

Example 2
^^^^^^^^^

To restrain the distance between atoms, one can add::

  plumed plumed.dat 1 0

before the :ref:`run command <kw_run>`. The plumed.dat file, for example, may look like::

  UNITS LENGTH=A TIME=fs ENERGY=eV
  FLUSH STRIDE=1
  DISTANCE ATOMS=1,2 LABEL=d1
  RESTRAINT ARG=d1 AT=0.0 KAPPA=2.0 LABEL=restraint
  PRINT FILE=colvar ARG=d1,restraint.bias

Notes
-----

* Repeat this command before each run that needs it.

Requirements and specifications
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

* This keyword requires an external package to operate.
  Instructions for how to set up the `PLUMED package <https://www.plumed.org/>`_ can be found :ref:`here <plumed_setup>`.
* Increasing the ``interval`` parameter will speed up your simulation if you only want PLUMED to calculate collective variables (CVs). But you have to set it to 1 if your simulation was biased by PLUMED.

Path-integral bias
------------------

For equilibrium PIMD, extend the same plugin command with an explicit mode::

  plumed <file> 1 <restart> path_integral coordinate_mean [path_checkpoint <stride>]
  plumed <file> 1 <restart> path_integral cv_mean [path_contraction <lambda>] [path_checkpoint <stride>]

Use a fixed atom count/order, a constant timestep and uniform periodicity (all directions periodic or all open).
The path integrators supported by this command are:

* Fixed-cell, orthogonal or triclinic ``pimd`` with ordinary or Eco frequencies.
* ``rpmd`` and ``trpmd`` after native PIMD initialization. The path temperature
  is inherited from the final PIMD target. A fixed restraint changes the
  dynamics. Remove the bias for an unbiased dynamics segment and use an
  appropriate initial ensemble. Time under an evolving bias cannot be
  interpreted as a physical reaction time.
* Native isotropic, three-axis and six-component ``pimd_scr`` (stochastic cell rescaling)
  and ``pimd`` (Berendsen pressure relaxation). These require a
  fully periodic box. Berendsen pressure control does not reproduce
  equilibrium volume fluctuations.

Fixed cells may also be fully nonperiodic if the PLUMED actions support
that boundary. Three-axis pressure uses an orthogonal cell. Six-component pressure
allows a fully periodic triclinic cell. Each PLUMED action must also support the
cell throughout the run. For a Voronoi plugin with orthogonal-only GPU kernels,
select its triclinic-capable CPU backend before using a shear barostat. Moving/fixed groups, an external deformation,
energy-dependent actions and multiple bias owners are
unsupported. The three-parameter command remains available for classical MD.
The existing interval > 1 analysis schedule does not propagate a whole-path bias.

Let :math:`P` denote the number of beads, :math:`c=P^{-1}\sum_b r_b` the image-consistent
atomic centroid, and :math:`q_b=c+\lambda(r_b-c)`. The physical potential always sees
:math:`r_b`. Only the input to the bias is contracted. The adapter images each atom's
beads around bead zero and rejects paths spanning half a cell or more along a periodic
fractional coordinate. The default contraction for ``cv_mean`` is 1.

* With ``coordinate_mean``, PLUMED receives the ordinary N-atom system at the centroid.
* With ``cv_mean``, PLUMED receives P blocks of N logical atoms, all in the same box.
  PLUMED index ``b*N+i`` denotes one-based physical atom ``i`` in zero-based bead ``b``.
  Define each CV on its own block, average the components in the PLUMED input,
  and apply **one** bias/history. No implicit PLUMED replica communicator is created.
  A LAMMPS ``ENSEMBLE`` input or an all-atoms neighbor list is inappropriate here.

For example, for two atoms and two beads with a bond distance as the CV::

  # run.in, after potential and velocity initialization
  ensemble pimd 2 300 300 100
  time_step 0.25
  plumed path.dat 1 0 path_integral cv_mean path_contraction 0.5
  run 1000

The corresponding ``path.dat`` is::

  UNITS LENGTH=A ENERGY=eV TIME=fs
  d0: DISTANCE ATOMS=1,2
  d1: DISTANCE ATOMS=3,4
  s: COMBINE ARG=d0,d1 COEFFICIENTS=0.5,0.5 PERIODIC=NO
  b: RESTRAINT ARG=s AT=1 KAPPA=2
  PRINT ARG=s,b.bias FILE=COLVAR STRIDE=1

PLUMED reports the scalar :math:`B=V(P^{-1}\sum_b s(q_b))` once per path.
In GPUMD's scaled-temperature convention the velocity kicks use
:math:`-P\,\partial B/\partial r_b`. Physical forces in ``dump_beads``, physical
potential energy and centroid-virial estimators exclude this external bias.
Their samples still come from the biased simulation. An unbiased free energy
requires a specified observable, appropriate reweighting and convergence checks.

Bias pressure
^^^^^^^^^^^^^

The native PIMD barostats rescale atomic centroids while preserving
internal displacements. With PLUMED logical-atom forces :math:`f_b` and
its virial tensor :math:`W` (PLUMED sign convention), the contribution
added to the instantaneous isotropic pressure is

.. math::

   p_{B} = \frac{-\mathrm{tr}(W) -
   \sum_{i,b}(q_{ib}-c_i)\cdot f_{ib}}{3V}.

For independent diagonal or symmetric strains the barostat uses the corresponding components
of the bias pressure tensor,

.. math::

   \Pi_B = -\mathrm{sym}\!\left(W + \sum_{i,b}
            (q_{ib}-c_i)\otimes f_{ib}\right)/V .

Here sym denotes the symmetric part. A symmetric shear changes two off-diagonal components.
The pressure tensor contains their average.

The PLUMED tensor includes explicit dependence on the periodic cell.
For a centroid-only graph the displacement term vanishes. Forces on the
logical atoms already include the derivative of the declared graph. No
additional bead-count multiplier enters this pressure. The pressure columns
in ``thermo.out`` retain the native physical estimator and exclude this
separate external bias contribution.

Temperature ramps
^^^^^^^^^^^^^^^^^

For pimd and pimd_scr the native target can change linearly from the specified
initial to final temperature. During a ramp no constant bath temperature is sent
to PLUMED. A thermal action such as OPES needs its own explicit reference
temperature (TEMP). That reference stays fixed while the GPUMD bath changes.
A ramp with adaptive bias is a driven protocol. Equilibrium free-energy
estimators require additional justification.
To resume an interrupted ramp, specify the original endpoints and run only
the remaining steps (or a portion of them). The checkpoint restores the
original ramp duration, elapsed steps and Eco-frequency solver state. Starting
a second ramp from a completed ramp checkpoint is unsupported.

Path restart
^^^^^^^^^^^^

To checkpoint a run, append ``path_checkpoint <stride>`` when using a PLUMED
kernel that provides its native ``CHECKPOINT`` action. The adapter installs this
action before reading the input. Do not include a second CHECKPOINT directive.
At every stride and the end of the run, preserve **both** ``<file>.path.md``
(engine state) and ``<file>.path.cpt`` (PLUMED state), together with the kernel's
output files. For example, reissue the ensemble and use::

  plumed path.dat 1 1 path_integral cv_mean path_contraction 0.5 path_checkpoint 100

Use the identical bias graph, model, order, masses, temperature, damping, timestep,
ensemble, mode and contraction, in the same output directory. Use the same
fixed box when applicable. For pressure control the checkpoint restores the
cell used to evaluate the bias and the rescaled cell used by the next step.
It also checks the pressure parameters and saves the stochastic barostat
generator and its spare Gaussian variate. Eco runs check the maximum frequency.
For RPMD/TRPMD issue a native PIMD initialization segment with the original
bead count and target temperature before restoring the dynamics checkpoint. Supply the ordinary
GPUMD model/topology and velocity initialization for a new process; the engine
checkpoint is authoritative for the bead phase space. It includes the complete
bead coordinates and velocities, previous forces, Langevin generator state
and simulation clock. It is a same-build, same-device-backend checkpoint.
The current file format is private to this feature branch. Keep externally
included action definitions and any auxiliary force-field files unchanged.
Use a single potential for coupled checkpointing.

The native PLUMED checkpoint stores the field immediately before the recorded
step. On restart PLUMED rolls back its managed outputs, restores the field and
replays that step once. The next half-kick consumes the saved applied force.
A missing, truncated or incompatible pair stops the run. The previous engine
generation is retained as ``<file>.path.md.prev``; PLUMED maintains its own previous
generation. After a write interruption, recover a matching archived pair and
work on copies of the output files. A regular ``restart.xyz`` alone cannot restore
this path. Long-time trajectory reproducibility across hardware, compilers,
kernels or precision modes is not promised.
