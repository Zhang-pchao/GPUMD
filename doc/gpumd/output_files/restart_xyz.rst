.. _restart_xyz:
.. index::
   single: restart.xyz (output file)

``restart.xyz``
===============

The :ref:`dump_restart command <kw_dump_restart>` writes the simulation cell and atomic data, including positions and velocities, to this file at the specified interval.
Each write overwrites the previous contents.

File format
-----------
This file has the same format as the :ref:`simulation model input file <model_xyz>`.

Continuing a simulation
-----------------------

Copy ``restart.xyz`` to ``model.xyz`` and provide the potential and a ``run.in`` for the next stage.
GPUMD uses the saved velocities, so the initial temperature in the :ref:`velocity command <kw_velocity>` is ignored and this command can be omitted.
The :ref:`ensemble <kw_ensemble>` target temperature still applies.
Set the desired ensemble, time step and output commands in the new ``run.in``.
This provides a continuation from the saved configuration; an identical trajectory to an uninterrupted run is not guaranteed.

Path-integral runs
------------------

For a ring polymer with P beads, the file also contains a real-valued
``pimd_phase`` property with 6P columns per atom. Each bead contributes
its x, y, z coordinates in angstrom followed by its three velocity components
in angstrom/fs, in bead order. The ordinary position and velocity columns
remain the centroid. A new PIMD run reads the full phase space when its bead
count matches. Older centroid-only files initialize all beads at the centroid.

This restores the bead coordinates and momenta. Stochastic thermostat or
barostat state, elapsed time and external bias history are separate. Follow
the biasing software's restart procedure for a history-dependent bias.
