/*
    Copyright 2017 Zheyong Fan and GPUMD development team
    This file is part of GPUMD.
    GPUMD is free software: you can redistribute it and/or modify
    it under the terms of the GNU Lesser General Public License as published by
    the Free Software Foundation, either version 3 of the License, or
    (at your option) any later version.
    GPUMD is distributed in the hope that it will be useful,
    but WITHOUT ANY WARRANTY; without even the implied warranty of
    MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
    GNU Lesser General Public License for more details.
    You should have received a copy of the GNU Lesser General Public License
    along with GPUMD.  If not, see <https://www.gnu.org/licenses/>.
*/

#ifdef USE_PLUMED

#pragma once
#include "action.cuh"
#include "force/potential.cuh"
#include "integrate/integrate.cuh"
#include <plumed/wrapper/Plumed.h>
#include <stdio.h>
#include <string>
#include <vector>

class PLUMED : public Action
{
public:
  int step = 0;
  int interval = 1;
  int use_plumed = 0;

  PLUMED(const std::vector<std::string>& tokens, const std::string& potential_file);

  bool uses_path_bias() const { return path_mode != PathMode::none; }
  double resumed_time() const { return restart && uses_path_bias() ? checkpoint_time : -1.0; }
  void parse(const std::vector<std::string>& tokens);
  void init(const double ts, const double T);

  virtual void pre_run(
    const int number_of_steps,
    const double time_step,
    Integrate& integrate,
    std::vector<Group>& group,
    Atom& atom,
    Box& box,
    Force& force);

  virtual void setup_force(
    const double time_step,
    Integrate& integrate,
    std::vector<Group>& group,
    Atom& atom,
    Box& box,
    Force& force);

  virtual void post_force(
    const int step,
    const double time_step,
    Integrate& integrate,
    std::vector<Group>& group,
    Atom& atom,
    Box& box,
    Force& force);

  virtual void end_of_step(
    const int number_of_steps,
    int step,
    const int fixed_group,
    const int move_group,
    const double global_time,
    const double temperature,
    Integrate& integrate,
    Box& box,
    std::vector<Group>& group,
    GPU_Vector<double>& thermo,
    Atom& atom,
    Force& force);

  virtual void post_run(
    Atom& atom,
    Box& box,
    Integrate& integrate,
    const int number_of_steps,
    const double time_step,
    const double temperature);

protected:
  enum class PathMode { none, coordinate_mean, cv_mean };
  PathMode path_mode = PathMode::none;
  double contraction = 1.0;
  int beads = 0;
  int physical_atoms = 0;
  double** bead_positions = nullptr;
  GPU_Vector<double> path_work;
  GPU_Vector<double> path_kick;
  std::string potential_file;
  double damping_steps = 0;
  bool variable_cell = false;
  double bias_virial[6] = {};
  int ramp_length = 0;
  double ramp_force_temperature = 0.0;
  std::vector<double> ensemble_settings;
  double checkpoint_time = 0.0;
  int checkpoint_stride = 0, start_step = 0, final_step = 0;
  std::vector<double> saved_position, saved_force, saved_kick;
  void
  checkpoint_path(bool reading, Atom& atom, Box& box, Integrate& integrate, int& absolute_step);
  void calculate_path(int plumed_step, Box& box, bool checkpoint, bool use_saved_positions = false);
  void prepare_path(Integrate& integrate, Atom& atom, Box& box);
  int n_atom;
  int restart;
  int stop_flag;
  double time_step;
  double bias_energy;
  std::string input_file;
  std::string output_file;
  std::vector<double> cpu_m_vector; // Mass
  std::vector<double> cpu_b_vector; // Box
  std::vector<double> cpu_f_vector; // Forces
  std::vector<double> cpu_q_vector; // Positions
  std::vector<double> cpu_v_vector; // PLUMED virial (CPU)
  plumed plumed_main;

  void calculate(int plumed_step, Box& box, Atom& atom);
};

#endif
