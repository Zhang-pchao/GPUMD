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

/*----------------------------------------------------------------------------80
Whole-path PLUMED bias in the GPUMD scaled-temperature PIMD convention.

Major contributors:
  Pengchao Zhang: Initial implementation.
------------------------------------------------------------------------------*/

#ifdef USE_PLUMED
#include "plumed.cuh"
#include "utilities/error.cuh"
#include "utilities/gpu_macro.cuh"
#include <algorithm>
#include <cmath>
#include <limits>

static __global__ void gpu_pack_path(
  Box box, int n, int p, bool centroid_only, double lambda, double** bead, double* packed)
{
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  const int d = blockIdx.y;
  if (i >= n)
    return;
  const int j = d * n + i;
  const double ref = bead[0][j];
  const double length = box.cpu_h[4 * d];
  const bool periodic = d == 0 ? box.pbc_x : (d == 1 ? box.pbc_y : box.pbc_z);
  double mean = 0.0;
  double min_dx = 0.0, max_dx = 0.0;
  for (int b = 1; b < p; ++b) {
    double dx = bead[b][j] - ref;
    if (periodic)
      dx -= length * nearbyint(dx / length);
    min_dx = fmin(min_dx, dx);
    max_dx = fmax(max_dx, dx);
    mean += dx;
  }
  mean /= p;
  // A spread of half a cell admits competing images. Reject it explicitly.
  if (periodic && max_dx - min_dx >= 0.5 * length)
    mean = NAN;
  if (centroid_only) {
    packed[j] = ref + mean;
  } else {
    for (int b = 0; b < p; ++b) {
      double dx = bead[b][j] - ref;
      if (periodic)
        dx -= length * nearbyint(dx / length);
      packed[(d * p + b) * n + i] = ref + mean + lambda * (dx - mean);
    }
  }
}

static __global__ void gpu_pack_triclinic_path(
  Box box, int n, int p, bool centroid_only, double lambda, double** bead, double* packed)
{
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n)
    return;
  double mean[3] = {}, lo[3] = {}, hi[3] = {};
  for (int b = 0; b < p; ++b) {
    double s[3] = {};
    for (int d = 0; d < 3; ++d) {
      for (int j = 0; j < 3; ++j)
        s[d] += box.cpu_h[9 + 3 * d + j] * (bead[b][j * n + i] - bead[0][j * n + i]);
      if (box.pbc_x)
        s[d] -= nearbyint(s[d]);
      lo[d] = fmin(lo[d], s[d]);
      hi[d] = fmax(hi[d], s[d]);
    }
    for (int d = 0; d < 3; ++d) {
      double dx = 0;
      for (int j = 0; j < 3; ++j)
        dx += box.cpu_h[3 * d + j] * s[j];
      mean[d] += dx / p;
      if (!centroid_only)
        packed[(d * p + b) * n + i] = lambda * dx;
    }
  }
  const bool ambiguous =
    box.pbc_x && (hi[0] - lo[0] >= 0.5 || hi[1] - lo[1] >= 0.5 || hi[2] - lo[2] >= 0.5);
  for (int d = 0; d < 3; ++d) {
    const double ref = ambiguous ? NAN : bead[0][d * n + i];
    if (centroid_only)
      packed[d * n + i] = ref + mean[d];
    else
      for (int b = 0; b < p; ++b)
        packed[(d * p + b) * n + i] += ref + (1.0 - lambda) * mean[d];
  }
}

static __global__ void gpu_pullback_path(
  int n, int p, bool centroid_only, double lambda, const double* gradient_force, double* kick)
{
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  const int d = blockIdx.y;
  if (i >= n)
    return;
  double sum = 0.0;
  if (!centroid_only) {
    for (int b = 0; b < p; ++b)
      sum += gradient_force[(d * p + b) * n + i];
  }
  for (int b = 0; b < p; ++b) {
    kick[(b * 3 + d) * n + i] =
      centroid_only ? gradient_force[d * n + i]
                    : p * lambda * gradient_force[(d * p + b) * n + i] + (1.0 - lambda) * sum;
  }
}

void PLUMED::prepare_path(Integrate& integrate, Atom& atom, Box& box)
{
  if (
    !is_pimd(integrate.get_type()) || interval != 1 ||
    (restart != 0 && (restart != 1 || !checkpoint_stride))) {
    PRINT_INPUT_ERROR(
      "Path bias requires ensemble pimd, interval 1 and path_checkpoint for restart.");
  }
  if (box.pbc_x != box.pbc_y || box.pbc_y != box.pbc_z) {
    PRINT_INPUT_ERROR("Path bias requires an fully periodic or nonperiodic box.");
  }
  beads = integrate.get_number_of_beads();
  physical_atoms = atom.number_of_atoms;
  if (
    beads < 2 || physical_atoms <= 0 ||
    physical_atoms > std::numeric_limits<int>::max() / (3 * beads)) {
    PRINT_INPUT_ERROR("Invalid logical atom count in PLUMED path bias.");
  }
  n_atom = physical_atoms * (path_mode == PathMode::coordinate_mean ? 1 : beads);
  path_work.resize(3 * n_atom);
  path_kick.resize(3 * physical_atoms * beads);
  variable_cell = integrate.get_num_target_pressure_components() > 0;
  if (variable_cell && !box.pbc_x)
    PRINT_INPUT_ERROR("Path pressure control requires a fully periodic box.");
  bead_positions = integrate.bind_path_bias(
    path_kick.data(), damping_steps, variable_cell ? bias_virial : nullptr, ensemble_settings);
}

void PLUMED::calculate_path(int plumed_step, Box& box, bool checkpoint, bool use_saved_positions)
{
  const dim3 grid((physical_atoms + 127) / 128, 3);
  const bool centroid_only = path_mode == PathMode::coordinate_mean;
  if (!use_saved_positions) {
    if (box.is_orthogonal) {
      gpu_pack_path<<<grid, 128>>>(
        box, physical_atoms, beads, centroid_only, contraction, bead_positions, path_work.data());
    } else {
      gpu_pack_triclinic_path<<<grid.x, 128>>>(
        box, physical_atoms, beads, centroid_only, contraction, bead_positions, path_work.data());
    }
    GPU_CHECK_KERNEL
    path_work.copy_to_host(cpu_q_vector.data());
  }
  for (const double x : cpu_q_vector) {
    if (!std::isfinite(x))
      PRINT_INPUT_ERROR("Nonfinite or image-ambiguous PIMD bias coordinates.");
  }
  std::fill(cpu_f_vector.begin(), cpu_f_vector.end(), 0.0);
  std::fill(cpu_v_vector.begin(), cpu_v_vector.end(), 0.0);
  if (!use_saved_positions || !variable_cell)
    for (int i = 0; i < 3; ++i) {
      for (int j = 0; j < 3; ++j)
        cpu_b_vector[3 * i + j] = box.pbc_x ? box.cpu_h[3 * j + i] : 0.0;
    }
  stop_flag = 0;
  plumed_cmd(plumed_main, "setStep", &plumed_step);
  plumed_cmd(plumed_main, "setMasses", cpu_m_vector.data());
  plumed_cmd(plumed_main, "setBox", cpu_b_vector.data());
  plumed_cmd(plumed_main, "setVirial", cpu_v_vector.data());
  plumed_cmd(plumed_main, "setPositionsX", cpu_q_vector.data());
  plumed_cmd(plumed_main, "setPositionsY", cpu_q_vector.data() + n_atom);
  plumed_cmd(plumed_main, "setPositionsZ", cpu_q_vector.data() + 2 * n_atom);
  plumed_cmd(plumed_main, "setForcesX", cpu_f_vector.data());
  plumed_cmd(plumed_main, "setForcesY", cpu_f_vector.data() + n_atom);
  plumed_cmd(plumed_main, "setForcesZ", cpu_f_vector.data() + 2 * n_atom);
  plumed_cmd(plumed_main, "setStopFlag", &stop_flag);
  if (checkpoint_stride) {
    int signal = checkpoint ? 1 : 0;
    plumed_cmd(plumed_main, "doCheckPoint", &signal);
  }
  plumed_cmd(plumed_main, "prepareCalc", nullptr);
  int needs_energy = 0;
  plumed_cmd(plumed_main, "isEnergyNeeded", &needs_energy);
  if (needs_energy)
    PRINT_INPUT_ERROR("Path bias does not support energy-dependent PLUMED actions.");
  // The paired kernel checkpoint is taken *before* this step. PLUMED restores
  // that state and truncates output, then replays this update exactly once.
  plumed_cmd(plumed_main, "performCalc", nullptr);
  plumed_cmd(plumed_main, "getBias", &bias_energy);
  if (stop_flag)
    PRINT_INPUT_ERROR("PLUMED requested that the path simulation stop.");
  if (!std::isfinite(bias_energy))
    PRINT_INPUT_ERROR("Nonfinite whole-path bias energy.");
  for (const double f : cpu_f_vector) {
    if (!std::isfinite(f))
      PRINT_INPUT_ERROR("Nonfinite PLUMED force in path bias.");
  }
  if (variable_cell) {
    // PLUMED differentiates an affine deformation of all virtual atoms and the cell.
    // GPUMD scales only each atomic centroid. Remove the internal displacement work.
    const int row[6] = {0, 1, 2, 0, 0, 1}, col[6] = {0, 1, 2, 1, 2, 2};
    for (int j = 0; j < 6; ++j) {
      const int a = row[j], b = col[j];
      bias_virial[j] = -0.5 * (cpu_v_vector[3 * a + b] + cpu_v_vector[3 * b + a]);
    }
    if (!centroid_only && contraction != 0.0) {
      for (int i = 0; i < physical_atoms; ++i) {
        double c[3] = {};
        for (int d = 0; d < 3; ++d) {
          for (int b = 0; b < beads; ++b)
            c[d] += cpu_q_vector[d * n_atom + b * physical_atoms + i];
          c[d] /= beads;
        }
        for (int b = 0; b < beads; ++b) {
          double u[3], f[3];
          for (int d = 0; d < 3; ++d) {
            const int k = d * n_atom + b * physical_atoms + i;
            u[d] = cpu_q_vector[k] - c[d];
            f[d] = cpu_f_vector[k];
          }
          for (int j = 0; j < 6; ++j)
            bias_virial[j] -= 0.5 * (u[row[j]] * f[col[j]] + u[col[j]] * f[row[j]]);
        }
      }
    }
    for (double v : bias_virial)
      if (!std::isfinite(v))
        PRINT_INPUT_ERROR("Nonfinite path bias virial.");
  }
  path_work.copy_from_host(cpu_f_vector.data());
  gpu_pullback_path<<<grid, 128>>>(
    physical_atoms, beads, centroid_only, contraction, path_work.data(), path_kick.data());
  GPU_CHECK_KERNEL
}
#endif
