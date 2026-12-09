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
Paired GPUMD and PLUMED checkpoints for same-build path integration.

Major contributors:
  Pengchao Zhang: Initial implementation.
------------------------------------------------------------------------------*/

#ifdef USE_PLUMED
#include "plumed.cuh"
#include "utilities/error.cuh"
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <limits>
#include <vector>

namespace
{
using Digest = std::uint64_t;
constexpr Digest basis = 14695981039346656037ULL;
static void hash_bytes(Digest& h, const void* data, size_t size)
{
  const auto* p = static_cast<const unsigned char*>(data);
  for (size_t i = 0; i < size; ++i)
    h = (h ^ p[i]) * 1099511628211ULL;
}

static Digest file_digest(const std::string& name)
{
  std::ifstream f(name, std::ios::binary);
  if (!f)
    PRINT_INPUT_ERROR(("Cannot open paired path checkpoint dependency: " + name).c_str());
  char data[8192];
  Digest h = basis;
  while (f.read(data, sizeof(data)) || f.gcount() > 0)
    hash_bytes(h, data, f.gcount());
  if (!f.eof())
    PRINT_INPUT_ERROR(("Failed reading " + name).c_str());
  return h;
}
} // namespace

void PLUMED::checkpoint_path(
  bool reading, Atom& atom, Box& box, Integrate& integrate, int& absolute_step)
{
  const std::string name = input_file + ".path.md";
  const std::string tmp = name + ".tmp";
  FILE* f = std::fopen((reading ? name : tmp).c_str(), reading ? "rb" : "wb");
  if (!f)
    PRINT_INPUT_ERROR(("Cannot open engine path checkpoint " + name).c_str());
  Digest payload = basis;
  auto bytes = [&](void* v, size_t n) {
    if ((reading ? std::fread(v, 1, n, f) : std::fwrite(v, 1, n, f)) != n)
      PRINT_INPUT_ERROR(("Incomplete path checkpoint " + name).c_str());
    hash_bytes(payload, v, n);
  };
  Digest signature = file_digest(input_file);
  const Digest pes = file_digest(potential_file);
  hash_bytes(signature, &pes, sizeof(pes));
  hash_bytes(signature, &damping_steps, sizeof(damping_steps));
  Digest kernel_state = file_digest(input_file + ".path.cpt");
  hash_bytes(signature, &kernel_state, sizeof(kernel_state));
  hash_bytes(signature, &beads, sizeof(beads));
  hash_bytes(signature, &physical_atoms, sizeof(physical_atoms));
  hash_bytes(signature, &path_mode, sizeof(path_mode));
  hash_bytes(signature, &contraction, sizeof(contraction));
  hash_bytes(signature, &time_step, sizeof(time_step));
  double temperature = integrate.get_temperature2();
  hash_bytes(signature, &temperature, sizeof(temperature));
  if (ramp_length) {
    double t0 = integrate.get_temperature1();
    hash_bytes(signature, &t0, sizeof(t0));
  }
  if (!ensemble_settings.empty())
    hash_bytes(signature, ensemble_settings.data(), ensemble_settings.size() * sizeof(double));
  if (!variable_cell)
    hash_bytes(signature, box.cpu_h, 9 * sizeof(double));
  hash_bytes(signature, &box.pbc_x, sizeof(box.pbc_x));
  hash_bytes(signature, atom.cpu_mass.data(), atom.cpu_mass.size() * sizeof(double));
  for (int i = 0; i < physical_atoms; ++i) {
    const auto& symbol = atom.get_symbol(i);
    hash_bytes(signature, symbol.c_str(), symbol.size() + 1);
  }
#ifdef USE_HIP
  const long long toolkit = -static_cast<long long>(HIP_VERSION);
#else
  const long long toolkit = CUDART_VERSION;
#endif
  hash_bytes(signature, &toolkit, sizeof(toolkit));
  Digest expected = signature;
  char magic[] = "GPUMD-PLUMED-PATH-4";
  bytes(magic, sizeof(magic));
  if (std::memcmp(magic, "GPUMD-PLUMED-PATH-4", sizeof(magic)) != 0)
    PRINT_INPUT_ERROR("Unrecognized engine path checkpoint format.");
  bytes(&signature, sizeof(signature));
  if (signature != expected)
    PRINT_INPUT_ERROR(
      "Path checkpoint mismatch: kernel state, graph, atoms, box, parameters or toolkit.");
  bytes(&absolute_step, sizeof(absolute_step));
  bytes(&checkpoint_time, sizeof(checkpoint_time));
  if (ramp_length) {
    bytes(&ramp_length, sizeof(ramp_length));
    bytes(&ramp_force_temperature, sizeof(ramp_force_temperature));
    if (ramp_length <= 0 || absolute_step > ramp_length)
      PRINT_INPUT_ERROR("Invalid path ramp checkpoint.");
  }
  if (absolute_step < 0)
    PRINT_INPUT_ERROR("Invalid checkpoint step.");
  std::vector<unsigned char> rng;
  // Obtain the expected size from this integrator, never from untrusted file data.
  integrate.path_rng_state(rng, false);
  if (!rng.empty())
    bytes(rng.data(), rng.size());
  if (variable_cell) {
    // End-of-step cell is already rescaled. Replay PLUMED with the force-evaluation cell.
    bytes(box.cpu_h, 9 * sizeof(double));
    bytes(cpu_b_vector.data(), 9 * sizeof(double));
  }
  const size_t bead_size = 3u * physical_atoms;
  std::vector<double> field(bead_size);
  if (reading) {
    saved_force.resize(bead_size * beads);
    saved_position.resize(bead_size * beads);
  }
  for (int b = 0; b < beads; ++b) {
    GPU_Vector<double>* arrays[] = {
      &atom.position_beads[b], &atom.velocity_beads[b], &atom.force_beads[b]};
    for (auto* array : arrays) {
      if (!reading)
        array->copy_to_host(field.data());
      bytes(field.data(), bead_size * sizeof(double));
      if (reading) {
        array->copy_from_host(field.data());
        if (array == &atom.position_beads[b]) {
          std::memcpy(
            saved_position.data() + b * bead_size, field.data(), bead_size * sizeof(double));
        }
        if (array == &atom.force_beads[b]) {
          std::memcpy(saved_force.data() + b * bead_size, field.data(), bead_size * sizeof(double));
        }
      }
    }
  }
  // compute2 reimages bead coordinates after the physical force and bias calculation.
  // Preserve the exact logical coordinates passed to PLUMED at the checkpoint step.
  bytes(cpu_q_vector.data(), cpu_q_vector.size() * sizeof(double));
  saved_kick.resize(path_kick.size());
  if (!reading)
    path_kick.copy_to_host(saved_kick.data());
  bytes(saved_kick.data(), saved_kick.size() * sizeof(double));
  if (reading) {
    Digest recorded;
    if (
      std::fread(&recorded, sizeof(recorded), 1, f) != 1 || recorded != payload ||
      std::fgetc(f) != EOF)
      PRINT_INPUT_ERROR("Corrupt or mismatched engine path checkpoint.");
    if (variable_cell)
      box.get_inverse();
    integrate.path_rng_state(rng, true);
    std::fclose(f);
  } else {
    if (std::fwrite(&payload, sizeof(payload), 1, f) != 1 || std::fclose(f) != 0)
      PRINT_INPUT_ERROR("Unable to flush engine path checkpoint.");
    const std::string previous = name + ".prev";
    std::ifstream old(name);
    if (old.good()) {
      old.close();
      if (std::rename(name.c_str(), previous.c_str()))
        PRINT_INPUT_ERROR("Cannot preserve previous engine path checkpoint.");
    }
    if (std::rename(tmp.c_str(), name.c_str()))
      PRINT_INPUT_ERROR("Cannot install engine path checkpoint.");
  }
}
#endif
