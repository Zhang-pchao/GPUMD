/*
    Copyright 2017 Zheyong Fan and GPUMD development team
    This file is part of GPUMD.
    GPUMD is free software: you can redistribute it and/or modify
    it under the terms of the GNU Lesser General Public License as published by
    the Free Software Foundation, either version 3 of the License, or
    (at your option) any later version. GPUMD is distributed in the hope that it will be useful, but
   WITHOUT ANY WARRANTY; without even the implied warranty of MERCHANTABILITY or FITNESS FOR A
   PARTICULAR PURPOSE.  See the GNU Lesser General Public License for more details. You should have
   received a copy of the GNU Lesser General Public License along with GPUMD.  If not, see
   <https://www.gnu.org/licenses/>.
*/

/*----------------------------------------------------------------------------80
Whole-bead parallel evaluation of a single short-range NEP potential.
Major contributors:
  Pengchao Zhang: Initial implementation.
------------------------------------------------------------------------------*/
#include "force.cuh"
#include "integrate/replica/gpu_stream.cuh"
#include "model/atom.cuh"
#include "nep/nep.cuh"
#include "nep_spin/runtime.cuh"
#include <algorithm>

#ifndef GPUMD_WPE_ENABLED
namespace
{
struct BeadFields {
  double *position, *energy, *force, *virial;
};

// Device-local copy between the engine fields and a contiguous transfer buffer.
static __global__ void pack_positions(size_t n, const BeadFields* fields, double* buffer)
{
  const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < 3 * n)
    buffer[static_cast<size_t>(blockIdx.y) * 3 * n + i] = fields[blockIdx.y].position[i];
}

static __device__ double* field_component(BeadFields f, size_t n, size_t i)
{
  if (i < 3 * n)
    return f.position + i;
  if (i < 4 * n)
    return f.energy + (i - 3 * n);
  if (i < 7 * n)
    return f.force + (i - 4 * n);
  return f.virial + (i - 7 * n);
}
static __global__ void pack_results(size_t n, BeadFields f, double* buffer)
{
  const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < 16 * n)
    buffer[i] = *field_component(f, n, i);
}
static __global__ void unpack_results(size_t n, const BeadFields* f, const double* buffer)
{
  const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < 16 * n)
    *field_component(f[blockIdx.y], n, i) = buffer[static_cast<size_t>(blockIdx.y) * 16 * n + i];
}
} // namespace

struct Force::BeadDevice {
  std::unique_ptr<NEP> potential;
  GPU_Vector<double> position, energy, force, virial;
  GPU_Vector<int> types;
  GPU_Vector<double> input, output;
  std::unique_ptr<GPU_Vector<double>> staging; // Primary device.
  std::unique_ptr<GPU_Vector<BeadFields>> primary_fields;
  std::vector<BeadFields> cached;
  GPU_Event ready, received, computed, returned;
  GPU_Stream transfer;

  void prepare(Atom& atom, int device, int count)
  {
    int n = atom.number_of_atoms, p = atom.number_of_beads;
    const size_t k = (p - 1 - device) / count + 1;
    if (cached.size() != k) {
      gpu_detail::Device_Guard guard(device);
      input.resize(k * 3 * n);
      output.resize(k * 16 * n);
      {
        gpu_detail::Device_Guard root(0);
        staging = std::make_unique<GPU_Vector<double>>(k * 16 * n);
        primary_fields = std::make_unique<GPU_Vector<BeadFields>>(k);
      }
      cached.assign(k, BeadFields{});
    }
    bool changed = false;
    for (size_t j = 0; j < k; ++j) {
      int b = device + j * count;
      BeadFields f = {
        atom.position_beads[b].data(),
        atom.potential_beads[b].data(),
        atom.force_beads[b].data(),
        atom.virial_beads[b].data()};
      const auto& c = cached[j];
      if (
        c.position != f.position || c.energy != f.energy || c.force != f.force ||
        c.virial != f.virial) {
        cached[j] = f;
        changed = true;
      }
    }
    if (changed)
      primary_fields->copy_from_host(cached.data());
  }
};

void Force::initialize_bead_devices(
  const std::string& filename, int n, const RunInput& input, int devices)
{
  // Index zero belongs to the ordinary Force and Atom objects.
  for (int g = 1; g < devices; ++g) {
    CHECK(gpuSetDevice(g));
    auto worker = std::make_unique<BeadDevice>();
    worker->potential = std::make_unique<NEP>(filename.c_str(), n, input);
    worker->potential->N1 = 0;
    worker->potential->N2 = n;
    worker->position.resize(3 * n);
    worker->energy.resize(n);
    worker->force.resize(3 * n);
    worker->virial.resize(9 * n);
    worker->types.resize(n);
    worker->ready.create(0);
    worker->received.create(g);
    worker->computed.create(g);
    worker->returned.create(g);
    worker->transfer.create(g);
    bead_devices.push_back(std::move(worker));
  }
  CHECK(gpuSetDevice(0));
  printf("    Whole-bead NEP force evaluation on up to %d visible GPU(s).\n", devices);
}
#endif

Force::Force() = default;
Force::~Force()
{
#ifndef GPUMD_WPE_ENABLED
  for (size_t i = 0; i < bead_devices.size(); ++i) {
    CHECK(gpuSetDevice(i + 1));
    {
      gpu_detail::Device_Guard root(0);
      bead_devices[i]->staging.reset();
      bead_devices[i]->primary_fields.reset();
    }
    bead_devices[i].reset();
  }
  if (!bead_devices.empty())
    CHECK(gpuSetDevice(0));
#endif
}

void Force::compute_beads(Box& box, Atom& atom, const std::vector<Group>& group)
{
  const int p = atom.number_of_beads;
  int count = 1;
#ifndef GPUMD_WPE_ENABLED
  count = std::min(p, static_cast<int>(bead_devices.size()) + 1);
  const size_t n = atom.number_of_atoms;
  // Pack each worker's positions on the primary stream before the local bead forces.
  // Transfer each batch of positions and results once, using a separate stream.
  for (int g = 1; g < count; ++g) {
    auto& w = *bead_devices[g - 1];
    w.prepare(atom, g, count);
    const dim3 grid((3 * n + 127) / 128, w.cached.size());
    pack_positions<<<grid, 128>>>(n, w.primary_fields->data(), w.staging->data());
    GPU_CHECK_KERNEL
    w.ready.record();
  }
  for (int g = 1; g < count; ++g) {
    auto& w = *bead_devices[g - 1];
    gpu_detail::Device_Guard guard(g);
    w.transfer.wait(w.ready);
    CHECK(gpuMemcpyPeerAsync(
      w.input.data(), g, w.staging->data(), 0, w.input.size() * sizeof(double), w.transfer.get()));
    CHECK(gpuMemcpyPeerAsync(
      w.types.data(), g, atom.type.data(), 0, n * sizeof(int), w.transfer.get()));
    w.received.record(w.transfer);
    CHECK(gpuStreamWaitEvent(0, w.received.get(), 0));
    for (size_t j = 0; j < w.cached.size(); ++j) {
      CHECK(gpuMemcpyAsync(
        w.position.data(),
        w.input.data() + j * 3 * n,
        3 * n * sizeof(double),
        gpuMemcpyDeviceToDevice,
        0));
      prepare_compute(n, box, w.position, w.energy, w.force, w.virial, nullptr);
      compute_single_potential(
        *w.potential, box, w.position, w.types, group, w.energy, w.force, w.virial);
      BeadFields f = {w.position.data(), w.energy.data(), w.force.data(), w.virial.data()};
      pack_results<<<(16 * n + 127) / 128, 128>>>(n, f, w.output.data() + j * 16 * n);
      GPU_CHECK_KERNEL
    }
    w.computed.record();
    w.transfer.wait(w.computed);
    CHECK(gpuMemcpyPeerAsync(
      w.staging->data(),
      0,
      w.output.data(),
      g,
      w.output.size() * sizeof(double),
      w.transfer.get()));
    w.returned.record(w.transfer);
  }
#endif
  for (int b = 0; b < p; b += count)
    compute(
      box,
      atom.position_beads[b],
      atom.type,
      group,
      atom.potential_beads[b],
      atom.force_beads[b],
      atom.virial_beads[b],
      atom.velocity_beads[b],
      atom.mass);
#ifndef GPUMD_WPE_ENABLED
  for (int g = 1; g < count; ++g) {
    auto& w = *bead_devices[g - 1];
    CHECK(gpuStreamWaitEvent(0, w.returned.get(), 0));
    const dim3 grid((16 * n + 127) / 128, w.cached.size());
    unpack_results<<<grid, 128>>>(n, w.primary_fields->data(), w.staging->data());
    GPU_CHECK_KERNEL
  }
#endif
}
