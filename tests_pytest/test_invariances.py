"""Translation / rotation / permutation / PBC invariance checks.

Parametrized over `structure` x `model_type` (see conftest.py); `calculator` always builds a
GPUNEP -- these checks validate GPUMD's own self-consistency under geometric transforms, not
agreement with an independent implementation.
"""
import subprocess

import numpy as np
import pytest
from ase.io import read, write

from conftest import (GPU_TRANSFORM_ENERGY_TOLERANCE, GPU_TRANSFORM_FORCE_TOLERANCE,
                      MODELS_DIR, STRUCTURES_DIR, TOLERANCES, approx_tol)

RNG_SEED = 7

pytestmark = pytest.mark.fast


def _rotation_matrix(angle_deg, axis):
    """Rodrigues' rotation formula; used instead of ase.Atoms.rotate() so the exact matrix is
    available to also transform the expected forces for comparison."""
    axis = np.asarray(axis, dtype=float)
    axis = axis / np.linalg.norm(axis)
    theta = np.radians(angle_deg)
    K = np.array([
        [0, -axis[2], axis[1]],
        [axis[2], 0, -axis[0]],
        [-axis[1], axis[0], 0],
    ])
    return np.eye(3) + np.sin(theta) * K + (1 - np.cos(theta)) * (K @ K)


def test_translation_invariance(structure, calculator):
    atoms = structure.copy()
    atoms.calc = calculator
    energy_before = atoms.get_potential_energy()

    rng = np.random.default_rng(RNG_SEED)
    shifted = structure.copy()
    shifted.translate(rng.uniform(-3.0, 3.0, size=3))
    if any(shifted.pbc):
        shifted.wrap()
    shifted.calc = calculator
    energy_after = shifted.get_potential_energy()

    assert energy_after == approx_tol(energy_before, GPU_TRANSFORM_ENERGY_TOLERANCE)


def test_rotation_invariance(structure, calculator):
    atoms = structure.copy()
    atoms.calc = calculator
    energy_before = atoms.get_potential_energy()
    forces_before = atoms.get_forces()

    angle = 37.0  # degrees; arbitrary, fixed for reproducibility
    axis = np.array([0.3, 0.5, 0.8113883008])  # arbitrary fixed axis, normalized in the helper
    rot = _rotation_matrix(angle, axis)

    rotated = structure.copy()
    center = rotated.get_center_of_mass()
    rotated.set_positions((rotated.get_positions() - center) @ rot.T + center)
    if any(rotated.pbc):
        rotated.set_cell(rotated.get_cell() @ rot.T, scale_atoms=False)
        rotated.wrap()
    rotated.calc = calculator
    energy_after = rotated.get_potential_energy()
    forces_after = rotated.get_forces()

    assert energy_after == approx_tol(energy_before, GPU_TRANSFORM_ENERGY_TOLERANCE)
    expected_forces_after = forces_before @ rot.T
    assert np.allclose(forces_after, expected_forces_after, **GPU_TRANSFORM_FORCE_TOLERANCE)


def test_permutation_invariance(structure, calculator):
    atoms = structure.copy()
    atoms.calc = calculator
    energy_before = atoms.get_potential_energy()
    forces_before = atoms.get_forces()

    symbols = np.array(atoms.get_chemical_symbols())
    # Cyclic shift within each species group rather than a random permutation: guarantees a
    # non-identity relabeling even for a 2-atom group (a random permutation of 2 elements has a
    # 50% chance of landing back on the identity for any given fixed seed).
    permutation = np.arange(len(atoms))
    for symbol in set(symbols):
        idx = np.where(symbols == symbol)[0]
        if len(idx) > 1:
            permutation[idx] = np.roll(idx, 1)
    assert not np.array_equal(permutation, np.arange(len(atoms))), (
        'test structure has no species with >1 atom; permutation invariance check is a no-op')

    permuted = structure.copy()[permutation]
    permuted.calc = calculator
    energy_after = permuted.get_potential_energy()
    forces_after = permuted.get_forces()

    assert energy_after == approx_tol(energy_before, GPU_TRANSFORM_ENERGY_TOLERANCE)
    assert np.allclose(
        forces_after, forces_before[permutation], **GPU_TRANSFORM_FORCE_TOLERANCE)


def test_lattice_vector_shift_invariance(structure, structure_name, calculator):
    # Currently unreachable -- all of this suite's structure fixtures are fully periodic -- but
    # kept as a guard against a future non-periodic fixture hitting a meaningless shift/wrap
    # instead of skipping cleanly.
    if not any(structure.pbc):
        pytest.skip(f'{structure_name} is not periodic; lattice-vector shift is N/A.')

    atoms = structure.copy()
    atoms.calc = calculator
    energy_before = atoms.get_potential_energy()

    shifted = structure.copy()
    shifted.translate(shifted.get_cell()[0])  # shift by the 'a' lattice vector
    shifted.wrap()
    shifted.calc = calculator
    energy_after = shifted.get_potential_energy()

    assert energy_after == approx_tol(energy_before, GPU_TRANSFORM_ENERGY_TOLERANCE)


@pytest.mark.parametrize('structure_file,model_file,repeats', [
    ('C-nat16-rattled.xyz', 'nep_C.txt', (2, 2, 2)),
    ('water-nat63-from-md.xyz', 'nep_water.txt', (2, 2, 3)),
])
def test_nep_periodic_supercell(structure_file, model_file, repeats, gpumd_command, tmp_path):
    """Periodic replication preserves mean site energy, atomic forces and virial density.

    The skew carbon cell exercises periodic images at both sizes. The repeated
    water cell crosses the threshold for the large-cell neighbor list.
    """
    unit = read(STRUCTURES_DIR / structure_file)
    frames = []
    for name, atoms in [('unit', unit), ('supercell', unit.repeat(repeats))]:
        work = tmp_path / name
        work.mkdir()
        write(work / 'model.xyz', atoms, columns=['symbols', 'positions'])
        (work / 'nep.txt').symlink_to(MODELS_DIR / model_file)
        (work / 'run.in').write_text(
            'potential nep.txt\nvelocity 300 seed 17\nensemble nve\ntime_step 0\n'
            'dump_xyz 1 frame.xyz precision double force potential virial\nrun 1\n')
        subprocess.run([gpumd_command], cwd=work, check=True)
        frames.append(read(work / 'frame.xyz'))

    small, large = frames
    assert large.get_potential_energy() / len(large) == approx_tol(
        small.get_potential_energy() / len(small), GPU_TRANSFORM_ENERGY_TOLERANCE)
    copies = large.get_forces().reshape(-1, len(small), 3)
    assert np.allclose(copies, small.get_forces(), **GPU_TRANSFORM_FORCE_TOLERANCE)
    virials = [frame.arrays['virial'].sum(axis=0) / frame.get_volume() for frame in frames]
    assert np.allclose(*virials, **TOLERANCES['virial'])
