"""Restart a spatially extended ring polymer through the public XYZ interface."""

import shutil
import subprocess

import numpy as np
import pytest

from conftest import MODELS_DIR, STRUCTURES_DIR


def run(exe, directory, commands):
    (directory / "run.in").write_text(commands)
    result = subprocess.run([exe], cwd=directory, capture_output=True, text=True)
    assert result.returncode == 0, result.stdout + result.stderr


@pytest.mark.fast
@pytest.mark.parametrize("beads,copies", [(2, 1), (4, 2)])
def test_pimd_restart_round_trip(tmp_path, gpumd_command, beads, copies):
    shutil.copy(STRUCTURES_DIR / "C-nat16-rattled.xyz", tmp_path / "model.xyz")
    shutil.copy(MODELS_DIR / "nep_C.txt", tmp_path / "nep.txt")
    run(gpumd_command, tmp_path, f"potential nep.txt\ntime_step 0.25\n"
        f"ensemble pimd {beads} 300 300 20\ndump_restart 40\ndump_beads 40 1 0\nrun 40\n")

    checkpoint = tmp_path / "restart.xyz"
    lines = checkpoint.read_text().splitlines()
    n = int(lines[0])
    assert f":pimd_phase:R:{6 * beads}" in lines[1]
    state = np.array([row.split()[-6 * beads:] for row in lines[2:]], dtype=float)
    state = state.reshape(n, beads, 6).transpose(1, 0, 2)
    assert np.max(np.abs(state[0] - state[1])) > 1e-4
    for b in range(beads):
        frame = np.loadtxt(tmp_path / f"beads_dump_{b}.xyz", skiprows=2, usecols=range(1, 7))
        np.testing.assert_allclose(state[b], frame, rtol=0, atol=5.1e-9)

    resume = tmp_path / "resume"
    resume.mkdir()
    shutil.copy(checkpoint, resume / "model.xyz")
    shutil.copy(tmp_path / "nep.txt", resume / "nep.txt")
    # The tiny step and weak centroid thermostat make the read-back visible
    # at the first available public post-step output.
    replicate = f"replicate {copies} 1 1\n" if copies > 1 else ""
    ramp = "velocity_ramp vx 0 0.002 y 0 15\n" if copies > 1 else ""
    run(gpumd_command, resume, replicate + ramp + f"potential nep.txt\ntime_step 1e-14\n"
        f"ensemble pimd {beads} 300 300 1e30\ndump_beads 1 1 0\nrun 1\n")
    cell = np.fromstring(lines[1].split('Lattice="')[1].split('"')[0], sep=" ").reshape(3, 3)
    supercell = cell.copy()
    supercell[0] *= copies
    centroid_y = np.loadtxt(checkpoint, skiprows=2, usecols=2)
    shifts = np.array([0.002 * np.clip((centroid_y + i * cell[0, 1]) / 15, 0, 1)
                       for i in range(copies)])
    # PIMD removes each bead's center-of-mass velocity during the first step.
    # All atoms in this fixture have the same mass.
    shifts -= shifts.mean()
    for b in range(beads):
        frame = np.loadtxt(resume / f"beads_dump_{b}.xyz", skiprows=2, usecols=range(1, 7))
        for i, block in enumerate(frame.reshape(copies, n, 6)):
            dq = block[:, :3] - state[b, :, :3] - i * cell[0]
            frac = dq @ np.linalg.inv(supercell)
            # The integrator wraps non-centroid bead coordinates through float.
            wrap_atol = 2 * np.finfo(np.float32).eps * np.max(np.abs(supercell))
            np.testing.assert_allclose((frac - np.rint(frac)) @ supercell, 0, atol=wrap_atol)
            expected_v = state[b, :, 3:].copy()
            if copies > 1:
                expected_v[:, 0] += shifts[i]
            np.testing.assert_allclose(block[:, 3:], expected_v, rtol=0, atol=1e-7)

    (resume / "run.in").write_text(
        f"potential nep.txt\nensemble pimd {beads + 2} 300 300 20\nrun 1\n"
    )
    result = subprocess.run([gpumd_command], cwd=resume, capture_output=True, text=True)
    assert result.returncode and "pimd_phase bead count" in result.stdout + result.stderr
