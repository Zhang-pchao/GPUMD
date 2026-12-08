"""Executable tests for the optional single-process PLUMED path adapter."""
import os
import subprocess
from pathlib import Path

import numpy as np
import pytest

# A zero-epsilon LJ pair leaves only the path bias in the physical half kick.
# GPUMD uses natural time internally and angstrom/fs in the bead dump.
_TIME_FS = 10.18051
_KB = 8.617343e-5
_HBAR = 0.06465412


def _run(exe, directory, p, lam, k0, k1, centroid=False, opposite=False):
    directory.mkdir()
    (directory / 'model.xyz').write_text(
        '2\nLattice="20 0 0 0 20 0 0 0 20" pbc="T T T" '
        'Properties=species:S:1:pos:R:3:mass:R:1\nH 19.8 5 5 1\nH 0.6 5.2 5.3 1\n')
    (directory / 'lj.txt').write_text('lj 1 H\n0 1 3\n')
    ens = f'ensemble pimd {p} 300 300 100\n'
    mode = 'coordinate_mean' if centroid else f'cv_mean path_contraction {lam}'
    (directory / 'run.in').write_text(
        'potential lj.txt\nvelocity 300 seed 5864\ntime_step 0.25\n'+ens+'run 80\n'
        +ens+'plumed graph.dat 1 0 path_integral '+mode+
        '\ndump_thermo 1\ndump_beads 1 1 1\nrun 1\n')
    copies = 1 if centroid else p
    graph = ['UNITS LENGTH=A TIME=fs ENERGY=eV']
    for b in range(copies):
        graph.append(f'd{b}: DISTANCE ATOMS={2*b+1},{2*b+2}'+(' COMPONENTS' if opposite else ''))
    graph += ['s: COMBINE ARG='+','.join('d'+str(b)+('.x' if opposite else '') for b in range(copies))
              +' COEFFICIENTS='+(','.join([str(1/copies)]*copies) if not opposite else '0.5,-0.5')+' PERIODIC=NO',
              f'b: MOVINGRESTRAINT ARG=s STEP0=0 AT0={int(opposite)} KAPPA0={k0} STEP1=1 AT1={int(opposite)} KAPPA1={k1}',
              'PRINT ARG=s,b.bias FILE=CV STRIDE=1 FMT=%24.16e']
    (directory / 'graph.dat').write_text('\n'.join(graph)+'\n')
    log=subprocess.run([str(exe)],cwd=directory,capture_output=True,text=True)
    assert log.returncode==0, (log.stdout+log.stderr)[-3000:]
    x=np.stack([np.loadtxt(directory/f'beads_dump_{b}.xyz',skiprows=2,usecols=range(1,10)) for b in range(p)])
    return x[:,:,:3],x[:,:,3:6],x[:,:,6:],np.loadtxt(directory/'CV')[:,1:],np.loadtxt(directory/'thermo.out')


def _field(r,lam,k):
    # Image each atom's ring around its bead-zero image, then use MIC for the bond.
    dx=r-r[:1]; dx-=20*np.rint(dx/20)
    c=r[:1]+dx.mean(axis=0)
    q=c+lam*(r[:1]+dx-c)
    bond=q[:,1]-q[:,0]; bond-=20*np.rint(bond/20)
    s=np.linalg.norm(bond,axis=1).mean()
    return s,0.5*k*s*s


def _case(exe,d,p,lam,centroid=False):
    z=_run(exe,d/'zero',p,lam,0,0,centroid)
    a=_run(exe,d/'load',p,lam,0,2,centroid)
    # At step zero neither run has a bias. First-step coordinates and physical
    # forces/estimators must agree even when the second kick receives a load.
    np.testing.assert_array_equal(a[0],z[0])
    np.testing.assert_array_equal(a[2],np.zeros_like(a[2]))
    np.testing.assert_array_equal(a[4],z[4])
    r=z[0]; s,bias=_field(r,lam,2)
    np.testing.assert_allclose(a[3][-1], [s,bias], rtol=3e-6,atol=2e-6)
    loads = []
    for h in (1e-4, 1e-5, 1e-6):
        load = np.empty_like(r)
        for idx in np.ndindex(r.shape):
            x = r.copy()
            x[idx] += h
            plus = _field(x, lam, 2)[1]
            x[idx] -= 2 * h
            minus = _field(x, lam, 2)[1]
            load[idx] = -p * (plus - minus) / (2 * h)
        loads.append(load)
    np.testing.assert_allclose(loads[0], loads[2], atol=1e-7, rtol=2e-6)
    load = loads[1]
    dt=0.25; omega=p*_KB*300/_HBAR
    # The final Langevin half step damps Fourier modes. Identical noise cancels.
    damping=np.exp(-dt/_TIME_FS*omega*np.sin(np.pi*np.arange(p)/p))
    damping[0]=np.exp(-0.5/100)
    predicted=np.fft.ifft(np.fft.fft(load,axis=0)*damping[:,None,None],axis=0).real*dt/(2*_TIME_FS**2)
    np.testing.assert_allclose(a[1]-z[1],predicted,atol=2e-8,rtol=5e-5)
    # A nonzero initial field must also enter compute1. Zeroing this hook would
    # leave the first-step coordinates unchanged for the two schedules.
    initial=_run(exe,d/'initial',p,lam,2,0,centroid)
    assert np.max(abs(initial[0]-z[0]))>1e-5
    return a[3][-1].tolist(),float(np.max(abs(a[1]-z[1]-predicted)))


@pytest.mark.parametrize('p,lam,centroid',[(p,l,False) for p in (2,4) for l in (0.,.5,1.)]+[(4,0.,True)])
def test_fixed_path_bias(tmp_path,p,lam,centroid):
    exe=os.environ.get('GPUMD_PLUMED_EXECUTABLE')
    if not exe: pytest.skip('set GPUMD_PLUMED_EXECUTABLE to the PLUMED-enabled executable')
    _case(Path(exe).resolve(),tmp_path,p,lam,centroid)

def test_opposite_internal_load(tmp_path):
    exe = os.environ.get('GPUMD_PLUMED_EXECUTABLE')
    if not exe: pytest.skip('requires a PLUMED-enabled GPU executable')
    exe=Path(exe).resolve()
    z=_run(exe,tmp_path/'zero',2,1.,0.,0.,opposite=True)
    b=_run(exe,tmp_path/'load',2,1.,0.,2.,opposite=True)
    delta=b[1]-z[1]
    np.testing.assert_allclose(delta.mean(axis=0),0.,atol=1e-8)
    np.testing.assert_allclose(delta[:,:,1:],0.,atol=1e-8)
    # 2-bead signed mean of the x-component of the bond. Only k=1 responds.
    s=b[3][-1,0]
    expected=2*(1-s)*(.25/(2*_TIME_FS**2))*np.exp(-.25/_TIME_FS*(2*_KB*300/_HBAR))
    np.testing.assert_allclose(delta[:,1,0],[expected,-expected],rtol=2e-5,atol=2e-8)


@pytest.mark.parametrize("ensemble,options,diagnostic",[
    ("pimd 2 300 300 100","2 0 path_integral cv_mean","interval 1"),
    ("pimd 2 300 300 100","1 0 path_integral cv_mean path_contraction 1.2","[0,1]"),
    ("pimd 2 300 300 100","1 0 path_integral cv_mean path_contraction nan","[0,1]"),
    ("pimd 2 300 300 100","1 0 path_integral unknown","coordinate_mean or cv_mean"),
    ("pimd 2 300 300 100","1 0","explicit path_integral"),
    ("pimd 2 300 320 100","1 0 path_integral coordinate_mean","constant-temperature"),
    ("pimd 2 300 300 100 eco 2500","1 0 path_integral coordinate_mean","Trotter"),
    ("pimd 2 300 300 100 0 100 1000","1 0 path_integral cv_mean","fixed-cell"),
    ("pimd 2 300 300 100","1 1 path_integral cv_mean","path_checkpoint"),
    ("pimd 2 300 300 100","1 1 path_integral cv_mean path_checkpoint 1","checkpoint"),
    ("nvt_bdp 300 300 100","1 0 path_integral coordinate_mean","ensemble pimd"),
])
def test_path_rejects_unsupported_inputs(tmp_path,ensemble,options,diagnostic):
    exe=os.environ.get('GPUMD_PLUMED_EXECUTABLE')
    if not exe: pytest.skip('requires a PLUMED-enabled GPU executable')
    (tmp_path/'model.xyz').write_text('2\nLattice="20 0 0 0 20 0 0 0 20" Properties=species:S:1:pos:R:3\nH 5 5 5\nH 6 5 5\n')
    (tmp_path/'lj.txt').write_text('lj 1 H\n0 1 3\n')
    (tmp_path/'graph.dat').write_text('d: DISTANCE ATOMS=1,2\n')
    (tmp_path/'run.in').write_text('potential lj.txt\nvelocity 300 seed 2413\ntime_step 0.25\nensemble '+ensemble+'\nplumed graph.dat '+options+'\nrun 2\n')
    result=subprocess.run([exe],cwd=tmp_path,capture_output=True,text=True)
    assert result.returncode!=0
    assert diagnostic in result.stderr+result.stdout


def test_path_restart_history(tmp_path):
    """Fork one stochastic two-bead checkpoint and compare alternate segment lengths."""
    import shutil

    executable = os.environ.get('GPUMD_PLUMED_EXECUTABLE')
    if not executable:
        pytest.skip('requires a PLUMED-enabled GPU executable')
    exe = str(Path(executable).resolve())
    first = tmp_path / 'initial'
    first.mkdir()
    (first / 'model.xyz').write_text(
        '2\nLattice="20 0 0 0 20 0 0 0 20" Properties=species:S:1:pos:R:3\n'
        'H 10 10 10\nH 11 10 10\n')
    (first / 'lj.txt').write_text('lj 1 H\n0 1 3\n')
    (first / 'graph.dat').write_text(
        'UNITS LENGTH=A TIME=fs ENERGY=eV\n'
        'a: DISTANCE ATOMS=1,2\nb: DISTANCE ATOMS=3,4\n'
        's: COMBINE ARG=a,b COEFFICIENTS=0.5,0.5 PERIODIC=NO\n'
        'bias: OPES_METAD ARG=s TEMP=300 PACE=2 SIGMA=0.1 FIXED_SIGMA '
        'BARRIER=0.4 FILE=KERNELS\nPRINT ARG=s,bias.bias FILE=CV STRIDE=1 FMT=%24.16e\n')

    def run(where, restart, length, ok=True):
        (where / 'run.in').write_text(
            'potential lj.txt\nvelocity 300 seed 7254\ntime_step 0.25\n'
            'ensemble pimd 2 300 300 100\n'
            f'plumed graph.dat 1 {restart} path_integral cv_mean path_contraction 0.5 '
            f'path_checkpoint 4\ndump_beads 4 1 1\ndump_thermo 1\nrun {length}\n')
        result = subprocess.run([exe], cwd=where, capture_output=True, text=True)
        assert (result.returncode == 0) == ok, (result.stdout + result.stderr)[-2500:]
        return result.stdout + result.stderr

    run(first, 0, 8)
    direct = tmp_path / 'direct'
    split = tmp_path / 'split'
    broken = tmp_path / 'broken'
    for d in (direct, split, broken):
        shutil.copytree(first, d)
    run(direct, 1, 12)
    run(split, 1, 4)
    run(split, 1, 8)
    for f in ('CV', 'KERNELS', 'thermo.out'):
        x = np.loadtxt(direct / f, ndmin=2)
        y = np.loadtxt(split / f, ndmin=2)
        assert x.shape == y.shape
        np.testing.assert_allclose(x, y, atol=1e-10, rtol=1e-10)
    time = np.loadtxt(split / 'CV')[:, 0]
    np.testing.assert_allclose(time, 0.25 * np.arange(21), atol=1e-8)
    for b in range(2):
        f = f'beads_dump_{b}.xyz'
        assert (direct / f).read_bytes() == (split / f).read_bytes()
    # A valid engine file paired with a different native history must be rejected.
    shutil.copyfile(direct / 'graph.dat.path.cpt', broken / 'graph.dat.path.cpt')
    assert 'mismatch' in run(broken, 1, 4, False)
    shutil.copyfile(first / 'graph.dat.path.cpt', broken / 'graph.dat.path.cpt')
    md = broken / 'graph.dat.path.md'
    md.write_bytes(md.read_bytes()[:-16])
    assert 'checkpoint' in run(broken, 1, 4, False)
