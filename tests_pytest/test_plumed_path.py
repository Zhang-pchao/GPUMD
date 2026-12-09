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


def _run(exe, directory, p, lam, k0, k1, centroid=False, opposite=False, ensemble=None, volume=False, cell="20 0 0 0 20 0 0 0 20", atoms=None):
    directory.mkdir()
    (directory / 'model.xyz').write_text(
        f'2\nLattice="{cell}" pbc="T T T" '
        'Properties=species:S:1:pos:R:3:mass:R:1\n'+(atoms or 'H 19.8 5 5 1\nH 0.6 5.2 5.3 1\n'))
    (directory / 'lj.txt').write_text('lj 1 H\n0 1 3\n')
    ens = f'ensemble pimd {p} 300 300 100\n'
    mode = 'coordinate_mean' if centroid else f'cv_mean path_contraction {lam}'
    (directory / 'run.in').write_text(
        'potential lj.txt\nvelocity 300 seed 5864\ntime_step 0.25\n'+ens+'run 80\n'
        +(ens if ensemble is None else 'ensemble '+ensemble+'\n')+'plumed graph.dat 1 0 path_integral '+mode+
        '\ndump_thermo 1\ndump_beads 1 1 1\nrun 1\n')
    copies = 1 if centroid else p
    graph = ['UNITS LENGTH=A TIME=fs ENERGY=eV']
    for b in range(copies):
        graph.append(f'd{b}: DISTANCE ATOMS={2*b+1},{2*b+2}'+(' COMPONENTS' if opposite else ''))
    graph += ['s: COMBINE ARG='+','.join('d'+str(b)+('.x' if opposite else '') for b in range(copies))
              +' COEFFICIENTS='+(','.join([str(1/copies)]*copies) if not opposite else '0.5,-0.5')+' PERIODIC=NO',
              f'b: MOVINGRESTRAINT ARG=s STEP0=0 AT0={int(opposite)} KAPPA0={k0} STEP1=1 AT1={int(opposite)} KAPPA1={k1}',
              'PRINT ARG=s,b.bias FILE=CV STRIDE=1 FMT=%24.16e']
    if volume:
        graph += ['v: VOLUME', f'bv: MOVINGRESTRAINT ARG=v STEP0=0 AT0=7999 KAPPA0=0 STEP1=1 AT1=7999 KAPPA1={0.001*k1}']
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


@pytest.mark.parametrize('ens', ['pimd 2 300 300 100', 'pimd 2 300 300 100 eco 3500',
                                 'rpmd 2', 'trpmd 2', 'pimd_scr 2 300 300 100 0 100 1000',
                                 'pimd 2 300 300 100 0 100 1000',
  'pimd_scr 2 300 300 100 0 0 0 100 110 120 1000',
  'pimd_scr 2 300 300 100 0 0 0 0 0 0 100 110 120 90 80 70 1000'])
def test_path_restart_history(tmp_path,ens):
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

    def run(where, restart, length, ok=True, mode=None):
        selected = ens if mode is None else mode
        (where / 'run.in').write_text(
            'potential lj.txt\nvelocity 300 seed 7254\ntime_step 0.25\n'
            + ('ensemble pimd 2 300 300 100\nrun 2\n' if selected.startswith(('rpmd','trpmd')) else '')
            + f'ensemble {selected}\n'
            f'plumed graph.dat 1 {restart} path_integral cv_mean path_contraction 0.5 '
            f'path_checkpoint 4\ndump_beads 1 1 1\ndump_thermo 1\nrun {length}\n')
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
    run(split, 1, 5)
    run(split, 1, 7)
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
    # The same PLUMED state and topology cannot be replayed under a different propagator.
    incompatible = {
        'pimd 2 300 300 100': 'pimd 2 300 300 100 eco 3500',
        'pimd 2 300 300 100 eco 3500': 'pimd 2 300 300 100 eco 3200',
        'rpmd 2': 'trpmd 2', 'trpmd 2': 'rpmd 2',
        'pimd_scr 2 300 300 100 0 100 1000': 'pimd_scr 2 300 300 100 0 200 1000',
        'pimd 2 300 300 100 0 100 1000': 'pimd_scr 2 300 300 100 0 100 1000',
    }
    assert 'mismatch' in run(broken, 1, 4, False, incompatible.get(ens,ens.replace('110','112')))
    # A valid engine file paired with a different native history must be rejected.
    shutil.copyfile(direct / 'graph.dat.path.cpt', broken / 'graph.dat.path.cpt')
    assert 'mismatch' in run(broken, 1, 4, False)
    shutil.copyfile(first / 'graph.dat.path.cpt', broken / 'graph.dat.path.cpt')
    md = broken / 'graph.dat.path.md'
    md.write_bytes(md.read_bytes()[:-16])
    assert 'checkpoint' in run(broken, 1, 4, False)

@pytest.mark.parametrize('p,lam', [(2,0.), (4,.5), (2,1.)])
@pytest.mark.parametrize('family', ['eco','rpmd','trpmd'])
def test_path_ensemble_kick(tmp_path, family, p, lam):
    exe = os.environ.get('GPUMD_PLUMED_EXECUTABLE')
    if not exe: pytest.skip('requires a PLUMED-enabled GPU executable')
    ens = f'pimd {p} 300 300 100 eco 3500' if family=='eco' else f'{family} {p}'
    z = _run(exe,tmp_path/'zero',p,lam,0,0,ensemble=ens)
    a = _run(exe,tmp_path/'load',p,lam,0,2,ensemble=ens)
    np.testing.assert_array_equal(z[0],a[0])
    r=z[0]; h=1e-5; load=np.empty_like(r)
    for i in np.ndindex(r.shape):
        x=r.copy(); x[i]+=h; plus=_field(x,lam,2)[1]; x[i]-=2*h
        load[i]=-p*(plus-_field(x,lam,2)[1])/(2*h)
    np.testing.assert_allclose(a[3][-1],_field(r,lam,2),atol=2e-6)
    delta=(a[1]-z[1])*2*_TIME_FS**2/.25
    if family=='eco':
        # The optimized internal frequencies leave the centroid thermostat unchanged.
        np.testing.assert_allclose(delta.mean(0),load.mean(0)*np.exp(-.5/100),atol=3e-5)
    else:
        damping=np.ones(p) if family=='rpmd' else np.exp(-.25/_TIME_FS*p*_KB*300/_HBAR*np.sin(np.pi*np.arange(p)/p))
        impulse=np.fft.ifft(np.fft.fft(load,axis=0)*damping[:,None,None],axis=0).real
        np.testing.assert_allclose(delta,impulse,atol=3e-5)


@pytest.mark.parametrize('lam',[0.,.5,1.])
def test_isotropic_centroid_strain(tmp_path,lam):
    exe=os.environ.get('GPUMD_PLUMED_EXECUTABLE')
    if not exe: pytest.skip('requires a PLUMED-enabled GPU executable')
    p=4
    fixed=_run(exe,tmp_path/'fixed',p,lam,0,0)
    ens=f'pimd {p} 300 300 100 0 10 20'
    zero=_run(exe,tmp_path/'zero',p,lam,0,0,ensemble=ens,volume=True)
    load=_run(exe,tmp_path/'load',p,lam,0,2,ensemble=ens,volume=True)
    # Both cells evolve from identical physical configurations at step 1.
    r=fixed[0];dx=r-r[:1];dx-=20*np.rint(dx/20);c=r[:1]+dx.mean(0)
    def energy(e):
        L=20*(1+e); q=c*(1+e)+lam*(dx-dx.mean(0))
        d=q[:,1]-q[:,0];d-=L*np.rint(d/L)
        return np.linalg.norm(d,axis=1).mean()**2+.001*(L**3-7999)**2
    h=1e-6; pressure=-(energy(h)-energy(-h))/(2*h*3*20**3)
    # GPUMD writes the post-rescaling cell in thermo.out in angstroms.
    measured=(load[4][9]-zero[4][9])/20 * (3*20*10)/160.2177
    np.testing.assert_allclose(measured,pressure,rtol=3e-5,atol=2e-9)

@pytest.mark.parametrize('ens', ['pimd 4 300 300 100 eco 3500', 'rpmd 4', 'trpmd 4',
                                 'pimd_scr 4 300 300 100 0 100 1000', 'pimd 4 300 350 100',
  'pimd_scr 4 300 300 100 0 0 0 100 110 120 1000',
  'pimd_scr 4 300 300 100 0 0 0 0 0 0 100 110 120 90 80 70 1000'])
def test_zero_bias_matches_native(tmp_path,ens):
    exe=os.environ.get('GPUMD_PLUMED_EXECUTABLE')
    if not exe: pytest.skip('requires a PLUMED-enabled GPU executable')
    import shutil
    _run(exe,tmp_path/'inputs',4,.5,0,0,ensemble=ens)
    for arm in ['native','coupled']:
        d=tmp_path/arm;d.mkdir()
        for f in ['lj.txt','model.xyz','graph.dat']:
            shutil.copyfile(tmp_path/'inputs'/f,d/f)
        s=(tmp_path/'inputs/run.in').read_text().replace('run 1\n','run 32\n')
        if arm=='native': s='\n'.join(l for l in s.splitlines() if not l.startswith('plumed '))+'\n'
        (d/'run.in').write_text(s)
        subprocess.run([exe],cwd=d,check=True,capture_output=True)
    for f in ['thermo.out']+[f'beads_dump_{b}.xyz' for b in range(4)]:
        assert (tmp_path/'native'/f).read_bytes()==(tmp_path/'coupled'/f).read_bytes()


def test_rpmd_restrained_energy_refinement(tmp_path):
    exe=os.environ.get('GPUMD_PLUMED_EXECUTABLE')
    if not exe: pytest.skip('requires a PLUMED-enabled GPU executable')
    errors=[]
    for n,dt in enumerate([.5,.125]):
        d=tmp_path/str(n);_run(exe,d,4,.5,2,2,ensemble='rpmd 4')
        s=(d/'run.in').read_text().replace('ensemble rpmd',f'time_step {dt}\nensemble rpmd')
        (d/'run.in').write_text(s.replace('run 1\n',f'run {int(10/dt)}\n'))
        for f in [*d.glob('beads_dump*.xyz'),d/'CV',d/'thermo.out']:f.unlink()
        subprocess.run([exe],cwd=d,check=True,capture_output=True)
        xyz=[]
        for b in range(4):
            rows=(d/f'beads_dump_{b}.xyz').read_text().splitlines()
            xyz.append([[[float(v) for v in row.split()[1:7]] for row in rows[j+2:j+4]]
                        for j in range(0,len(rows),4)])
        a=np.array(xyz); dr=a[:,:,:,:3]-np.roll(a[:,:,:,:3],1,axis=0);dr-=20*np.rint(dr/20)
        kin=(a[:,:,:,3:]*_TIME_FS)**2; spring=(4*_KB*300/_HBAR)**2*dr**2
        energy=.5*(kin+spring).sum(axis=(2,3)).mean(0)+np.loadtxt(d/'CV')[1:,2]
        errors.append(np.ptp(energy))
    assert errors[1] < .25*errors[0], errors


def test_scr_pressure_noise(tmp_path):
    # Ideal gas, B=0: the native update gives a known conditional Gaussian volume scale.
    exe=os.environ.get('GPUMD_PLUMED_EXECUTABLE')
    if not exe: pytest.skip('requires a PLUMED-enabled GPU executable')
    d=tmp_path/'scr'
    _run(exe,d,4,.5,0,0,ensemble='pimd_scr 4 300 300 100 0 100 1000')
    s=(d/'run.in').read_text().replace('run 1\n','run 2048\n').replace('dump_beads 1 1 1\n','')
    (d/'run.in').write_text(s);(d/'thermo.out').unlink()
    subprocess.run([exe],cwd=d,check=True,capture_output=True)
    th=np.loadtxt(d/'thermo.out'); L=th[:,9];prev=np.r_[20,L[:-1]];vol=prev**3
    g=160.2177/(3*100*1000); kbt=_KB*300
    z=(L/prev-1-g*2*kbt/vol)/np.sqrt(2*g*kbt/(3*vol))
    assert abs(np.mean(z))<.1 and abs(np.var(z)-1)<.15

@pytest.mark.parametrize('triclinic', [False, True])
@pytest.mark.parametrize('lam', [0., .5, 1.])
def test_path_tensor_strain(tmp_path, triclinic, lam):
    """Differentiate a periodic bond and a volume restraint under centroid strain."""
    exe = os.environ.get('GPUMD_PLUMED_EXECUTABLE')
    if not exe:
        pytest.skip('requires a PLUMED-enabled GPU executable')
    cell = '20 0 0 2 20 0 -1 3 20' if triclinic else '20 0 0 0 20 0 0 0 20'
    h0 = np.fromstring(cell, sep=' ').reshape(3, 3).T
    n = 6 if triclinic else 3
    params = ' '.join(['0']*n + ['10']*n + ['20'])
    ens = 'pimd 4 300 300 100 '+params
    fixed = _run(exe, tmp_path/'fixed', 4, lam, 0, 0, cell=cell)
    zero = _run(exe, tmp_path/'zero', 4, lam, 0, 0, ensemble=ens, volume=True, cell=cell)
    loaded = _run(exe, tmp_path/'loaded', 4, lam, 0, 2, ensemble=ens, volume=True, cell=cell)
    delta = fixed[0]-fixed[0][:1]
    def mic(r, h):
        s = r @ np.linalg.inv(h).T
        return (s-np.rint(s)) @ h.T
    u = mic(delta, h0)
    c = fixed[0][:1] + u.mean(0)
    def energy(strain):
        h = (np.eye(3)+strain) @ h0
        q = c @ (np.eye(3)+strain).T + lam*(u-u.mean(0))
        d = mic(q[:,1]-q[:,0], h)
        return np.linalg.norm(d, axis=1).mean()**2 + .001*(np.linalg.det(h)-7999)**2
    measured = (loaded[4][9:]-zero[4][9:]).reshape(3,3).T @ np.linalg.inv(h0)
    measured *= 3*20*10/160.2177
    for i,j in [(0,0),(1,1),(2,2),(0,1),(0,2),(1,2)][:n]:
        diff = np.zeros((3,3))
        diff[i,j] = diff[j,i] = 1e-6 if i==j else 0.5e-6
        fd = -(energy(diff)-energy(-diff))/(2e-6*np.linalg.det(h0))
        np.testing.assert_allclose(measured[i,j], fd, rtol=1e-4, atol=2e-9)

@pytest.mark.parametrize('eco', ['', ' eco 3500'])
def test_interrupted_temperature_ramp(tmp_path, eco):
    """Restore the penultimate checkpoint of a declared 12-step ramp."""
    import shutil
    exe = os.environ.get('GPUMD_PLUMED_EXECUTABLE')
    if not exe:
        pytest.skip('requires a PLUMED-enabled GPU executable')
    d=tmp_path/'full'
    d.mkdir()
    (d/'model.xyz').write_text('2\nLattice="20 0 0 1 20 0 0 1 20" Properties=species:S:1:pos:R:3\nH 3 3 3\nH 4 4 4\n')
    (d/'lj.txt').write_text('lj 1 H\n0 1 3\n')
    (d/'graph.dat').write_text('UNITS LENGTH=A TIME=fs ENERGY=eV\nd: DISTANCE ATOMS=1,2\nb: RESTRAINT ARG=d AT=1 KAPPA=2\nPRINT ARG=d,b.bias FILE=CV STRIDE=1 FMT=%24.16e\n')
    inp=('potential lj.txt\nvelocity 300 seed 27\ntime_step 0.25\nensemble pimd 4 280 340 100'+eco+
         '\nplumed graph.dat 1 0 path_integral coordinate_mean path_checkpoint 4\ndump_beads 1 1 1\ndump_thermo 1\nrun 12\n')
    (d/'run.in').write_text(inp)
    subprocess.run([exe], cwd=d, capture_output=True, check=True)
    th=np.loadtxt(d/'thermo.out')
    np.testing.assert_allclose(th[:,0],280+5*np.arange(12))
    r=tmp_path/'resume'
    shutil.copytree(d,r)
    for old,new in [('graph.dat.path.md.prev','graph.dat.path.md'),('graph.dat.path_prev.cpt','graph.dat.path.cpt')]:
        shutil.copyfile(r/old,r/new)
    (r/'run.in').write_text(inp.replace('1 0 path','1 1 path').replace('run 12','run 4'))
    out=subprocess.run([exe],cwd=r,capture_output=True,text=True)
    assert out.returncode==0, (out.stdout+out.stderr)[-2000:]
    np.testing.assert_allclose(np.loadtxt(r/'thermo.out')[-4:],th[-4:],atol=1e-10,rtol=1e-10)
    np.testing.assert_allclose(np.loadtxt(r/'CV'),np.loadtxt(d/'CV'),atol=1e-10,rtol=1e-10)
    for b in range(4):
        f=f'beads_dump_{b}.xyz'
        assert (r/f).read_bytes().splitlines()[-16:]==(d/f).read_bytes().splitlines()[-16:]

def test_parallel_nep_beads_from_checkpoint(tmp_path):
    """Compare one device and the allocation on a common, non-collapsed ring."""
    import shutil
    from conftest import MODELS_DIR, STRUCTURES_DIR
    dev=os.environ.get('CUDA_VISIBLE_DEVICES','').split(',')
    exe=os.environ.get('GPUMD_PLUMED_EXECUTABLE')
    if not exe or len(dev)<2:
        pytest.skip('requires at least two allocated GPUs and a PLUMED-enabled executable')
    source=tmp_path/'source'
    source.mkdir()
    shutil.copy(STRUCTURES_DIR/'C-nat16-rattled.xyz',source/'model.xyz')
    shutil.copy(MODELS_DIR/'nep_C.txt',source/'nep.txt')
    (source/'graph.dat').write_text('UNITS LENGTH=A ENERGY=eV TIME=fs\nd: DISTANCE ATOMS=1,2\nb: RESTRAINT ARG=d AT=1 KAPPA=0.5\nPRINT ARG=d,b.bias FILE=CV STRIDE=1 FMT=%24.16e\n')
    inp=('potential nep.txt\nvelocity 300 seed 241\nensemble pimd 6 300 300 100\n'
         'time_step 0.1\nplumed graph.dat 1 0 path_integral coordinate_mean path_checkpoint 4\n'
         'dump_beads 1 1 1\ndump_thermo 1\nrun 12\n')
    def run(d,deck,ids):
        (d/'run.in').write_text(deck)
        result=subprocess.run([exe],cwd=d,env=dict(os.environ,CUDA_VISIBLE_DEVICES=','.join(ids)),
                              capture_output=True,text=True)
        assert result.returncode==0, (result.stdout+result.stderr)[-2500:]
    run(source,inp,dev[:1])
    restarted=inp.replace('1 0 path','1 1 path').replace('run 12','run 3')
    for arm,ids in [('serial',dev[:1]),('parallel',dev)]:
        d=tmp_path/arm
        shutil.copytree(source,d)
        run(d,restarted if arm=='serial' else restarted.replace('potential nep.txt','potential nep.txt beads'),ids)
    for f in ['CV','thermo.out']:
        np.testing.assert_allclose(np.loadtxt(tmp_path/'serial'/f),np.loadtxt(tmp_path/'parallel'/f),atol=3e-5,rtol=2e-5)
    for b in range(6):
        def fields(arm):
            rows=(tmp_path/arm/f'beads_dump_{b}.xyz').read_text().splitlines()
            n=int(rows[0])
            return np.array([[float(v) for v in l.split()[1:]] for j,l in enumerate(rows) if j%(n+2)>=2])
        np.testing.assert_allclose(fields('serial'),fields('parallel'),atol=3e-5,rtol=2e-5)

@pytest.mark.parametrize('angle,shift', [(0.0, (0,0,0)), (.46,(3.2,-4.1,1.7))])
def test_skew_path_image_invariance(tmp_path, angle, shift):
    """Compare the public CV with a lattice-coordinate reference in a rotated cell."""
    exe=os.environ.get('GPUMD_PLUMED_EXECUTABLE')
    if not exe:
        pytest.skip('requires a PLUMED-enabled GPU executable')
    rot=np.array([[np.cos(angle),-np.sin(angle),0],[np.sin(angle),np.cos(angle),0],[0,0,1]])
    cell=np.array([[20.,0,0],[2,20,0],[-1,3,20]]) @ rot.T
    xyz=(np.array([[.99,.25,.25],[.03,.26,.265]]) @ cell)+shift
    atoms=''.join('H '+' '.join(str(v) for v in r)+' 1\n' for r in xyz)
    r,_,_,cv,_=_run(exe,tmp_path/'run',4,.5,0,2,cell=' '.join(map(str,cell.flat)),atoms=atoms)
    def mic(x):
        s=x @ np.linalg.inv(cell)
        return (s-np.rint(s)) @ cell
    u=mic(r-r[:1]);c=r[:1]+u.mean(0)
    q=c+.5*(u-u.mean(0))
    d=np.linalg.norm(mic(q[:,1]-q[:,0]),axis=1).mean()
    np.testing.assert_allclose(cv[-1],[d,d*d],atol=3e-6,rtol=3e-6)

def test_open_box_path_pressure_rejected(tmp_path):
    exe=os.environ.get('GPUMD_PLUMED_EXECUTABLE')
    if not exe:
        pytest.skip('requires a PLUMED-enabled executable')
    (tmp_path/'model.xyz').write_text('2\nLattice="20 0 0 0 20 0 0 0 20" pbc="F F F" Properties=species:S:1:pos:R:3\nH 3 3 3\nH 4 4 4\n')
    (tmp_path/'lj.txt').write_text('lj 1 H\n0 1 3\n')
    (tmp_path/'graph.dat').write_text('d: DISTANCE ATOMS=1,2 NOPBC\n')
    (tmp_path/'run.in').write_text('potential lj.txt\nvelocity 300 seed 27\ntime_step 0.25\nensemble pimd 4 300 300 100 0 0 0 100 100 100 20\nplumed graph.dat 1 0 path_integral coordinate_mean\nrun 1\n')
    result=subprocess.run([exe],cwd=tmp_path,capture_output=True,text=True)
    assert result.returncode!=0 and 'fully periodic' in result.stdout+result.stderr
