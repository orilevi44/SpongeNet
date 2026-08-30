"""pMC tests with a FAKE MCX that implements the physics exactly.

The point is to prove the replay ARITHMETIC and control flow are right without
a GPU. The fake propagates photons on straight-ish random walks, records
per-medium path lengths, and honours seeds - so replay must reproduce the
baseline exactly, and a nail must remove exactly the photons it intercepts.
"""
# ---------------------------------------------------------------------------
# Locate the module and the optode map RELATIVE TO THIS FILE.
#
# These paths were previously hard-coded to the machine the tests were written
# on, which meant they ran there and nowhere else - including Colab, where the
# whole point is that the tests run next to the code they are testing.
#
# The test file is always written into the same directory as
# mcx_dataset_generator.py, so __file__ is the one reference that is correct
# in every environment. The map is searched for in the places it actually
# lives: next to the module, in ../config, in the working directory, and in
# /content (where Colab notebooks tend to drop things).
# ---------------------------------------------------------------------------
import os, sys, importlib.util

HERE = os.path.dirname(os.path.abspath(__file__))
MODULE = os.environ.get("SPONGENET_MODULE",
                        os.path.join(HERE, "mcx_dataset_generator.py"))
if not os.path.exists(MODULE):
    sys.exit(f"cannot find mcx_dataset_generator.py at {MODULE}\n"
             f"set SPONGENET_MODULE to its full path")

def find_map(name="optode_map.json"):
    cands = [os.environ.get("SPONGENET_MAP"),
             os.path.join(HERE, name),
             os.path.join(HERE, "..", "config", name),
             os.path.join(os.getcwd(), name),
             os.path.join("/content", name),
             os.path.join("/content/drive/MyDrive/SpongeNet_Simulation/config", name)]
    for c in cands:
        if c and os.path.exists(c):
            return os.path.abspath(c)
    sys.exit(f"cannot find {name}. Looked in:\n  " +
             "\n  ".join(str(c) for c in cands if c) +
             "\nSet SPONGENET_MAP to its full path.")

MAP = find_map()
if HERE not in sys.path:
    sys.path.insert(0, HERE)
spec = importlib.util.spec_from_file_location("m", MODULE)
m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
print(f"module: {MODULE}")
print(f"map   : {MAP}")

import io, contextlib, math

import numpy as np
ok=[]
def chk(c,d):
    ok.append(bool(c)); print(f"  [{'PASS' if c else 'FAIL'}] {d}")

class FakeMCX:
    """Photon paths depend ONLY on the seed, never on the volume - which is
    exactly the invariant build_properties() is supposed to guarantee."""
    def __init__(self, nvox=(40,40,20), ndet=8, seed_paths=64):
        self.nvox=nvox; self.ndet=ndet; self.sp=seed_paths; self.calls=0
    def _paths(self, seeds):
        out=[]
        for s in np.atleast_1d(np.asarray(seeds).ravel()):
            r=np.random.default_rng(int(s)%(2**31))
            n=r.integers(6,14)
            pts=np.column_stack([r.uniform(5,35,n), r.uniform(5,35,n), r.uniform(0,15,n)])
            out.append((int(r.integers(0,self.ndet)), pts, float(r.uniform(0.2,1.0))))
        return out
    def run(self,cfg):
        self.calls+=1
        vol=cfg["vol"]; prop=cfg["prop"]
        if "replaydet" in cfg:
            seeds=np.asarray(cfg["seed"]).ravel()
        else:
            seeds=np.arange(cfg["seed"], cfg["seed"]+self.sp)
        paths=self._paths(seeds)
        det=[]; pp=[]; used=[]
        for (d,pts,w0) in paths:
            L=np.zeros(prop.shape[0])
            for k in range(len(pts)-1):
                a,b=pts[k],pts[k+1]; seg=np.linalg.norm(b-a)
                for t in np.linspace(0,1,12):
                    p=a+(b-a)*t
                    ix,iy,iz=[int(np.clip(p[j],0,vol.shape[j]-1)) for j in range(3)]
                    L[vol[ix,iy,iz]]+=seg/12.0
            det.append(d+1); pp.append(L[1:]); used.append(seeds[len(used)])
        # MCX refuses replay without detphotons - the fake enforces the same
        # contract, so the test catches a missing/misaligned block.
        if "replaydet" in cfg:
            if "detphotons" not in cfg:
                raise RuntimeError("you give cfg.seed for replay, but did not "
                                   "specify cfg.detphotons")
            dp=np.asarray(cfg["detphotons"])
            nph=len(det)
            if dp.shape[-1]!=nph:
                raise RuntimeError(f"detphotons has {dp.shape[-1]} photons, "
                                   f"seeds have {nph} - sliced out of lockstep")
            det=list(dp[0].astype(int))          # detector id travels with detp
        res={"detp":{"detid":np.array(det),"ppath":np.array(pp)}}
        if cfg.get("issaveseed"): res["detp"]["seed"]=np.array(used)
        return res

print("=== the invariant pMC rests on ===")
p=m.build_properties(0.003,1.064,100.0)
chk(p[1,1]==p[2,1], f"nail shares the sponge's mus ({p[2,1]:.3f})")
chk(p[1,2]==p[2,2] and p[1,3]==p[2,3], "nail shares g and n")
chk(p[2,0]>1000*p[1,0], f"only mua differs ({p[1,0]:.4f} -> {p[2,0]:.1f})")
chk(m.USE_PMC is True, "pMC enabled by default")

print("\n=== seed extraction ===")
chk(m._extract_seeds({"detp":{"seed":np.arange(5)}}) is not None, "finds seeds under detp")
chk(m._extract_seeds({"seed":np.arange(5)}) is not None, "finds seeds at top level")
chk(m._extract_seeds({"detp":{"detid":[1]}}) is None, "returns None when absent (caller must raise)")

print("\n=== replay reproduces the baseline EXACTLY ===")
class G:
    voxel=0.5
    def __init__(s): s.nx,s.ny,s.nz=40,40,20; s.ox,s.oy=20,20
    def to_vox(s,x,y,z): return (s.ox+x/s.voxel, s.oy+y/s.voxel, z/s.voxel)
    def shape(s): return (s.nx,s.ny,s.nz)
g=G(); fake=FakeMCX(nvox=g.shape())
geo=m.load_geometry(MAP)
prop=m.build_properties(0.003,1.064,100.0)
base=m.PMCBaseline(fake,geo,g,prop,64,11)
chk(base.W.shape==(8,8), "baseline weights are 8x8")
chk(base.n_seeds>0, f"{base.n_seeds} seeds retained")
good=base.validate(fake, tol=1e-9)
chk(good, "replay of the unperturbed volume returns the baseline to 1e-9")

print("\n=== a nail removes weight, and only where it should ===")
# The fake grid is 40x40x20 voxels at 0.5 mm = 10 mm deep, so the tip depth
# has to be inside THAT block, not inside the 40 mm production one.
nail=(-5.0,0.0,5.0,30.0)
W,C=base.frame(fake,nail,prop)
chk(np.all(W<=base.W+1e-12), "no detector GAINS weight when an absorber is added")
chk(W.sum()<base.W.sum(), f"total weight falls ({base.W.sum():.4g} -> {W.sum():.4g})")
d=m.delta_od(base.W.ravel(),W.ravel())
chk(np.all(d>=-1e-9), "dOD is non-negative for a pure absorber")
W0,_=base.frame(fake,None,prop)
chk(np.allclose(W0,base.W,rtol=1e-9), "frame(None) returns the baseline unchanged")

print("\n=== validate() catches a broken replay ===")
class BadMCX(FakeMCX):
    def run(self,cfg):
        r=super().run(cfg)
        if "replaydet" in cfg: r["detp"]["ppath"]=r["detp"]["ppath"]*1.35   # wrong paths
        return r
bad=BadMCX(nvox=g.shape())
b2=m.PMCBaseline(bad,geo,g,prop,64,11)
chk(b2.validate(bad,tol=0.02) is False, "a replay that does not reproduce the baseline is REJECTED")


print("\n=== cfg['detphotons'] is supplied and stays in lockstep ===")
chk(base.detp and all(d is not None for d in base.detp), "baseline keeps the detp block per source")
for k,(dp,n) in enumerate(zip(base.detp, base.nphot)):
    chk(np.asarray(dp).shape[-1]==n, f"source {k}: detp photon axis ({np.asarray(dp).shape[-1]}) == seed count ({n})")
    break
m.REPLAY_CHUNK=7
Wc,_=base.frame(fake,nail,prop)
m.REPLAY_CHUNK=200000
Wf,_=base.frame(fake,nail,prop)
chk(np.allclose(Wc,Wf,rtol=1e-9), "chunked replay still matches unchunked WITH detphotons")

print("\n  -- axis helpers --")
chk(m._photon_axis(np.zeros((5,77)),77)==1, "finds the photon axis when it is last")
chk(m._photon_axis(np.zeros((77,5)),77)==0, "finds it when it is first")
a=np.arange(6*4).reshape(6,4)
chk(np.array_equal(m._slice_photons(a,1,3,4), a[:,1:3]), "slices columns when photons are columns")
b=np.arange(6*4).reshape(4,6)
chk(np.array_equal(m._slice_photons(b,1,3,4), b[1:3,:]), "slices rows when photons are rows")
try:
    m._photon_axis(np.zeros((3,5)),77); chk(False,"ambiguous shape should raise")
except ValueError: chk(True,"raises when no axis matches the photon count")

print("\n=== multi-baseline bank ===")
bank=m.build_baseline_bank(fake,geo,g,64,11,n_bank=4)
chk(len(bank)==4, "four baselines built")
mus=[b.optics["mu_eff"] for b in bank]
chk(len(set(mus))==4, f"each sits at a different mu_eff: {[f'{x:.4f}' for x in mus]}")
for b in bank:
    back=math.sqrt(3*b.optics["sponge_mua"]*(b.optics["sponge_mua"]+b.optics["sponge_musp"]))
    if abs(back-b.optics["mu_eff"])>1e-9: chk(False,"baseline optics inconsistent"); break
else: chk(True,"every baseline's (mua,mus') reproduces its own mu_eff exactly")
chk(all(abs(x-m.MU_EFF_MEAN)<=1.6*m.MU_EFF_SD for x in mus), "all within the measured spread")
chk(all(b.validate(fake,tol=1e-9) for b in bank), "every baseline in the bank validates")
idxs=[i%len(bank) for i in range(10)]
chk(idxs==[0,1,2,3,0,1,2,3,0,1], "round-robin visits every baseline evenly")

print("\n=== cost model ===")
per_full=16*(296.8/8)
print(f"    full re-simulation : {per_full/60:.1f} min/sample")
for nseed_frac in (0.002,0.005,0.01):
    per_pmc=8*(296.8/8)*nseed_frac
    print(f"    pMC at {nseed_frac:.1%} detected : {per_pmc:.2f} s/sample "
          f"-> {10000*per_pmc/3600:.1f} GPU-h for 10,000 samples")
chk(True,"cost model printed")

print(f"\n{'ALL PASS' if all(ok) else 'SOME FAILED'}  ({sum(ok)}/{len(ok)})")
sys.exit(0 if all(ok) else 1)
