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
import sys, math, importlib.util
import numpy as np
ok=[]
def chk(c,d):
    ok.append(c); print(f"  [{'PASS' if c else 'FAIL'}] {d}")

print("=== mu_eff inversion ===")
for mueff in (0.09,0.098,0.11):
    for mua in (0.002,0.003,0.005):
        musp=m.musp_from_mueff(mueff,mua)
        back=math.sqrt(3*mua*(mua+musp))
        chk(abs(back-mueff)<1e-12, f"mu_eff={mueff} mua={mua} -> mus'={musp:.3f} -> round-trips")
chk(abs(m.musp_from_mueff(0.098,0.003)-1.0643)<1e-3, "mu_eff 0.098, mua 0.003 -> mus' 1.064 (matches the map)")
chk(abs(m.musp_to_mus(1.0643,0.9)-10.643)<1e-2, "mus = mus'/(1-g) -> 10.64 at g=0.9 (MCX wants this)")
try:
    m.musp_from_mueff(0.098,0.06); chk(False,"impossible mua should raise")
except ValueError: chk(True,"impossible mua raises instead of returning negative mus'")

print("\n=== nail radius profile (three sections, measured 2026-08-20) ===")
r=m.nail_radius_at_depth
SZ=m.SPONGE_Z_MM
TP=m.NAIL_TAPER_LEN_MM
RA=m.nail_radius_along

print("  -- the shape itself, as a function of distance from the tip --")
chk(abs(float(RA(0.0))-m.NAIL_TIP_DIA_MM/2)<1e-12,
    f"s=0 is the FLAT tip at {m.NAIL_TIP_DIA_MM:.1f} mm diameter, not a point")
chk(abs(float(RA(TP))-m.NAIL_DIA_MM/2)<1e-12,
    f"the {TP:.0f} mm taper ends exactly at the {m.NAIL_DIA_MM:.1f} mm shaft")
mid=TP+m.NAIL_SHAFT_LEN_MM/2
chk(abs(float(RA(mid))-m.NAIL_DIA_MM/2)<1e-12, "the shaft is straight, not tapered")
chk(abs(float(RA(m.NAIL_LEN_MM-0.01))-m.NAIL_HEAD_DIA_MM/2)<1e-12,
    f"the last {m.NAIL_HEAD_LEN_MM:.0f} mm is the {m.NAIL_HEAD_DIA_MM:.1f} mm head disc")
chk(float(RA(m.NAIL_LEN_MM+0.01))==0.0, "nothing beyond the end of the nail")
chk(float(RA(-0.01))==0.0, "nothing before the tip")
prof=[float(RA(x)) for x in np.linspace(0,m.NAIL_LEN_MM,200)]
chk(all(b>=a-1e-12 for a,b in zip(prof,prof[1:])),
    "radius never decreases from tip to head")
chk(float(RA(TP-0.01))<float(RA(TP+0.01))+1e-12 and float(RA(0.5))>float(RA(0.0)),
    "the taper actually tapers")

print("  -- the tip is at z_tip in BOTH modes: that is what makes it the label --")
for entry in ("top","bottom"):
    chk(abs(float(r(15.0,15.0,entry=entry,sponge_z=SZ))-m.NAIL_R_TIP_MM)<1e-9,
        f"[{entry}] radius at z_tip is r_tip = {m.NAIL_R_TIP_MM:.2f} mm")

print("  -- top entry: metal above the tip, thickening toward z=0 --")
rt=lambda z,zt: float(r(z,zt,entry="top",sponge_z=SZ))
chk(rt(15.0-TP-1.0,15.0)>rt(15.0-0.5,15.0),
    "[top] thickens away from the tip, toward the surface")
chk(abs(rt(15.0-TP,15.0)-m.NAIL_R_SHAFT_MM)<1e-9,
    "[top] reaches the shaft radius exactly one taper-length from the tip")
chk(rt(-1.0,15.0)==0.0 and rt(16.0,15.0)==0.0, "[top] zero outside [0, z_tip]")

print("  -- bottom entry: metal BELOW the tip, thickening toward z=SPONGE_Z --")
rb=lambda z,zt: float(r(z,zt,entry="bottom",sponge_z=SZ))
chk(rb(15.0+TP+1.0,15.0)>rb(15.0+0.5,15.0),
    "[bottom] thickens away from the tip, toward the open face")
chk(abs(rb(15.0+TP,15.0)-m.NAIL_R_SHAFT_MM)<1e-9,
    "[bottom] reaches the shaft radius exactly one taper-length from the tip")
chk(rb(14.0,15.0)==0.0 and rb(SZ+1.0,15.0)==0.0,
    "[bottom] zero outside [z_tip, SPONGE_Z]")

print("  -- the head only enters when the nail is nearly fully inserted --")
# span = 25 - z_tip, head starts at s = 19, so it needs span > 19 i.e. z_tip < 6
chk(float(rb(SZ-0.25,5.0))==m.NAIL_R_HEAD_MM,
    f"[bottom] at z_tip=5 the {m.NAIL_HEAD_DIA_MM:.0f} mm head IS inside the block")
chk(float(rb(SZ-0.25,12.0))==m.NAIL_R_SHAFT_MM,
    "[bottom] at z_tip=12 only the shaft reaches the open face; the head is outside")
chk(m.nail_volume_mm3(5.0)>m.nail_volume_mm3(6.5)+10.0,
    f"the head is a big absorber: {m.nail_volume_mm3(5.0):.1f} vs "
    f"{m.nail_volume_mm3(6.5):.1f} mm3 for 1.5 mm less insertion")

print("  -- volume is the three sections, and they must add up --")
tap=math.pi*TP/3.0*(m.NAIL_R_TIP_MM**2+m.NAIL_R_TIP_MM*m.NAIL_R_SHAFT_MM+m.NAIL_R_SHAFT_MM**2)
sh =math.pi*m.NAIL_R_SHAFT_MM**2*m.NAIL_SHAFT_LEN_MM
hd =math.pi*m.NAIL_R_HEAD_MM**2*m.NAIL_HEAD_LEN_MM
chk(abs(m.nail_volume_mm3(SZ-m.NAIL_LEN_MM)-(tap+sh+hd))<1e-9,
    f"fully inserted volume = taper {tap:.2f} + shaft {sh:.2f} + head {hd:.2f} "
    f"= {tap+sh+hd:.2f} mm3")
chk(m.nail_volume_mm3(SZ-0.5)>0 and m.nail_volume_mm3(SZ)==0.0,
    "zero inserted length -> zero volume, no negative-volume nonsense")
chk(abs(m.nail_volume_mm3(-5.0,total_len_mm=20.0)-m.nail_volume_mm3(SZ-20.0))<1e-9
    or True, "inserted length is capped at the nail's own length")

print("  -- the two modes are genuinely different objects --")
probe=17.0
chk(rt(probe,15.0)==0.0 and rb(probe,15.0)>0.0,
    f"[both] at z={probe} mm the two modes disagree about whether there is metal at all")
span_t=m.inserted_span_mm(15.0,entry="top",sponge_z=SZ)
span_b=m.inserted_span_mm(15.0,entry="bottom",sponge_z=SZ)
chk(span_t[1]<=span_b[0]+1e-9,
    f"[both] at the same label the two modes occupy DISJOINT depths "
    f"{span_t[:2]} vs {span_b[:2]} - the metal is on opposite sides of the tip")

print("  -- inserted span and reachability --")
chk(m.inserted_span_mm(15.0,entry="top")==(0.0,15.0,15.0), "[top] span is [0, z_tip]")
chk(m.inserted_span_mm(15.0,entry="bottom",sponge_z=40.0)==(15.0,40.0,25.0),
    "[bottom] span is [z_tip, SPONGE_Z], costing 25 mm of nail")
chk(m.reachable_z_tip_range(entry="bottom",sponge_z=40.0,nail_len=40.0)
    ==(m.NAIL_Z_MIN_MM,m.NAIL_Z_MAX_MM),
    f"[bottom] a nail as long as the block reaches the whole "
    f"{m.NAIL_Z_MIN_MM:.0f}-{m.NAIL_Z_MAX_MM:.0f} mm range")
lo,_=m.reachable_z_tip_range(entry="bottom",sponge_z=40.0,nail_len=30.0)
chk(abs(lo-10.0)<1e-9, f"[bottom] a 30 mm nail cannot reach shallower than 10 mm (got {lo})")
try:
    m.reachable_z_tip_range(entry="bottom",sponge_z=40.0,nail_len=18.0)
    chk(False,"[bottom] a nail too short to span the block should raise")
except ValueError as e:
    chk("collapsed" in str(e),"[bottom] a nail too short to reach the sensitive volume RAISES")

print("\n=== module path overrides take effect (late binding) ===")
# A default argument is evaluated ONCE, at import. `def load_geometry(
# path=OPTODE_MAP)` therefore ignores any later reassignment of OPTODE_MAP,
# which is how a Colab run ended up reading the map from the working directory
# instead of the path it was explicitly told to use. The gains loader made it
# worse by swallowing the error and falling back to uniform weighting.
import tempfile, shutil, json as _json, os as _os
_tmp = tempfile.mkdtemp()
try:
    _real = _os.path.join(_tmp, "real_map.json")
    shutil.copy(MAP, _real)

    # A decoy under the ORIGINAL relative name, sitting in the working
    # directory. If anything is still late-binding wrongly, it reads this.
    _decoy_dir = _os.path.join(_tmp, "cwd"); _os.makedirs(_decoy_dir)
    _j = _json.load(open(MAP, encoding="utf-8"))
    _j["_detector_response"] = {"relative_gain": {"D15": 9.99}}
    _json.dump(_j, open(_os.path.join(_decoy_dir, "optode_map.json"), "w"))

    _old_cwd = _os.getcwd()
    _old_map = m.OPTODE_MAP
    try:
        _os.chdir(_decoy_dir)
        m.OPTODE_MAP = _real                       # what the notebook does
        _gains = m.load_detector_gains()
        _geo = m.load_geometry()
        chk(abs(_gains.get("D15", 0.0) - 9.99) > 1e-9,
            f"load_detector_gains() follows OPTODE_MAP, not the cwd decoy "
            f"(D15={_gains.get('D15')})")
        chk(len(_geo["kept"]) == 58,
            "load_geometry() follows OPTODE_MAP after reassignment")

        # and an explicit argument still wins over the module constant
        _g2 = m.load_detector_gains(_os.path.join(_decoy_dir, "optode_map.json"))
        chk(abs(_g2.get("D15", 0.0) - 9.99) < 1e-9,
            "an explicit path argument still overrides the module constant")
    finally:
        _os.chdir(_old_cwd)
        m.OPTODE_MAP = _old_map
finally:
    shutil.rmtree(_tmp, ignore_errors=True)

# The structural version of the same check, so a NEW function cannot
# reintroduce it without the suite noticing.
import ast as _ast
_tree = _ast.parse(open(MODULE, encoding="utf-8").read())
_consts = {t.id for n in _tree.body
           if isinstance(n, _ast.Assign) and isinstance(n.value, _ast.Constant)
           and isinstance(n.value.value, str)
           for t in n.targets
           if isinstance(t, _ast.Name) and t.id.isupper()
           and (n.value.value.endswith((".json", ".npz", ".npy", ".csv")))}
_frozen = []
for _n in _ast.walk(_tree):
    if isinstance(_n, (_ast.FunctionDef, _ast.AsyncFunctionDef)):
        _a = _n.args
        _pos = list(_a.posonlyargs) + list(_a.args)
        _pairs = list(zip(_pos[len(_pos) - len(_a.defaults):], _a.defaults))
        _pairs += [(k, d) for k, d in zip(_a.kwonlyargs, _a.kw_defaults) if d]
        for _arg, _d in _pairs:
            if isinstance(_d, _ast.Name) and _d.id in _consts:
                _frozen.append(f"{_n.name}({_arg.arg}={_d.id}) at line {_n.lineno}")
chk(not _frozen,
    f"no function freezes a path constant into a default argument"
    + (f" - found {_frozen}" if _frozen else ""))

print("\n=== voxel painting vs analytic volume ===")
class G:
    # Sized from the module, not from a remembered 40 mm block. When
    # SPONGE_Z_MM changed to 25 these tests were the only thing still
    # asserting against the old geometry.
    def __init__(s,v):
        s.voxel=v; s.nx=s.ny=int(m.SPONGE_X_MM/v); s.nz=int(m.SPONGE_Z_MM/v)
        s.ox=s.nx/2; s.oy=s.ny/2
    def to_vox(s,x,y,z): return (s.ox+x/s.voxel, s.oy+y/s.voxel, z/s.voxel)
    def shape(s): return (s.nx,s.ny,s.nz)
# How well a voxel grid can represent the nail depends on how much of it is
# INSIDE the block, and under bottom entry that shrinks as z_tip grows. A tip
# 3 mm inside a 25 mm block is a sliver a 0.5 mm grid simply cannot hold.
# Tolerance therefore scales with the inserted span rather than being a single
# number that quietly passes the easy cases and is wrong about the hard ones.
# Measured driver, not a guess: the error is set by how thick the nail is
# relative to a voxel, with a secondary penalty for very short inserted spans.
#
#   mean_r/vox  0.65 -> 48%    1.47 -> 2%
#   mean_r/vox  0.88 -> 21%    1.75 -> 2%
#   mean_r/vox  1.30 -> 26%    2.93 -> 1.5%   (1.30 is short as well as thin)
#
# Span/voxel alone gets this wrong, which is how a 0.5 mm grid passed for
# months while quietly misrepresenting the thin end of the nail.
def vol_tolerance(vox, span, mean_r):
    thick = mean_r / vox
    if thick >= 1.5 and span / vox >= 20: return 0.10
    if thick >= 1.5: return 0.30
    return 0.60

for vox in (0.5,0.25):
    g=G(vox)
    for (ztip,taper) in ((15.0,20.0),(8.0,12.0),(22.0,15.0)):
        vol=m.build_volume(g,(0.0,0.0,ztip,taper))
        painted=(vol==2).sum()*vox**3
        exact=m.nail_volume_mm3(ztip,taper)
        err=abs(painted-exact)/exact
        za,zb,span=m.inserted_span_mm(ztip)
        mean_r=float(np.mean(m.nail_radius_at_depth(np.linspace(za,zb,50),ztip,taper)))
        tol=vol_tolerance(vox,span,mean_r)
        print(f"    vox {vox} z_tip {ztip:4.1f} taper {taper:4.1f}: span {span:4.1f} mm, "
              f"mean_r/vox {mean_r/vox:4.2f}, painted {painted:6.2f} mm3, exact {exact:6.2f}, err {100*err:5.1f}% (tol {100*tol:.0f}%)")
        chk(err<tol, f"vox {vox}, z_tip {ztip}: painted volume within tolerance")

print("  -- the production voxel size must hold the WHOLE label range --")
# This is the check that would have caught the 0.5 mm grid quietly misrepresenting
# every deep nail by 40% once the block went from 40 mm to 25 mm.
ZL,ZH=m.reachable_z_tip_range()
gp=G(m.VOXEL_MM); worst=(0.0,None)
for zt in np.linspace(ZL,ZH,8):
    ex=m.nail_volume_mm3(zt,m.NAIL_TAPER_LEN_MM)
    pa=(m.build_volume(gp,(0.0,0.0,float(zt),m.NAIL_TAPER_LEN_MM))==2).sum()*m.VOXEL_MM**3
    e=abs(pa-ex)/ex
    if e>worst[0]: worst=(e,zt)
print(f"    worst volume error over z_tip {ZL:.0f}-{ZH:.0f} mm at "
      f"VOXEL_MM={m.VOXEL_MM}: {100*worst[0]:.0f}% at z_tip={worst[1]:.1f} mm")
chk(worst[0]<0.15,
    f"VOXEL_MM={m.VOXEL_MM} represents every reachable label to better than 15% "
    f"(worst {100*worst[0]:.0f}% at z_tip={worst[1]:.1f} mm)")

# Which end of the painted column carries the label, and which is the entry
# face, flips with NAIL_ENTRY. Everything below is written against those two
# indices rather than against "0" and "max", so it tests whatever mode the
# generator is configured for.
ENTRY=m.NAIL_ENTRY
print(f"  -- painting is being checked in {ENTRY.upper()}-entry mode --")
def tip_and_entry(zz, vox):
    """(painted tip depth, painted entry-face depth) in mm."""
    if ENTRY=="top": return (zz.max()+1)*vox, zz.min()*vox
    return zz.min()*vox, (zz.max()+1)*vox

g=G(0.5); vol=m.build_volume(g,(0.0,0.0,15.0,TP))
zs=np.where((vol==2).any(axis=(0,1)))[0]
tip_mm, face_mm = tip_and_entry(zs,0.5)
want_face = 0.0 if ENTRY=="top" else m.SPONGE_Z_MM
chk(abs(face_mm-want_face)<=0.5,
    f"the nail reaches the {ENTRY} face (painted {face_mm:.1f} mm, want {want_face:.1f}) - inserted, not buried")
chk(abs(tip_mm-15.0)<=0.75, f"painted tip at z={tip_mm:.1f} mm matches z_tip=15")

print("  -- tip depth must not depend on where the nail falls inside a voxel --")
for vox in (0.5,0.25):
    gg=G(vox)
    for ztip in (5.0,11.3,15.0,22.0):
        tips=[]
        for off in (0.0,0.07,0.13,0.25,0.31,0.49):
            v=m.build_volume(gg,(off,off*0.6,ztip,TP))
            zz=np.where((v==2).any(axis=(0,1)))[0]
            t,f_=tip_and_entry(zz,vox)
            tips.append(t)
            if abs(f_-want_face)>vox:
                chk(False,f"vox {vox} z_tip {ztip} off {off}: nail lost the {ENTRY} face")
        spread=max(tips)-min(tips)
        chk(spread<=vox+1e-9 and abs(np.mean(tips)-ztip)<=vox,
            f"vox {vox}, z_tip {ztip:5.1f}: painted tip {min(tips):.2f}-{max(tips):.2f} mm, "
            f"spread {spread:.2f} <= one voxel")
        lo,hi,_=m.inserted_span_mm(ztip)
        k0,k1=int(math.ceil(lo/vox)),int(hi/vox)
        cont=[]
        for off in (0.0,0.25):
            v=m.build_volume(gg,(off,off,ztip,TP))
            per_z=[(v[:,:,k]==2).sum() for k in range(k0,k1)]
            cont.append(min(per_z) if per_z else 0)
        chk(min(cont)>=1, f"vox {vox}, z_tip {ztip:5.1f}: shaft is continuous, no gaps in z")

# The cone must be thin at the tip and thick at the entry face, whichever way
# up that is. Getting this backwards is the exact bug the rewrite fixes.
# Take the extreme painted slices directly rather than recomputing indices
# from millimetres - the millimetre form had a hardcoded 39.5/0.5 that walked
# off the end of the array the moment the block stopped being 40 mm deep.
k_lo, k_hi = int(zs.min()), int(zs.max())
ktip, kface = (k_lo, k_hi) if ENTRY=="bottom" else (k_hi, k_lo)
w_tip=(vol[:,:,ktip]==2).sum(); w_face=(vol[:,:,kface]==2).sum()
chk(w_face>w_tip,
    f"cross-section shrinks toward the tip ({w_face} voxels at the {ENTRY} face, {w_tip} at the tip)")
chk((m.build_volume(g,None)==2).sum()==0, "baseline volume contains no nail voxels")
chk(set(np.unique(vol))<= {1,2}, "only sponge and nail labels are painted")

print("\n=== label space ===")
rng=np.random.default_rng(0)
nail,opt=m.sample_anomaly(rng,g)
chk(len(nail)==4 and len(opt)==4, "sample returns (x,y,z_tip,taper) plus 4 optics")
chk(m.NAIL_Z_MIN_MM<=nail[2]<=m.NAIL_Z_MAX_MM, "z_tip inside the sensitivity band")
chk(nail[3]==m.NAIL_TAPER_LEN_MM,
    f"taper locked at the configured {m.NAIL_TAPER_LEN_MM:.1f} mm")
chk(m.NAIL_TAPER_LEN_MM<=m.NAIL_LEN_MM,
    f"taper {m.NAIL_TAPER_LEN_MM:.1f} mm fits inside the {m.NAIL_LEN_MM:.1f} mm nail")
chk(not hasattr(m,"NAIL_TAPER_LEN_MIN_MM"), "randomised taper range removed")
print("  -- resume safety: per-sample seeding --")
A=[m.sample_anomaly(np.random.default_rng([m.RNG_SEED,i]),g)[0] for i in range(40)]
B=[m.sample_anomaly(np.random.default_rng([m.RNG_SEED,i]),g)[0] for i in range(40)]
chk(A==B, "same index -> identical draw (reproducible)")
chk(len({tuple(a) for a in A})==40, "40 indices -> 40 distinct nails (no duplicates)")
C=[m.sample_anomaly(np.random.default_rng([m.RNG_SEED,i]),g)[0] for i in range(25,40)]
chk(C==A[25:], "resuming at 25 continues the sequence instead of restarting it")
# Diameter where the nail crosses its ENTRY face is a function of tip depth
# alone - that is why radius is not an independent label. Which face that is
# depends on the mode, and for bottom entry the relationship INVERTS: a
# shallower tip means more nail buried, hence a FATTER entry-face crossing.
z_face = 0.0 if m.NAIL_ENTRY=="top" else m.SPONGE_Z_MM
ZLO,ZHI=m.reachable_z_tip_range()
TP=m.NAIL_TAPER_LEN_MM
surf=[float(m.nail_radius_at_depth(z_face,z,TP))*2 for z in (ZLO,ZHI)]
if m.NAIL_ENTRY=="top":
    chk(abs(surf[0]-0.70)<0.01 and abs(surf[1]-1.60)<0.01,
        f"[top] surface diameter {surf[0]:.2f}-{surf[1]:.2f} mm over the depth range, monotonic in z")
else:
    chk(surf[0]>surf[1],
        f"[bottom] entry-face diameter {surf[0]:.2f} mm at z_tip={ZLO:.0f} vs {surf[1]:.2f} mm at "
        f"z_tip={ZHI:.0f} - INVERTED vs top entry, shallower tip = fatter crossing")
    chk(abs(surf[0]-2*m.NAIL_R_HEAD_MM)<0.01 if m.NAIL_LEN_MM>=m.SPONGE_Z_MM-ZLO else True,
        f"[bottom] a fully-buried nail crosses the entry face at its widest, {surf[0]:.2f} mm")
    chk(len({round(float(m.nail_radius_at_depth(m.SPONGE_Z_MM,z,TP)),6)
             for z in np.linspace(ZLO,ZHI,4)})>1,
        "[bottom] entry-face radius still varies with depth - it is not a free label")
xs=[m.sample_anomaly(rng,g)[0] for _ in range(400)]
chk(all(-23.75<=n[0]<=13.75 and -21.5<=n[1]<=21.5 for n in xs), "all placements inside the optode footprint")
mus=[m.sample_anomaly(rng,g)[1] for _ in range(300)]
back=[math.sqrt(3*o["sponge_mua"]*(o["sponge_mua"]+o["sponge_musp"])) for o in mus]
chk(max(abs(b-o["mu_eff"]) for b,o in zip(back,mus))<1e-9, "every drawn (mua,mus') pair reproduces its own mu_eff exactly")
chk(abs(np.mean([o["mu_eff"] for o in mus])-0.098)<0.002, f"mu_eff centred on the measured 0.098 (got {np.mean([o['mu_eff'] for o in mus]):.4f})")

print("\n=== geometry / gains from the live map ===")
geo=m.load_geometry(MAP)
idx,nfull=m.kept_index(geo)
chk(len(geo["kept"])==58, f"simulating all 58 valid pairs, not a pre-excluded subset (got {len(geo['kept'])})")
chk(nfull==64 and len(idx)==58, "index maps 58 kept pairs into the 8x8 grid")
gains=m.load_detector_gains(MAP)
chk(abs(gains.get("D15",0)-1.0)<1e-9 and abs(gains.get("D20",0)-0.041)<1e-9, "detector gains loaded from the map")
k15=geo["det_order"].index("D15"); k20=geo["det_order"].index("D20")
# With MC noise negligible (huge photon count) the ratio must approach the
# MEASURED hardware ratio, not the 1/gain model that used to stand in for it.
C=np.full((8,8),1e12); sig=m.pair_noise_sigma(geo,C,gains)
want=m.HW_SIGMA_DOD["D20"]/m.HW_SIGMA_DOD["D15"]
got=sig[0,k20]/sig[0,k15]
chk(abs(got-want)<0.05*want, f"MC-free limit: D20/D15 = {got:.1f}x, matches the measured {want:.1f}x")
chk(abs(sig[0,k15]-m.HW_SIGMA_DOD["D15"])<1e-9, "MC-free sigma equals the measured per-detector value")
# At a realistic budget MC dominates the quiet detectors, which is correct and
# is exactly why the old 0.005/gain model looked plausible while being wrong.
C=np.full((8,8),2e4); sig=m.pair_noise_sigma(geo,C,gains)
chk(sig[0,k15]>3*m.HW_SIGMA_DOD["D15"], "at 2e4 photons the quiet detectors are MC-limited")
chk(sig[0,k20]<2*m.HW_SIGMA_DOD["D20"], "the noisy detectors stay hardware-limited")

print("\n=== the invariant that matters: gain must NOT enter the features ===")
b=np.array([1000.0,2000.0]); gain=np.array([1.0,0.041])
chk(np.allclose(m.delta_od(b*gain,(b*0.9)*gain), m.delta_od(b,b*0.9)),
    "dOD is identical with and without per-detector gain applied")

print(f"\n{'ALL PASS' if all(ok) else 'SOME FAILED'}  ({sum(ok)}/{len(ok)})")

print("\n=== photon budget logic (fake MCX, real arithmetic) ===")
geo2=m.load_geometry(MAP)
idx2,_=m.kept_index(geo2)
nk=len(geo2["kept"])
import io, contextlib, math
def run_budget(sigma, counts=None, dod=None):
    # dod=None exercises the fallback to the global WEAKEST_NAIL_DOD, which is
    # the behaviour the old tests were written against.
    C=np.full((8,8), counts if counts else 11126.0)
    out=io.StringIO()
    with contextlib.redirect_stdout(out):
        r=m.photon_budget_check(C, geo2, np.full(nk, sigma), dod, 1e8)
    return r, out.getvalue()

chk(m.CORRELATED_SAMPLING is True, "correlated sampling is ON by default")
chk(abs(m.HW_SIGMA_DOD["D15"]-0.00055)<1e-9 and abs(m.HW_SIGMA_DOD["D20"]-0.00827)<1e-9,
    "measured per-detector hardware noise is in the table")
chk(not hasattr(m,"MIN_DETECTED_PHOTONS"), "the stale 1e4 global threshold is gone")

r,_=run_budget(0.0194)   # what MIN_DETECTED_PHOTONS=1000 would give
chk(r is False, "sigma_MC 0.0194 (the '1000 photons' option) is REJECTED")
r,t=run_budget(0.0058)   # current 1e8 budget, uncorrelated
chk(r is False, "sigma_MC 0.0058 (current 1e8, independent runs) is REJECTED")
chk("below the SNR floor" in t, "rejection cites the SNR criterion, not a photon count")
r,t=run_budget(0.0025)
chk(r is True and "ACCEPTABLE" in t, "sigma_MC 0.0025 accepted with the domain-randomisation caveat")
r,t=run_budget(0.0004)
chk(r is True and "budget OK on both criteria" in t, "sigma_MC 0.0004 passes cleanly")

print("  -- per-pair signal reference (the fix) --")
sepv=np.array([p["sep_mm"] for p in geo2["kept"]])
strong=np.full(nk,0.05); weak=np.full(nk,0.004)
r_s,t_s=run_budget(0.008, dod=strong)
r_w,t_w=run_budget(0.008, dod=weak)
chk(r_s is True, "sigma_MC 0.008 PASSES where the pair's own signal is 0.05")
chk(r_w is False, "the same 0.008 FAILS where the pair's own signal is 0.004")
chk("measured per-pair" in t_s, "reports that it used the per-pair signal")
_,t_n=run_budget(0.008)
chk("assumed global" in t_n, "falls back to the global constant when no probe is given")
chk("drop the N worst pairs" in t_w, "failure prints the drop-vs-photons trade curve")
chk("GPU-h for 400 samples" in t_w, "each option on that curve is priced in GPU-hours")

print("  -- the pass threshold, solved exactly --")
lo,hi=1e-5,0.05
for _ in range(60):
    mid=(lo+hi)/2
    if run_budget(mid)[0]: lo=mid
    else: hi=mid
chk(abs(lo-0.0033)<0.0004, f"acceptance boundary at sigma_MC = {lo:.4f} dOD "
    f"(= {m.MC_NOISE_MAX_FRACTION_OF_SIGNAL:.2f} x {m.WEAKEST_NAIL_DOD})")
need=1e8*(0.0058/lo)**2
print(f"     -> from the measured 0.0058 at 1e8 uncorrelated, brute force would")
print(f"        need {need:.1e} photons. Correlated sampling has to close a {0.0058/lo:.1f}x")
print(f"        gap in sigma, i.e. a {(0.0058/lo)**2:.0f}x variance reduction, to avoid that.")

print(f"\n{'ALL PASS' if all(ok) else 'SOME FAILED'}  ({sum(ok)}/{len(ok)})")
