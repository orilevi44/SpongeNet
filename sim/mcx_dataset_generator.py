"""
=============================================================================
SpongeNet / BrainChip  -  MCX training-set generator  (Google Colab)
=============================================================================
Generates dOD = log10(baseline / measurement) features that match the physical
instrument exactly, so a network trained here transfers to the hardware.

Mirrors the hardware state as of 2026-08-15:
  - 8x 850 nm sources, 8 detectors, CW only
  - pairs with separation < 15 mm discarded  ->  58 features per sample
  - NO source exclusions baked in. Every valid pair is simulated and the
    current exclusion is saved as a mask, so changing the exclusion later
    costs a boolean index rather than another GPU run.
  - sponge mu_eff = 0.098 /mm, MEASURED, randomised along the mua/mus' curve
  - anomaly is a TAPERED VERTICAL NAIL entering the top surface, not a sphere

LABELS ARE (x_mm, y_mm, z_tip_mm) - three, not four.
The nail is rigid, so its radius at any depth follows from the tip depth and
its own fixed taper. A fourth "r" output would be a deterministic function of
the third; predicting it would look like accuracy and be nothing of the kind.

Colab setup (first cell):
    !pip install pmcx
    # runtime -> change runtime type -> GPU

Then paste this file into the next cell, or:
    !python mcx_dataset_generator.py
=============================================================================
"""

import json
import math
import os
import time

import numpy as np

# =============================================================================
# CONSTANTS  -  measured values, or marked ASSUMED
# =============================================================================
# Anything still marked ASSUMED is a guess. The dataset is only as good as
# these numbers, so replace them before generating the real run.

# ---- Sponge (background medium) --------------------------------------------
SPONGE_X_MM = 80.0          # ASSUMED  outer dimension, x
SPONGE_Y_MM = 90.0          # ASSUMED  outer dimension, y
SPONGE_Z_MM = 25.0          # MEASURED 2026-08-20. Was 40.0 (assumed).
# 25 mm sits exactly ON the limit this constant used to warn about. The rho/2
# rule puts the deepest banana for our 45.1 mm pairs at ~22.6 mm, which is
# 2.4 mm off the bottom face. The long-separation pairs therefore SAMPLE THE
# BOTTOM BOUNDARY, and what the model assumes is there matters:
#
#   the simulation treats everything below z = 25 mm as ambient (label 0), so
#   photons that reach the bottom face LEAVE and never return.
#
# That is only right if the block is suspended in air. If it is resting on a
# table, a breadboard or a book, some of those photons scatter back in and
# every long pair reads high relative to the simulation - a coherent,
# separation-dependent error, which is exactly the kind `compare` reports as
# SCALE_MISMATCH or PARTIAL rather than as noise.
#
# Bottom insertion needs the block raised anyway, to get the nail in. Raise it
# on two thin rails at the edges so the middle of the underside sees air.

# IMPORTANT: MCX wants mus (SCATTERING coefficient), not mus' (REDUCED).
#
# MEASURED 2026-08-15, not assumed: mu_eff = 0.098 /mm on the 20:02 run and
# 0.101 /mm on an independent earlier run, from the slope of ln(m*r) vs r over
# 58 pairs after removing per-detector gain. See _optical_properties_measured
# in config/optode_map.json.
#
# mu_eff alone does NOT fix mua and mus' separately - it constrains only the
# product, through mu_eff^2 = 3*mua*(mua + mus'). Splitting them needs a second
# wavelength or time-resolved data, and we have neither. So we randomise ALONG
# the curve: draw mua, then solve for the mus' that reproduces the drawn
# mu_eff. Every sample is consistent with the measurement; the network learns
# not to depend on where on the curve we happen to sit.
MU_EFF_MEAN  = 0.098        # MEASURED, 1/mm
MU_EFF_SD    = 0.004        # spread between the two independent fits
SPONGE_MUA_MIN = 0.002      # ASSUMED plausible range for white dry foam
SPONGE_MUA_MAX = 0.006
SPONGE_G     = 0.9          # ASSUMED  anisotropy
SPONGE_N     = 1.4          # ASSUMED  refractive index

# ---- Anomaly: a rusty iron NAIL, not a sphere ------------------------------
# Specified as: gray rusty iron, inserted VERTICALLY into the top
# surface, ~2 mm diameter at the wide end tapering to ~0.5 mm at the tip.
#
# Metal is not a diffusive medium. It is modelled as a near-perfect absorber:
# essentially every photon that enters is lost. Rust scatters somewhat at the
# surface, so mua is randomised over a wide range rather than set to infinity -
# the result is insensitive to the exact value once the object is opaque.
NAIL_MUA_MIN = 20.0         # 1/mm - opaque on any voxel scale we use
NAIL_MUA_MAX = 200.0
NAIL_MUSP    = 1.0          # ASSUMED; irrelevant while mua dominates
NAIL_G       = 0.9
NAIL_N       = 1.4

# --- the rigid cone --------------------------------------------------------
# THIS IS THE PART THAT NEEDS A CALIPER. The nail is a RIGID object, so its
# radius profile is a fixed property, not a free parameter. Inserting it deeper
# does not make it fatter at the tip - it pushes a WIDER part of the shank
# through the surface. That means the surface diameter is DETERMINED by the
# insertion depth, and is not independently labellable.
# MEASURED 2026-08-20 with calipers. This nail is NOT a cone. It has three
# distinct sections, and modelling it as a single linear taper - which is what
# this file did until now - gets both the volume and its distribution wrong.
#
#        tip                                                    head
#         |<-- 3 mm -->|<---------- 16 mm ---------->|<- 1 mm ->|
#        ( 1 mm dia )==( ========= 2 mm dia ======== )[ 4 mm dia ]
#         flat, not a point                            a disc
#
# Radius as a function of distance s measured ALONG THE NAIL FROM THE TIP:
#
#     0  <= s < 3     r = 0.5 -> 1.0    linear taper
#     3  <= s < 19    r = 1.0           straight shaft
#     19 <= s <= 20   r = 2.0           head disc
#
# Two things follow that matter more than they look:
#
#  1. The tip is FLAT at 1 mm diameter, not a 0.5 mm point. The old model put
#     a sub-voxel needle at the shallow end - the end nearest the optodes and
#     therefore the end carrying nearly all the signal. The real tip is four
#     times the cross-section.
#  2. The nail is 2 mm diameter over 16 of its 20 mm. The old cone averaged
#     roughly 1.4 mm. Inserted volume rises from 27.5 to 68.3 mm3 - 2.5x the
#     absorber, so the expected dOD rises with it.
NAIL_TIP_DIA_MM  = 1.0      # flat tip
NAIL_DIA_MM      = 2.0      # straight shaft
NAIL_HEAD_DIA_MM = 4.0      # head disc
NAIL_HEAD_LEN_MM = 1.0      # head thickness
NAIL_R_TIP_MM  = NAIL_TIP_DIA_MM / 2.0
NAIL_R_SHAFT_MM = NAIL_DIA_MM / 2.0
NAIL_R_HEAD_MM = NAIL_HEAD_DIA_MM / 2.0
# RESOLVED 2026-08-20. The earlier "30 mm taper" was measuring the whole nail,
# not the tapered section. The taper is only the 3 mm tip.
NAIL_TAPER_LEN_MM = 3.0     # MEASURED - the 2 mm -> 1 mm tip taper only
NAIL_SHAFT_LEN_MM = (20.0 - NAIL_TAPER_LEN_MM - NAIL_HEAD_LEN_MM)   # 16.0

NAIL_Z_MIN_MM = 4.0         # tip depth range. The rho/2 rule over our
NAIL_Z_MAX_MM = 18.0        # 15.7-45.1 mm separations. See docs/01.
# Trimmed from 22.0 on 2026-08-20. The old 22 came from the rho/2 rule applied
# to the SINGLE longest pair (45.1 mm -> 22.6 mm). That is not a depth the
# array can localise at. Counting how many of the 58 pairs actually reach a
# given tip depth:
#
#     z_tip  5 mm -> 58/58 pairs (100%)
#     z_tip 10 mm -> 46/58 pairs ( 79%)
#     z_tip 15 mm -> 20/58 pairs ( 34%)
#     z_tip 18 mm ->  8/58 pairs ( 14%)
#     z_tip 20 mm ->  1/58 pairs (  2%)   <- one measurement, three unknowns
#     z_tip 22 mm ->  1/58 pairs (  2%)
#
# Below about 8 contributing pairs there is no longer enough independent
# information to place a point in 3D, however strong the individual signal is.
# 18 mm is already the marginal end of the range; 20 mm is unrecoverable.
#
# Note this is a constraint on the ARRAY, not on the nail or the block. More
# depth needs wider source-detector separations, not a longer nail.
#
# The reachable range is [5, 18] mm: 5 mm because a 20 mm nail in a 25 mm block
# cannot reach shallower, 18 mm by the argument above.

# --- WHICH FACE THE NAIL ENTERS -------------------------------------------
# Changed to "bottom" on 2026-08-20. The reversibility experiment of that date
# showed top insertion cannot be done without lifting the PCB, and lifting the
# PCB changes the optical coupling by ~0.24 dOD - fifty times any nail signal.
# Bottom entry leaves the PCB, tent and towel untouched.
#
# z_tip KEEPS ITS MEANING: depth of the tip below the TOP surface, the face the
# optodes sit on. It is the same label in both modes, so spongenet_infer.py,
# the GUI and the accuracy figures all still mean the same thing. What changes
# is which side of the tip the metal is on.
#
#   entry "top"    metal occupies z in [0, z_tip],          widening downward->up
#   entry "bottom" metal occupies z in [z_tip, SPONGE_Z_MM], widening upward->down
#
# The taper inverts with it. Inserted from below, the thin tip is the SHALLOW
# end and the shank thickens as it goes back down toward the entry face. That
# is a genuinely different object optically: the sensitive volume now sees the
# narrow end of the cone, not the wide end.
NAIL_ENTRY = "bottom"       # "top" | "bottom"

# Total length of the physical nail, tip to head. Bottom entry needs the nail
# to span (SPONGE_Z_MM - z_tip) mm of foam before the tip reaches the depth we
# are asking the network to read, so this constant decides the reachable label
# range. MEASURE IT WITH THE CALIPERS - the default below is a placeholder and
# main() will refuse to run a full job if it makes the range collapse.
NAIL_LEN_MM = 20.0          # MEASURED 2026-08-20

# ---- Optics / detectors ----------------------------------------------------
DET_RADIUS_MM = 1.55        # VBPW34S: 7.5 mm^2 active area -> sqrt(7.5/pi)
SRC_TYPE      = "pencil"    # ASSUMED. 'pencil' | 'cone' | 'isotropic'
SRC_CONE_DEG  = 30.0        # only used when SRC_TYPE == 'cone'

# ---- Simulation ------------------------------------------------------------
VOXEL_MM   = 0.5            # MUST be sub-mm: at 1.0 mm the 1 mm nail tip is
                            # a single voxel and the taper disappears.
# Briefly halved to 0.25 mm on 2026-08-20 and then reverted the same day, once
# the nail was measured properly. The case for 0.25 mm rested on the OLD cone
# model, whose thin end was a 0.5 mm-diameter needle - genuinely sub-voxel, and
# genuinely misrepresented by 45% at the deep labels.
#
# The real nail is not that shape. It is 2 mm diameter over 16 of its 20 mm,
# with a FLAT 1 mm tip. Measured volume error against the analytic profile:
#
#     z_tip   inserted   err @0.5mm   err @0.25mm
#       5.0     20.0 mm        1.9%         3.4%
#      12.0     13.0 mm        2.5%         3.3%
#      18.0      7.0 mm        0.4%         3.1%
#
# 0.5 mm is not merely adequate, it is slightly BETTER here - the 0.25 mm grid
# carries a constant +3.3% from the axis-column fill, which matters relatively
# more when the voxels are small. So 0.5 mm it is, at an eighth of the memory.
#
# The lesson is worth keeping: the right voxel size is a property of the
# object, and we had the object wrong.
N_PHOTONS  = 1e8            # per source. See the photon-budget check below.
N_SAMPLES  = 1000           # anomaly configurations to generate
RNG_SEED   = 20260808

# ---- Paths -----------------------------------------------------------------
OPTODE_MAP = "optode_map.json"          # upload from config/ in the repo
OUT_NPZ    = "spongenet_mcx_dataset.npz"
CKPT_NPZ   = "spongenet_mcx_checkpoint.npz"
CKPT_EVERY = 25                          # Colab disconnects; save often

# ---- CORRELATED SAMPLING (common random numbers) ---------------------------
# The baseline and the nail run differ by ~14 mm^3 of absorber inside a
# 288,000 mm^3 domain. Almost every photon never goes near the nail. If both
# runs are driven by the SAME random sequence, those photons follow IDENTICAL
# trajectories in both, and their contribution cancels exactly in
# dOD = log10(baseline/measurement).
#
# What is left is only the photons the nail actually perturbed - which is the
# signal. The variance of the DIFFERENCE collapses even though the variance of
# each individual run is unchanged.
#
# The generator previously used seed and seed+500 for the two runs, which
# deliberately destroyed this. That was a mistake and it is the single most
# expensive line in the file: it forces you to buy accuracy with photons that
# correlated sampling gives away.
#
# Set False only to measure how much it is buying you.
CORRELATED_SAMPLING = True

# ---- MEASURED hardware noise, per detector ---------------------------------
# End-to-end dOD repeatability, from two 20-frame baselines 132 s apart on
# 2026-08-15 (the runs that passed the acceptance gate). This is what the
# simulation's Monte-Carlo noise has to be compared against.
#
# The old code compared against 2.0e-5, a dark-noise-only figure that predates
# any drift measurement and is 25x to 600x too optimistic. Every photon-budget
# decision made against it was wrong.
HW_SIGMA_DOD = {
    "D15": 0.00055, "D12": 0.00057, "D24": 0.00055, "D19": 0.00070,
    "D14": 0.00209, "D22": 0.00153, "D10": 0.00988, "D20": 0.00827,
}
HW_SIGMA_DEFAULT = 0.002

# Target: MC noise no worse than this multiple of the hardware noise on the
# same pair. 1.0 means the simulation is exactly as noisy as the instrument.
#
# Being somewhat ABOVE 1.0 is not a failure - simulated noise at the
# instrument's own level acts as domain randomisation and makes the network
# robust to it. What must be avoided is MC noise approaching the SIGNAL, which
# is where features stop carrying information.
MC_NOISE_TARGET_RATIO = 3.0

# Weakest anomaly we expect to have to detect, in dOD. MC noise must stay well
# under this or the feature is pure noise regardless of the hardware.
WEAKEST_NAIL_DOD = 0.01
MC_NOISE_MAX_FRACTION_OF_SIGNAL = 0.33

# ---- PERTURBATION MONTE CARLO ----------------------------------------------
# One expensive baseline pass per source, then every nail configuration is a
# replay of only the DETECTED photons. See the PERTURBATION MONTE CARLO
# section for why this is exact and not an approximation.
USE_PMC = True
REPLAY_CHUNK = 200_000        # seeds per replay call - memory, not accuracy
REPLAY_VALIDATE_TOL = 0.02    # replay of the unperturbed volume must return
                              # the baseline to within 2%
N_BASELINES = 4               # baselines spread along the mu_eff curve.
                              # Replay cannot vary the sponge's scattering, so
                              # this is where sponge domain randomisation has
                              # to live. ~5 min each, bought once.
N_VALIDATION_SAMPLES = 20     # full-MCX cross-checks before trusting the
                              # surrogate for the whole dataset
VALIDATION_MAX_DOD_ERROR = 0.005   # agreement required, in dOD. Set at the
                              # instrument's own repeatability - there is no
                              # point demanding the surrogate beat the rig.


# =============================================================================
# GEOMETRY  -  loaded from the same JSON the acquisition software uses
# =============================================================================
def load_geometry(path=None):
    """Single source of truth. Do not retype coordinates here: if the map and
    the instrument ever disagree, every label in the dataset is wrong.

    path=None means "whatever OPTODE_MAP is RIGHT NOW". It must not default to
    OPTODE_MAP directly: a default argument is evaluated once, when the module
    is imported, so `gen.OPTODE_MAP = "/some/path"` afterwards would have no
    effect here and the function would keep opening the original relative name.
    That cost a Colab run - see the guard in build_colab_notebook.py.
    """
    path = OPTODE_MAP if path is None else path
    with open(path, "r", encoding="utf-8") as fh:
        j = json.load(fh)

    detectors = {k: (v["x_mm"], v["y_mm"], int(str(v["adc_channel"])[2:]))
                 for k, v in j["detectors_VBPW34S"].items()}
    sources = {k: (v["x_mm"], v["y_mm"])
               for k, v in j["leds_850nm"].items()}

    excluded = set(j.get("_dataset_exclusions", {}).get("excluded_sources", []))
    min_sep = float(j["acquisition"]["min_valid_separation_mm"])

    # Firmware firing order, so simulated and measured vectors line up index
    # for index. This MUST match the LEDS[] table in arduino_scanner.ino.
    src_order = ["D30", "D26", "D6", "D2", "D29", "D25", "D5", "D3"]
    det_order = sorted(detectors, key=lambda k: detectors[k][2])   # ch0..ch7

    assert set(src_order) == set(sources), "source order does not match the map"

    pairs = []
    for s in src_order:
        for d in det_order:
            sep = math.hypot(sources[s][0] - detectors[d][0],
                             sources[s][1] - detectors[d][1])
            pairs.append({"src": s, "det": d, "sep_mm": sep,
                          "valid": sep >= min_sep,
                          "kept": sep >= min_sep and s not in excluded})

    # SIMULATE EVERY VALID PAIR, exclude at TRAINING time.
    #
    # The exclusion list has changed four times in a week - D5/D6 went out and
    # came back, D30 went out on evidence that later turned out to be an
    # artefact. Baking the current list into the dataset means every future
    # change costs another full GPU run. So "kept" is every pair over the
    # minimum separation, and the exclusion is recorded as a MASK alongside.
    kept = [p for p in pairs if p["valid"]]
    exc = j.get("_dataset_exclusions", {})
    expected = exc.get("valid_pairs_all_sources")
    if expected is not None and len(kept) != expected:
        raise ValueError(f"simulating {len(kept)} valid pairs, JSON says {expected}")

    return {"detectors": detectors, "sources": sources,
            "src_order": src_order, "det_order": det_order,
            "excluded": excluded, "pairs": pairs, "kept": kept}


# =============================================================================
# COORDINATES  -  PCB millimetres  ->  MCX voxel indices
# =============================================================================
class Grid:
    """PCB coords are centred on the board: x in [-23.75, +13.75],
    y in [-21.5, +21.5], z = 0 at the sponge surface, +z downwards into it.

    MCX indexes voxels from 0, so everything is shifted into the first octant
    with the optode footprint centred in x and y."""

    def __init__(self, sx_mm, sy_mm, sz_mm, voxel_mm):
        self.voxel = float(voxel_mm)
        self.nx = int(round(sx_mm / self.voxel))
        self.ny = int(round(sy_mm / self.voxel))
        self.nz = int(round(sz_mm / self.voxel))
        # PCB origin sits at the centre of the x-y face
        self.ox = self.nx / 2.0
        self.oy = self.ny / 2.0

    def to_vox(self, x_mm, y_mm, z_mm):
        return (self.ox + x_mm / self.voxel,
                self.oy + y_mm / self.voxel,
                z_mm / self.voxel)

    def shape(self):
        return (self.nx, self.ny, self.nz)

    def describe(self):
        return (f"{self.nx} x {self.ny} x {self.nz} voxels "
                f"@ {self.voxel} mm = {self.nx*self.ny*self.nz/1e6:.2f} M voxels "
                f"({self.nx*self.voxel:.0f} x {self.ny*self.voxel:.0f} x "
                f"{self.nz*self.voxel:.0f} mm)")


def musp_to_mus(musp, g):
    """MCX takes the SCATTERING coefficient, not the reduced one.
    mus' = mus (1 - g)  ->  mus = mus' / (1 - g).
    Getting this backwards is the single most common MCX modelling error:
    at g = 0.9 it is a factor of 10."""
    return musp / (1.0 - g)


def resolve_mus(mus, musp, g, label):
    if mus is not None:
        return float(mus)
    if musp is None:
        raise ValueError(f"{label}: give either mus or musp")
    out = musp_to_mus(musp, g)
    print(f"  [{label}] mus' = {musp} /mm, g = {g}  ->  mus = {out:.2f} /mm")
    return out


def musp_from_mueff(mu_eff, mua):
    """Invert mu_eff^2 = 3*mua*(mua + mus') for mus'.

    This is what lets us honour a MEASURED mu_eff without pretending to know
    the mua/mus' split. Every (mua, mus') pair this returns reproduces the same
    diffuse attenuation, which is the only thing the measurement constrains."""
    if mua <= 0:
        raise ValueError("mua must be positive")
    musp = mu_eff * mu_eff / (3.0 * mua) - mua
    if musp <= 0:
        raise ValueError(f"mu_eff={mu_eff} is impossible at mua={mua}: "
                         f"mua alone already exceeds it")
    return musp


def build_properties(sponge_mua, sponge_musp, nail_mua):
    """prop[0] is ambient. 1 = sponge, 2 = nail.

    THE NAIL SHARES THE SPONGE'S SCATTERING. Only mua differs.

    This is what makes perturbation Monte Carlo exact rather than approximate,
    and it is not a fudge. MCX moves a photon by sampling a step from mus and a
    deflection from g, then multiplies its weight by exp(-mua*ds). If mus, g
    and n are identical everywhere, then for a GIVEN random number stream every
    photon follows EXACTLY the same geometric path whether the nail is there or
    not - only its accumulated weight differs. Replay is then not an
    approximation of the perturbed run, it IS the perturbed run.

    Give the nail its own mus and that guarantee dies: step lengths inside it
    change, trajectories diverge, and replayed photons stop corresponding to
    anything.

    Physically this costs nothing. Iron at 850 nm absorbs within microns; a
    photon that enters is gone regardless of what scattering coefficient we
    nominally assign. mua = 20-200 /mm over a 0.5-2 mm object gives
    exp(-mua*L) < 1e-4, so the object is opaque and its scattering is
    unobservable.
    """
    mus_s = musp_to_mus(sponge_musp, SPONGE_G)
    return np.array([
        [0.0,        0.0,   1.0,      1.0],       # 0 = ambient / outside
        [sponge_mua, mus_s, SPONGE_G, SPONGE_N],  # 1 = sponge
        [nail_mua,   mus_s, SPONGE_G, SPONGE_N],  # 2 = nail - SAME scattering
    ], dtype=np.float32)


def validate_nail_geometry(taper_len=None, nail_len=None, sponge_z=None,
                           entry=None):
    """Refuse physically impossible nails before spending GPU hours on them.

    Every one of these was a real mismatch between a measurement taken on one
    date and a constant edited on another. None of them would crash - they all
    produce a plausible dataset that trains a model to expect the wrong signal
    magnitude, which surfaces weeks later as an unexplained scale error.
    """
    taper_len = NAIL_TAPER_LEN_MM if taper_len is None else float(taper_len)
    nail_len = NAIL_LEN_MM if nail_len is None else float(nail_len)
    sponge_z = SPONGE_Z_MM if sponge_z is None else float(sponge_z)
    entry = NAIL_ENTRY if entry is None else entry
    problems = []

    sections = taper_len + NAIL_SHAFT_LEN_MM + NAIL_HEAD_LEN_MM
    if abs(sections - nail_len) > 1e-6:
        problems.append(
            f"the three sections sum to {sections:.2f} mm "
            f"(taper {taper_len:.1f} + shaft {NAIL_SHAFT_LEN_MM:.1f} + head "
            f"{NAIL_HEAD_LEN_MM:.1f}) but the nail measures {nail_len:.1f} mm. "
            f"They must agree - the mismatch would land silently in the shaft.")
    if taper_len > nail_len + 1e-9:
        problems.append(
            f"the taper is {taper_len:.1f} mm but the nail is only "
            f"{nail_len:.1f} mm long.")
    if not (NAIL_R_TIP_MM < NAIL_R_SHAFT_MM <= NAIL_R_HEAD_MM):
        problems.append(
            f"radii must increase from tip to head: got tip "
            f"{NAIL_R_TIP_MM:.2f}, shaft {NAIL_R_SHAFT_MM:.2f}, head "
            f"{NAIL_R_HEAD_MM:.2f} mm.")
    if nail_len > sponge_z and entry == "bottom":
        problems.append(
            f"a {nail_len:.1f} mm nail is longer than the {sponge_z:.1f} mm "
            f"block, so at the shallowest reachable tip depth it protrudes "
            f"from the far face. That is allowed, but the simulation does not "
            f"model the protruding metal - check it is not sitting against the "
            f"PCB or a reflective surface.")
    return problems


def reachable_z_tip_range(entry=None, sponge_z=None, nail_len=None):
    """The (lo, hi) tip depths the physical nail can actually be put at.

    Top entry: anything from NAIL_Z_MIN_MM down to the shallower of
    NAIL_Z_MAX_MM, the nail's own length, and 2 mm short of the far face.

    Bottom entry: reaching a tip depth of z_tip costs (SPONGE_Z_MM - z_tip) mm
    of nail, so a SHALLOW label is the EXPENSIVE one. A nail of length L can
    only reach z_tip >= SPONGE_Z_MM - L. This is the constraint that decides
    whether bottom insertion is viable at all, and it is why NAIL_LEN_MM needs
    a caliper reading rather than a guess.

    Raises if the range collapses - silently narrowing it would train a network
    on a label range the operator can never produce.
    """
    entry = NAIL_ENTRY if entry is None else entry
    sponge_z = SPONGE_Z_MM if sponge_z is None else float(sponge_z)
    nail_len = NAIL_LEN_MM if nail_len is None else float(nail_len)

    lo, hi = NAIL_Z_MIN_MM, min(NAIL_Z_MAX_MM, sponge_z - 2.0)
    if entry == "bottom":
        lo = max(lo, sponge_z - nail_len)
    elif entry == "top":
        hi = min(hi, nail_len)
    else:
        raise ValueError(f"NAIL_ENTRY must be 'top' or 'bottom', got {entry!r}")

    if hi - lo < 1.0:
        raise ValueError(
            f"the reachable tip-depth range has collapsed to "
            f"[{lo:.1f}, {hi:.1f}] mm.\n"
            f"  entry={entry}  sponge_z={sponge_z:.1f} mm  "
            f"nail_len={nail_len:.1f} mm\n"
            f"  A {nail_len:.0f} mm nail entering the bottom of a "
            f"{sponge_z:.0f} mm block reaches no shallower than "
            f"{sponge_z - nail_len:.1f} mm,\n"
            f"  and the optodes see roughly the top {NAIL_Z_MAX_MM:.0f} mm. "
            f"Use a longer nail or a thinner block.")
    return lo, hi


def inserted_span_mm(z_tip_mm, entry=None, sponge_z=None):
    """(z_near, z_far) of the metal, and how much nail that consumes.

    z_tip is ALWAYS depth below the top face. The tip is the shallow end for
    bottom entry and the deep end for top entry, so the span flips but the
    label does not.

    Returns (z_lo, z_hi, length_mm) with z_lo <= z_hi.
    """
    entry = NAIL_ENTRY if entry is None else entry
    sponge_z = SPONGE_Z_MM if sponge_z is None else float(sponge_z)
    z_tip = float(z_tip_mm)
    if entry == "top":
        return 0.0, z_tip, z_tip
    if entry == "bottom":
        return z_tip, sponge_z, sponge_z - z_tip
    raise ValueError(f"NAIL_ENTRY must be 'top' or 'bottom', got {entry!r}")


def nail_radius_along(s_mm, taper_len_mm=None, head_len_mm=None,
                      total_len_mm=None, r_tip=None, r_shaft=None,
                      r_head=None):
    """THE SHAPE OF THE NAIL, as a function of distance s from the tip.

    This is the one function that knows what the object looks like. Everything
    else maps depth to s and calls it, so there is a single place to change if
    the nail is ever swapped.

        0        <= s < taper           r_tip -> r_shaft, linear
        taper    <= s < taper+shaft     r_shaft
        ...      <= s <= total          r_head
        s outside [0, total]            0

    Returns 0 beyond the nail's own length, which is what makes it safe to
    call with an inserted span longer than the nail.
    """
    taper = NAIL_TAPER_LEN_MM if taper_len_mm is None else float(taper_len_mm)
    head_l = NAIL_HEAD_LEN_MM if head_len_mm is None else float(head_len_mm)
    total = NAIL_LEN_MM if total_len_mm is None else float(total_len_mm)
    rt = NAIL_R_TIP_MM if r_tip is None else float(r_tip)
    rs = NAIL_R_SHAFT_MM if r_shaft is None else float(r_shaft)
    rh = NAIL_R_HEAD_MM if r_head is None else float(r_head)

    s = np.asarray(s_mm, dtype=float)
    shaft_end = max(total - head_l, taper)      # where the head begins

    frac = np.clip(s / taper, 0.0, 1.0) if taper > 0 else np.ones_like(s)
    r = np.where(s < taper, rt + (rs - rt) * frac,
                 np.where(s < shaft_end, rs, rh))
    return np.where((s >= 0.0) & (s <= total), r, 0.0)


def nail_radius_at_depth(z_mm, z_tip_mm, taper_len_mm=None,
                         r_tip=None, r_head=None,
                         entry=None, sponge_z=None, **kw):
    """Radius of the nail at depth z, for a tip sitting at z_tip.

    Distance is always measured ALONG THE NAIL FROM ITS TIP, which is what the
    rigid shape is a function of. Which direction that runs in z depends on the
    entry face:

        entry "top"     along = z_tip - z   (tip deepest,  shank rises)
        entry "bottom"  along = z - z_tip   (tip shallowest, shank descends)

    Outside the inserted span, or beyond the nail's own length, returns 0.
    """
    entry = NAIL_ENTRY if entry is None else entry
    z = np.asarray(z_mm, dtype=float)
    z_lo, z_hi, _ = inserted_span_mm(z_tip_mm, entry, sponge_z)
    along = (z_tip_mm - z) if entry == "top" else (z - z_tip_mm)
    r = nail_radius_along(along, taper_len_mm=taper_len_mm,
                          r_tip=r_tip, r_head=r_head, **kw)
    return np.where((z >= z_lo) & (z <= z_hi), r, 0.0)


def nail_volume_mm3(z_tip_mm, taper_len_mm=None, head_len_mm=None,
                    total_len_mm=None, r_tip=None, r_shaft=None, r_head=None,
                    entry=None, sponge_z=None):
    """Analytic volume of the INSERTED part, integrating the three sections.

    Used to validate the voxel painting: a shape whose thin end is comparable
    to a voxel is easy to paint wrong and impossible to notice by eye.

    Only the inserted LENGTH matters, not which face it came in through, so
    this is the same formula for both modes with L taken from the span. The
    inserted length is capped at the nail's own length - pushing a 20 mm nail
    into a 25 mm block cannot bury more than 20 mm of it.
    """
    taper = NAIL_TAPER_LEN_MM if taper_len_mm is None else float(taper_len_mm)
    head_l = NAIL_HEAD_LEN_MM if head_len_mm is None else float(head_len_mm)
    total = NAIL_LEN_MM if total_len_mm is None else float(total_len_mm)
    rt = NAIL_R_TIP_MM if r_tip is None else float(r_tip)
    rs = NAIL_R_SHAFT_MM if r_shaft is None else float(r_shaft)
    rh = NAIL_R_HEAD_MM if r_head is None else float(r_head)

    _, _, span = inserted_span_mm(z_tip_mm, entry, sponge_z)
    L = min(float(span), total)
    if L <= 0:
        return 0.0
    shaft_end = max(total - head_l, taper)

    # 1. tapered tip, a frustum from r_tip to whatever radius L reaches
    lt = min(L, taper)
    v = 0.0
    if lt > 0:
        r_at = rt + (rs - rt) * (lt / taper) if taper > 0 else rs
        v += math.pi * lt / 3.0 * (rt * rt + rt * r_at + r_at * r_at)
    # 2. straight shaft
    ls = max(0.0, min(L, shaft_end) - taper)
    v += math.pi * rs * rs * ls
    # 3. head disc
    lh = max(0.0, L - shaft_end)
    v += math.pi * rh * rh * lh
    return v


def build_volume(grid, nail=None):
    """Uniform sponge, optionally with a tapered vertical NAIL as label 2.

    nail = (x_mm, y_mm, z_tip_mm, taper_len_mm). z_tip is the depth of the TIP
    below the top face in both modes; NAIL_ENTRY decides which side of it the
    metal lies on.
    """
    vol = np.ones(grid.shape(), dtype=np.uint8)
    if nail is None:
        return vol

    cx, cy, z_tip, taper = nail
    vx, vy, _ = grid.to_vox(cx, cy, 0.0)
    rmax_v = NAIL_R_HEAD_MM / grid.voxel

    # The bottom face comes from the GRID, not from SPONGE_Z_MM. They are the
    # same in production, but a mismatch here fails silently and catastrophically
    # for bottom entry: the span starts below the grid, nothing is painted, and
    # the sample is a nail-free baseline wearing a nail's label.
    depth_mm = grid.nz * grid.voxel
    z_lo, z_hi, span = inserted_span_mm(z_tip, sponge_z=depth_mm)
    if span <= 0.0:
        raise ValueError(
            f"a nail with z_tip={z_tip:.2f} mm entering the {NAIL_ENTRY} face "
            f"of a {depth_mm:.2f} mm deep grid has no metal in it "
            f"(span {span:+.2f} mm).\n"
            f"Returning a bare sponge here would hand the trainer a nail-free "
            f"volume carrying a nail's label, which is unrecoverable and "
            f"invisible. Check z_tip against reachable_z_tip_range().")

    x0 = max(0, int(math.floor(vx - rmax_v - 1)))
    x1 = min(grid.nx, int(math.ceil(vx + rmax_v + 1)))
    y0 = max(0, int(math.floor(vy - rmax_v - 1)))
    y1 = min(grid.ny, int(math.ceil(vy + rmax_v + 1)))
    z0 = max(0, int(math.floor(z_lo / grid.voxel)))
    z1 = min(grid.nz, int(math.ceil(z_hi / grid.voxel)) + 1)
    if x1 <= x0 or y1 <= y0 or z1 <= z0:
        return vol

    xx, yy, zz = np.meshgrid(np.arange(x0, x1), np.arange(y0, y1),
                             np.arange(z0, z1), indexing="ij")
    # voxel centres, in mm
    dx = (xx + 0.5 - vx) * grid.voxel
    dy = (yy + 0.5 - vy) * grid.voxel
    z_mm = (zz + 0.5) * grid.voxel
    r_here = nail_radius_at_depth(z_mm, z_tip, taper,
                                  sponge_z=grid.nz * grid.voxel)
    mask = (dx * dx + dy * dy) <= (r_here * r_here)
    vol[x0:x1, y0:y1, z0:z1][mask] = 2

    # ---- guarantee the shaft is continuous down to the tip -----------------
    # Centre-in-voxel painting silently truncates the nail wherever its radius
    # falls below the distance to the nearest voxel centre. With a 0.25 mm tip
    # on a 0.5 mm grid that is most of the lower shank, and if the axis lands
    # on a voxel CORNER the four nearest centres are 0.354 mm away, so nothing
    # gets painted at all near the tip.
    #
    # That is not a rounding detail: z_tip is the label we are asking the
    # network to predict, and this would make the painted depth depend on where
    # the nail happened to fall inside a voxel. Two samples with identical
    # labels would carry different geometry.
    #
    # So the voxel column containing the axis is always filled over the full
    # inserted depth. The nail is then never shorter than its label.
    #
    # Which end is label-critical depends on the entry face. For bottom entry
    # the TIP IS THE SHALLOW END, so it is z_lo that must never be painted
    # deeper than the label - floor it. The far end is the entry face and
    # carries no label, so ceil it. Both ends are therefore covered inclusively
    # and the metal is never shorter than what we claim it is.
    ax = int(vx)
    ay = int(vy)
    if 0 <= ax < grid.nx and 0 <= ay < grid.ny:
        iz_lo = max(0, min(grid.nz - 1, int(math.floor(z_lo / grid.voxel))))
        iz_hi = max(iz_lo + 1, min(grid.nz, int(math.ceil(z_hi / grid.voxel))))
        vol[ax, ay, iz_lo:iz_hi] = 2
    return vol


# =============================================================================
# MCX
# =============================================================================
def detector_weights(res, prop, n_det, unitinmm):
    """CW detector reading = sum over detected photons of exp(-sum_j mua_j * L_j).

    This is the physically correct detector response, not the fluence in the
    detector voxel. pmcx returns detp in a couple of shapes depending on
    version, so both are handled.

    Returns (weights[n_det], counts[n_det]).
    """
    detp = res.get("detp", None)
    if detp is None:
        return np.zeros(n_det), np.zeros(n_det, dtype=int)

    if isinstance(detp, dict):
        detid = np.asarray(detp["detid"]).ravel().astype(int)
        ppath = np.asarray(detp["ppath"], dtype=np.float64)
        if ppath.shape[0] != detid.size:
            ppath = ppath.T
    else:
        arr = np.asarray(detp, dtype=np.float64)
        n_media = prop.shape[0] - 1
        n_cols = 1 + n_media                     # savedetflag='dp'
        if arr.shape[0] == n_cols:               # (cols, photons)
            arr = arr.T
        elif arr.shape[1] != n_cols:
            raise ValueError(f"unexpected detp shape {arr.shape}, "
                             f"expected {n_cols} columns")
        detid = arr[:, 0].astype(int)
        ppath = arr[:, 1:1 + n_media]

    mua = prop[1:, 0]                            # skip the ambient row
    # ppath comes back in grid units; convert to mm before applying mua [1/mm]
    w = np.exp(-(ppath * unitinmm) @ mua)

    weights = np.zeros(n_det, dtype=np.float64)
    counts = np.zeros(n_det, dtype=int)
    for d in range(n_det):
        m = (detid == d + 1)                     # MCX detector ids are 1-based
        weights[d] = w[m].sum()
        counts[d] = int(m.sum())
    return weights, counts


def run_one_source(pmcx, vol, prop, grid, src_xy, det_list, nphoton, seed):
    sx, sy, sz = grid.to_vox(src_xy[0], src_xy[1], 0.0)
    detpos = np.array([list(grid.to_vox(dx, dy, 0.0)) + [DET_RADIUS_MM / grid.voxel]
                       for (dx, dy) in det_list], dtype=np.float32)

    cfg = {
        "nphoton": int(nphoton),
        "vol": vol,
        "prop": prop,
        "tstart": 0.0,
        "tend": 5e-9,
        "tstep": 5e-9,                 # ONE time gate = continuous wave
        "srcpos": [sx, sy, sz],
        "srcdir": [0.0, 0.0, 1.0],     # into the sponge
        "srctype": SRC_TYPE,
        "detpos": detpos,
        "issavedet": 1,
        "savedetflag": "dp",           # detector id + partial pathlengths
        "issrcfrom0": 1,
        "unitinmm": grid.voxel,
        "seed": int(seed),
        "isreflect": 1,
        "autopilot": 1,
    }
    if SRC_TYPE == "cone":
        cfg["srcparam1"] = [math.radians(SRC_CONE_DEG), 0, 0, 0]
    return pmcx.run(cfg)


def simulate_frame(pmcx, geo, grid, prop, sphere, nphoton, seed):
    """One full 8-source scan. Returns (weights[8,8], counts[8,8])."""
    vol = build_volume(grid, sphere)
    det_list = [(geo["detectors"][d][0], geo["detectors"][d][1])
                for d in geo["det_order"]]

    W = np.zeros((len(geo["src_order"]), len(det_list)))
    C = np.zeros_like(W, dtype=int)
    for i, s in enumerate(geo["src_order"]):
        res = run_one_source(pmcx, vol, prop, grid, geo["sources"][s],
                             det_list, nphoton, seed + i)
        W[i], C[i] = detector_weights(res, prop, len(det_list), grid.voxel)
    return W, C


# =============================================================================
# PERTURBATION MONTE CARLO
#
# The observation that removes the photon budget as a problem:
#
#   Adding a pure absorber cannot change any photon's TRAJECTORY, and cannot
#   turn an undetected photon into a detected one. It can only reduce the
#   weight of photons that were already detected.
#
# So the only photons that matter are the ones the baseline detected - a few
# times 1e5 out of 1e8 launched. Replaying just those, with the nail in place,
# reproduces the perturbed run EXACTLY while touching ~0.5% of the photons.
#
# This is not an approximation being traded for speed. Given the shared
# scattering in build_properties(), it is arithmetically the same answer.
# validate_replay() below asserts that on every run rather than asking you to
# take it on faith.
# =============================================================================
def _photon_axis(arr, n):
    """Which axis of `arr` indexes photons, given there are n of them.

    pmcx hands back detp and seeds in whichever orientation the build was
    compiled for - (nphoton, ncol) or (ncol, nphoton). Guessing wrong silently
    slices columns instead of photons, and the run still completes.
    """
    arr = np.asarray(arr)
    if arr.ndim == 1:
        return 0
    cands = [ax for ax in range(arr.ndim) if arr.shape[ax] == n]
    if not cands:
        raise ValueError(f"no axis of shape {arr.shape} has length {n}")
    # Prefer the last axis when ambiguous: that is mcxlab's native layout.
    return cands[-1]


def _slice_photons(arr, lo, hi, n):
    """Take photons [lo:hi] along whichever axis indexes them."""
    arr = np.asarray(arr)
    ax = _photon_axis(arr, n)
    sl = [slice(None)] * arr.ndim
    sl[ax] = slice(lo, hi)
    return arr[tuple(sl)]


def _raw_detp(res):
    """The detected-photon block in the layout MCX wants back for replay.

    MCX refuses to replay from seeds alone:
        'you give cfg.seed for replay, but did not specify cfg.detphotons'
    because the seed only reproduces the RNG stream - MCX still needs to know
    which detector each replayed photon belongs to and how many columns the
    record has. So the baseline's detp must be carried alongside its seeds and
    sliced in lockstep with them.
    """
    detp = res.get("detp", None)
    if detp is None:
        return None
    if isinstance(detp, dict):
        if "data" in detp:
            return np.asarray(detp["data"])
        # Rebuild the flat block in MCX's column order: detid, ppath, then
        # anything else the build chose to emit.
        cols = []
        if "detid" in detp:
            cols.append(np.atleast_2d(np.asarray(detp["detid"], dtype=np.float32).ravel()))
        if "ppath" in detp:
            pp = np.asarray(detp["ppath"], dtype=np.float32)
            cols.append(pp.T if pp.ndim == 2 and pp.shape[0] != cols[0].shape[1] else pp.T)
        if not cols:
            return None
        return np.vstack(cols)
    return np.asarray(detp)


def _n_photons(res, seeds):
    seeds = np.asarray(seeds)
    detp = res.get("detp", None)
    if isinstance(detp, dict) and "detid" in detp:
        return int(np.asarray(detp["detid"]).ravel().size)
    return int(seeds.shape[-1] if seeds.ndim > 1 else len(seeds))


def _extract_seeds(res):
    """Pull the per-photon RNG seeds out of a pmcx result.

    pmcx has moved this field around between versions, so probe rather than
    assume. Returns None if seeds were not saved, which is a hard error
    upstream - silently continuing would produce a dataset that looks fine.
    """
    detp = res.get("detp")
    if isinstance(detp, dict) and "seed" in detp:
        return np.asarray(detp["seed"])
    for key in ("seed", "seeds"):
        if key in res:
            return np.asarray(res[key])
    return None


def run_source_saving_seeds(pmcx, vol, prop, grid, src_xy, det_list,
                            nphoton, seed):
    """Baseline pass: run the full photon budget once and keep the seeds of
    the photons that actually reached a detector."""
    sx, sy, sz = grid.to_vox(src_xy[0], src_xy[1], 0.0)
    detpos = np.array([list(grid.to_vox(dx, dy, 0.0)) + [DET_RADIUS_MM / grid.voxel]
                       for (dx, dy) in det_list], dtype=np.float32)
    cfg = {
        "nphoton": int(nphoton), "vol": vol, "prop": prop,
        "tstart": 0.0, "tend": 5e-9, "tstep": 5e-9,
        "srcpos": [sx, sy, sz], "srcdir": [0.0, 0.0, 1.0], "srctype": SRC_TYPE,
        "detpos": detpos,
        "issavedet": 1, "savedetflag": "dp", "issaveseed": 1,
        "issrcfrom0": 1, "unitinmm": grid.voxel, "seed": int(seed),
        "isreflect": 1, "autopilot": 1,
    }
    if SRC_TYPE == "cone":
        cfg["srcparam1"] = [math.radians(SRC_CONE_DEG), 0, 0, 0]
    res = pmcx.run(cfg)
    seeds = _extract_seeds(res)
    if seeds is None:
        raise RuntimeError(
            "pmcx did not return per-photon seeds even with issaveseed=1.\n"
            "Perturbation MC cannot work without them. Check the pmcx version "
            "(replay needs a build with the seed buffer enabled), or set "
            "USE_PMC = False to fall back to full re-simulation.")
    return res, seeds, cfg


def replay_source(pmcx, base_cfg, seeds, vol_perturbed, prop, n_det,
                  voxel, detphotons=None, nphot=None, chunk=REPLAY_CHUNK):
    """Replay the saved seeds against a volume that now contains the nail.

    MCX needs BOTH halves of the baseline record: cfg['seed'] to reproduce each
    photon's random stream, and cfg['detphotons'] to know which detector that
    photon belongs to. Supplying only the seeds is rejected outright.

    Chunked because the seed and detp buffers are the only things here that
    scale with the number of DETECTED photons. Both are sliced on whichever
    axis actually indexes photons - and they must be sliced in LOCKSTEP, or
    photon k gets photon j's detector and the weights are quietly wrong.
    """
    seeds = np.asarray(seeds)
    n = nphot if nphot is not None else (seeds.shape[-1] if seeds.ndim > 1 else len(seeds))
    W = np.zeros(n_det)
    C = np.zeros(n_det, dtype=int)
    for lo in range(0, n, chunk):
        hi = min(n, lo + chunk)
        cfg = dict(base_cfg)
        cfg["vol"] = vol_perturbed
        cfg["prop"] = prop
        cfg["seed"] = _slice_photons(seeds, lo, hi, n)
        cfg["nphoton"] = int(hi - lo)
        cfg["replaydet"] = 0             # every detector
        cfg["issaveseed"] = 0
        if detphotons is not None:
            cfg["detphotons"] = _slice_photons(detphotons, lo, hi, n)
        res = pmcx.run(cfg)
        w, c = detector_weights(res, prop, n_det, voxel)
        W += w
        C += c
    return W, C


def validate_replay(pmcx, base_cfg, seeds, vol_baseline, prop, n_det, voxel,
                    W_reference, tol=0.02, detphotons=None, nphot=None):
    """Replay the UNPERTURBED volume and demand the baseline back.

    This is the whole safety net. If replay reproduces the baseline to within
    tolerance then the seeds, the detector mapping and the weight arithmetic
    all line up, and every perturbed replay after it is trustworthy. If it does
    not, the surrogate is silently wrong in a way no downstream statistic would
    reveal - the dOD values would simply be someone else's.
    """
    W, _ = replay_source(pmcx, base_cfg, seeds, vol_baseline, prop, n_det,
                         voxel, detphotons=detphotons, nphot=nphot)
    ref = np.maximum(W_reference, 1e-30)
    rel = np.abs(W - ref) / ref
    ok = bool(np.all(rel < tol))
    return ok, rel, W


class PMCBaseline:
    """The expensive part, computed once: for each source, the detected-photon
    seeds and the baseline detector weights.

    After this exists, a nail configuration costs one replay per source over a
    few hundred thousand photons instead of a fresh 1e8-photon simulation.
    """

    def __init__(self, pmcx, geo, grid, prop, nphoton, seed, optics=None,
                 label=""):
        self.geo, self.grid, self.prop = geo, grid, prop
        self.optics = optics or {}
        self.label = label
        self.n_det = len(geo["det_order"])
        det_list = [(geo["detectors"][d][0], geo["detectors"][d][1])
                    for d in geo["det_order"]]
        self.vol_base = build_volume(grid, None)
        self.cfgs, self.seeds, self.detp, self.nphot = [], [], [], []
        self.W = np.zeros((len(geo["src_order"]), self.n_det))
        self.C = np.zeros_like(self.W, dtype=int)

        t0 = time.time()
        for i, s in enumerate(geo["src_order"]):
            res, sd, cfg = run_source_saving_seeds(
                pmcx, self.vol_base, prop, grid, geo["sources"][s],
                det_list, nphoton, seed + i)
            self.W[i], self.C[i] = detector_weights(res, prop, self.n_det, grid.voxel)
            n = _n_photons(res, sd)
            dp = _raw_detp(res)
            if dp is None:
                raise RuntimeError(
                    "pmcx returned no detected-photon block. MCX replay needs "
                    "cfg['detphotons'] as well as cfg['seed'], so this run "
                    "cannot be replayed. Check savedetflag/issavedet.")
            self.cfgs.append(cfg)
            self.seeds.append(sd)
            self.detp.append(dp)
            self.nphot.append(n)
            print(f"    {s:>4}: {int(self.C[i].sum()):>8d} detected, "
                  f"{n:>8d} replayable  [{time.time()-t0:5.1f} s]")
        self.n_seeds = int(sum(self.nphot))
        print(f"  baseline {label} done in {time.time()-t0:.1f} s, "
              f"{self.n_seeds} photons retained "
              f"({100.0*self.n_seeds/(nphoton*len(geo['src_order'])):.3f}% of launched)")

    def validate(self, pmcx, tol=REPLAY_VALIDATE_TOL):
        print(f"\n  validating replay against the unperturbed volume {self.label}...")
        worst = 0.0
        for i, s in enumerate(self.geo["src_order"]):
            ok, rel, _ = validate_replay(pmcx, self.cfgs[i], self.seeds[i],
                                         self.vol_base, self.prop, self.n_det,
                                         self.grid.voxel, self.W[i], tol,
                                         detphotons=self.detp[i],
                                         nphot=self.nphot[i])
            worst = max(worst, float(rel.max()))
            if not ok:
                print(f"    {s}: WORST {rel.max():.3%} - FAIL")
                return False
        print(f"    all 8 sources reproduce the baseline, worst error {worst:.3%}")
        return True

    def frame(self, pmcx, nail, prop=None):
        """dOD-ready detector weights for one nail configuration."""
        prop = self.prop if prop is None else prop
        vol = build_volume(self.grid, nail)
        W = np.zeros_like(self.W)
        C = np.zeros_like(self.C)
        for i in range(len(self.geo["src_order"])):
            W[i], C[i] = replay_source(pmcx, self.cfgs[i], self.seeds[i],
                                       vol, prop, self.n_det, self.grid.voxel,
                                       detphotons=self.detp[i],
                                       nphot=self.nphot[i])
        return W, C


def build_baseline_bank(pmcx, geo, grid, nphoton, seed, n_bank=N_BASELINES):
    """Several baselines spread along the measured mu_eff curve.

    Replay cannot vary the SPONGE's optics - changing mus' would change every
    trajectory and break the guarantee the whole method rests on. So sponge
    randomisation has to happen at baseline-build time instead, and samples are
    round-robined across the bank.

    Each baseline sits at a different mu_eff drawn across the measured spread
    (0.098 +/- 0.004), with mua chosen and mus' solved from it, so every
    baseline is individually consistent with the measurement.
    """
    bank = []
    offsets = np.linspace(-1.5, 1.5, n_bank) if n_bank > 1 else np.array([0.0])
    for k, z in enumerate(offsets):
        mu_eff = float(MU_EFF_MEAN + z * MU_EFF_SD)
        mua = float(np.interp(k, [0, max(n_bank - 1, 1)],
                              [SPONGE_MUA_MIN, SPONGE_MUA_MAX]))
        musp = musp_from_mueff(mu_eff, mua)
        prop = build_properties(mua, musp, 0.5 * (NAIL_MUA_MIN + NAIL_MUA_MAX))
        lab = f"[{k+1}/{n_bank}] mu_eff={mu_eff:.4f} mua={mua:.4f} mus'={musp:.3f}"
        print(f"\n  {lab}")
        b = PMCBaseline(pmcx, geo, grid, prop, nphoton, seed + 137 * k,
                        optics={"mu_eff": mu_eff, "sponge_mua": mua,
                                "sponge_musp": musp},
                        label=f"[{k+1}/{n_bank}]")
        bank.append(b)
    return bank


def validate_surrogate(pmcx, geo, grid, prop, base, nphoton, rng, n_check,
                       max_err=VALIDATION_MAX_DOD_ERROR):
    """Cross-check the replay surrogate against full re-simulation.

    validate() already proves replay reproduces the BASELINE. This proves it
    reproduces the PERTURBED case too, which is the claim the dataset actually
    rests on. Costs n_check full frames - buy it once, not per sample.
    """
    idx, _ = kept_index(geo)
    print(f"\n  cross-checking {n_check} configurations against full MCX...")
    errs = []
    for k in range(n_check):
        nail, _ = sample_anomaly(np.random.default_rng([RNG_SEED, 900000 + k]), grid)
        W_pmc, _ = base.frame(pmcx, nail, prop)
        d_pmc = delta_od(base.W.ravel(), W_pmc.ravel())[idx]
        W_full, _ = simulate_frame(pmcx, geo, grid, prop, nail, nphoton,
                                   RNG_SEED + 7000 + k)
        d_full = delta_od(base.W.ravel(), W_full.ravel())[idx]
        e = np.abs(d_pmc - d_full)
        errs.append(e)
        print(f"    {k+1:>3}/{n_check}  z_tip={nail[2]:5.1f} mm  "
              f"|dOD|max {np.abs(d_full).max():.4f}  "
              f"pMC error: median {np.median(e):.5f} worst {e.max():.5f}")
    errs = np.array(errs)
    med, worst = float(np.median(errs)), float(errs.max())
    print(f"\n  median error {med:.5f} dOD, worst {worst:.5f} dOD, "
          f"tolerance {max_err:.5f}")
    if med > max_err:
        print("  *** SURROGATE REJECTED - it disagrees with full MCX ***")
        print("  Do NOT generate a dataset from it. Most likely causes, in order:")
        print("    - the nail medium does not share the sponge's mus/g/n, so")
        print("      trajectories diverge and replay is no longer exact")
        print("    - pmcx replay is not honouring the supplied seeds")
        print("    - the full-MCX comparison is itself MC-noise dominated;")
        print("      check |dOD|max above is well clear of the per-pair sigma")
        return False
    print("  surrogate ACCEPTED.")
    return True


# =============================================================================
# FEATURES
# =============================================================================
def load_detector_gains(path=None):
    """Per-detector response gains, measured 2026-08-15, spanning 24x.

    path=None resolves OPTODE_MAP at CALL time, not at import time. See
    load_geometry for why that distinction matters. This one is the more
    dangerous of the two: given the wrong file it does not raise, it prints a
    note and falls back to uniform gains, so the dataset is generated with the
    wrong noise weighting and nothing downstream looks unusual.

    These are used ONLY to weight the per-pair noise. They must never touch the
    features: dOD = log10(baseline/measurement) cancels any multiplicative
    per-detector factor exactly, so applying them would create a sim-to-real
    mismatch that the hardware does not have."""
    path = OPTODE_MAP if path is None else path
    try:
        with open(path, "r", encoding="utf-8") as fh:
            j = json.load(fh)
        g = j.get("_detector_response", {}).get("relative_gain", {})
        if g:
            return {k: float(v) for k, v in g.items()}
    except (OSError, ValueError) as e:
        # Say WHICH file and WHY. The silent version of this message sent a
        # run out with uniform noise weighting and no way to tell from the
        # output that anything had gone wrong.
        print(f"  [gain] could not read {path!r}: {type(e).__name__}: {e}")
    print("  [gain] no _detector_response in the map - assuming all gains = 1.0")
    print("         per-pair noise weighting will be uniform, which understates")
    print("         how much worse D10 and D20 are.")
    return {}


def kept_index(geo):
    """Indices into the flattened 8x8 grid for the pairs we simulate."""
    ns, nd = len(geo["src_order"]), len(geo["det_order"])
    keptset = {(p["src"], p["det"]) for p in geo["kept"]}
    idx = [i * nd + k for i, s in enumerate(geo["src_order"])
           for k, d in enumerate(geo["det_order"]) if (s, d) in keptset]
    assert len(idx) == len(geo["kept"])
    return np.array(idx, dtype=int), ns * nd


def delta_od(baseline_W, meas_W, eps=1e-30):
    """dOD = log10(baseline / measurement), the same quantity data_logger
    produces from hardware. Positive means the anomaly ATTENUATED that path."""
    b = np.maximum(baseline_W, eps)
    m = np.maximum(meas_W, eps)
    return np.log10(b / m)


# =============================================================================
# PHOTON BUDGET CHECK  -  run this before committing to a long job
# =============================================================================
def measure_mc_noise(pmcx, geo, grid, prop, nail, nphoton, seed_a, seed_b):
    """MEASURE sigma_MC(dOD) instead of predicting it.

    The analytic 0.614/sqrt(Ndet) assumes the baseline and the perturbed run
    are statistically INDEPENDENT. With correlated sampling they are not, by
    design, and the formula then overestimates the noise by however much the
    correlation is buying - which is the whole point and cannot be known
    without measuring it.

    So: generate the same dOD vector twice with different photon seeds, and
    take the scatter between the two.  sigma = |d1 - d2| / sqrt(2).
    """
    idx, _ = kept_index(geo)
    out = []
    for sd in (seed_a, seed_b):
        b_W, _ = simulate_frame(pmcx, geo, grid, prop, None, nphoton, sd)
        n_seed = sd if CORRELATED_SAMPLING else sd + 500
        n_W, _ = simulate_frame(pmcx, geo, grid, prop, nail, nphoton, n_seed)
        out.append(delta_od(b_W.ravel(), n_W.ravel())[idx])
    return np.abs(out[0] - out[1]) / math.sqrt(2.0), out[0]


def photon_budget_check(counts, geo, sigma_mc=None, dod=None, nphoton=None):
    """Decide whether the budget is good enough, per pair, against MEASURED
    hardware noise rather than one global constant.

    Two separate questions, both of which have to pass:
      1. Is MC noise small next to the INSTRUMENT's own noise on that pair?
         If not, the simulation is not reproducing the hardware, it is
         reproducing its own sampling error.
      2. Is MC noise small next to the SIGNAL we need to detect? If not, the
         feature carries no information at any hardware noise level.
    """
    idx, _ = kept_index(geo)
    flat = counts.ravel()[idx]
    kept = geo["kept"]
    print("\n--- photon budget on the %d kept pairs ---" % len(kept))
    print(f"  detected photons: min {flat.min():.0f}  median {np.median(flat):.0f} "
          f"max {flat.max():.0f}")

    analytic = 0.614 / np.sqrt(np.maximum(flat, 1))
    if sigma_mc is None:
        sigma_mc = analytic
        how = "PREDICTED from photon counts (assumes independent runs)"
    else:
        gain = np.median(analytic / np.maximum(sigma_mc, 1e-12))
        how = (f"MEASURED from two seeds. Correlated sampling is buying "
               f"{gain:.1f}x versus the independent-run formula.")
    print(f"  sigma_MC: {how}")

    hw = np.array([HW_SIGMA_DOD.get(p["det"], HW_SIGMA_DEFAULT) for p in kept])
    ratio = sigma_mc / hw

    # Compare MC noise to the signal THAT PAIR actually carries, not to one
    # global constant.
    #
    # The previous version divided every pair by WEAKEST_NAIL_DOD = 0.01. That
    # is the weakest signal anywhere in the array, so it condemned pairs whose
    # real dOD is 0.05 for being noisy at a level they never operate at, while
    # letting through pairs that carry almost no signal at all. `dod` was even
    # passed into this function and then ignored - my error.
    #
    # A pair is useful when its own signal stands above its own noise. That is
    # the only comparison that means anything.
    if dod is not None:
        sig = np.maximum(np.abs(np.asarray(dod)), 1e-9)
        sig_label = "measured per-pair |dOD| from the probe nail"
    else:
        sig = np.full(len(kept), WEAKEST_NAIL_DOD)
        sig_label = f"assumed global {WEAKEST_NAIL_DOD} dOD (no probe supplied)"
    sig_frac = sigma_mc / sig
    print(f"  signal reference: {sig_label}")

    print(f"\n  {'pair':>12} {'sep':>6} {'Ndet':>8} {'sigma_MC':>10} "
          f"{'sigma_hw':>10} {'MC/hw':>7} {'MC/signal':>10}")
    order = np.argsort(-ratio)
    for i in order[:6]:
        p = kept[i]
        print(f"  {p['src']+'->'+p['det']:>12} {p['sep_mm']:6.1f} {flat[i]:8.0f} "
              f"{sigma_mc[i]:10.5f} {hw[i]:10.5f} {ratio[i]:7.1f} {sig_frac[i]:10.2f}")

    bad_hw  = int((ratio > MC_NOISE_TARGET_RATIO).sum())
    bad_sig = int((sig_frac > MC_NOISE_MAX_FRACTION_OF_SIGNAL).sum())
    print(f"\n  pairs with MC noise > {MC_NOISE_TARGET_RATIO:.0f}x the instrument : "
          f"{bad_hw}/{len(kept)}")
    print(f"  pairs with MC noise > {MC_NOISE_MAX_FRACTION_OF_SIGNAL:.0%} of the weakest signal : "
          f"{bad_sig}/{len(kept)}")

    if bad_sig:
        # How many photons to rescue EVERY pair, versus how many to rescue the
        # pairs that are worth rescuing. These are usually very different
        # numbers, and the first one is what makes projects unaffordable.
        srt = np.sort(sig_frac)[::-1]
        worst = float(srt[0])
        need_all = (nphoton or N_PHOTONS) * (worst / MC_NOISE_MAX_FRACTION_OF_SIGNAL) ** 2
        print(f"\n  *** {bad_sig} pair(s) below the SNR floor at this budget ***")
        print(f"\n  {'drop the N worst pairs':>24} {'photons needed for the rest':>29}")
        for k in (0, 2, 4, 6, 8, 12):
            if k >= len(srt):
                break
            w = float(srt[k])
            nd = (nphoton or N_PHOTONS) * (w / MC_NOISE_MAX_FRACTION_OF_SIGNAL) ** 2
            hrs = 400 * 16 * (296.8 / 8) * (nd / 1e8) / 3600
            print(f"  {k:>24d} {nd:>18.1e}   ({hrs:>5.0f} GPU-h for 400 samples)")
        print(f"\n  Keeping all {len(kept)} pairs costs {need_all:.1e} photons.")
        print(f"  The curve above is the honest trade. A pair whose own signal")
        print(f"  never clears its own noise contributes nothing at ANY photon")
        print(f"  count - buying it is buying noise at high resolution.")
        return False
    if bad_hw:
        print(f"\n  ACCEPTABLE. {bad_hw} pair(s) are noisier in simulation than in")
        print(f"  hardware, but all of them still resolve the weakest anomaly.")
        print(f"  Simulated noise at or above the instrument's own level acts as")
        print(f"  domain randomisation - the network learns not to trust those")
        print(f"  pairs too much, which is correct behaviour on the real rig.")
        return True
    print("\n  budget OK on both criteria.")
    return True


# =============================================================================
# MAIN
# =============================================================================
def sample_anomaly(rng, grid):
    """Draw one nail placement plus the optical nuisance parameters.

    Returns (nail, optics) where
        nail   = (x_mm, y_mm, z_tip_mm, taper_len_mm)
        optics = dict of the drawn sponge/nail properties

    THE LABEL SPACE IS (x, y, z_tip). It is NOT (x, y, z, r).

    The original plan predicted a radius as a fourth output. With a rigid nail
    that is not a free parameter: the radius everywhere along the shank follows
    from the tip depth and the nail's own fixed taper. Asking the network for a
    fourth number that is a deterministic function of the third would teach it
    to output a redundant value, and any apparent accuracy on it would be
    accuracy on z_tip wearing a different hat.

    taper_len is carried in the file so it can be turned into a label later if
    you ever use nails of different shapes - but with one nail it is a
    constant, and a constant is not a label.
    """
    taper = NAIL_TAPER_LEN_MM          # measured constant, see the header
    lo, hi = reachable_z_tip_range()
    z_tip = rng.uniform(lo, hi)

    # The nail enters at a face, so only its own radius has to clear the
    # footprint edge - unlike a buried sphere, there is no depth-dependent
    # margin to respect.
    m = NAIL_R_HEAD_MM + 0.5
    x = rng.uniform(-23.75 + m, 13.75 - m)
    y = rng.uniform(-21.5 + m, 21.5 - m)

    mu_eff = float(rng.normal(MU_EFF_MEAN, MU_EFF_SD))
    mu_eff = float(np.clip(mu_eff, 0.06, 0.14))
    for _ in range(50):
        mua = float(rng.uniform(SPONGE_MUA_MIN, SPONGE_MUA_MAX))
        try:
            musp = musp_from_mueff(mu_eff, mua)
        except ValueError:
            continue
        if musp > 0.05:
            break
    else:
        mua, musp = 0.003, musp_from_mueff(mu_eff, 0.003)

    optics = {"mu_eff": mu_eff, "sponge_mua": mua, "sponge_musp": musp,
              "nail_mua": float(rng.uniform(NAIL_MUA_MIN, NAIL_MUA_MAX))}
    return (x, y, z_tip, taper), optics


def pair_noise_sigma(geo, counts, det_gain, instr_floor_dod=0.005):
    """Per-pair sigma(dOD), combining Monte-Carlo and instrument noise.

    Two things make pairs unequal, and both belong here:

      MC noise      0.614/sqrt(Ndet)  - long separations detect fewer photons.
      instrument    scales as 1/gain  - the array's detector gains span 24x
                    (D15 = 1.00 down to D20 = 0.041), so a pair landing on D20
                    carries ~24x the dOD noise of the same pair on D15.

    Note the gains do NOT belong in the FEATURES. dOD = log10(b/m) and a
    multiplicative per-detector gain cancels exactly. It survives only here, in
    how much a pair should be TRUSTED. Applying gain to the features as well
    would be double counting, and would inject a sim-to-real difference that
    does not exist in the hardware.
    """
    nd = len(geo["det_order"])
    sigma = np.zeros_like(counts, dtype=float)
    for i in range(counts.shape[0]):
        for k in range(nd):
            det = geo["det_order"][k]
            mc = 0.614 / math.sqrt(max(counts[i, k], 1.0))
            # Use the MEASURED per-detector repeatability where we have it.
            #
            # The old form was instr_floor_dod / gain with a 0.005 floor. The
            # 1/gain shape is right - it tracks the measurement well - but the
            # scale was 9x to 16x too pessimistic, because 0.005 was the
            # acceptance GATE for the whole array, not the noise of one pair.
            # That inflated every sigma in the dataset by roughly an order of
            # magnitude and made a perfectly good dataset report a median SNR
            # of 0.3 when the truth was nearer 3.
            if det in HW_SIGMA_DOD:
                instr = HW_SIGMA_DOD[det]
            else:
                g = det_gain.get(det, 1.0)
                instr = 0.0005 / max(g, 1e-3)
            sigma[i, k] = math.hypot(mc, instr)
    return sigma


def main():
    import pmcx

    print("=" * 70)
    print("SpongeNet MCX dataset generator")
    print("=" * 70)

    geo = load_geometry()
    print(f"sources  : {geo['src_order']}")
    print(f"excluded : {sorted(geo['excluded'])}")
    print(f"features : {len(geo['kept'])} kept pairs "
          f"({min(p['sep_mm'] for p in geo['kept']):.1f}-"
          f"{max(p['sep_mm'] for p in geo['kept']):.1f} mm)")

    grid = Grid(SPONGE_X_MM, SPONGE_Y_MM, SPONGE_Z_MM, VOXEL_MM)
    print(f"domain   : {grid.describe()}")
    if NAIL_R_TIP_MM < grid.voxel:
        print(f"  NOTE tip radius {NAIL_R_TIP_MM} mm < voxel {grid.voxel} mm - the")
        print(f"       last few mm of the nail are sub-voxel. That is acceptable")
        print(f"       (the tip carries little of the perturbation) but it does")
        print(f"       mean depth resolution near z_tip is voxel-limited.")

    # ---- insertion geometry, loudly ---------------------------------------
    for prob in validate_nail_geometry():
        print(f"  *** NAIL GEOMETRY: {prob}")
    lo, hi = reachable_z_tip_range()
    want_lo, want_hi = NAIL_Z_MIN_MM, min(NAIL_Z_MAX_MM, SPONGE_Z_MM - 2.0)
    print(f"nail     : enters the {NAIL_ENTRY.upper()} face, "
          f"{NAIL_LEN_MM:.0f} mm long, {NAIL_TAPER_LEN_MM:.0f} mm taper")
    print(f"           tip depth (below the TOP face) {lo:.1f}-{hi:.1f} mm")
    if NAIL_ENTRY == "bottom":
        print(f"           that means driving it "
              f"{SPONGE_Z_MM - hi:.0f}-{SPONGE_Z_MM - lo:.0f} mm in from below")
    if lo > want_lo + 0.05 or hi < want_hi - 0.05:
        print(f"  *** WARNING: the nail cannot cover the full sensitive depth.")
        print(f"      wanted {want_lo:.1f}-{want_hi:.1f} mm, "
              f"can only reach {lo:.1f}-{hi:.1f} mm.")
        print(f"      Labels outside the reachable range will never appear in")
        print(f"      training, so the network will not be able to report them")
        print(f"      even if the operator manages to produce one.")
        if hi - lo < 6.0:
            print(f"      A {hi - lo:.1f} mm span is too narrow to learn depth")
            print(f"      from. Use a longer nail or a thinner block first.")

    det_gain = load_detector_gains()
    idx, n_full = kept_index(geo)

    # ---- baseline, empty sponge ------------------------------------------
    # The baseline must use the SAME optics as the sample it is differenced
    # against, or dOD picks up the optics change instead of the nail. So the
    # baseline is re-run per sample. That doubles the cost and is not optional:
    # differencing against a single fixed-optics baseline would make mu_eff
    # randomisation leak straight into the labels.
    print("\nrunning a probe baseline to check the photon budget...")
    t0 = time.time()
    probe_optics = {"sponge_mua": 0.003,
                    "sponge_musp": musp_from_mueff(MU_EFF_MEAN, 0.003),
                    "nail_mua": 100.0}
    probe_prop = build_properties(probe_optics["sponge_mua"],
                                  probe_optics["sponge_musp"],
                                  probe_optics["nail_mua"])
    base_W, base_C = simulate_frame(pmcx, geo, grid, probe_prop, None,
                                    N_PHOTONS, RNG_SEED)
    print(f"  done in {time.time()-t0:.1f} s")

    # Measure sigma_MC rather than predicting it. Costs three more frames and
    # settles a question that otherwise gets answered by guesswork.
    print("\nmeasuring the ACTUAL dOD noise (2 more seeds, ~3 frames)...")
    probe_nail = (-5.0, 0.0, 12.0, NAIL_TAPER_LEN_MM)
    sigma_mc, probe_dod = measure_mc_noise(pmcx, geo, grid, probe_prop,
                                           probe_nail, N_PHOTONS,
                                           RNG_SEED + 11, RNG_SEED + 22)
    print(f"  probe nail at x=-5 y=0 z_tip=12 mm gives |dOD| up to "
          f"{np.abs(probe_dod).max():.4f}")
    if not photon_budget_check(base_C, geo, sigma_mc, probe_dod, N_PHOTONS):
        print("\nStopping. Fix the budget and re-run.")
        return

    # ---- resume from a checkpoint if Colab dropped ------------------------
    X, Y, S, start = [], [], [], 0
    if os.path.exists(CKPT_NPZ):
        ck = np.load(CKPT_NPZ)
        X, Y, S = list(ck["X"]), list(ck["Y"]), list(ck["sigma"])
        start = len(X)
        print(f"\nresuming from checkpoint at sample {start}")

    print(f"\ngenerating {N_SAMPLES} nail configurations...")
    # ---- build the pMC baseline once -------------------------------------
    bank = []
    if USE_PMC:
        print(f"\nbuilding {N_BASELINES} pMC baselines - the only expensive pass...")
        bank = build_baseline_bank(pmcx, geo, grid, N_PHOTONS, RNG_SEED + 31)
        for b in bank:
            if not b.validate(pmcx):
                print("\n*** REPLAY DOES NOT REPRODUCE THE BASELINE ***")
                print("Every dOD built on it would be wrong. Set USE_PMC = False")
                print("to fall back to full re-simulation, or fix the replay path.")
                return
        # Cross-check the surrogate on ONE baseline. If replay is exact there it
        # is exact everywhere - the mechanism does not depend on which optics
        # the baseline was built at.
        if not validate_surrogate(pmcx, geo, grid, bank[0].prop, bank[0],
                                  N_PHOTONS, None, N_VALIDATION_SAMPLES):
            return
        per = 16 * (296.8 / 8) * (N_PHOTONS / 1e8)
        avg = int(np.mean([b.n_seeds for b in bank]))
        print(f"\n  full re-simulation: ~{per/60:.1f} min/sample "
              f"= {N_SAMPLES*per/3600:.0f} GPU-h for {N_SAMPLES} samples.")
        print(f"  pMC replays ~{avg} photons/frame instead of {int(N_PHOTONS)*8}"
              f"  ({100.0*avg/(N_PHOTONS*8):.3f}%).")
        print(f"  {N_BASELINES} baselines give {N_BASELINES} points on the "
              f"mu_eff curve; samples round-robin across them.")

    for i in range(start, N_SAMPLES):
        # RESUME SAFETY: seed per SAMPLE INDEX, never from one stream advanced
        # by the loop. A single rng seeded before the loop restarts from
        # scratch after a Colab disconnect, so sample 25 would draw exactly
        # what sample 0 drew and the dataset would silently fill with
        # duplicates - identical labels, identical features, invisible in any
        # summary statistic. Keying the seed to i makes every sample a pure
        # function of its index: resumable, reproducible, order-independent.
        rng = np.random.default_rng([RNG_SEED, i])
        nail, optics = sample_anomaly(rng, grid)
        prop = build_properties(optics["sponge_mua"], optics["sponge_musp"],
                                optics["nail_mua"])
        seed = RNG_SEED + 1000 * (i + 1)
        if bank:
            # Round-robin across the baseline bank. The SPONGE optics come from
            # whichever baseline this sample uses - they cannot be redrawn here,
            # because replay reproduces the trajectories of the run it was built
            # from. The NAIL's mua is still free: it changes absorption only, so
            # it is exactly what replay handles.
            base = bank[i % len(bank)]
            optics = dict(optics)
            optics.update(base.optics)
            b_W, b_C = base.W, base.C
            prop_i = build_properties(base.optics["sponge_mua"],
                                      base.optics["sponge_musp"],
                                      optics["nail_mua"])
            W, C = base.frame(pmcx, nail, prop_i)
        else:
            # SAME seed for both runs unless explicitly disabled - see
            # CORRELATED_SAMPLING at the top. Free variance reduction.
            nail_seed = seed if CORRELATED_SAMPLING else seed + 500
            b_W, b_C = simulate_frame(pmcx, geo, grid, prop, None, N_PHOTONS, seed)
            W, C = simulate_frame(pmcx, geo, grid, prop, nail, N_PHOTONS, nail_seed)

        d = delta_od(b_W.ravel(), W.ravel())[idx]
        sig = pair_noise_sigma(geo, np.minimum(b_C, C), det_gain).ravel()[idx]
        X.append(d)
        Y.append((nail[0], nail[1], nail[2]))       # x, y, z_tip  - 3 labels
        S.append(np.concatenate([sig, [nail[3], optics["mu_eff"],
                                       optics["sponge_mua"],
                                       optics["sponge_musp"],
                                       float(i % len(bank)) if bank else -1.0]]))

        if (i + 1) % 10 == 0 or i == start:
            el = time.time() - t0
            print(f"  {i+1:5d}/{N_SAMPLES}  x={nail[0]:+6.1f} y={nail[1]:+6.1f} "
                  f"z_tip={nail[2]:5.1f} taper={nail[3]:4.1f}  "
                  f"dOD max {np.abs(d).max():.4f}  SNR {np.abs(d).max()/max(sig.min(),1e-12):5.1f}  "
                  f"[{el/60:.1f} min]")
        if (i + 1) % CKPT_EVERY == 0:
            np.savez_compressed(CKPT_NPZ, X=np.array(X), Y=np.array(Y),
                                sigma=np.array(S))

    X = np.array(X, dtype=np.float32)
    Y = np.array(Y, dtype=np.float32)
    S = np.array(S, dtype=np.float32)

    np.savez_compressed(
        OUT_NPZ,
        X=X, Y=Y,
        sigma_and_nuisance=S,
        sigma_cols=np.array([f"sigma_pair_{i}" for i in range(len(idx))]
                            + ["taper_len_mm", "mu_eff", "sponge_mua",
                               "sponge_musp", "baseline_index"]),
        baseline_weights=base_W.astype(np.float32),
        baseline_counts=base_C,
        pair_src=np.array([p["src"] for p in geo["kept"]]),
        pair_det=np.array([p["det"] for p in geo["kept"]]),
        pair_sep_mm=np.array([p["sep_mm"] for p in geo["kept"]], dtype=np.float32),
        pair_excluded=np.array([p["src"] in geo["excluded"] for p in geo["kept"]]),
        y_labels=np.array(["x_mm", "y_mm", "z_tip_mm"]),
        nail_shape=np.array([NAIL_R_TIP_MM, NAIL_R_HEAD_MM]),
        # Full three-section profile, so a checkpoint can always be traced back
        # to the physical object it was trained on.
        nail_profile=np.array([NAIL_TIP_DIA_MM, NAIL_DIA_MM, NAIL_HEAD_DIA_MM,
                               NAIL_TAPER_LEN_MM, NAIL_SHAFT_LEN_MM,
                               NAIL_HEAD_LEN_MM], dtype=np.float32),
        nail_profile_keys=np.array(["tip_dia_mm", "shaft_dia_mm", "head_dia_mm",
                                    "taper_len_mm", "shaft_len_mm",
                                    "head_len_mm"]),
        sponge_mm=np.array([SPONGE_X_MM, SPONGE_Y_MM, SPONGE_Z_MM],
                           dtype=np.float32),
        # Which face the nail came in through. A model trained on one and fed
        # the other will still emit three confident numbers, so this travels
        # WITH the data rather than living only in a comment.
        nail_entry=np.array(NAIL_ENTRY),
        nail_len_mm=NAIL_LEN_MM,
        z_tip_range_mm=np.array(reachable_z_tip_range(), dtype=np.float32),
        detector_gain=np.array([det_gain.get(d, 1.0) for d in geo["det_order"]],
                               dtype=np.float32),
        voxel_mm=VOXEL_MM,
        n_photons=N_PHOTONS,
        excluded_sources=np.array(sorted(geo["excluded"])),
    )
    if os.path.exists(CKPT_NPZ):
        os.remove(CKPT_NPZ)

    print(f"\nsaved {OUT_NPZ}")
    print(f"  X {X.shape}   Y {Y.shape}")
    print(f"  dOD range {X.min():.4f} .. {X.max():.4f}")
    print(f"  |dOD| median {np.median(np.abs(X)):.4f}")
    print("\nSanity check before training: |dOD| should grow with anomaly radius")
    print("and shrink with depth. If it does not, the geometry mapping is wrong.")


if __name__ == "__main__":
    main()
