# Questions for the Supervisor — MCX Simulation Design (Task 4)

**Purpose:** every parameter below is something MCX needs as an explicit number. Where we can't get an answer, we must simulate a *range* and the training set grows — so each unanswered question directly costs us simulation time and model accuracy.

**How to use this:** the ⭐ items are blocking — we cannot start building the volume without them. The rest can be estimated with stated assumptions if the supervisor doesn't know.

---

## A. The Sponge (background medium)

### A1. Identity and procurement ⭐
1. **Can we have a physical sample of the exact sponge that will be used for testing?** Ideally the same batch. If we can hold it, we can measure most of the following ourselves and stop asking.
2. What is the manufacturer / product name / part number?
3. Is it a **household cleaning sponge**, a **polyurethane foam block**, a **melamine foam** (Magic Eraser type), or a **cellulose** sponge? These have very different pore structures and therefore very different μ_s′.
4. **What colour is it?** This matters more than it sounds — a yellow or green dyed sponge has substantially higher μ_a at 740 nm than at 850 nm, which will break the two-wavelength ratio we're relying on. A white or uncoloured sponge is far easier to model.

### A2. Geometry ⭐
5. **Exact outer dimensions (length × width × height, in mm)?** Our optode array footprint is 37.5 × 43.0 mm, so the sponge must be meaningfully larger than that in x and y or we get edge effects that MCX must model as a boundary rather than as semi-infinite.
6. **What is the thickness (depth) of the sponge?** Our array probes to roughly 5–25 mm depth. If the sponge is 10 mm thick, most of our long-separation channels are measuring the table underneath. If it's 100 mm thick, our deep channels see nothing useful.
7. Is the sponge a **single solid block**, or several layers/pieces stacked?
8. Does it have a **skin / rind / denser surface layer** on the face the PCB will press against? Many foams do, and it's a distinct optical layer in the model.
9. What sits **underneath** the sponge during the test — a black cloth, a white table, a metal bench, air? MCX needs the bottom boundary condition, and a reflective surface underneath will contaminate every long-separation channel.

### A3. Physical state ⭐
10. **Will the sponge be tested dry, or wetted?** This is one of the highest-impact questions on the list. Dry foam is air-filled: extremely high scattering, very low absorption. Water-saturated foam has water's absorption band, and at 850 nm water absorbs measurably more than at 740 nm. The two states are almost different experiments.
11. If wetted: **with what — plain water, water + intralipid, water + ink/dye, saline?** And what is the saturation fraction (fully soaked, damp, %by weight)?
12. If wetted: **how do we control for drying during the measurement session?** A sponge that dries over 20 minutes gives us a drifting baseline that the network will interpret as a moving tumor.
13. Is the sponge **compressed** by the PCB pressing on it? If so, by how much? Compression changes local density and therefore local μ_s′ right where the optodes are.

### A4. Optical properties ⭐
14. **Do we have measured μ_a and μ_s′ for this sponge at 740 nm and 850 nm?** If yes, that's the single most valuable number on this page.
15. If not measured — **is there any equipment available to measure them** (integrating sphere, time-resolved system, a reference phantom)? Or an existing literature value the supervisor trusts?
16. If we must assume: does the supervisor accept a starting assumption of **μ_s′ ≈ 0.5–2.0 /mm, μ_a ≈ 0.001–0.02 /mm, g = 0.9, n = 1.4**? (See §F1 — this assumed range is what forces us to simulate multiple property sets.)
17. **Refractive index** of the sponge material — should we model it as bulk polymer (n ≈ 1.5) or as effective-medium air-foam (n closer to 1.05–1.2)? For dry foam the effective index is much closer to air than people expect, and it changes the boundary reflection significantly.
18. Is the medium **optically homogeneous at our scale**, or are there visible large pores / voids that we should model as structure rather than as a bulk μ_s′?

---

## B. The Simulated Tumor (inclusion)

### B1. Material ⭐
19. **What material will the tumor be made of?** The prompt mentions liquid or plasticine — please pin it down, because they behave completely differently:
    - **Plasticine/clay:** solid, opaque, high μ_a, sharp boundary, easy to model as a hard sphere. Also easy to place repeatably.
    - **Liquid in a container:** we then need the container's optical properties too (see B7).
    - **Liquid injected directly:** it will wick into the sponge and have no defined boundary — very hard to model, and I'd push back on this option.
20. If plasticine: **what colour?** Black, brown and red plasticine have wildly different NIR absorption. Black is the strongest contrast and the easiest case.
21. If liquid: **what liquid — intralipid, milk, ink solution, dyed water, blood-mimicking phantom?** And at what concentration?
22. **Is the tumor primarily absorbing, primarily scattering, or both** relative to the sponge? A purely absorbing inclusion and a purely scattering inclusion produce different signatures, and the network needs to be trained on the right one.
23. **Do we have measured (or estimable) μ_a and μ_s′ for the tumor material at 740 nm and 850 nm?** Failing that, what contrast ratio should we assume (e.g. "tumor μ_a is 10× the background")?

### B2. Geometry ⭐
24. **What is the range of radii we will be tested on?** The requirements ask the network to output `r`, so we need min, max, and the increments actually available (e.g. "5, 8, 10, 15 mm" — three or four discrete balls, or a continuous range?).
25. **How many distinct tumor sizes physically exist** for the test? If it's three plasticine balls, that's a 3-class problem, not a regression — and that changes the network design.
26. **Is the tumor spherical?** Or will it be irregular / a lump / a cylinder? MCX can do any shape but we must know which.
27. If irregular: **can we get a photo, or measure it with calipers,** so we can build the actual geometry?
28. **Will there ever be more than one inclusion at a time?** The current requirement implies a single tumor. Please confirm, because multi-inclusion is a much harder learning problem.

### B3. Placement ⭐
29. **What is the range of depths (z) the tumor will be placed at?** Our array's realistic sensitivity is ~5–25 mm below the PCB face. Anything shallower than 5 mm or deeper than 25 mm we will simply not detect, and we should establish that expectation now rather than after the demo.
30. **What is the range of lateral positions (x, y)?** Confined to under the optode array, or anywhere in the sponge including the edges?
31. **How is the tumor physically inserted** — cut a slot and close it, pre-formed cavity, insert through a hole from the side, sandwich between two sponge halves? Each of these leaves a different air gap / seam that MCX should ideally model, because a cut seam is a strong optical discontinuity.
32. **How accurately is the position known?** If the supervisor places it "roughly in the middle", our ground-truth labels have several mm of error and we should not expect sub-mm regression accuracy.
33. **What is the coordinate origin and axis convention for the test?** We use PCB-centered coordinates (see the JSON). We need an unambiguous mapping between "the supervisor's position" and our (x, y, z). Suggestion: agree that z = 0 is the sponge's top surface where the PCB touches, +z is downward into the sponge, and x/y match the PCB's own axes.

### B4. Container (if liquid)
34. What is the container — a **latex balloon, plastic vial, thin-walled sphere, gel capsule**?
35. Wall material, wall thickness, and is the wall **transparent, translucent, or coloured** in NIR?
36. Is the container **filled completely** (no air bubble)? An air bubble is a huge optical discontinuity.

---

## C. The Measurement Setup

37. **How is the PCB coupled to the sponge?** Direct contact, or is there a gap / spacer / transparent window between the optodes and the foam? Any air gap changes the coupling dramatically and must be in the model.
38. **What pressure is applied,** and is it repeatable between runs? (See A13.)
39. **Is the whole assembly light-tight** — enclosed in a dark box, covered with black cloth, or open to the room? This determines how hard we have to work on ambient rejection (see the strategy document).
40. **What is the ambient lighting during the test** — fluorescent, LED panels, daylight, dark room?
41. **Is the PCB position fixed** relative to the sponge across runs, or repositioned each time? If repositioned, that's another source of label noise.
42. **Will the PCB be rotated or moved** to collect multiple views of the same phantom? (Relevant: our array has a coverage hole at x > +5 mm — see strategy doc §0.4 — and a 180° rotation would fill it.)

---

## D. Optical Source & Detector Characteristics

These are needed to define the MCX source and detector definitions correctly.

43. **Confirmed peak wavelengths and spectral bandwidth (FWHM)** of the two LED types? Datasheet says 740 nm (Marktech MTSM0074-843-IR) and 850 nm (Würth 15412085A3060), but LED centre wavelength drifts with drive current and temperature, sometimes by 10–20 nm. Does the supervisor want us to model a single wavelength or the full spectral band?
44. **What is the LED emission profile** — Lambertian, or a narrower cone? The Würth part is SMD reverse-mount shining *through* the PCB; the Marktech is a 1206 dome. These are different angular distributions and MCX needs the right `srctype` for each.
45. ⚠️ **The 850 nm LEDs shine through the PCB.** What is the PCB substrate thickness and is there a drilled aperture, or do the photons pass through FR4? FR4 is highly attenuating and scattering in NIR. **This could mean the 850 nm channels are 10–100× weaker than the 740 nm channels** for purely mechanical reasons. Please confirm how these are mounted — this is worth checking with a multimeter and a phone camera before we simulate anything.
46. **What is the actual forward current per LED,** and are the LEDs driven directly from the PCA9685 outputs (25 mA/channel limit) or through driver transistors?
47. **What is the effective active area of the VBPW34S detectors** as mounted, and is there an aperture/mask limiting it? MCX detector radius must match.
48. **Detector angular acceptance / numerical aperture** — full hemisphere, or restricted by the package and any solder mask around it?
49. **Is there any optical isolation between adjacent optodes** (black mask, physical barriers)? Without it, direct surface leakage from LED to detector can dominate the diffuse signal, especially for the shorter separations.
50. **TIA feedback resistance and bandwidth** — needed to convert MCX's output (photon weight / fluence) into predicted volts so we can compare simulation to hardware. Also needed to predict settling time (strategy doc §1.5).

---

## E. Test Protocol and Success Criteria

51. **How many test cases will we be evaluated on?** Number of distinct (position, size) combinations.
52. **What accuracy is considered a pass?** "Within 5 mm" and "within 15 mm" are very different engineering targets and would lead us to different network architectures.
53. **Is `z` (depth) weighted equally with `x`,`y`?** Depth is intrinsically much harder in reflectance NIRS — we should set expectations that lateral accuracy will be several times better than depth accuracy.
54. **Will we be allowed a baseline / reference measurement of the sponge with no tumor** before each test? This is enormously helpful — differential measurements (with-tumor minus without-tumor) remove all the unknown coupling and sponge-property errors at a stroke. **If the answer is yes, half the questions in section A become much less critical.** This is probably the single highest-leverage question on this page.
55. **Can we do a calibration/training session on the actual physical setup** before the evaluation, so we can fine-tune the simulation-trained network on real data? (Sim-to-real transfer without any real data is the main technical risk in this project.)
56. **How long is the test session,** and can we take repeated measurements per case?
57. **Is the tumor visible/known to us during the test,** or is it blind?
58. **Is the sponge the same physical piece** for training-calibration and for the final test?

---

## F. Simulation Scope — decisions we need the supervisor to sign off on

59. **How much uncertainty should we simulate over?** Every unknown optical property becomes an axis in the training set. If we must sweep μ_a over 4 values × μ_s′ over 4 values × 3 tumor contrasts, the dataset is 48× larger than if the properties are known. **We would like agreement that we will simulate a bounded range and document the assumption**, rather than trying to cover everything.
60. **Voxel resolution:** we propose **0.5 mm** isotropic voxels (a 60 × 60 × 40 mm volume at 0.5 mm = 120 × 120 × 80 = 1.15 M voxels, comfortable for MCX). At 0.5 mm the smallest plausible tumor (r = 3 mm) is still 12 voxels across. Does the supervisor agree, or do they want finer?
61. **Photon count per source:** we propose 10⁸–10⁹ per source position. The far pairs (ρ > 40 mm) need the high end to get acceptable variance. Is GPU time available for this? What hardware do we have?
62. **Do we model both wavelengths separately** (two full runs per configuration) — yes, we believe so, since the tumor contrast is wavelength-dependent and that contrast is the network's main cue.
63. **Should we simulate the invalid (< 15 mm) pairs too?** Our recommendation: yes, simulate all 128, and let the network decide which to use — but exclude them from the primary feature set as the requirements specify.
64. **Does the supervisor want us to model the PCB itself** as an absorbing boundary above the sponge (which it is — a dark FR4 slab), rather than assuming an open air boundary? This is a real effect and we think it should be included.

---

## G. Fallback — if the supervisor can't answer

If most of section A and B come back as "we'll see on the day", our recommendation is:

1. **Push hard for a physical sponge sample** (A1) — one sample removes the need for a dozen answers.
2. **Push hard for the no-tumor baseline measurement** (Q54) — differential measurement is our best defence against unknown optical properties.
3. Otherwise: build the simulation with a **parameterised sweep** over μ_a ∈ {0.002, 0.005, 0.01, 0.02} /mm and μ_s′ ∈ {0.5, 1.0, 2.0} /mm, train the network with these as **domain-randomisation nuisance parameters** (so it learns to be invariant to them rather than assuming one value), and accept a larger dataset and a modest accuracy cost. This is the standard sim-to-real approach and it is robust, but it is strictly worse than knowing the real numbers.

---

## Priority shortlist — if you only get five minutes with the supervisor

1. **Can we have a sample of the exact sponge?** (Q1)
2. **Will we get a no-tumor baseline measurement before each test?** (Q54)
3. **Sponge dimensions — especially thickness — and dry or wet?** (Q5, Q6, Q10)
4. **What is the tumor made of, and what radii exist?** (Q19, Q24)
5. **What depth range will the tumor be placed at?** (Q29)
