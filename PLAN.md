# Plan: 3D Mixing Lab — process train into a stirred tank

Streamlit app, same house style as Couette / pipe-mixture: physics from shell
balances, momentum arguments and dimensional scaling. Navier–Stokes is
allowed for this project (see §0): NS derivations where they earn their
keep, geometric arguments where they're better.

## The process (user-specified, 2026-11-28)

**Tote (330 gal ≈ 1,249 L of highly viscous detergent) → pump → pipe up →
pipe horizontal → nozzle end → stirred tank.**

Consequences that shape the model:
- **Deep laminar in the line.** Detergent μ ~ 1–50 Pa·s (power-law,
  shear-thinning) at U ~ 0.2 m/s in a ~50 mm pipe → Re ~ O(1). No turbulence
  in the transfer line; turbulence, if any, lives only in the tank.
- **Positive-displacement pump is the right machine** (gear / progressing
  cavity / peristaltic). Centrifugal kept as a comparison with viscous
  derating — it will look bad, which is the point.
- **Slip matters here.** Viscous non-Newtonian fluids slip at pipe walls;
  the 1 + 4b/R (or power-law) enhancement is a first-order effect, not a
  correction.
- **Static head counts.** The riser adds ρgH against the pump; the nozzle
  discharges into the tank (free jet or submerged — toggle).
- **Batch dynamics.** 330 gal transferred at pump rate Q → transfer time
  V/Q. Tote level falls (suction head worsens), tank level rises (impeller
  submergence, back-pressure if nozzle submerged). Levels are state
  variables, not constants.
- **Tank blending is the hard part.** A viscous, denser stream into a
  lighter tank fluid: coherent jet/plume, viscosity-ratio-limited blending,
  possible liquid-rope coiling at the surface, cavern formation if the
  blend develops a yield stress. Molecular diffusion negligible; impeller
  shear + advection do the work.

Diffuser and filter from the original brief stay as **optional toggles**
(inline strainer; tank-inlet diffuser fitting), off by default — the stated
process doesn't include them.

### Specs from the user (2026-11-28)
- **Tank rated 10,000 kg**, containing water + detergent — the operation is
  **diluting the detergent to spec**.
- **Pipe reaches ~30 ft (9.14 m)** — riser height H ≈ 9.14 m (tall/elevated
  tank or up-and-over routing; tank D/H still to confirm).
- **Transfer time < 30 s** (per tote, assumed — confirm).
- **Viscosity:** target (blend/product) 400–600 cP; tote concentrate reads
  1000+ cP. → the model carries **μ(c)**: concentration field → viscosity
  field via a log-mixing rule (ln μ = Σxᵢ ln μᵢ), coupled back into the flow.
  Blend uniformity *is* spec compliance.

### Transfer sizing (checked numbers; ρ = 1050 kg/m³, μ = 1 Pa·s, L ≈ 15 m)
330 gal = 1,249 L in 30 s → **Q ≈ 41.6 L/s (660 gpm)**.

| Pipe | U (m/s) | Re | Δp_fric | + static (94 kPa) | P_hyd |
|---|---|---|---|---|---|
| 4" (100 mm) | 5.30 | 557 | 254 kPa | ~349 kPa | ~14.5 kW |
| 6" (150 mm) | 2.36 | 371 | 50 kPa | ~144 kPa | ~6.0 kW |
| 8" (200 mm) | 1.33 | 278 | 16 kPa | ~110 kPa | ~4.6 kW |

Laminar throughout. Wall shear rates 53–424 s⁻¹ — if the tote's 1000+ cP is
a low-shear reading, in-pipe apparent viscosity (shear-thinning) will be
lower and the budget only improves. Slip (b/R ~ 0.1) cuts friction ~30%.

**Dilution check (log-mixing):** 1000 → 500 cP needs detergent fraction
x = ln500/ln1000 ≈ 0.90 (400 cP → 0.87; 600 cP → 0.93). One tote ≈ 1,312 kg
≈ 13% of a 10,000 kg batch → a single tote into water lands at ~2.5 cP, not
400–600. **Resolved (2026-11-28):** the tank already holds a
detergent/water mixture (a heel); the tote is a top-up/adjustment, not a
full-batch make. E.g. 8,000 kg heel at 400 cP + 1,312 kg at 1000 cP →
log-mix ≈ 455 cP, in spec. Heel mass + viscosity are sliders (defaults:
8,000 kg, 400 cP — confirm).

**Tank sizing (10,000 kg water = 10 m³ working volume):**

| H/D | D (m) | H (m) | Note |
|---|---|---|---|
| 1.0 | 2.33 | 2.33 | standard mixing geometry |
| 1.5 | 2.04 | 3.06 | **recommended "tall"** — single impeller still circulates well |
| 2.0 | 1.85 | 3.71 | upper limit for one impeller |
| 3.0 | 1.62 | 4.86 | needs 2 impellers |
| 7.7 | 1.18 | 9.14 | 30-ft liquid height = silo; mixes poorly |

**Chosen (user, 2026-11-28): 15 ft tall tank, one impeller + recirculation.**
15 ft = 4.57 m liquid depth → **D ≈ 1.67 m, H/D ≈ 2.7** (if 15 ft is vessel
height at ~85% fill: D ≈ 1.8 m, liquid ≈ 4.0 m). H/D = 2.7 with one impeller
leaves a poorly-exchanged top zone — the recirculation loop is what fixes
it: impeller does local blending/shear, recirc does bulk top↔bottom
turnover. Two mechanisms, two timescales.

**Recirculation loop (proposed):** bottom outlet → recirc pump → return
nozzle at top. Q_recirc slider 10–100 L/s (default 40 L/s → turnover
V/Q ≈ 225 s at 9 m³). Model: two-zone compartment exchange (impeller zone /
upper zone, exchange = Q_recirc + impeller entrainment) for blend-time
estimates; in the 3D NS solve the return is an inlet BC (jet) and the
outlet a sink — the loop is *in* the solved field, not bolted on.

**Nozzle / impeller defaults (user unsure — proposed):**
- Nozzle: 6" pipe → 4" nozzle (150→100 mm), exit U ≈ 5.3 m/s; open-pipe-end
  toggle. (Riser crest 30 ft vs tank top 15 ft: free jet from above, or
  line comes back down — toggle.)
- Impeller: pitched-blade turbine (45°, axial), D/T = 0.4 → D ≈ 0.67 m,
  placed ~0.3H off bottom, 4 baffles (T/12). Speed slider 30–180 rpm; at
  blend μ ≈ 0.5 Pa·s, 90 rpm → Re_i ≈ 1,400 (transitional), pumping
  Q_imp ≈ 225 L/s, tip speed ≈ 3.2 m/s. Rushton as toggle.
- Heel check: 8,000 kg ≈ 7.8 m³ → 3.55 m deep in D = 1.67 m tank; after
  tote ≈ 4.1 m — under the 4.57 m rim ✓.

Still open: heel mass/viscosity (defaults above), horizontal run length
(default 6 m).

### Proposed defaults (correct me)
| Item | Default |
|---|---|
| Detergent (tote) | ρ ≈ 1,050 kg/m³, 1000+ cP low-shear, power-law K, n sliders |
| Tote | 330 gal (1,249 L), full at t = 0 |
| Pump | PD, sized for Q ≈ 42 L/s (transfer < 30 s) |
| Pipe | 6" (150 mm) baseline (4"/8" selectable), riser 9.14 m, horizontal ~6 m |
| Nozzle | contraction at pipe end, discharge above tank surface (toggle: submerged) |
| Tank | 10,000 kg rating; D/H TBD; water + detergent, dilution to 400–600 cP |
| Slip | b/R slider 0–0.5, Navier or Mooney |

## 0. The 3D decision (resolved 2026-11-28: Navier–Stokes allowed)

The tank velocity field comes from an actual momentum solve, not a
constructed field. Upstream units stay 1D (pump, pipes, nozzle/diffuser,
filter) and feed the tank its flow rate and inlet conditions. Theory tab may
now use Navier–Stokes derivations where they earn their keep (pipe profile
from the axial momentum equation, vorticity transport, Reynolds averaging);
geometric arguments stay where they're better (turbomachine, Borda–Carnot,
Kozeny–Carman). This is a project-specific exception to the usual
no-Navier–Stokes preference.

### Solver (tank, 3D)
- **Grid:** Cartesian MAC (staggered) grid, ~48³–64³, numpy-vectorized.
  Cylindrical tank + baffles as stair-stepped blocked cells; impeller swept
  volume as moving-wall cells with prescribed solid-body velocity (Ω×r) —
  discharge pattern emerges from the solve.
- **Method:** Chorin projection — advect (semi-Lagrangian), diffuse
  (explicit, variable viscosity), pressure Poisson, correct. Poisson via
  SOR iterations (or DCT-based direct solve if the box geometry allows).
  Rigid-lid top (flat surface), no-slip walls.
- **Rheology:** generalized Newtonian — μ(γ̇) from power-law / Carreau /
  Bingham-regularized models, γ̇ = √(2·D:D) from the solved field.
- **Turbulence, honestly:** DNS only to Re_i ~ a few hundred at this
  resolution. Beyond that, Smagorinsky eddy viscosity
  μ_t = ρ(C_sΔ)²|S| (LES-lite) carries the unresolved scales. The app states
  which regime the current run is in.
- **Scalar:** advection–diffusion of concentration on the solved field
  (semi-Lagrangian + explicit diffusion), molecular D_m plus eddy
  diffusivity from the same Smagorinsky field.
- **Cost honesty:** Δt from CFL + diffusion stability, shown in-app;
  parameter changes trigger a recompute with progress, not a fake-live solve.

### Solver validation (before any mixing claim)
- Taylor–Green vortex: kinetic-energy decay vs analytic solution.
- Lid-driven cavity: centerline velocity vs Ghia et al. (Re = 100, 400).
- Divergence norm after projection ~ machine-zero trend; scalar mass exact.

## 1. Process train (1D models, each with a geometric derivation)

Tote → **PD pump** → **vertical riser** → **horizontal run** → **nozzle** →
**stirred tank**. Optional toggles: inline filter/strainer, tank-inlet
diffuser. Batch state: tote level ↓, tank level ↑, transfer time = V/Q.

### Pump
- Centrifugal: head–capacity curve H(Q) ∩ system curve H = H_static + K·Q²
  (turbulent) or K·Q (laminar) → operating point. Affinity laws Q∝N, H∝N²,
  P∝N³. Derivation: Euler turbomachine equation from angular-momentum
  bookkeeping — torque = ρQ(r₂v_θ2 − r₁v_θ1), head = ω·torque/(ρgQ).
- Positive displacement (gear/screw): Q ≈ N·V_disp, head set by the system,
  slip ∝ Δp/μ back through clearances.
- Non-Newtonian derating: apparent viscosity at pump shear rates lowers head
  and efficiency (viscosity correction factors).

### Pipe friction (Newtonian + non-Newtonian; no-slip AND slip)
- Shell balance gives τ(r) = r·Δp/(2L) for *any* fluid; the constitutive law
  picks the profile. (Same opening move as the pipe app.) Slip never touches
  τ(r) — statics is statics; it only adds a wall offset u_s.
- Newtonian: laminar parabola, f = 64/Re; turbulent Blasius / Colebrook,
  power-law profile.
- Power-law τ = K·γ̇ⁿ: Rabinowitsch–Mooney wall shear rate
  γ̇_w = ((3n+1)/4n)·(8U/D); Metzner–Reed generalized Re — and f = 64/Re_MR
  survives in laminar flow. Profile exponent (n+1)/n.
- Carreau (shear-thinning with plateaus); Bingham (yield stress τ_y): plug
  flow, Buckingham–Reiner, start-up pressure Δp_y = 4Lτ_y/D.

#### Slip conditions (Navier slip, both situations explored)
- Navier condition u_s = b·γ̇_w. Geometric picture: b is an *extrapolation
  length* — extend the near-wall profile linearly and it hits zero a
  distance b inside the solid. Two-layer argument for apparent slip: a thin
  solvent-rich wall layer (thickness δ, viscosity μ_s) gives
  b = δ(μ/μ_s − 1). b < 0 (immobile/adsorbed layer) allowed too.
- Laminar Newtonian: profile gains a uniform offset u_s; at fixed Δp the
  flow enhancement is Q/Q₀ = 1 + 4b/R; at fixed Q, Δp and f drop by
  1/(1 + 4b/R). Limits: b→0 recovers no-slip exactly; b/R→∞ → plug flow,
  Δp→0.
- Power-law: enhancement 1 + (b/R)(3n+1)/n (→ 1 + 4b/R at n = 1 ✓).
- Bingham / Mooney slip: u_s = 0 below a critical wall stress τ_s, then
  u_s = β(τ_w − τ_s) — the classic rheometry artifact, now a feature.
- Mooney's method as an in-app diagnostic: at fixed τ_w, apparent shear
  rate γ̇_a = γ̇_true + 8u_s/D — plot γ̇_a vs 1/R, slope reads off u_s with
  no constitutive assumption. (Theory-tab material.)
- Turbulent: slip shifts the log law by ΔU⁺(b⁺), b⁺ = b·u_τ/ν — the
  superhydrophobic drag-reduction route.
- Tie-in: the filter's porous face presents a Beavers–Joseph slip condition
  (slip length ~ √k) to the pipe flow — same mathematics, next unit over.
- Controls: slip length b (or b/R), slip model (Navier constant-b vs
  Mooney stress-dependent). Scope: pipes (tank walls stay no-slip for now;
  the solver can take the same switch later).

### Nozzle (contraction)
- Continuity + Bernoulli core: velocity rises as area falls.
- Vena contracta: streamlines can't turn the corner → necking, C_c ≈ 0.61
  (sharp), C_d = C_c·C_v. Cavitation check: σ = (p − p_v)/(½ρU²).

### Diffuser (expansion)
- Ideal recovery C_p = 1 − (A₁/A₂)² (Bernoulli). Real recovery limited by
  separation: half-angle ≳ 7° → stall.
- Sudden expansion: Borda–Carnot loss ½ρ(U₁−U₂)² from a momentum balance
  (the "missing" pressure force on the annular face).

### Filter
- Darcy: Δp = μL·U/k. Kozeny–Carman k = d_p²ε³/(180(1−ε)²) — tortuous-
  capillary / hydraulic-radius argument.
- Forchheimer (inertial): Δp/L = μU/k + βρU².
- Cake growth: R = R_medium + α_c·m_cake/A; Ruth t/V vs V linear;
  constant-pressure vs constant-rate modes.

## 2. Stirred tank (the 3D part)

### Impellers and dimensionless groups
- Types: Rushton (radial), pitched-blade (axial/mixed), marine propeller
  (axial), anchor / helical ribbon (laminar, viscous).
- Impeller Reynolds Re_i = ρND²/μ (generalized for power-law via
  Metzner–Otto: mean shear rate γ̇ ≈ k_s·N → apparent viscosity).
- Power number Np = P/(ρN³D⁵): turbulent ≈ const (Rushton ~5, pitched ~1.3);
  laminar Np·Re_i = const. Pumping number Nq = Q/(ND³). Circulation time
  from Q. Baffles: kill solid-body swirl, convert it to turbulence.

### Velocity field (solved — Navier–Stokes)
- Projection-method solve on the MAC grid (see §0): baffles/walls no-slip,
  rigid lid. Impeller as a *drive region* (as built — refined from the
  moving-wall sketch): faces in the swept volume are relaxed toward
  solid-body rotation Ω×r plus a pumping component (axial pitched-blade /
  radial Rushton, coefficient k_pump), then projected — fluid passes through
  the impeller plane; discharge magnitude is partly prescribed, tank-scale
  circulation emerges. Pressure Poisson by sparse direct solve (scipy LU,
  factorized once; SOR fallback).
- Diagnostics from the field: pumping rate through the impeller plane
  (→ effective Nq), drive-region power (→ effective Np), volume-averaged ε.
  Compare against the correlations in §2 — agreement is a result,
  disagreement is reported, not hidden.

### Scalar transport (blending + diffusion)
- ∂c/∂t + u·∇c = ∇·((D_m + D_t)∇c) on the same grid, u from the solve.
- Semi-Lagrangian advection (stable at large Δt) + explicit diffusion with
  CFL check.
- D_m ~ 10⁻⁹ m²/s → Sc ~ 1000: diffusion alone is hopeless at tank scale;
  advection thins striations to the Batchelor scale λ_B = λ_K/√Sc, diffusion
  finishes. D_t from the Smagorinsky field (same eddy viscosity as momentum).
- Metrics: concentration variance decay σ²(t)/σ₀², blend time θ₉₅,
  striation thickness, specific energy input.

### Turbulence (woven through)
- ε = P/(ρV) from the power draw; Kolmogorov scale η = (ν³/ε)^¼;
  eddy turnover τ(ℓ) ~ ε^(−1/3)·ℓ^(2/3); inertial-subrange E(k) ∝ ε^⅔k^(−5/3)
  as dimensional scaling. Non-uniform ε (max at impeller) noted honestly.

## 3. App layout

Sidebar: fluid model (Newtonian / power-law n,K / Carreau / Bingham τ_y) ·
slip (length b or b/R; Navier vs Mooney model) · pump type + speed ·
pipe D, L, roughness · nozzle contraction ratio ·
diffuser area ratio + angle · filter (d_p, ε, cake on/off) · tank (T, H,
impeller type, D/T, N, baffles) · scalar (D_m, injection point).

Tabs:
1. **Process train** — operating-point chart (pump ∩ system curve), Δp budget
   stacked bar, pipe v(r) for chosen rheology, nozzle/diffuser pressure
   trace, filter Δp vs throughput.
2. **Tank 3D** — concentration slices on 3 orthogonal planes + isosurface,
   time scrub/play, variance-decay curve, blend-time readout.
3. **Metrics** — power draw, specific energy, Re_i, Np, Nq, circulation time,
   Pe, Kolmogorov/Batchelor scales, regime map.
4. **Theory** — derivations per unit: geometric where better, Navier–Stokes
   where it earns its keep (§0 exception).

## 4. Verification (same discipline as before)

- Conservation: scalar mass and mean concentration exact to machine precision.
- Limiting cases: n=1 → Newtonian; τ_y→0 → Newtonian; k→∞ → Δp_filter→0;
  N→0 → pure diffusion vs analytic slab; laminar pipe → f=64/Re;
  b→0 → every no-slip result recovered exactly; b/R→∞ → plug flow,
  Δp→0 at fixed Q; Mooney plot (γ̇_a vs 1/R at fixed τ_w) linear with
  slope 8u_s/D-form.
- Stability: CFL diagnostics in-app; grid sensitivity noted.
- Rendering: KaTeX parse of all Theory equations; figure previews inspected.
- Honest limits stated up front: localhost wall applies — GitHub push route
  from day one; live in-app screenshot unverified, said plainly.

## 5. Phases

1. **1D process train** — pump, pipes, nozzle, diffuser, filter; operating
   point + Δp budget. (Reuses pipe-app machinery.)
   **DONE 2026-11-28** (`physics.py`, `app.py`, `test_physics.py` — 41 checks
   pass; theory tab covers Phase-1 units; diffuser dropped — not in the
   concrete process; filter is a toggle). Default case reproduces the
   sizing table: Q = 42.7 L/s, Δp = 164 kPa (static 83 + friction 51 +
   nozzle 22 + minors 7), 10.0 kW shaft, transfer 29 s, Re ≈ 380 laminar.
   Verified: closed forms (Newtonian/power-law/Bingham), conservation,
   slip limits (b→0, plug), Mooney linearity, Carreau solve, turbulent
   fallbacks vs Blasius/Prandtl–Kármán, AppTest clean, KaTeX 62/62,
   figure previews inspected. Not verified: live in-app screenshot
   (localhost wall — same as prior apps).
2. **Tank NS solver** — MAC projection solve + impeller/baffle geometry;
   validate (Taylor–Green, lid-driven cavity, divergence) before any
   mixing claim. Then scalar transport + blend metrics on the solved field.
   **DONE 2026-11-29** (`solver.py`, `tank.py`, `test_solver.py`, Tank 3D tab
   in `app.py`). Validation: Taylor–Green E(t) within 2–4% of analytic,
   L2 velocity error 0.014; lid-driven cavity vs Ghia et al. (1982):
   max centerline error 0.0036 (Re=100), 0.032 (Re=400) on 48²;
   max|div u| ~1e-13 (direct Poisson) / ~1e-6 (SOR); scalar mass drift
   1.2% uncorrected, exact with rescale; diffusion variance exact.
   Two bugs found+fixed during validation: plain semi-Lagrangian 15–25%
   too dissipative → MacCormack; edge-pad Laplacian gave slip walls →
   no-slip ghost correction. SOR hits iteration cap on tall Neumann
   domains → sparse-direct (scipy LU) default. Tank tab: impeller
   (pitched/Rushton), D/T, rpm, recirculation, transfer jet from Phase-1
   operating point, μ(γ̇,c) log-mixing, θ95/Np/Nq vs correlations,
   regime note with Δ/η. Theory §8–12 added; KaTeX 118/118.
   Not verified: live in-app screenshot (localhost wall).
3. **Theory tab** — derivations per unit (geometric where better, NS where
   it earns its keep) + regime map.
   **DONE 2026-11-29** (§1–13: shell balance, constitutive laws + turbulent
   friction (log law, Colebrook/Haaland, Dodge–Metzner), slip, pumps +
   minor losses (Borda–Carnot), nozzle/diffuser/discharge, filter, batch,
   NS + projection, MAC grid, Re_i/Np/Nq, turbulence scales + diffusion
   timescales, μ(c) coupling, regime map). Bug found+fixed: multi-line
   `$$...$$` blocks with content on the opening line are not valid
   micromark flow math — Streamlit parsed them as inline, KaTeX errored,
   and the `$` pairing desynced through the rest of the tab. All display
   blocks now fence-style. Verified through the full remark-math +
   rehype-katex pipeline (190/190 spans, 0 errors, 0 leftover `$`) and
   against KaTeX 0.16.11 — not just per-expression KaTeX parsing, which
   is what missed the bug the first time. Not verified: live in-app
   screenshot (localhost wall).
4. **Verify + push** — conservation, limits, solver benchmarks, KaTeX,
   previews; push to GitHub (repo name on your word, g1ber handle).
