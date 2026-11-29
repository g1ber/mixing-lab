# 3D Mixing Lab

Streamlit model of a detergent transfer + dilution process:
tote (330 gal viscous detergent) → pump → riser (30 ft) → horizontal run →
nozzle → stirred tank (10,000 kg rating, 15 ft tall, one impeller + recirculation).

## Phases
- **Phase 1: the transfer line.** Generalized-Newtonian rheology
  (Newtonian / power-law / Carreau / Bingham), wall slip (Navier / Mooney)
  explored against no-slip, PD vs centrifugal pump, pressure budget,
  operating point, Mooney slip diagnostic, batch transfer with moving levels.
- **Phase 2 (this build): the stirred tank in 3D.** MAC-grid Navier–Stokes
  solve (`solver.py`: Chorin projection, MacCormack semi-Lagrangian
  advection, variable-viscosity diffusion, Smagorinsky eddy viscosity,
  sparse-direct pressure Poisson), tank geometry + impeller drive region +
  recirculation + transfer jet (`tank.py`), scalar blending with μ(γ̇, c)
  log-mixing coupling, Np/Nq/θ95 diagnostics vs correlations.
  Solver validated in `test_solver.py` (Taylor–Green energy decay;
  lid-driven cavity vs Ghia et al. 1982; divergence; scalar conservation)
  before any mixing claim.
- **Phase 3 (done): theory completion + regime map.** Turbulent friction
  (log law, Colebrook/Haaland, Dodge–Metzner), minor losses / Borda–Carnot,
  diffuser + discharge/submergence, diffusion timescales / Péclet, §13
  regime map. Verified through the full markdown + KaTeX pipeline
  (190/190 expressions, 0 errors).
- Phase 4: final verification + GitHub push (Phases 1–3 pushed; a
  scalar-transport fix in `solver.py` is verified locally, pending push).

## Run
```
pip install -r requirements.txt
streamlit run app.py
```

## Verify
```
python test_physics.py   # 41 checks: closed forms, limits, conservation, sizing table
python test_solver.py    # solver validation: Taylor-Green, cavity vs Ghia, scalar
python make_previews.py  # renders the key figures as PNGs
```

Physics core is in `physics.py` (shell balance τ(r)=rΔp/2L + constitutive law
+ Rabinowitsch–Mooney integral; slip enters only as the wall offset u_s).
Tank core is in `solver.py` (MAC projection NS) + `tank.py` (geometry,
impeller drive, recirculation, diagnostics).
