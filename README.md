# 3D Mixing Lab

Streamlit model of a detergent transfer + dilution process:
tote (330 gal viscous detergent) → pump → riser (30 ft) → horizontal run →
nozzle → stirred tank (10,000 kg rating, 15 ft tall, one impeller + recirculation).

## Phases
- **Phase 1 (this build): the transfer line.** Generalized-Newtonian rheology
  (Newtonian / power-law / Carreau / Bingham), wall slip (Navier / Mooney)
  explored against no-slip, PD vs centrifugal pump, pressure budget,
  operating point, Mooney slip diagnostic, batch transfer with moving levels.
- Phase 2: stirred tank — 3D Navier–Stokes solve (MAC projection method),
  scalar blending, μ(c) coupling, recirculation loop.
- Phase 3: full theory tab + regime map.
- Phase 4: verification + GitHub push.

## Run
```
pip install -r requirements.txt
streamlit run app.py
```

## Verify
```
python test_physics.py   # 41 checks: closed forms, limits, conservation, sizing table
python make_previews.py  # renders the key figures as PNGs
```

Physics core is in `physics.py` (shell balance τ(r)=rΔp/2L + constitutive law
+ Rabinowitsch–Mooney integral; slip enters only as the wall offset u_s).
