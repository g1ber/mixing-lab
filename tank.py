"""
tank.py — stirred-tank model on top of solver.py (Phase 2).

Tank: D = 1.67 m, liquid depth ~4.1-4.6 m (15 ft vessel), one impeller
(pitched-blade default) + recirculation loop (top return jet, bottom outlet).
Scalar c = detergent mass fraction; mu(gamma_dot, c) by log-mixing between
the tote concentrate rheology (physics.py) and water.

Impeller model (stated plainly): faces inside the swept volume are driven
toward solid-body rotation plus a pumping component (axial for pitched-blade,
radial for Rushton; coefficient k_pump exposed). The discharge magnitude is
therefore partly prescribed; the tank-scale circulation, blend dynamics and
power draw emerge from the solve. Np comes from the drive power; Nq from the
flux through the impeller plane. Both are compared with correlations, and
disagreement is reported, not hidden.

Transfer: the Phase-1 jet (Q from the operating point) enters through a top
nozzle patch for t < t_transfer, injecting c = 1; the outlet patch carries
Q_recirc + Q_transfer so volume is conserved on the fixed grid (liquid depth
held at its post-transfer value — the heel is ~86% of final volume).
"""

import numpy as np

import solver as sv


def build_tank(D_tank=1.67, H_liq=4.12, N=(20, 20, 48), rho=1030.0,
               impeller="pitched", D_imp=0.67, z_imp_frac=0.30, N_rps=1.5,
               baffles=True, Q_recirc=0.040, nozzle_d=0.10, outlet_d=0.15,
               Q_transfer=0.0, transfer_nozzle_d=0.10, k_pump=None,
               Cs=0.17):
    """Create a MACSolver configured for the tank. Returns (solver, meta)."""
    Nx, Ny, Nz = N
    Lx = Ly = D_tank * 1.08
    Lz = H_liq * 1.02
    s = sv.MACSolver(Nx, Ny, Nz, Lx, Ly, Lz, rho=rho,
                     periodic=(False, False, False), Cs=Cs)
    xc, yc = Lx / 2, Ly / 2
    R_tank = D_tank / 2
    r_c = np.sqrt((s.Xc - xc) ** 2 + (s.Yc - yc) ** 2)
    s.solid[:] = r_c > R_tank
    if baffles:
        # 4 baffles at 0/90/180/270 deg, radial width T/12 from the wall
        bw = D_tank / 12.0
        ang = np.arctan2(s.Yc - yc, s.Xc - xc)
        for a0 in (0.0, np.pi / 2, np.pi, 3 * np.pi / 2):
            da = np.abs(np.angle(np.exp(1j * (ang - a0))))
            s.solid |= (da < 0.5 * bw / np.maximum(r_c, 1e-9)) & (r_c > R_tank - bw) \
                & (r_c <= R_tank)
    s.build_face_masks()

    # --- impeller drive region ---
    z_imp = z_imp_frac * H_liq
    blade_h = 0.2 * D_imp
    Omega = 2 * np.pi * N_rps
    if k_pump is None:
        k_pump = 0.4
    R_imp = D_imp / 2

    def drive_targets(X, Y, Z):
        dx, dy = X - xc, Y - yc
        r = np.sqrt(dx**2 + dy**2)
        in_region = (r <= R_imp) & (np.abs(Z - z_imp) <= blade_h / 2)
        # solid-body rotation (tangential)
        ut = -Omega * dy
        vt = Omega * dx
        if impeller == "pitched":      # axial pumping (down)
            wt = -k_pump * Omega * r
        elif impeller == "rushton":    # radial pumping
            ut = ut + k_pump * Omega * dx
            vt = vt + k_pump * Omega * dy
            wt = np.zeros_like(r)
        else:
            raise ValueError(impeller)
        return in_region, ut, vt, wt

    m, ut, vt, wt = drive_targets(s.Xu, s.Yu, s.Zu)
    s.u_drive[m] = True; s.u_drive_val[m] = ut[m]
    m, ut, vt, wt = drive_targets(s.Xv, s.Yv, s.Zv)
    s.v_drive[m] = True; s.v_drive_val[m] = vt[m]
    m, ut, vt, wt = drive_targets(s.Xw, s.Yw, s.Zw)
    s.w_drive[m] = True; s.w_drive_val[m] = wt[m]

    # --- recirculation + transfer patches (top/bottom boundary w-faces) ---
    def patch_mask(X, Y, cx, cy, d):
        # radius at least ~3/4 cell so a patch is never empty on coarse grids
        rad = max(d / 2, 0.75 * max(s.hx, s.hy))
        return np.sqrt((X - cx) ** 2 + (Y - cy) ** 2) <= rad

    top = np.zeros_like(s.w, dtype=bool); top[:, :, -1] = True
    bot = np.zeros_like(s.w, dtype=bool); bot[:, :, 0] = True
    recirc_in = top & patch_mask(s.Xw, s.Yw, xc, yc, nozzle_d)
    outlet = bot & patch_mask(s.Xw, s.Yw, xc, yc, outlet_d)
    x_off = xc + 0.30 * D_tank
    transfer_in = top & patch_mask(s.Xw, s.Yw, x_off, yc, transfer_nozzle_d)
    face_area = s.hx * s.hy

    def set_patch(mask, Q):
        n = int(mask.sum())
        if n > 0:
            s.w_fix[mask] = True
            s.w_fix_val[mask] = -Q / (n * face_area) if Q > 0 else 0.0

    set_patch(recirc_in, Q_recirc)
    set_patch(outlet, Q_recirc + Q_transfer)
    set_patch(transfer_in, Q_transfer)

    # scalar inflow cells (top layer under the transfer patch)
    inflow_cells = np.zeros_like(s.solid)
    inflow_cells[:, :, -1] = patch_mask(s.Xc[:, :, -1], s.Yc[:, :, -1],
                                        x_off, yc, transfer_nozzle_d)
    inflow_cells &= ~s.solid
    # recirculation loop scalar bookkeeping: the return inlet carries the
    # outlet's concentration (same fluid coming back), so the loop is
    # conservative for the scalar
    recirc_in_cells = np.zeros_like(s.solid)
    recirc_in_cells[:, :, -1] = patch_mask(s.Xc[:, :, -1], s.Yc[:, :, -1],
                                           xc, yc, nozzle_d)
    recirc_in_cells &= ~s.solid
    outlet_cells = np.zeros_like(s.solid)
    outlet_cells[:, :, 0] = patch_mask(s.Xc[:, :, 0], s.Yc[:, :, 0],
                                       xc, yc, outlet_d)
    outlet_cells &= ~s.solid

    meta = {
        "D_tank": D_tank, "H_liq": H_liq, "xc": xc, "yc": yc,
        "D_imp": D_imp, "z_imp": z_imp, "N_rps": N_rps, "Omega": Omega,
        "impeller": impeller, "k_pump": k_pump,
        "Q_recirc": Q_recirc, "Q_transfer": Q_transfer,
        "recirc_in": recirc_in, "outlet": outlet, "transfer_in": transfer_in,
        "inflow_cells": inflow_cells, "recirc_in_cells": recirc_in_cells,
        "outlet_cells": outlet_cells, "set_patch": set_patch,
        "V_liquid": float((~s.solid).sum() * s.hx * s.hy * s.hz),
    }
    return s, meta


def set_transfer(s, meta, active):
    """Toggle the transfer jet (and matching outlet increment)."""
    Q_tr = meta["Q_transfer"] if active else 0.0
    meta["set_patch"](meta["transfer_in"], Q_tr)
    meta["set_patch"](meta["outlet"], meta["Q_recirc"] + Q_tr)


def diagnostics(s, meta):
    """Np (drive power), Nq (impeller-plane flux), blend variance."""
    rho, N, D = s.rho, meta["N_rps"], meta["D_imp"]
    Np = s.drive_power / (rho * N**3 * D**5) if N > 0 else np.nan
    # axial flux through impeller plane (w-faces nearest z_imp, r < D_imp/2)
    k = int(round(meta["z_imp"] / s.hz))
    k = min(max(k, 0), s.w.shape[2] - 1)
    r_w = np.sqrt((s.Xw[:, :, k] - meta["xc"]) ** 2 + (s.Yw[:, :, k] - meta["yc"]) ** 2)
    disk = r_w <= D / 2
    Q_ax = float(np.abs(s.w[:, :, k][disk]).sum() * s.hx * s.hy)
    Nq = Q_ax / (N * D**3) if N > 0 else np.nan
    fluid = ~s.solid
    cbar = float(s.c[fluid].mean())
    var = float(((s.c[fluid] - cbar) ** 2).mean())
    return {"Np": Np, "Nq": Nq, "P_drive": s.drive_power,
            "c_mean": cbar, "c_var": var, "c_std": np.sqrt(var),
            "eps_avg": s.drive_power / (rho * meta["V_liquid"]) if meta["V_liquid"] > 0 else np.nan}


def run_tank(rheo, mu_water=1e-3, c_heel=0.85, t_transfer=29.0, t_end=180.0,
             D_m=1e-9, dt=None, cfl=2.5, poisson_tol=3e-6,
             snapshot_times=(0.0, 15.0, 29.0, 60.0, 120.0, 180.0),
             progress=None, **tank_kwargs):
    """
    Full run: heel at uniform c_heel, transfer jet for t < t_transfer,
    then blending until t_end or sigma/sigma_ref < 0.02.
    Returns dict with time series, snapshots, final diagnostics.
    """
    s, meta = build_tank(**tank_kwargs)
    fluid = ~s.solid
    s.c[fluid] = c_heel
    vol_cell = s.hx * s.hy * s.hz
    mass0 = float(s.c[fluid].sum())
    Q_tr = meta["Q_transfer"]
    set_transfer(s, meta, Q_tr > 0)

    times, stds, means = [0.0], [0.0], [c_heel]
    snapshots = {}
    snap_set = sorted(snapshot_times)
    power_hist = []
    sigma_ref = None
    theta95 = None

    def take_snapshot():
        uc, vc, wc = s.center_velocity()
        snapshots[round(s.t, 1)] = {
            "c": s.c.copy(),
            "speed": np.sqrt(uc**2 + vc**2 + wc**2),
            "uc": uc, "vc": vc, "wc": wc,
        }

    take_snapshot()
    mass_target = mass0
    while s.t < t_end - 1e-12:
        if dt is None:
            h = min(s.suggest_dt(cfl=cfl), 0.25, t_end - s.t)
        else:
            h = min(dt, t_end - s.t)
        if Q_tr > 0 and s.t >= t_transfer and meta["Q_transfer"] > 0:
            set_transfer(s, meta, False)
            meta["Q_transfer"] = 0.0
            sigma_ref = float(s.c[fluid].std())
        # Fixed-grid scalar bookkeeping: the transfer jet adds concentrate
        # at Q_tr; the matching outlet increment removes mixture at the
        # outlet concentration (this is the level rise, in fixed-grid form).
        # The recirculation loop itself is conservative (inlet c = outlet c).
        if Q_tr > 0 and s.t < t_transfer:
            c_out = float(s.c[meta["outlet_cells"]].mean()) \
                if meta["outlet_cells"].any() else c_heel
            mass_target += Q_tr * (1.0 - c_out) * h / vol_cell
        s.step(h, rheo, mu_water=mu_water, use_smagorinsky=True, D_m=D_m,
               advect_scalar=True, poisson_tol=poisson_tol,
               scalar_mass_target=mass_target)
        if Q_tr > 0 and s.t <= t_transfer:
            s.c[meta["inflow_cells"]] = 1.0
        if meta["recirc_in_cells"].any() and meta["outlet_cells"].any():
            s.c[meta["recirc_in_cells"]] = float(s.c[meta["outlet_cells"]].mean())
        if s.t > t_transfer and sigma_ref is None:
            sigma_ref = float(s.c[fluid].std())
        d = diagnostics(s, meta)
        times.append(s.t); stds.append(d["c_std"]); means.append(d["c_mean"])
        power_hist.append(s.drive_power)
        if sigma_ref and sigma_ref > 0 and theta95 is None \
                and s.t > t_transfer and d["c_std"] / sigma_ref < 0.05:
            theta95 = s.t - t_transfer
        if snap_set and s.t >= snap_set[0]:
            take_snapshot()
            snap_set.pop(0)
        if progress is not None:
            progress(s.t / t_end, s.t, d)
        if sigma_ref and sigma_ref > 0 and s.t > t_transfer \
                and d["c_std"] / sigma_ref < 0.02:
            break
    take_snapshot()
    final = diagnostics(s, meta)
    final["P_drive_avg"] = float(np.mean(power_hist[-max(1, len(power_hist) // 4):])) \
        if power_hist else np.nan
    rho, N, D = s.rho, meta["N_rps"], meta["D_imp"]
    final["Np_avg"] = final["P_drive_avg"] / (rho * N**3 * D**5) if N > 0 else np.nan
    meta_out = {k: v for k, v in meta.items() if k != "set_patch"}  # picklable
    return {
        "solver": s, "meta": meta_out, "times": np.array(times),
        "stds": np.array(stds), "means": np.array(means),
        "snapshots": snapshots, "final": final,
        "sigma_ref": sigma_ref, "theta95": theta95, "t_end_run": s.t,
    }
