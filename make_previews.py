"""make_previews.py — render the app's key figures as PNGs for visual inspection."""
import numpy as np
import matplotlib.pyplot as plt
import physics as ph

GAL_TO_M3 = 3.785411784e-3
rho = 1050.0
rheo = {"model": "newtonian", "mu": 1.0}
pump = {"type": "pd", "N_rps": 10.0, "V_rev": 4.5e-3, "C_slip": 1.4e-8, "eta": 0.7}
V_tote = 330 * GAL_TO_M3
A_tote, A_tank, V_heel = 1.2, np.pi * 1.67**2 / 4, 8000 / 1030
base = {
    "rho": rho, "rheo": rheo, "R_pipe": 0.075, "L_riser": 9.14, "L_horiz": 6.0,
    "H_lift": 9.14 - V_tote / A_tote, "d_nozzle": 0.10, "Cd_nozzle": 0.85,
    "submerged_depth": 0.0, "K_minors": 2.3, "eps_pipe": 4.5e-5,
    "filter": None, "tank_base_elev": 0.0,
}

# --- 1. budget + pump/system curve (no-slip default) ---
cfg = dict(base, slip={"model": "navier", "b": 0.0})
op = ph.operating_point(cfg, pump)
sysd = op["system"]
fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
labels = ["Riser friction", "Horizontal friction", "Static lift", "Nozzle", "Minors", "Filter"]
vals = [sysd[k] for k in ("riser", "horiz", "static", "nozzle", "minors", "filter")]
left = 0.0
for lab, v in zip(labels, vals):
    if v > 0:
        axes[0].barh([0], [v / 1000], left=left / 1000, label=lab)
        left += v
axes[0].set_xlabel("Δp (kPa)")
axes[0].set_yticks([])
axes[0].legend(fontsize=8, frameon=False, loc="upper center", bbox_to_anchor=(0.5, 1.35), ncol=2)
axes[0].set_title("Pressure budget (no-slip default)")
axes[0].grid(axis="x", alpha=0.3)

Qs = np.linspace(0.001, 0.045, 25)
dp_sys, dp_pmp = [], []
for Q in Qs:
    s = ph.system_dp(Q, cfg)
    dp_sys.append(s["total"] / 1000)
    dp_pmp.append(ph.pump_dp(Q, pump, rho, ph.viscosity_for_pump(rheo, s["sol"]["gamma_w"])) / 1000)
axes[1].plot(Qs * 1000, dp_sys, label="System")
axes[1].plot(Qs * 1000, np.clip(dp_pmp, -50, None), label="Pump")
axes[1].plot([op["Q"] * 1000], [op["dp"] / 1000], "o", ms=9, label="Operating point")
axes[1].set_xlabel("Q (L/s)")
axes[1].set_ylabel("Δp (kPa)")
axes[1].set_ylim(bottom=0)
axes[1].grid(alpha=0.3)
axes[1].legend()
axes[1].set_title("Pump ∩ system")
fig.tight_layout()
fig.savefig("preview_budget_curves.png", dpi=130)
plt.close(fig)

# --- 2. profiles with slip on (b = 10 mm) vs no-slip, same Q ---
cfg_s = dict(base, slip={"model": "navier", "b": 0.010})
op_s = ph.operating_point(cfg_s, pump)
sol = op_s["system"]["sol"]
sol_ns = ph.pipe_solution(op_s["Q"], 0.075, 15.14, rheo, {"model": "none"})
fig, axes = plt.subplots(1, 3, figsize=(12, 4.0), sharey=True)
r_mm = sol["r"] * 1000
axes[0].plot(sol["u"], r_mm, label=f"slip b=10 mm (Δp={sol['dp']/1000:.0f} kPa)")
axes[0].plot(sol_ns["u"], r_mm, "--", label=f"no-slip (Δp={sol_ns['dp']/1000:.0f} kPa)")
axes[0].set_xlabel("u (m/s)")
axes[0].set_ylabel("r (mm)")
axes[0].legend(fontsize=8)
axes[1].plot(sol["tau"], r_mm)
axes[1].set_xlabel("τ(r) (Pa)")
axes[2].plot(sol["gamma"], r_mm)
axes[2].set_xlabel("γ̇(r) (s⁻¹)")
for ax in axes:
    ax.grid(alpha=0.3)
fig.suptitle(f"Profiles at Q={op_s['Q']*1000:.1f} L/s, Navier slip b=10 mm (b/R={0.010/0.075:.2f})")
fig.tight_layout()
fig.savefig("preview_profiles_slip.png", dpi=130)
plt.close(fig)
print(f"slip case: Q={op_s['Q']*1000:.1f} L/s, dp_total={op_s['dp']/1000:.0f} kPa "
      f"(no-slip {op['dp']/1000:.0f} kPa), u_s={sol['u_s']*1000:.0f} mm/s")

# --- 3. Mooney + batch ---
fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
curves = ph.mooney_curves(rheo, {"model": "navier", "b": 0.010},
                          [0.5 * sol["tau_w"], sol["tau_w"], 1.5 * sol["tau_w"]],
                          [0.025, 0.05, 0.075, 0.1, 0.125])
for cv in curves:
    axes[0].plot(cv["invR"], cv["gamma_a"], "o",
                 label=f"τ_w={cv['tau_w']:.0f} Pa: u_s={cv['u_s_extracted']*1000:.0f} mm/s")
    xx = np.linspace(cv["invR"].min(), cv["invR"].max(), 10)
    axes[0].plot(xx, cv["slope"] * xx + cv["intercept"], "-")
axes[0].set_xlabel("1/R (m⁻¹)")
axes[0].set_ylabel("γ̇_a = 8U/D (s⁻¹)")
axes[0].grid(alpha=0.3)
axes[0].legend(fontsize=8)
axes[0].set_title("Mooney diagnostic (b = 10 mm)")

bt = ph.batch_transfer(cfg, pump, V_tote, A_tote, A_tank, V_heel, 9.14, n_steps=15)
rows = bt["rows"]
tt = [r["t"] for r in rows]
axes[1].plot(tt, [r["h_tote"] for r in rows], label="tote surface")
axes[1].plot(tt, [r["h_tank"] for r in rows], label="tank surface")
axes[1].set_xlabel("t (s)")
axes[1].set_ylabel("level (m)")
axes[1].grid(alpha=0.3)
axes[1].legend()
axes[1].set_title(f"Batch levels (transfer {bt['t_total']:.0f} s)")
fig.tight_layout()
fig.savefig("preview_mooney_batch.png", dpi=130)
plt.close(fig)
print("previews written")

# --- 4. Tank (Phase 2): variance decay + slices from a saved run ---
# Requires tank_run_default.pkl / tank_fields_default.npz from a run_tank()
# execution (see tank.py). Skipped silently if absent.
import os, pickle
if os.path.exists("tank_run_default.pkl") and os.path.exists("tank_fields_default.npz"):
    res = pickle.load(open("tank_run_default.pkl", "rb"))
    d = np.load("tank_fields_default.npz")
    solid = d["solid"]
    Lx, Lz = float(d["Lx"]), float(d["Lz"])
    sr = res["sigma_ref"] or res["stds"].max()
    fig, ax = plt.subplots(figsize=(7.5, 3.8))
    ax.plot(res["times"], res["stds"] / sr)
    ax.axhline(0.05, ls="--", color="gray", label="σ/σ₀ = 0.05 (θ95)")
    ax.axvline(29.3, ls=":", color="gray", label="transfer ends")
    ax.set_xlabel("t (s)"); ax.set_ylabel("σ_c / σ₀"); ax.set_ylim(0, 1.3)
    ax.grid(alpha=0.3); ax.legend(fontsize=8)
    ax.set_title("Tank blend: variance decay (default run)")
    fig.tight_layout(); fig.savefig("preview_tank_variance.png", dpi=110)
    plt.close(fig)

    snap_t = sorted(float(k[2:]) for k in d.files if k.startswith("c_"))
    pick = [snap_t[1], snap_t[len(snap_t) // 2], snap_t[-1]]
    j_mid = solid.shape[1] // 2
    extent = [0, Lx, 0, Lz]
    fig, axes = plt.subplots(2, 3, figsize=(11, 6.4), sharex=True, sharey=True)
    for col, tt in enumerate(pick):
        c_s = np.ma.masked_where(solid, d[f"c_{tt}"])
        sp_s = np.ma.masked_where(solid, d[f"sp_{tt}"])
        im0 = axes[0, col].imshow(c_s[:, j_mid, :].T, origin="lower", extent=extent,
                                  aspect="auto", vmin=0.7, vmax=1.0, cmap="viridis")
        axes[0, col].set_title(f"c at t={tt:.0f}s", fontsize=10)
        im1 = axes[1, col].imshow(sp_s[:, j_mid, :].T, origin="lower", extent=extent,
                                  aspect="auto", cmap="magma")
        axes[1, col].set_title(f"|u| at t={tt:.0f}s", fontsize=10)
    fig.colorbar(im0, ax=axes[0, :], shrink=0.85, label="c")
    fig.colorbar(im1, ax=axes[1, :], shrink=0.85, label="m/s")
    for ax in axes.ravel():
        ax.set_xlabel("x (m)"); ax.set_ylabel("z (m)")
    fig.tight_layout(); fig.savefig("preview_tank_slices.png", dpi=110)
    plt.close(fig)
    print("tank previews written")
