"""
test_solver.py — validation of solver.py (MAC projection NS solver).

1. Taylor-Green vortex (exact 2D solution in a thin periodic box):
   energy decay E ~ exp(-4 nu t), L2 velocity error, divergence.
2. Lid-driven cavity vs Ghia, Ghia & Shin (1982), J. Comput. Phys. 48,
   Tables I-II: u(0.5, y) at Re = 100 and 400.
3. Scalar: mass drift under semi-Lagrangian advection; Gaussian diffusion
   variance growth sigma^2 = sigma0^2 + 2 D t.
4. Smagorinsky adds dissipation (qualitative); variable-viscosity run stays
   bounded and divergence-free.

Run: .venv/bin/python test_solver.py
"""

import time
import numpy as np
import solver as sv

FAILURES = []


def check(name, value, expected, tol, mode="rel"):
    err = abs(value - expected) / max(abs(expected), 1e-30) if mode == "rel" \
        else abs(value - expected)
    ok = err <= tol
    print(f"{'PASS' if ok else 'FAIL'}  {name:<58s} got {value:.6g}  "
          f"expected {expected:.6g}  err {err:.2e} (tol {tol:.0e})")
    if not ok:
        FAILURES.append(name)


# Ghia, Ghia & Shin (1982): u(0.5, y) on the vertical centerline.
GHIA_Y = np.array([1.0, 0.9766, 0.9688, 0.9609, 0.9531, 0.8516, 0.7344, 0.6172,
                   0.5, 0.4531, 0.2813, 0.1719, 0.1016, 0.0703, 0.0625, 0.0547, 0.0])
GHIA_U = {
    100: [1.0, 0.84123, 0.78871, 0.73722, 0.68717, 0.23151, 0.00332, -0.13641,
          -0.20581, -0.21090, -0.15662, -0.10150, -0.06434, -0.04775, -0.04192,
          -0.03717, 0.0],
    400: [1.0, 0.75837, 0.68439, 0.61756, 0.55892, 0.29093, 0.16256, 0.02135,
          -0.11477, -0.17119, -0.32726, -0.24299, -0.14612, -0.10338, -0.09266,
          -0.08186, 0.0],
}


def taylor_green(N=32, nu=0.05, dt=0.05, t_end=2.0, Cs=0.0):
    L = 2 * np.pi
    s = sv.MACSolver(N, N, 4, L, L, L * 4 / N, rho=1.0,
                     periodic=(True, True, True), Cs=Cs)
    s.u[:] = np.sin(s.Xu) * np.cos(s.Yu)
    s.v[:] = -np.cos(s.Xv) * np.sin(s.Yv)
    s.w[:] = 0.0
    rheo = {"model": "newtonian", "mu": nu}
    E0 = s.kinetic_energy()
    hist = {}
    t0 = time.time()

    def cb(sv_):
        if abs(sv_.t - 1.0) < dt / 2:
            hist[1.0] = sv_.kinetic_energy()
        if abs(sv_.t - 2.0) < dt / 2:
            hist[2.0] = sv_.kinetic_energy()

    s.run(t_end, dt, rheo, use_smagorinsky=(Cs > 0), advect_scalar=False,
          callback=cb)
    print(f"      TG N={N} nu={nu} Cs={Cs}: {s.nsteps} steps in "
          f"{time.time()-t0:.1f} s, max|div| = {s.max_divergence():.2e}")
    return s, E0, hist


print("=" * 100)
print("1. Taylor-Green vortex: E(t) = E0 exp(-4 nu t), divergence, L2 error")
s, E0, hist = taylor_green()
for tt in (1.0, 2.0):
    check(f"E({tt})/E0 vs exp(-4 nu t)", hist[tt] / E0, np.exp(-4 * 0.05 * tt), 0.06)
check("max |div u| after projection", s.max_divergence(), 0.0, 0.02, mode="abs")
# L2 error vs analytic at t=2
decay = np.exp(-2 * 0.05 * 2.0)
uc, vc, wc = s.center_velocity()
u_ex = np.sin(s.Xc) * np.cos(s.Yc) * decay
v_ex = -np.cos(s.Xc) * np.sin(s.Yc) * decay
l2 = np.sqrt(np.mean((uc - u_ex) ** 2 + (vc - v_ex) ** 2 + wc**2))
check("L2 velocity error at t=2 (abs)", l2, 0.0, 0.03, mode="abs")

print("=" * 100)
print("2. Smagorinsky adds dissipation (TG at nu=0.005, exaggerated Cs=0.3)")
_, _, hist_lam = taylor_green(nu=0.005, Cs=0.0)
s_s, _, hist_s = taylor_green(nu=0.005, Cs=0.3)
check("E_smag(2) < E_laminar(2) (ratio < 0.99)", hist_s[2.0] / hist_lam[2.0], 0.0, 0.99, mode="abs")
check("mean nu_t > 0 with Smagorinsky on", float(s_s.nu_t.mean()), 0.0, 1.0, mode="abs")

print("=" * 100)
print("3. Scalar: mass drift under advection; Gaussian diffusion variance")
s2 = sv.MACSolver(32, 32, 4, 2 * np.pi, 2 * np.pi, 2 * np.pi * 4 / 32,
                  rho=1.0, periodic=(True, True, True), Cs=0.0)
s2.u[:] = np.sin(s2.Xu) * np.cos(s2.Yu)
s2.v[:] = -np.cos(s2.Xv) * np.sin(s2.Yv)
r2 = (s2.Xc - np.pi) ** 2 + (s2.Yc - np.pi) ** 2
s2.c[:] = np.exp(-r2 / (2 * 0.5**2))
M0 = s2.c.sum()
s2.run(1.0, 0.05, {"model": "newtonian", "mu": 0.05}, use_smagorinsky=False,
       D_m=0.0, advect_scalar=True)
check("scalar mass drift, no correction (rel)", s2.c.sum() / M0, 1.0, 0.03)
s2b = sv.MACSolver(32, 32, 4, 2 * np.pi, 2 * np.pi, 2 * np.pi * 4 / 32,
                   rho=1.0, periodic=(True, True, True), Cs=0.0)
s2b.u[:] = np.sin(s2b.Xu) * np.cos(s2b.Yu)
s2b.v[:] = -np.cos(s2b.Xv) * np.sin(s2b.Yv)
s2b.c[:] = np.exp(-r2 / (2 * 0.5**2))
s2b.run(1.0, 0.05, {"model": "newtonian", "mu": 0.05}, use_smagorinsky=False,
        D_m=0.0, advect_scalar=True, scalar_mass_target=float(M0))
check("scalar mass with correction (rel)", s2b.c.sum() / M0, 1.0, 1e-9)

s3 = sv.MACSolver(48, 48, 4, 2 * np.pi, 2 * np.pi, 2 * np.pi * 4 / 48,
                  rho=1.0, periodic=(True, True, True), Cs=0.0)
s3.c[:] = np.exp(-(((s3.Xc - np.pi) ** 2 + (s3.Yc - np.pi) ** 2) / (2 * 0.5**2)))
D_m = 0.02
s3.run(1.0, 0.01, {"model": "newtonian", "mu": 0.05}, use_smagorinsky=False,
       D_m=D_m, advect_scalar=True)
w = s3.c / s3.c.sum()
var_x = float((w * (s3.Xc - np.pi) ** 2).sum())
check("diffusion variance sigma^2 = sigma0^2 + 2 D t", var_x, 0.25 + 2 * D_m * 1.0, 0.05)


def cavity(Re, N, dt, t_max):
    nu = 1.0 / Re
    s = sv.MACSolver(N, N, 4, 1.0, 1.0, 0.25, rho=1.0,
                     periodic=(False, False, True), Cs=0.0)
    s.build_face_masks()
    s.lid_U = 1.0
    rheo = {"model": "newtonian", "mu": nu}
    u_prev = s.u.copy()
    t0 = time.time()
    steady = False
    while s.t < t_max:
        for _ in range(100):
            s.step(dt, rheo, use_smagorinsky=False, advect_scalar=False)
        du = float(np.abs(s.u - u_prev).max())
        u_prev = s.u.copy()
        if du < 2e-5:
            steady = True
            break
    print(f"      cavity Re={Re} N={N}: t={s.t:.1f} ({s.nsteps} steps, "
          f"{time.time()-t0:.0f} s), steady={steady}, max|div|={s.max_divergence():.2e}")
    uc, vc, wc = s.center_velocity()
    # u on vertical centerline x=0.5: average the two central columns, mid-z
    i0 = N // 2
    u_line = 0.5 * (uc[i0 - 1, :, 2] + uc[i0, :, 2])
    y_c = (np.arange(N) + 0.5) / N
    u_interp = np.interp(GHIA_Y, y_c, u_line)
    u_interp[0] = 1.0   # lid value at y=1
    u_interp[-1] = 0.0  # wall at y=0
    err = np.abs(u_interp - np.array(GHIA_U[Re]))
    return float(err.max()), float(np.sqrt(np.mean(err**2))), s


print("=" * 100)
print("4. Lid-driven cavity vs Ghia et al. (1982)")
maxerr, rmserr, s100 = cavity(100, 48, 0.008, 25.0)  # dt < diffusion limit 0.0103
print(f"      Re=100: max err {maxerr:.4f}, rms err {rmserr:.4f}")
check("cavity Re=100 max |u - Ghia|", maxerr, 0.0, 0.035, mode="abs")
maxerr, rmserr, s400 = cavity(400, 48, 0.015, 40.0)  # dt < diffusion limit 0.041
print(f"      Re=400: max err {maxerr:.4f}, rms err {rmserr:.4f}")
check("cavity Re=400 max |u - Ghia|", maxerr, 0.0, 0.07, mode="abs")

print("=" * 100)
print("5. Variable viscosity (mu(c) step): bounded, divergence-free")
s5 = sv.MACSolver(24, 24, 24, 1.0, 1.0, 1.0, rho=1000.0,
                  periodic=(False, False, False), Cs=0.17)
s5.build_face_masks()
s5.c[:] = (s5.Zc > 0.5).astype(float)
s5.w_drive[:, :, 12] = True
s5.w_drive_val[:, :, 12] = 0.5
rheo_pl = {"model": "powerlaw", "K": 3.16, "n": 0.5}
# adaptive dt: power-law mu blows up at low shear -> tiny diffusion limit
t_end5 = 0.5
while s5.t < t_end5 - 1e-12:
    h5 = min(s5.suggest_dt(cfl=0.5), t_end5 - s5.t)
    s5.step(h5, rheo_pl, mu_water=1e-3, use_smagorinsky=True,
            D_m=1e-9, advect_scalar=True)
check("variable-mu run: max |div|", s5.max_divergence(), 0.0, 0.05, mode="abs")
check("variable-mu run: velocities bounded (max |u| < 5)",
      float(np.abs(s5.u).max()), 0.0, 5.0, mode="abs")
check("variable-mu run: no NaN in c", float(np.isnan(s5.c).any()), 0.0, 0.0, mode="abs")

print("=" * 100)
if FAILURES:
    print(f"{len(FAILURES)} FAILURE(S): {FAILURES}")
    raise SystemExit(1)
print("ALL CHECKS PASSED")
