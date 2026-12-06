"""Real satellite orbits from public TLE data (CelesTrak) propagated with SGP4.

1. Downloads current TLEs for a few satellites (cached in tle_cache.txt for 2 hours).
2. Propagates each for 3 orbits with SGP4 and plots the orbits and altitudes.
3. Compares the ISS SGP4 path with:
     a) plain two-body RK4 (gravity only, no perturbations)
     b) J2-perturbed RK4 (adds Earth oblateness — the dominant perturbation in LEO)
   This shows how much of the SGP4/two-body divergence is explained by J2 alone.

Altitude here is |r| - 6378.137 km (spherical Earth), so it is approximate.
Coordinates are TEME (True Equator, Mean Equinox) throughout — same frame as SGP4.

Run:  python real_satellites.py        Needs: numpy, matplotlib, sgp4
"""
import os
import time
import urllib.request
import numpy as np
import matplotlib
matplotlib.use("Agg")  # remove this line to show plots in a window
import matplotlib.pyplot as plt
from sgp4.api import Satrec, jday


SATS = {"ISS": 25544, "Hubble": 20580, "Tiangong (CSS)": 48274,
        "Terra": 25994, "NOAA 20": 43013}
CACHE = "tle_cache.txt"
URL = "https://celestrak.org/NORAD/elements/gp.php?CATNR={}&FORMAT=tle"
R_EARTH = 6378.137          # km
MU = 398600.4418            # km^3/s^2
J2 = 1.08263e-3             # Earth's second zonal harmonic (oblateness)


def tle_checksum_ok(line):
    total = sum(int(c) if c.isdigit() else (1 if c == "-" else 0) for c in line[:68])
    return total % 10 == int(line[68])


def load_tles():
    """Return {name: (line1, line2)}; download if the cache is missing or old."""
    if not os.path.exists(CACHE) or time.time() - os.path.getmtime(CACHE) > 2 * 3600:
        lines = []
        for name, cat in SATS.items():
            with urllib.request.urlopen(URL.format(cat), timeout=30) as f:
                txt = [l.strip() for l in f.read().decode().splitlines() if l.strip()]
            if len(txt) < 2 or not txt[-2].startswith("1 "):
                print(f"Skipping {name}: no TLE returned (is it still in orbit?)")
                continue
            lines += [name, txt[-2], txt[-1]]
        with open(CACHE, "w") as f:
            f.write("\n".join(lines) + "\n")
    with open(CACHE) as f:
        L = [l.rstrip("\n") for l in f if l.strip()]
    tles = {L[i]: (L[i + 1], L[i + 2]) for i in range(0, len(L), 3)}
    for name, (l1, l2) in tles.items():
        assert tle_checksum_ok(l1) and tle_checksum_ok(l2), f"bad TLE checksum for {name}"
    return tles


def propagate(sat, n_orbits=3, step_s=30.0):
    """SGP4 positions (km, TEME) over n_orbits starting at the TLE epoch."""
    period_s = 2 * np.pi / sat.no_kozai * 60.0   # no_kozai is rad/min
    t_s = np.arange(0, n_orbits * period_s, step_s)
    jd = sat.jdsatepoch + t_s / 86400.0
    fr = sat.jdsatepochF * np.ones_like(t_s)
    err, r, v = sat.sgp4_array(jd, fr)
    if np.any(err != 0):
        raise RuntimeError("SGP4 error code(s): %s" % set(err[err != 0]))
    return t_s, r, v


def acc_twobody(r):
    """Pure two-body gravitational acceleration (km/s^2)."""
    return -MU * r / np.linalg.norm(r) ** 3


def acc_j2(r):
    """Two-body + J2 oblateness acceleration (km/s^2).

    J2 is Earth's dominant perturbation in LEO: it arises from Earth being
    slightly flattened at the poles (equatorial bulge). The extra acceleration
    is largest in the z-direction and causes RAAN regression and argp precession.

    Formula: Montenbruck & Gill, 'Satellite Orbits', eq. 3.29.
    """
    x, y, z = r
    rn = np.linalg.norm(r)
    fac = 1.5 * J2 * MU * R_EARTH**2 / rn**5
    ax = fac * x * (5 * z**2 / rn**2 - 1)
    ay = fac * y * (5 * z**2 / rn**2 - 1)
    az = fac * z * (5 * z**2 / rn**2 - 3)
    return acc_twobody(r) + np.array([ax, ay, az])


def _rk4_integrate(r0, v0, t_s, dt, acc_fn):
    """Generic RK4 integrator; acc_fn(r) -> acceleration vector."""
    def step(r, v, h):
        k1r, k1v = v, acc_fn(r)
        k2r, k2v = v + 0.5 * h * k1v, acc_fn(r + 0.5 * h * k1r)
        k3r, k3v = v + 0.5 * h * k2v, acc_fn(r + 0.5 * h * k2r)
        k4r, k4v = v + h * k3v, acc_fn(r + h * k3r)
        return (r + h / 6 * (k1r + 2 * k2r + 2 * k3r + k4r),
                v + h / 6 * (k1v + 2 * k2v + 2 * k3v + k4v))

    r, v, t, out = r0.copy(), v0.copy(), 0.0, []
    for target in t_s:
        while t + dt <= target + 1e-9:
            r, v = step(r, v, dt)
            t += dt
        out.append(r.copy())
    return np.array(out)


def two_body_rk4(r0, v0, t_s, dt=10.0):
    """Plain two-body RK4 (no perturbations)."""
    return _rk4_integrate(r0, v0, t_s, dt, acc_twobody)


def j2_rk4(r0, v0, t_s, dt=10.0):
    """RK4 with J2 oblateness perturbation (Earth's equatorial bulge)."""
    return _rk4_integrate(r0, v0, t_s, dt, acc_j2)


def main():
    tles = load_tles()
    fig = plt.figure(figsize=(12, 5))
    ax3 = fig.add_subplot(1, 2, 1, projection="3d")
    ax2 = fig.add_subplot(1, 2, 2)
    u, w = np.mgrid[0:2 * np.pi:40j, 0:np.pi:20j]
    ax3.plot_wireframe(R_EARTH * np.cos(u) * np.sin(w), R_EARTH * np.sin(u) * np.sin(w),
                       R_EARTH * np.cos(w), color="lightgray", lw=0.3)
    results = {}
    for name, (l1, l2) in tles.items():
        sat = Satrec.twoline2rv(l1, l2)
        t_s, r, v = propagate(sat)
        results[name] = (sat, t_s, r, v)
        ax3.plot(r[:, 0], r[:, 1], r[:, 2], lw=1, label=name)
        alt = np.linalg.norm(r, axis=1) - R_EARTH
        ax2.plot(t_s / 3600, alt, lw=1, label=name)
        print(f"{name:16s} mean altitude {alt.mean():7.1f} km   range {alt.min():7.1f}-{alt.max():7.1f} km")
    ax3.set_title("Real satellite orbits (SGP4, 3 orbits each)")
    ax3.set_box_aspect((1, 1, 1))
    ax3.legend(fontsize=7)
    ax2.set_xlabel("hours since TLE epoch")
    ax2.set_ylabel("approx. altitude (km)")
    ax2.set_title("Altitude over time")
    plt.tight_layout()
    plt.savefig("real_satellites.png", dpi=120)

    # Two-body vs J2 vs SGP4 for the ISS
    sat, t_s, r, v = results["ISS"]
    r0, v0 = r[0], v[0]
    print("Running two-body RK4...")
    r_tb = two_body_rk4(r0, v0, t_s)
    print("Running J2-perturbed RK4...")
    r_j2 = j2_rk4(r0, v0, t_s)

    diff_tb = np.linalg.norm(r_tb - r, axis=1)
    diff_j2 = np.linalg.norm(r_j2 - r, axis=1)

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    fig.suptitle("ISS: how much does J2 explain the SGP4 vs two-body gap?",
                 fontsize=12, fontweight="bold")

    # Left: divergence over time
    axes[0].plot(t_s / 3600, diff_tb, label="Two-body RK4 vs SGP4", color="#C44E52", lw=2)
    axes[0].plot(t_s / 3600, diff_j2, label="J2-perturbed RK4 vs SGP4", color="#4C72B0",
                 lw=2, ls="--")
    axes[0].set_xlabel("Hours since TLE epoch")
    axes[0].set_ylabel("Position difference vs SGP4 (km)")
    axes[0].set_title("Divergence from SGP4 over 3 orbits")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)
    axes[0].text(0.02, 0.97,
                 f"Two-body final error:  {diff_tb[-1]:.1f} km\n"
                 f"J2-perturbed final error: {diff_j2[-1]:.1f} km\n"
                 f"J2 explains {100*(1-diff_j2[-1]/diff_tb[-1]):.0f}% of the gap",
                 transform=axes[0].transAxes, va="top", fontsize=9,
                 bbox=dict(boxstyle="round", fc="lightyellow", alpha=0.9))

    # Right: altitude comparison — does J2 bring the altitude profile closer to SGP4?
    alt_sgp4 = np.linalg.norm(r,    axis=1) - R_EARTH
    alt_tb   = np.linalg.norm(r_tb, axis=1) - R_EARTH
    alt_j2   = np.linalg.norm(r_j2, axis=1) - R_EARTH
    axes[1].plot(t_s / 3600, alt_sgp4, label="SGP4",             color="#55A868", lw=2)
    axes[1].plot(t_s / 3600, alt_tb,   label="Two-body RK4",     color="#C44E52", lw=1.5, ls=":")
    axes[1].plot(t_s / 3600, alt_j2,   label="J2-perturbed RK4", color="#4C72B0", lw=1.5, ls="--")
    axes[1].set_xlabel("Hours since TLE epoch")
    axes[1].set_ylabel("Approximate altitude (km)")
    axes[1].set_title("Altitude profile: SGP4 vs two-body vs J2")
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig("iss_twobody_vs_sgp4.png", dpi=120)
    print(f"\nISS after 3 orbits (~{t_s[-1]/3600:.1f} h):")
    print(f"  Two-body vs SGP4:     {diff_tb[-1]:.1f} km")
    print(f"  J2-perturbed vs SGP4: {diff_j2[-1]:.1f} km")
    print(f"  J2 explains {100*(1-diff_j2[-1]/diff_tb[-1]):.0f}% of the two-body/SGP4 gap")


if __name__ == "__main__":
    main()
