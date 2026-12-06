"""Visualize and explain every GP (general perturbation) element from real TLEs.

Partha Chowdhury (IIIT Delhi Space Systems Lab) suggested: first know the GP data,
plot its components, understand what each component is related to for a space object's
position and orbit, then proceed.

This script does exactly that:
  1. Reads the cached TLEs (run real_satellites.py first).
  2. Plots each orbital element across all 5 satellites as a bar chart.
  3. For each element, draws a small orbit diagram showing its geometric meaning.
  4. Shows how the element physically connects to the satellite's position/orbit.

Also shows what SGP4 adds on top of plain Keplerian elements:
  - BSTAR encodes atmospheric drag → orbit decay
  - Mean elements (not osculating) → SGP4 needed to get real position

Run:  python gp_visualization.py     (run real_satellites.py first)
Needs: numpy, matplotlib, sgp4
"""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyArrowPatch, Arc, Wedge
from datetime import datetime, timedelta, timezone
from sgp4.api import Satrec

MU = 398600.4418
R_EARTH = 6378.137

# ── colours ──────────────────────────────────────────────────────────────────
COLORS = ["#4C72B0", "#DD8452", "#55A868", "#C44E52", "#8172B2"]
EARTH_COLOR = "#1a6fa8"
ORBIT_COLOR = "#aaaaaa"
SAT_COLOR = "#e63946"
ANNOT_COLOR = "#2d6a4f"


def jd_to_utc(jd):
    return datetime(2000, 1, 1, 12, tzinfo=timezone.utc) + timedelta(days=jd - 2451545.0)


def extract_elements(tles):
    """Return dict of element arrays across satellites."""
    names, incs, raans, eccs, argps, mas, ns, bstars, alts, periods = \
        [], [], [], [], [], [], [], [], [], []
    for name, (l1, l2) in tles.items():
        sat = Satrec.twoline2rv(l1, l2)
        n = sat.no_kozai / 60.0          # rad/s
        a = (MU / n**2) ** (1/3)
        names.append(name)
        incs.append(np.degrees(sat.inclo))
        raans.append(np.degrees(sat.nodeo))
        eccs.append(sat.ecco)
        argps.append(np.degrees(sat.argpo))
        mas.append(np.degrees(sat.mo))
        ns.append(sat.no_kozai * 1440 / (2*np.pi))   # rev/day
        bstars.append(sat.bstar)
        alts.append(a - R_EARTH)
        periods.append(2*np.pi / sat.no_kozai)        # minutes
    return dict(names=names, incs=incs, raans=raans, eccs=eccs,
                argps=argps, mas=mas, ns=ns, bstars=bstars,
                alts=alts, periods=periods)


# ── small orbit diagram helpers ───────────────────────────────────────────────

def draw_earth(ax, r=0.15):
    ax.add_patch(plt.Circle((0, 0), r, color=EARTH_COLOR, zorder=5))


def orbit_ellipse(ax, ecc=0.0, argp_deg=0.0, color=ORBIT_COLOR, lw=1.5):
    """Draw an ellipse with given eccentricity, rotated by argp."""
    a = 1.0
    b = a * np.sqrt(1 - ecc**2)
    c = a * ecc                        # focus offset
    theta = np.linspace(0, 2*np.pi, 300)
    x = a * np.cos(theta) - c
    y = b * np.sin(theta)
    argp = np.radians(argp_deg)
    xr = x * np.cos(argp) - y * np.sin(argp)
    yr = x * np.sin(argp) + y * np.cos(argp)
    ax.plot(xr, yr, color=color, lw=lw)
    return xr, yr


def sat_point(ax, ecc, argp_deg, ma_deg, color=SAT_COLOR):
    """Approximate satellite position from mean anomaly (Kepler solve)."""
    # Solve Kepler's equation M = E - e*sin(E) via Newton's method
    M = np.radians(ma_deg)
    E = M
    for _ in range(50):
        E = E - (E - ecc * np.sin(E) - M) / (1 - ecc * np.cos(E))
    # True anomaly
    nu = 2 * np.arctan2(np.sqrt(1+ecc)*np.sin(E/2), np.sqrt(1-ecc)*np.cos(E/2))
    r = (1 - ecc**2) / (1 + ecc*np.cos(nu))    # in units of semi-latus rectum
    r /= (1 + ecc)                               # normalise to ~1 at periapsis
    argp = np.radians(argp_deg)
    x = r * np.cos(nu + argp)
    y = r * np.sin(nu + argp)
    ax.plot(x, y, 'o', color=color, ms=7, zorder=10)
    return x, y


# ── Figure 1: bar charts for all elements ────────────────────────────────────

def plot_element_bars(el, outfile="gp_elements_bars.png"):
    names = [n.replace(" (CSS)", "\n(CSS)") for n in el["names"]]
    x = np.arange(len(names))
    width = 0.6

    fig, axes = plt.subplots(2, 4, figsize=(18, 9))
    fig.suptitle("GP (TLE) orbital elements — 5 LEO satellites", fontsize=14, fontweight="bold")

    specs = [
        (axes[0, 0], el["incs"],    "Inclination (deg)",      "Angle between orbit plane\nand equatorial plane",    "#4C72B0"),
        (axes[0, 1], el["raans"],   "RAAN (deg)",             "Right ascension of the\nascending node",             "#DD8452"),
        (axes[0, 2], el["eccs"],    "Eccentricity",           "How elliptical the orbit is\n(0 = circular)",        "#55A868"),
        (axes[0, 3], el["argps"],   "Arg. of perigee (deg)",  "Angle from ascending node\nto closest point",        "#C44E52"),
        (axes[1, 0], el["mas"],     "Mean anomaly (deg)",     "Where the satellite is\nin its orbit at epoch",      "#8172B2"),
        (axes[1, 1], el["alts"],    "Approx. altitude (km)",  "Derived from mean motion\n(spherical Earth)",        "#937860"),
        (axes[1, 2], el["periods"], "Orbital period (min)",   "Time for one full orbit\n(from mean motion)",        "#64b5f6"),
        (axes[1, 3], el["bstars"],  "BSTAR drag term",        "Encodes atmospheric drag;\nhigher → faster decay",   "#ef5350"),
    ]

    for ax, vals, title, desc, color in specs:
        bars = ax.bar(x, vals, width, color=[color]*len(vals), alpha=0.85, edgecolor="white")
        ax.set_xticks(x)
        ax.set_xticklabels(names, fontsize=7.5)
        ax.set_title(title, fontsize=9, fontweight="bold")
        ax.set_ylabel(title.split("(")[-1].replace(")", "").strip() if "(" in title else "", fontsize=8)
        ax.text(0.97, 0.97, desc, transform=ax.transAxes, fontsize=7.5,
                va="top", ha="right", color="#444444",
                bbox=dict(boxstyle="round,pad=0.3", fc="white", alpha=0.7))
        # value labels on bars
        for bar, val in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height(),
                    f"{val:.2e}" if abs(val) < 0.01 else f"{val:.1f}",
                    ha="center", va="bottom", fontsize=6.5)

    plt.tight_layout()
    plt.savefig(outfile, dpi=130, bbox_inches="tight")
    plt.close()
    print(f"Saved {outfile}")


# ── Figure 2: orbit geometry diagrams ────────────────────────────────────────

def plot_geometry_diagrams(el, outfile="gp_geometry_diagrams.png"):
    fig = plt.figure(figsize=(18, 12))
    fig.suptitle("What each GP element means geometrically", fontsize=14, fontweight="bold")

    # We'll draw 6 panels (one per key angular/shape element)
    # Using a simplified 2D projection for clarity

    # ── 1. Inclination ────────────────────────────────────────────────────────
    ax1 = fig.add_subplot(2, 3, 1, aspect="equal")
    ax1.set_title("Inclination (i)", fontweight="bold")
    # equatorial plane reference
    ax1.axhline(0, color="#aaa", lw=1, ls="--", label="Equatorial plane")
    inc_ex = np.radians(51.6)   # ISS-like
    theta = np.linspace(0, 2*np.pi, 200)
    # project tilted orbit: z = sin(i)*sin(θ), xy-plane shows tilt
    ox = np.cos(theta)
    oy = np.sin(theta) * np.cos(inc_ex)
    ax1.plot(ox, oy, color=ORBIT_COLOR, lw=2, label=f"Orbit (i ≈ 52°, ISS-like)")
    # equatorial orbit
    ax1.plot(np.cos(theta), np.zeros_like(theta)*0, color="#aaa", lw=1, ls=":")
    draw_earth(ax1, 0.12)
    arc = Arc((0,0), 0.5, 0.5*np.cos(inc_ex), angle=0, theta1=0, theta2=90, color=ANNOT_COLOR, lw=1.5)
    ax1.add_patch(arc)
    ax1.text(0.32, 0.12, "i", color=ANNOT_COLOR, fontsize=12, fontweight="bold")
    ax1.text(-1.1, -0.6,
             "Inclination sets HOW TILTED\nthe orbit is vs the equator.\n"
             "0°=equatorial, 90°=polar,\n>90°=retrograde",
             fontsize=8, color="#333")
    ax1.set_xlim(-1.3, 1.3); ax1.set_ylim(-0.9, 0.9)
    ax1.axis("off")

    # ── 2. RAAN ───────────────────────────────────────────────────────────────
    ax2 = fig.add_subplot(2, 3, 2, aspect="equal")
    ax2.set_title("RAAN (Ω)", fontweight="bold")
    ax2.add_patch(plt.Circle((0,0), 1.0, color="#e3f2fd", zorder=0))   # equatorial plane
    ax2.text(0.0, 1.05, "Vernal\nequinox ♈", ha="center", fontsize=7, color="#555")
    ax2.annotate("", xy=(0, 1.0), xytext=(0, 0),
                 arrowprops=dict(arrowstyle="->", color="#555", lw=1))
    # two orbits at different RAANs
    for raan_deg, col, label in [(60, "#4C72B0", "Sat A (Ω=60°)"),
                                  (200, "#DD8452", "Sat B (Ω=200°)")]:
        raan = np.radians(raan_deg)
        # ascending node direction
        nx, ny = np.cos(raan), np.sin(raan)
        ax2.annotate("", xy=(nx, ny), xytext=(0, 0),
                     arrowprops=dict(arrowstyle="->", color=col, lw=2))
        ax2.text(nx*1.15, ny*1.15, f"Ω={raan_deg}°", color=col, fontsize=8, ha="center")
    draw_earth(ax2, 0.12)
    ax2.text(-1.4, -1.3,
             "RAAN fixes WHERE the orbit\ncrosses the equator going north.\n"
             "It rotates over time due to\nEarth's oblateness (J2 effect).",
             fontsize=8, color="#333")
    ax2.set_xlim(-1.5, 1.5); ax2.set_ylim(-1.5, 1.3)
    ax2.axis("off")

    # ── 3. Eccentricity ───────────────────────────────────────────────────────
    ax3 = fig.add_subplot(2, 3, 3, aspect="equal")
    ax3.set_title("Eccentricity (e)", fontweight="bold")
    for ecc, col, label in [(0.0, "#55A868", "e=0 (circular)"),
                             (0.3, "#C44E52", "e=0.3"),
                             (0.6, "#8172B2", "e=0.6")]:
        orbit_ellipse(ax3, ecc=ecc, color=col)
        # label periapsis
        px = -(1 - ecc)   # periapsis in orbit coords (at nu=0, rotated 180° by our convention)
        ax3.text(px*0.85, 0.08, f"e={ecc}", color=col, fontsize=8)
    draw_earth(ax3, 0.12)
    ax3.text(-1.3, -1.15,
             "Eccentricity sets orbit shape.\n"
             "LEO sats have e ≈ 0.0001–0.001\n(nearly circular).\n"
             "Higher e → more elongated.",
             fontsize=8, color="#333")
    ax3.set_xlim(-1.4, 1.2); ax3.set_ylim(-1.2, 1.0)
    ax3.axis("off")

    # ── 4. Argument of perigee ────────────────────────────────────────────────
    ax4 = fig.add_subplot(2, 3, 4, aspect="equal")
    ax4.set_title("Argument of perigee (ω)", fontweight="bold")
    orbit_ellipse(ax4, ecc=0.35, argp_deg=50, color=ORBIT_COLOR)
    # ascending node direction
    ax4.annotate("", xy=(1.0, 0), xytext=(0, 0),
                 arrowprops=dict(arrowstyle="->", color="#aaa", lw=1.5))
    ax4.text(1.05, 0.05, "ascending\nnode", fontsize=7, color="#888")
    # periapsis direction
    argp = np.radians(50)
    px, py = -np.cos(argp)*(1-0.35), -np.sin(argp)*(1-0.35)
    ax4.annotate("", xy=(px, py), xytext=(0, 0),
                 arrowprops=dict(arrowstyle="->", color=ANNOT_COLOR, lw=2))
    ax4.text(px*1.1-0.1, py*1.1, "perigee\n(closest)", color=ANNOT_COLOR, fontsize=8)
    arc2 = Arc((0,0), 0.55, 0.55, angle=0, theta1=180, theta2=180+50, color=ANNOT_COLOR, lw=1.5)
    ax4.add_patch(arc2)
    ax4.text(-0.45, 0.15, "ω=50°", color=ANNOT_COLOR, fontsize=9, fontweight="bold")
    draw_earth(ax4, 0.12)
    ax4.text(-1.3, -1.15,
             "Arg. of perigee rotates the\norbit within its plane.\n"
             "Sets which direction the\nclosest point faces.",
             fontsize=8, color="#333")
    ax4.set_xlim(-1.4, 1.2); ax4.set_ylim(-1.2, 1.0)
    ax4.axis("off")

    # ── 5. Mean anomaly ───────────────────────────────────────────────────────
    ax5 = fig.add_subplot(2, 3, 5, aspect="equal")
    ax5.set_title("Mean anomaly (M)", fontweight="bold")
    orbit_ellipse(ax5, ecc=0.25, argp_deg=0, color=ORBIT_COLOR)
    for ma, col in [(30, "#4C72B0"), (150, "#DD8452"), (280, "#55A868")]:
        sx, sy = sat_point(ax5, ecc=0.25, argp_deg=0, ma_deg=ma, color=col)
        ax5.text(sx+0.07, sy+0.05, f"M={ma}°", color=col, fontsize=8)
    # perigee marker
    ax5.plot(-(1-0.25), 0, 'x', color="#888", ms=8)
    ax5.text(-(1-0.25)-0.05, -0.12, "perigee", fontsize=7, color="#888", ha="center")
    draw_earth(ax5, 0.12)
    ax5.text(-1.35, -1.15,
             "Mean anomaly is WHERE the\nsatellite is in its orbit at epoch.\n"
             "M=0° at perigee; increases\nuniformly with time.",
             fontsize=8, color="#333")
    ax5.set_xlim(-1.4, 1.2); ax5.set_ylim(-1.2, 1.0)
    ax5.axis("off")

    # ── 6. BSTAR / perturbations summary ─────────────────────────────────────
    ax6 = fig.add_subplot(2, 3, 6)
    ax6.set_title("What SGP4 adds: perturbations", fontweight="bold")
    t = np.linspace(0, 10, 500)   # days
    # illustrative altitude decay for two BSTAR values
    for bstar, col, label in [(1.5e-4, "#C44E52", "High BSTAR (ISS-like, ~1.7e-4)"),
                               (5e-5, "#4C72B0",  "Low BSTAR (Terra-like, ~7e-5)")]:
        alt0 = 420
        decay = alt0 * np.exp(-bstar * 20000 * t)   # illustrative, not exact
        ax6.plot(t, decay, color=col, lw=2, label=label)
    ax6.set_xlabel("Days from epoch (illustrative)")
    ax6.set_ylabel("Altitude (km, relative)")
    ax6.legend(fontsize=7.5)
    ax6.text(0.02, 0.05,
             "BSTAR encodes drag: higher BSTAR → faster\n"
             "altitude decay. This is a perturbation that\n"
             "pure two-body ignores — explaining why SGP4\n"
             "and two-body diverge over time.",
             transform=ax6.transAxes, fontsize=8, color="#333",
             bbox=dict(boxstyle="round", fc="lightyellow", alpha=0.8))

    plt.tight_layout()
    plt.savefig(outfile, dpi=130, bbox_inches="tight")
    plt.close()
    print(f"Saved {outfile}")


# ── Figure 3: time evolution of RAAN and argument of perigee (J2 drift) ──────

def plot_j2_drift(el, outfile="gp_j2_drift.png"):
    """Show how J2 (Earth oblateness) causes RAAN and argp to drift over time."""
    # J2 precession rates (approximate analytic formulas)
    J2 = 1.08263e-3
    R_E = R_EARTH

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    fig.suptitle("J2 perturbation: how GP elements drift over time\n"
                 "(this is what SGP4 models; two-body ignores it)",
                 fontsize=12, fontweight="bold")

    days = np.linspace(0, 30, 300)

    for idx, (name, alt, inc, ecc, n_revday) in enumerate(zip(
            el["names"], el["alts"], el["incs"], el["eccs"], el["ns"])):
        a = R_E + alt   # rough semi-major axis
        n = n_revday / 1440 * 2 * np.pi   # rad/min → need rad/s? keep consistent
        inc_r = np.radians(inc)
        p = a * (1 - ecc**2)

        # Mean motion in rad/s
        n_rads = n_revday * 2 * np.pi / 86400.0
        # RAAN precession rate (rad/s → convert to deg/day)
        dRAAN_rads = -1.5 * n_rads * J2 * (R_E/a)**2 * np.cos(inc_r) / (1-ecc**2)**2
        dRAAN = np.degrees(dRAAN_rads) * 86400   # deg/day
        # Argp precession rate (deg/day)
        dargp_rads = 0.75 * n_rads * J2 * (R_E/a)**2 * (5*np.cos(inc_r)**2 - 1) / (1-ecc**2)**2
        dargp = np.degrees(dargp_rads) * 86400   # deg/day

        # Plot CHANGE from epoch (not absolute value) so drift is visible
        raan_change = dRAAN * days
        argp_change = dargp * days

        axes[0].plot(days, raan_change, color=COLORS[idx], lw=2,
                     label=f"{name} ({dRAAN:+.2f}°/day)")
        axes[1].plot(days, argp_change, color=COLORS[idx], lw=2,
                     label=f"{name} ({dargp:+.2f}°/day)")

    axes[0].axhline(0, color="#aaa", lw=0.8, ls="--")
    axes[1].axhline(0, color="#aaa", lw=0.8, ls="--")

    for ax, title, ylabel in [
        (axes[0], "RAAN drift from epoch (J2 node regression)", "ΔRAAN (deg)"),
        (axes[1], "Arg. of perigee drift from epoch (J2 apsidal precession)", "Δarg. of perigee (deg)")
    ]:
        ax.set_title(title, fontsize=10)
        ax.set_xlabel("Days from TLE epoch")
        ax.set_ylabel(ylabel)
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.3)

    axes[0].text(0.02, 0.05,
                 "RAAN regresses (moves westward) for\n"
                 "prograde orbits (i < 90°), precesses\n"
                 "eastward for retrograde (i > 90°).\n"
                 "Sun-synchronous orbits use i ≈ 97–98°\nto keep the drift ~1°/day eastward.",
                 transform=axes[0].transAxes, fontsize=8,
                 bbox=dict(boxstyle="round", fc="lightyellow", alpha=0.8))

    plt.tight_layout()
    plt.savefig(outfile, dpi=130, bbox_inches="tight")
    plt.close()
    print(f"Saved {outfile}")


# ── main ──────────────────────────────────────────────────────────────────────

def main():
    from real_satellites import load_tles
    tles = load_tles()
    el = extract_elements(tles)

    print("Satellites loaded:", el["names"])
    print()
    for name, inc, raan, ecc, argp, ma, n, bstar, alt in zip(
            el["names"], el["incs"], el["raans"], el["eccs"],
            el["argps"], el["mas"], el["ns"], el["bstars"], el["alts"]):
        print(f"{name:20s}  i={inc:6.2f}°  RAAN={raan:7.2f}°  e={ecc:.6f}  "
              f"ω={argp:7.2f}°  M={ma:7.2f}°  n={n:.4f} rev/day  "
              f"alt={alt:.0f} km  BSTAR={bstar:.2e}")

    plot_element_bars(el)
    plot_geometry_diagrams(el)
    plot_j2_drift(el)
    print("\nAll plots saved.")


if __name__ == "__main__":
    main()
