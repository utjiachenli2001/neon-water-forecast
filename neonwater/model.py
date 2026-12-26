"""Lumped heat balance of a water body.

One well mixed volume of depth h exchanges heat with the air and with inflowing
(ground) water:

    rho c h dT/dt = K (T_e - T) + k_g (T_g - T)

T_e(t)  equilibrium temperature: the water temperature at which the surface heat
        balance F(T) is zero for the weather of that day
K(t)    heat exchange coefficient -dF/dT at T_e
T_g(t)  temperature of the source water, a yearly curve (annual + half-yearly wave)

    F(T) = v (1-albedo) S                       absorbed solar radiation
         + eps [ v L + (1-v) sigma Ta^4 ]       long-wave from sky and canopy
         - eps sigma T^4                        long-wave emitted
         - f(u) [ e_s(T) - e_a + g (T - Ta) ]   evaporation and convection
    f(u) = w (4.4 + 1.82 u)                     W/m2/hPa, Sweers (1976)

The weather is constant within a day, so each day is integrated exactly.
"""
import numpy as np

RHO_C = 1000.0 * 4186.0   # J/m3/K
SIGMA = 5.670e-8          # W/m2/K4
EPS = 0.97
ALBEDO = 0.06
DAY = 86400.0             # s
OMEGA = 2 * np.pi / 365.25

# theta = (ln h, v, ln w, offset of Ta, ln k_g, and mean, cos, sin, cos2, sin2 of the yearly curve T_g)
WEATHER = ("ta", "ea", "sw", "lw", "u")   # degC, hPa, W/m2, W/m2, m/s


def e_sat(t):
    """Saturation vapour pressure over water in hPa, t in degC."""
    return 6.112 * np.exp(17.62 * t / (243.12 + t))


def bowen(elevation_m):
    """Ratio of convective to evaporative transfer in hPa/K at the site's air pressure."""
    pressure = 1013.25 * (1 - 2.25577e-5 * elevation_m) ** 5.2559
    return 6.6e-4 * pressure


def equilibrium(weather, v, w, da, gamma):
    """Equilibrium temperature T_e and exchange coefficient K, elementwise."""
    ta, ea, sw, lw, u = weather
    ta = ta + da
    f = w * (4.4 + 1.82 * u)
    gain = v * (1 - ALBEDO) * sw + EPS * (v * lw + (1 - v) * SIGMA * (ta + 273.15) ** 4) + f * (ea + gamma * ta)
    t = ta
    for _ in range(4):                     # Newton steps; F is smooth and monotone
        t = np.clip(t, -60.0, 60.0)
        es = e_sat(t)
        loss = EPS * SIGMA * (t + 273.15) ** 4 + f * (es + gamma * t)
        k = 4 * EPS * SIGMA * (t + 273.15) ** 3 + f * (es * 17.62 * 243.12 / (243.12 + t) ** 2 + gamma)
        t = t + (gain - loss) / k
    return t, k


def coefficients(theta, weather, day_of_year, gamma):
    """Daily decay x = K dt / C and target temperature of the relaxation."""
    ln_h, v, ln_w, da, ln_kg, g0, gc1, gs1, gc2, gs2 = theta
    phase = OMEGA * day_of_year
    te, k = equilibrium(weather, v, np.exp(ln_w), da, gamma)
    kg = np.exp(ln_kg)
    tg = g0 + gc1 * np.cos(phase) + gs1 * np.sin(phase) + gc2 * np.cos(2 * phase) + gs2 * np.sin(2 * phase)
    x = (k + kg) * DAY / (RHO_C * np.exp(ln_h))
    target = (k * te + kg * tg) / (k + kg)
    return x, np.maximum(target, 0.0)      # liquid water does not get colder than 0 degC


def simulate(theta, weather, day_of_year, gamma, start=None):
    """Daily mean and end-of-day water temperature.

    weather: array (5, days, ...) in the order of WEATHER; day_of_year broadcasts to (days, ...).
    start: temperature at the beginning of the first day, default is the first target temperature.
    """
    x, target = coefficients(theta, weather, day_of_year, gamma)
    a = np.exp(-x)
    b = (1 - a) / x
    t = target[0] if start is None else start
    mean = np.empty_like(target)
    end = np.empty_like(target)
    for n in range(len(target)):
        d = t - target[n]
        mean[n] = target[n] + d * b[n]
        t = target[n] + d * a[n]
        end[n] = t
    return mean, end
