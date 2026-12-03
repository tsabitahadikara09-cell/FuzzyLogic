"""Fuzzy Mamdani logic and fixed-scale plotting helpers."""
from __future__ import annotations

import numpy as np
import matplotlib.pyplot as plt


def triangular(x, a, b, c):
    x = np.asarray(x, dtype=float)
    left = np.divide(x - a, b - a, out=np.zeros_like(x), where=(b != a))
    right = np.divide(c - x, c - b, out=np.zeros_like(x), where=(c != b))
    return np.clip(np.minimum(left, right), 0.0, 1.0)


def left_shoulder(x, b, c):
    return np.clip((c - np.asarray(x, dtype=float)) / (c - b), 0.0, 1.0)


def right_shoulder(x, a, b):
    return np.clip((np.asarray(x, dtype=float) - a) / (b - a), 0.0, 1.0)


TEMP = {
    "Low": lambda x: left_shoulder(x, 10, 20),
    "Medium": lambda x: triangular(x, 15, 25, 35),
    "High": lambda x: right_shoulder(x, 30, 40),
}
HUM = {
    "Low": lambda x: left_shoulder(x, 20, 40),
    "Medium": lambda x: triangular(x, 30, 50, 70),
    "High": lambda x: right_shoulder(x, 60, 80),
}
FAN = {
    "Slow": lambda x: left_shoulder(x, 1.0, 1.5),
    "Medium": lambda x: triangular(x, 1.0, 1.5, 2.0),
    "Fast": lambda x: right_shoulder(x, 1.5, 2.0),
}

RULES = [
    ("Low", "Low", "Slow"),
    ("Low", "Medium", "Slow"),
    ("Low", "High", "Medium"),
    ("Medium", "Low", "Slow"),
    ("Medium", "Medium", "Medium"),
    ("Medium", "High", "Fast"),
    ("High", "Low", "Medium"),
    ("High", "Medium", "Fast"),
    ("High", "High", "Fast"),
]

COLORS = {
    "Low": "#2583D8", "Medium": "#F28E2B", "High": "#20A34A",
    "Slow": "#2583D8", "Fast": "#20A34A",
}


def _integrate(y, x):
    return float(np.sum((y[:-1] + y[1:]) * np.diff(x) * 0.5))


def run_fuzzy_inference(temperature: float, humidity: float):
    """Mamdani max-min inference followed by centroid defuzzification."""
    t, h = float(temperature), float(humidity)
    if not 0.0 <= t <= 50.0:
        raise ValueError("Temperature harus berada pada rentang 0–50 °C.")
    if not 0.0 <= h <= 100.0:
        raise ValueError("Humidity harus berada pada rentang 0–100 %.")

    temp_mu = {name: float(fn(t)) for name, fn in TEMP.items()}
    hum_mu = {name: float(fn(h)) for name, fn in HUM.items()}
    rule_evaluations, active_rules = [], []
    output_activation = {name: 0.0 for name in FAN}

    for index, (temp_set, hum_set, fan_set) in enumerate(RULES, start=1):
        alpha = min(temp_mu[temp_set], hum_mu[hum_set])
        rule_evaluations.append({
            "Rule": f"R{index}", "Temperature": temp_set,
            "Temperature μ": temp_mu[temp_set], "Humidity": hum_set,
            "Humidity μ": hum_mu[hum_set], "Fan": fan_set,
            "Alpha": alpha, "Status": "ACTIVE" if alpha > 0 else "–",
        })
        output_activation[fan_set] = max(output_activation[fan_set], alpha)
        if alpha > 0:
            active_rules.append({
                "rule": f"R{index}", "temperature_set": temp_set,
                "humidity_set": hum_set, "fan_set": fan_set,
                "temperature_mu": temp_mu[temp_set],
                "humidity_mu": hum_mu[hum_set], "alpha": alpha,
            })

    z = np.linspace(0.0, 3.0, 3001)
    aggregated = np.zeros_like(z)
    for fan_set, alpha in output_activation.items():
        aggregated = np.maximum(aggregated, np.minimum(alpha, FAN[fan_set](z)))

    area = _integrate(aggregated, z)
    moment = _integrate(z * aggregated, z)
    crisp = moment / area if area > 0 else float("nan")
    label = "Slow" if crisp < 1.5 else "Medium" if crisp < 2.0 else "Fast"

    return {
        "temperature": t, "humidity": h,
        "temperature_membership": temp_mu, "humidity_membership": hum_mu,
        "rule_evaluations": rule_evaluations, "active_rules": active_rules,
        "output_activation": output_activation, "z": z,
        "aggregated": aggregated, "area": area, "moment": moment,
        "crisp": crisp, "label": label,
    }


def _base_axes(ax):
    """Keep plot geometry and membership y-scale constant across input changes."""
    ax.set_ylim(0.0, 1.05)
    ax.grid(True, alpha=0.2)
    ax.set_ylabel("μ")
    ax.margins(x=0)


def plot_input_membership(kind: str, value=None, show_input=True):
    """Draw a fixed-domain membership plot; changing input moves only its marker."""
    if kind == "temperature":
        x, sets = np.linspace(0, 50, 501), TEMP
        title, xlabel = "Temperature Membership Function", "Temperature (°C)"
        xlim = (0, 50)
    elif kind == "humidity":
        x, sets = np.linspace(0, 100, 501), HUM
        title, xlabel = "Humidity Membership Function", "Humidity (%)"
        xlim = (0, 100)
    elif kind in ("fan", "output", "fan_speed"):
        x, sets = np.linspace(0, 3, 501), FAN
        title, xlabel = "Fan Speed Membership Function", "Fan Speed"
        xlim = (0, 3)
    else:
        raise ValueError("kind harus temperature, humidity, atau fan.")

    # Same figsize, dpi and fixed x/y limits for every redraw.
    fig, ax = plt.subplots(figsize=(7.0, 3.4), dpi=120)
    for name, fn in sets.items():
        ax.plot(x, fn(x), color=COLORS[name], linewidth=2.2, label=name)
    if show_input and value is not None:
        ax.axvline(float(value), color="#F4F7F8", linestyle="--", linewidth=1.6,
                   label=f"Input = {float(value):.1f}")
    ax.set_title(title, fontsize=12, fontweight="bold", pad=10)
    ax.set_xlabel(xlabel)
    ax.set_xlim(*xlim)
    _base_axes(ax)
    ax.legend(fontsize=9, loc="best", ncol=2)
    fig.tight_layout(pad=1.4)
    return fig


def plot_output_membership(result=None):
    fig, ax = plt.subplots(figsize=(9.0, 4.0), dpi=120)
    z = np.linspace(0, 3, 1001)
    for name, fn in FAN.items():
        ax.plot(z, fn(z), color=COLORS[name], linewidth=2, label=f"FS_{name}")
    if result is not None:
        ax.fill_between(result["z"], 0, result["aggregated"],
                        color="#9B59D0", alpha=0.42, label="Aggregated Output")
        ax.axvline(result["crisp"], color="#FF6B6B", linewidth=2,
                   label=f"Centroid = {result['crisp']:.3f}")
    ax.set_title("Mamdani Aggregation & Centroid", fontsize=12, fontweight="bold", pad=10)
    ax.set_xlabel("Fan Speed")
    ax.set_xlim(0, 3)
    _base_axes(ax)
    ax.legend(fontsize=9, loc="upper left", ncol=2)
    fig.tight_layout(pad=1.4)
    return fig


def _draw_rule_memberships(ax, x, sets, selected, alpha, input_value=None):
    for name, fn in sets.items():
        ax.plot(x, fn(x), color=COLORS[name], linewidth=1.8, label=name)
    ax.fill_between(x, 0, np.minimum(alpha, sets[selected](x)),
                    color=COLORS[selected], alpha=0.42)
    ax.axhline(alpha, color="#DCE8EC", linestyle=":", linewidth=1.1)
    if input_value is not None:
        ax.axvline(input_value, color="#F4F7F8", linestyle="--", linewidth=1.3)
    _base_axes(ax)
    ax.legend(fontsize=8, loc="best")


def plot_rule_inference(rule, variable, temperature, humidity):
    fig, ax = plt.subplots(figsize=(4.8, 3.1), dpi=115)
    if variable == "temperature":
        x, sets = np.linspace(0, 50, 501), TEMP
        selected, degree, value = rule["temperature_set"], rule["temperature_mu"], temperature
        title, xlabel, xlim = f"Temperature: {selected} (μ={degree:.2f})", "Temperature (°C)", (0, 50)
    elif variable == "humidity":
        x, sets = np.linspace(0, 100, 501), HUM
        selected, degree, value = rule["humidity_set"], rule["humidity_mu"], humidity
        title, xlabel, xlim = f"Humidity: {selected} (μ={degree:.2f})", "Humidity (%)", (0, 100)
    elif variable == "fan":
        x, sets = np.linspace(0, 3, 501), FAN
        selected, degree, value = rule["fan_set"], rule["alpha"], None
        title, xlabel, xlim = f"THEN Fan: FS_{selected} (α={degree:.2f})", "Fan Speed", (0, 3)
    else:
        raise ValueError("variable harus temperature, humidity, atau fan.")
    _draw_rule_memberships(ax, x, sets, selected, degree, value)
    ax.set_title(title, fontsize=9, fontweight="bold")
    ax.set_xlabel(xlabel)
    ax.set_xlim(*xlim)
    fig.tight_layout()
    return fig
