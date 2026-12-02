"""Fuzzy Mamdani logic and plotting helpers for the Streamlit dashboard."""
from __future__ import annotations

import numpy as np
import pandas as pd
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

# Rule ordering and consequent are retained from the assignment's 3x3 table.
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
    "Low": "#2583D8",
    "Medium": "#F28E2B",
    "High": "#20A34A",
    "Slow": "#2583D8",
    "Fast": "#20A34A",
}


def _integrate(y, x):
    return float(np.sum((y[:-1] + y[1:]) * np.diff(x) * 0.5))


def run_fuzzy_inference(temperature: float, humidity: float):
    """Run Mamdani max-min inference and centroid defuzzification."""
    t = float(temperature)
    h = float(humidity)
    if not 0.0 <= t <= 50.0:
        raise ValueError("Temperature harus berada pada rentang 0–50 °C.")
    if not 0.0 <= h <= 100.0:
        raise ValueError("Humidity harus berada pada rentang 0–100 %.")

    temp_mu = {name: float(fn(t)) for name, fn in TEMP.items()}
    hum_mu = {name: float(fn(h)) for name, fn in HUM.items()}

    rule_evaluations = []
    active_rules = []
    output_activation = {name: 0.0 for name in FAN}

    for index, (temp_set, hum_set, fan_set) in enumerate(RULES, start=1):
        alpha = min(temp_mu[temp_set], hum_mu[hum_set])
        row = {
            "Rule": f"R{index}",
            "Temperature": temp_set,
            "Temperature μ": temp_mu[temp_set],
            "Humidity": hum_set,
            "Humidity μ": hum_mu[hum_set],
            "Fan": fan_set,
            "Alpha": alpha,
            "Status": "ACTIVE" if alpha > 0 else "–",
        }
        rule_evaluations.append(row)
        output_activation[fan_set] = max(output_activation[fan_set], alpha)

        if alpha > 0:
            active_rules.append({
                "rule": f"R{index}",
                "temperature_set": temp_set,
                "humidity_set": hum_set,
                "fan_set": fan_set,
                "temperature_mu": temp_mu[temp_set],
                "humidity_mu": hum_mu[hum_set],
                "alpha": alpha,
            })

    z = np.linspace(0.0, 3.0, 3001)
    aggregated = np.zeros_like(z)
    for fan_set, alpha in output_activation.items():
        aggregated = np.maximum(
            aggregated,
            np.minimum(alpha, FAN[fan_set](z)),
        )

    area = _integrate(aggregated, z)
    moment = _integrate(z * aggregated, z)
    crisp = moment / area if area > 0 else float("nan")

    if crisp < 1.5:
        label = "Slow"
    elif crisp < 2.0:
        label = "Medium"
    else:
        label = "Fast"

    return {
        "temperature": t,
        "humidity": h,
        "temperature_membership": temp_mu,
        "humidity_membership": hum_mu,
        "rule_evaluations": rule_evaluations,
        "active_rules": active_rules,
        "output_activation": output_activation,
        "z": z,
        "aggregated": aggregated,
        "area": area,
        "moment": moment,
        "crisp": crisp,
        "label": label,
    }


def _draw_memberships(ax, x, sets, selected, alpha=None, input_value=None):
    for name, fn in sets.items():
        ax.plot(x, fn(x), color=COLORS[name], linewidth=1.8, label=name)
    if selected is not None and alpha is not None:
        ax.fill_between(
            x, 0, np.minimum(alpha, sets[selected](x)),
            color=COLORS[selected], alpha=0.48,
        )
        ax.axhline(alpha, color="gray", linestyle=":", linewidth=1.2)
    if input_value is not None:
        ax.axvline(input_value, color="black", linestyle="--", linewidth=1.4)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("μ")
    ax.grid(True, alpha=0.18)
    ax.legend(fontsize=8, loc="best")


def plot_input_membership(kind: str, value=None):
    """Plot one of the input/output membership-function families."""
    fig, ax = plt.subplots(figsize=(4.1, 2.55), dpi=110)
    if kind == "temperature":
        x = np.linspace(0, 50, 501)
        sets = TEMP
        title, xlabel = "Temperature Membership Function", "Temperature (°C)"
    elif kind == "humidity":
        x = np.linspace(0, 100, 501)
        sets = HUM
        title, xlabel = "Humidity Membership Function", "Humidity (%)"
    elif kind in ("fan", "output", "fan_speed"):
        x = np.linspace(0, 3, 501)
        sets = FAN
        title, xlabel = "Fan Speed Membership Function", "Fan Speed"
    else:
        raise ValueError("kind harus temperature, humidity, atau fan.")

    for name, fn in sets.items():
        ax.plot(x, fn(x), color=COLORS[name], linewidth=2, label=name)
    if value is not None:
        ax.axvline(float(value), color="black", linestyle="--", linewidth=1.4)
    ax.set_title(title, fontsize=10, fontweight="bold")
    ax.set_xlabel(xlabel)
    ax.set_ylabel("μ")
    ax.set_ylim(0, 1.05)
    ax.grid(True, alpha=0.2)
    ax.legend(fontsize=7, loc="best")
    fig.tight_layout()
    return fig


def plot_output_membership(result=None):
    """Plot output sets and, when available, the max-aggregated output."""
    fig, ax = plt.subplots(figsize=(8.0, 3.2), dpi=110)
    z = np.linspace(0, 3, 1001)
    for name, fn in FAN.items():
        ax.plot(z, fn(z), color=COLORS[name], linewidth=1.8, label=f"FS_{name}")

    if result is not None:
        ax.fill_between(
            result["z"], 0, result["aggregated"],
            color="#9B59D0", alpha=0.42, label="Aggregated Output",
        )
        ax.axvline(
            result["crisp"], color="red", linewidth=2,
            label=f"Centroid = {result['crisp']:.3f}",
        )

    ax.set_title("Mamdani Aggregation & Centroid", fontsize=11, fontweight="bold")
    ax.set_xlabel("Fan Speed")
    ax.set_ylabel("μ")
    ax.set_xlim(0, 3)
    ax.set_ylim(0, 1.05)
    ax.grid(True, alpha=0.2)
    ax.legend(fontsize=8, loc="upper left", ncol=2)
    fig.tight_layout()
    return fig


def plot_rule_inference(rule, variable, temperature, humidity):
    """Plot one selected rule's input/output clipping, matching the user's tab layout."""
    fig, ax = plt.subplots(figsize=(4.0, 2.65), dpi=110)

    if variable == "temperature":
        x = np.linspace(0, 50, 501)
        sets = TEMP
        selected = rule["temperature_set"]
        degree = rule["temperature_mu"]
        value = temperature
        title = f"Temperature: {selected} (μ = {degree:.2f})"
        xlabel = "Temperature (°C)"
    elif variable == "humidity":
        x = np.linspace(0, 100, 501)
        sets = HUM
        selected = rule["humidity_set"]
        degree = rule["humidity_mu"]
        value = humidity
        title = f"Humidity: {selected} (μ = {degree:.2f})"
        xlabel = "Humidity (%)"
    elif variable == "fan":
        x = np.linspace(0, 3, 501)
        sets = FAN
        selected = rule["fan_set"]
        degree = rule["alpha"]
        value = None
        title = f"THEN Fan: FS_{selected} (α = {degree:.2f})"
        xlabel = "Fan Speed"
    else:
        raise ValueError("variable harus temperature, humidity, atau fan.")

    _draw_memberships(ax, x, sets, selected, degree, value)
    ax.set_title(title, fontsize=9, fontweight="bold")
    ax.set_xlabel(xlabel)
    fig.tight_layout()
    return fig
