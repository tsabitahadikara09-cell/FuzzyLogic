import numpy as np
import matplotlib.pyplot as plt

# Approximate numerical breakpoints read from the IMF/OMF plots in HW#1 DSC.
# Temperature domain: 0-50 °C
# Humidity domain: 0-100 %
# Fan-speed output domain: 0-3 (as shown in the assignment OMF plot).
TEMP_SETS = {
    "Low": ("trap", (0.0, 0.0, 10.0, 20.0)),
    "Medium": ("tri", (10.0, 20.0, 30.0)),
    "High": ("trap", (20.0, 30.0, 50.0, 50.0)),
}
HUMIDITY_SETS = {
    "Low": ("trap", (0.0, 0.0, 20.0, 40.0)),
    "Medium": ("tri", (20.0, 40.0, 60.0)),
    "High": ("trap", (40.0, 60.0, 100.0, 100.0)),
}
FAN_SETS = {
    "Slow": ("trap", (0.0, 0.0, 1.0, 1.5)),
    "Medium": ("tri", (1.0, 1.5, 2.0)),
    "Fast": ("trap", (1.5, 2.0, 3.0, 3.0)),
}

# Rule matrix from Figure 3 of HW#1 DSC.
RULES = {
    ("Low", "Low"): "Slow",
    ("Low", "Medium"): "Slow",
    ("Low", "High"): "Medium",
    ("Medium", "Low"): "Slow",
    ("Medium", "Medium"): "Medium",
    ("Medium", "High"): "Fast",
    ("High", "Low"): "Medium",
    ("High", "Medium"): "Fast",
    ("High", "High"): "Fast",
}


def trapmf(x, a, b, c, d):
    """Trapezoidal membership function, including left/right shoulder cases."""
    values = np.asarray(x, dtype=float)
    y = np.zeros_like(values, dtype=float)

    # Rising edge (left shoulder when a == b).
    if a == b:
        y[values <= b] = 1.0
    else:
        mask = (values >= a) & (values < b)
        y[mask] = (values[mask] - a) / (b - a)

    # Plateau.
    y[(values >= b) & (values <= c)] = 1.0

    # Falling edge (right shoulder when c == d).
    if c == d:
        y[values >= c] = 1.0
    else:
        mask = (values > c) & (values <= d)
        y[mask] = (d - values[mask]) / (d - c)

    return np.clip(y, 0.0, 1.0)


def trimf(x, a, b, c):
    """Triangular membership function."""
    values = np.asarray(x, dtype=float)
    y = np.zeros_like(values, dtype=float)

    if b > a:
        rising = (values >= a) & (values <= b)
        y[rising] = (values[rising] - a) / (b - a)

    if c > b:
        falling = (values > b) & (values <= c)
        y[falling] = (c - values[falling]) / (c - b)

    y[values == b] = 1.0
    return np.clip(y, 0.0, 1.0)


def membership_array(x, definition):
    kind, params = definition
    if kind == "tri":
        return trimf(x, *params)
    return trapmf(x, *params)


def membership_value(value, definition):
    return float(membership_array(np.asarray([value], dtype=float), definition)[0])


def evaluate_memberships(value, sets):
    return {label: membership_value(value, definition) for label, definition in sets.items()}


def run_fuzzy_inference(temperature, humidity, resolution=3001):
    """
    Mamdani Max-Min inference:
      1) fuzzification
      2) min for AND rule firing
      3) max aggregation of clipped output MFs
      4) centroid defuzzification
    """
    temperature = float(temperature)
    humidity = float(humidity)

    if not 0.0 <= temperature <= 50.0:
        raise ValueError("Temperature harus berada pada rentang 0–50 °C.")
    if not 0.0 <= humidity <= 100.0:
        raise ValueError("Humidity harus berada pada rentang 0–100 %.")
    if resolution < 101:
        raise ValueError("Resolusi perhitungan minimal 101 titik.")

    temp_mu = evaluate_memberships(temperature, TEMP_SETS)
    humidity_mu = evaluate_memberships(humidity, HUMIDITY_SETS)

    output_x = np.linspace(0.0, 3.0, int(resolution))
    aggregated = np.zeros_like(output_x)
    rule_evaluations = []
    active_rules = []

    rule_number = 0
    for temp_label in ("Low", "Medium", "High"):
        for humidity_label in ("Low", "Medium", "High"):
            rule_number += 1
            alpha = min(temp_mu[temp_label], humidity_mu[humidity_label])
            output_label = RULES[(temp_label, humidity_label)]
            output_mf = membership_array(output_x, FAN_SETS[output_label])
            clipped_output = np.minimum(alpha, output_mf)
            aggregated = np.maximum(aggregated, clipped_output)

            evaluation = {
                "Rule": f"R{rule_number}",
                "Temperature": temp_label,
                "Humidity": humidity_label,
                "Output": f"FS_{output_label}",
                "Alpha": float(alpha),
            }
            rule_evaluations.append(evaluation)
            if alpha > 0.0:
                active_rules.append({
                    "rule": f"R{rule_number}",
                    "temperature": temp_label,
                    "humidity": humidity_label,
                    "output": f"FS_{output_label}",
                    "alpha": float(alpha),
                })

    # Composite trapezoidal integration (kept NumPy-version independent).
    dx = np.diff(output_x)
    area = float(np.sum((aggregated[:-1] + aggregated[1:]) * dx * 0.5))
    if area <= 1e-12:
        crisp = float("nan")
        output_membership = {label: 0.0 for label in FAN_SETS}
        dominant_label = "Undefined"
    else:
        weighted_output = output_x * aggregated
        moment = float(np.sum((weighted_output[:-1] + weighted_output[1:]) * dx * 0.5))
        crisp = moment / area
        output_membership = evaluate_memberships(crisp, FAN_SETS)
        dominant_label = max(output_membership, key=output_membership.get)

    return {
        "temperature": temperature,
        "humidity": humidity,
        "temperature_membership": temp_mu,
        "humidity_membership": humidity_mu,
        "rule_evaluations": rule_evaluations,
        "active_rules": active_rules,
        "output_x": output_x,
        "aggregated": aggregated,
        "crisp": float(crisp),
        "output_membership": output_membership,
        "label": dominant_label,
        "area": area,
    }


def plot_input_membership(kind, input_value=None):
    fig, ax = plt.subplots(figsize=(4.0, 2.35), dpi=120)
    if kind == "temperature":
        sets = TEMP_SETS
        x = np.linspace(0, 50, 501)
        xlabel = "Temperature (°C)"
        title = "Temperature Membership Function"
    elif kind == "humidity":
        sets = HUMIDITY_SETS
        x = np.linspace(0, 100, 501)
        xlabel = "Humidity (%)"
        title = "Humidity Membership Function"
    elif kind == "fan":
        sets = FAN_SETS
        x = np.linspace(0, 3, 501)
        xlabel = "Fan Speed"
        title = "Fan Speed Membership Function"
    else:
        raise ValueError("kind harus temperature, humidity, atau fan.")

    colors = {"Low": "#1976D2", "Medium": "#F28E2B", "High": "#16A34A",
              "Slow": "#1976D2", "Fast": "#16A34A"}
    for label, definition in sets.items():
        ax.plot(x, membership_array(x, definition), linewidth=2.0,
                color=colors[label], label=label)

    if input_value is not None:
        ax.axvline(float(input_value), color="#D62728", linestyle="--",
                   linewidth=1.5, label=f"Input = {input_value:g}")

    ax.set_title(title, fontsize=9, fontweight="bold", pad=7)
    ax.set_xlabel(xlabel, fontsize=8)
    ax.set_ylabel("μ(x)", fontsize=8)
    ax.set_ylim(-0.03, 1.06)
    ax.grid(True, alpha=0.25, linewidth=0.6)
    ax.tick_params(labelsize=7)
    ax.legend(fontsize=7, loc="best", framealpha=0.9)
    fig.tight_layout()
    return fig


def plot_output_membership(result=None):
    fig, ax = plt.subplots(figsize=(7.4, 3.0), dpi=120)
    x = np.linspace(0.0, 3.0, 601)

    colors = {"Slow": "#1976D2", "Medium": "#F28E2B", "Fast": "#16A34A"}
    for label, definition in FAN_SETS.items():
        ax.plot(x, membership_array(x, definition), color=colors[label],
                linewidth=2.0, label=f"FS_{label} (OMF)")

    if result is not None and result["area"] > 1e-12:
        ax.fill_between(
            result["output_x"], 0.0, result["aggregated"],
            color="#9B6AE8", alpha=0.30, label="Aggregated Output",
        )
        ax.plot(
            result["output_x"], result["aggregated"],
            color="#8B5CF6", linewidth=1.5,
        )
        ax.axvline(
            result["crisp"], color="#E11D48", linestyle="--",
            linewidth=1.8, label=f"Centroid (z*) = {result['crisp']:.3f}",
        )
    else:
        ax.text(
            1.5, 0.5, "Run inference to display aggregated output",
            ha="center", va="center", fontsize=9, color="#627D98",
            bbox={"boxstyle": "round,pad=0.4", "facecolor": "white", "alpha": 0.85, "edgecolor": "#D6E1EE"},
        )

    ax.set_title("Output Membership Function / Aggregation", fontsize=10, fontweight="bold")
    ax.set_xlabel("Fan Speed (domain 0–3)", fontsize=8)
    ax.set_ylabel("μ(y)", fontsize=8)
    ax.set_xlim(0, 3)
    ax.set_ylim(-0.03, 1.06)
    ax.grid(True, alpha=0.25, linewidth=0.6)
    ax.tick_params(labelsize=8)
    ax.legend(fontsize=7, loc="upper right", framealpha=0.95)
    fig.tight_layout()
    return fig
