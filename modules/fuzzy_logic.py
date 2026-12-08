"""Fuzzy Mamdani logic and fixed-scale plotting helpers.

Perhitungan Fuzzy Logic menggunakan Python standard library:
- Fuzzification
- Mamdani inference (AND=MIN, implication=MIN, aggregation=MAX)
- Defuzzification (Centroid / Center of Gravity)

NumPy tidak digunakan. Matplotlib hanya digunakan untuk visualisasi grafik.
"""
from __future__ import annotations

from math import isfinite


# ---------------------------------------------------------------------
# Membership functions (manual, scalar Python)
# ---------------------------------------------------------------------

def triangular(x, a, b, c):
    x = float(x)
    if not (a <= b <= c) or a == c:
        raise ValueError("Parameter triangular harus memenuhi a <= b <= c dan a != c.")
    if x <= a or x >= c:
        return 0.0
    if x == b:
        return 1.0
    if x < b:
        return (x - a) / (b - a) if b != a else 1.0
    return (c - x) / (c - b) if c != b else 1.0


def left_shoulder(x, b, c):
    x = float(x)
    if b >= c:
        raise ValueError("Parameter left_shoulder harus memenuhi b < c.")
    if x <= b:
        return 1.0
    if x >= c:
        return 0.0
    return (c - x) / (c - b)


def right_shoulder(x, a, b):
    x = float(x)
    if a >= b:
        raise ValueError("Parameter right_shoulder harus memenuhi a < b.")
    if x <= a:
        return 0.0
    if x >= b:
        return 1.0
    return (x - a) / (b - a)


# ---------------------------------------------------------------------
# Knowledge base: keep the project's existing breakpoints and rules
# ---------------------------------------------------------------------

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
    "Low": "#2583D8",
    "Medium": "#F28E2B",
    "High": "#20A34A",
    "Slow": "#2583D8",
    "Fast": "#20A34A",
}


# ---------------------------------------------------------------------
# Numerical integration: composite trapezoidal rule, implemented manually
# ---------------------------------------------------------------------

def _integrate(y, x):
    """Integral aproximal dengan aturan trapesium komposit."""
    if len(y) != len(x):
        raise ValueError("Panjang data y dan x harus sama.")
    total = 0.0
    for i in range(len(x) - 1):
        dx = x[i + 1] - x[i]
        total += ((y[i] + y[i + 1]) / 2.0) * dx
    return total


# ---------------------------------------------------------------------
# Mamdani max-min inference + centroid
# ---------------------------------------------------------------------

def run_fuzzy_inference(temperature: float, humidity: float):
    """Mamdani max-min inference followed by centroid defuzzification."""
    try:
        t = float(temperature)
        h = float(humidity)
    except (TypeError, ValueError):
        raise ValueError("Temperature dan Humidity harus berupa angka.")

    if not isfinite(t) or not 0.0 <= t <= 50.0:
        raise ValueError("Temperature harus berada pada rentang 0–50 °C.")
    if not isfinite(h) or not 0.0 <= h <= 100.0:
        raise ValueError("Humidity harus berada pada rentang 0–100 %.")

    # 1. FUZZIFICATION
    temp_mu = {name: fn(t) for name, fn in TEMP.items()}
    hum_mu = {name: fn(h) for name, fn in HUM.items()}

    rule_evaluations = []
    active_rules = []
    output_activation = {name: 0.0 for name in FAN}

    # 2. RULE EVALUATION: AND = MIN
    for index, (temp_set, hum_set, fan_set) in enumerate(RULES, start=1):
        mu_t = temp_mu[temp_set]
        mu_h = hum_mu[hum_set]
        alpha = min(mu_t, mu_h)

        rule_evaluations.append({
            "Rule": f"R{index}",
            "Temperature": temp_set,
            "Temperature μ": mu_t,
            "Humidity": hum_set,
            "Humidity μ": mu_h,
            "Fan": fan_set,
            "Alpha": alpha,
            "Status": "ACTIVE" if alpha > 0.0 else "–",
        })

        # 3. AGGREGATION antar-rule dengan consequent sama = MAX
        output_activation[fan_set] = max(output_activation[fan_set], alpha)

        if alpha > 0.0:
            active_rules.append({
                "rule": f"R{index}",
                "temperature_set": temp_set,
                "humidity_set": hum_set,
                "fan_set": fan_set,
                "temperature_mu": mu_t,
                "humidity_mu": mu_h,
                "alpha": alpha,
            })

    # Output universe: 0 sampai 3, 3001 titik seperti kode sebelumnya.
    point_count = 3001
    z = [i * 3.0 / (point_count - 1) for i in range(point_count)]
    aggregated = []

    # Mamdani implication = MIN; aggregation across output sets = MAX.
    for zi in z:
        clipped_outputs = [
            min(alpha, FAN[fan_set](zi))
            for fan_set, alpha in output_activation.items()
        ]
        aggregated.append(max(clipped_outputs))

    # 4. DEFUZZIFICATION: centroid = integral(z*mu(z))/integral(mu(z))
    area = _integrate(aggregated, z)
    moment_values = [zi * mu for zi, mu in zip(z, aggregated)]
    moment = _integrate(moment_values, z)

    if area <= 0.0:
        raise ValueError(
            "Tidak ada area fuzzy output. Periksa membership function dan rule base."
        )

    crisp = moment / area
    label = "Slow" if crisp < 1.5 else "Medium" if crisp < 2.0 else "Fast"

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


# ---------------------------------------------------------------------
# Plotting helpers: Matplotlib is only for display, not FIS calculations
# ---------------------------------------------------------------------

def _base_axes(ax):
    ax.set_ylim(0.0, 1.05)
    ax.grid(True, alpha=0.2)
    ax.set_ylabel("μ")
    ax.margins(x=0)


def _sample_values(function, x_values):
    return [function(value) for value in x_values]


def plot_input_membership(kind: str, value=None, show_input=True):
    """Draw a fixed-domain membership plot; input changes move its marker."""
    import matplotlib.pyplot as plt

    if kind == "temperature":
        x = [i * 50.0 / 500 for i in range(501)]
        sets = TEMP
        title, xlabel = "Temperature Membership Function", "Temperature (°C)"
        xlim = (0, 50)
    elif kind == "humidity":
        x = [i * 100.0 / 500 for i in range(501)]
        sets = HUM
        title, xlabel = "Humidity Membership Function", "Humidity (%)"
        xlim = (0, 100)
    elif kind in ("fan", "output", "fan_speed"):
        x = [i * 3.0 / 500 for i in range(501)]
        sets = FAN
        title, xlabel = "Fan Speed Membership Function", "Fan Speed"
        xlim = (0, 3)
    else:
        raise ValueError("kind harus temperature, humidity, atau fan.")

    fig, ax = plt.subplots(figsize=(7.0, 3.4), dpi=120)
    for name, fn in sets.items():
        ax.plot(x, _sample_values(fn, x), color=COLORS[name],
                linewidth=2.2, label=name)

    if show_input and value is not None:
        ax.axvline(float(value), color="#F4F7F8", linestyle="--",
                   linewidth=1.6, label=f"Input = {float(value):.1f}")

    ax.set_title(title, fontsize=12, fontweight="bold", pad=10)
    ax.set_xlabel(xlabel)
    ax.set_xlim(*xlim)
    _base_axes(ax)
    ax.legend(fontsize=9, loc="best", ncol=2)
    fig.tight_layout(pad=1.4)
    return fig


def plot_output_membership(result=None):
    import matplotlib.pyplot as plt

    z = [i * 3.0 / 1000 for i in range(1001)]
    fig, ax = plt.subplots(figsize=(9.0, 4.0), dpi=120)

    for name, fn in FAN.items():
        ax.plot(z, _sample_values(fn, z), color=COLORS[name],
                linewidth=2, label=f"FS_{name}")

    if result is not None:
        ax.fill_between(result["z"], [0.0] * len(result["z"]),
                        result["aggregated"], color="#9B59D0",
                        alpha=0.42, label="Aggregated Output")
        ax.axvline(result["crisp"], color="#FF6B6B", linewidth=2,
                   label=f"Centroid = {result['crisp']:.3f}")

    ax.set_title("Mamdani Aggregation & Centroid",
                 fontsize=12, fontweight="bold", pad=10)
    ax.set_xlabel("Fan Speed")
    ax.set_xlim(0, 3)
    _base_axes(ax)
    ax.legend(fontsize=9, loc="upper left", ncol=2)
    fig.tight_layout(pad=1.4)
    return fig


def _draw_rule_memberships(ax, x, sets, selected, alpha, input_value=None):
    for name, fn in sets.items():
        ax.plot(x, _sample_values(fn, x), color=COLORS[name],
                linewidth=1.8, label=name)

    selected_values = _sample_values(sets[selected], x)
    clipped = [min(alpha, value) for value in selected_values]
    ax.fill_between(x, [0.0] * len(x), clipped,
                    color=COLORS[selected], alpha=0.42)
    ax.axhline(alpha, color="#DCE8EC", linestyle=":", linewidth=1.1)

    if input_value is not None:
        ax.axvline(input_value, color="#F4F7F8",
                   linestyle="--", linewidth=1.3)

    _base_axes(ax)
    ax.legend(fontsize=8, loc="best")


def plot_rule_inference(rule, variable, temperature, humidity):
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(4.8, 3.1), dpi=115)

    if variable == "temperature":
        x, sets = [i * 50.0 / 500 for i in range(501)], TEMP
        selected = rule["temperature_set"]
        degree, value = rule["temperature_mu"], temperature
        title = f"Temperature: {selected} (μ={degree:.2f})"
        xlabel, xlim = "Temperature (°C)", (0, 50)
    elif variable == "humidity":
        x, sets = [i * 100.0 / 500 for i in range(501)], HUM
        selected = rule["humidity_set"]
        degree, value = rule["humidity_mu"], humidity
        title = f"Humidity: {selected} (μ={degree:.2f})"
        xlabel, xlim = "Humidity (%)", (0, 100)
    elif variable == "fan":
        x, sets = [i * 3.0 / 500 for i in range(501)], FAN
        selected = rule["fan_set"]
        degree, value = rule["alpha"], None
        title = f"THEN Fan: FS_{selected} (α={degree:.2f})"
        xlabel, xlim = "Fan Speed", (0, 3)
    else:
        raise ValueError("variable harus temperature, humidity, atau fan.")

    _draw_rule_memberships(ax, x, sets, selected, degree, value)
    ax.set_title(title, fontsize=9, fontweight="bold")
    ax.set_xlabel(xlabel)
    ax.set_xlim(*xlim)
    fig.tight_layout()
    return fig
