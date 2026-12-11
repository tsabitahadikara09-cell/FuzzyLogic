"""Binary-coded Genetic Algorithm for the DSC optimization assignment.

Operators follow the lecture material:
- binary chromosome representation
- fitness computation
- roulette-wheel parent selection
- one-point crossover
- bit-flip mutation
- generational replacement with elitism
- termination by maximum generations, objective threshold, or stagnation
"""
from __future__ import annotations

import math
import random
import pandas as pd


def objective_function(x: float, y: float) -> float:
    """Objective function from the assignment (minimize to zero)."""
    return (x + 2.0 * y - 7.0) ** 2 + (2.0 * x + y - 5.0) ** 2


def decode_chromosome(chromosome: str, x_bounds, y_bounds, bits_per_variable: int):
    """Decode chromosome [x bits | y bits] from binary to real-valued x and y."""
    if len(chromosome) != 2 * bits_per_variable or set(chromosome) - {"0", "1"}:
        raise ValueError("Kromosom harus berupa string biner dengan panjang yang sesuai.")
    max_integer = (1 << bits_per_variable) - 1
    x_integer = int(chromosome[:bits_per_variable], 2)
    y_integer = int(chromosome[bits_per_variable:], 2)
    x = x_bounds[0] + (x_integer / max_integer) * (x_bounds[1] - x_bounds[0])
    y = y_bounds[0] + (y_integer / max_integer) * (y_bounds[1] - y_bounds[0])
    return float(x), float(y)


def evaluate_population(population, x_bounds, y_bounds, bits_per_variable, generation):
    """Decode and evaluate every individual in one generation."""
    rows = []
    for index, chromosome in enumerate(population, start=1):
        x, y = decode_chromosome(chromosome, x_bounds, y_bounds, bits_per_variable)
        objective = objective_function(x, y)
        # Since the task is minimization and objective >= 0, this transformation
        # makes smaller objective values correspond to larger roulette fitness.
        fitness = 1.0 / (1.0 + objective)
        rows.append({
            "Generasi": generation,
            "Individu": index,
            "Kromosom (x)": chromosome[:bits_per_variable],
            "Kromosom (y)": chromosome[bits_per_variable:],
            "x (dec)": x,
            "y (dec)": y,
            "f(x, y)": objective,
            "Fitness": fitness,
        })
    return pd.DataFrame(rows)


def roulette_wheel_selection(population, fitness_values, rng):
    """Fitness-proportionate parent selection (roulette wheel)."""
    total_fitness = sum(fitness_values)
    if total_fitness <= 0 or not math.isfinite(total_fitness):
        return rng.choice(population)
    pointer = rng.random() * total_fitness
    cumulative = 0.0
    for chromosome, fitness in zip(population, fitness_values):
        cumulative += fitness
        if cumulative >= pointer:
            return chromosome
    return population[-1]


def one_point_crossover(parent1: str, parent2: str, crossover_rate: float, rng):
    """Swap chromosome tails after one randomly selected cut point."""
    if len(parent1) != len(parent2):
        raise ValueError("Panjang kromosom parent harus sama.")
    if len(parent1) < 2 or rng.random() >= crossover_rate:
        return parent1, parent2
    cut = rng.randint(1, len(parent1) - 1)
    return parent1[:cut] + parent2[cut:], parent2[:cut] + parent1[cut:]


def bit_flip_mutation(chromosome: str, mutation_rate: float, rng):
    """Invert each bit independently with the mutation probability."""
    mutated = []
    for bit in chromosome:
        if rng.random() < mutation_rate:
            mutated.append("1" if bit == "0" else "0")
        else:
            mutated.append(bit)
    return "".join(mutated)


def run_genetic_algorithm(
    population_size=50,
    generations=100,
    crossover_rate=0.8,
    mutation_rate=None,
    x_min=-10.0,
    x_max=10.0,
    y_min=-10.0,
    y_max=10.0,
    bits_per_variable=16,
    target_objective=1e-6,
    random_state=42,
    elitism_count=1,
    stagnation_limit=20,
):
    """Execute GA and return full population history (generation 0..N).

    Mutation default follows the lecture's suggested order of magnitude 1/L,
    where L is the total chromosome length (both variables combined).
    """
    if isinstance(population_size, bool) or int(population_size) < 2:
        raise ValueError("Ukuran populasi minimal 2.")
    if isinstance(generations, bool) or int(generations) < 1:
        raise ValueError("Jumlah generasi minimal 1.")
    if not 0.0 <= float(crossover_rate) <= 1.0:
        raise ValueError("Crossover rate harus berada pada 0 sampai 1.")
    if not float(x_min) < float(x_max) or not float(y_min) < float(y_max):
        raise ValueError("Batas minimum harus lebih kecil dari batas maksimum.")
    if isinstance(bits_per_variable, bool) or not 2 <= int(bits_per_variable) <= 24:
        raise ValueError("Panjang gen per variabel harus 2 sampai 24 bit.")
    if float(target_objective) < 0:
        raise ValueError("Target fungsi objektif tidak boleh negatif.")
    if isinstance(elitism_count, bool) or int(elitism_count) < 0:
        raise ValueError("Jumlah elitism tidak boleh negatif.")
    if int(elitism_count) >= int(population_size):
        raise ValueError("Jumlah elitism harus lebih kecil dari ukuran populasi.")
    if isinstance(stagnation_limit, bool) or int(stagnation_limit) < 1:
        raise ValueError("Batas stagnasi minimal 1 generasi.")

    population_size = int(population_size)
    generations = int(generations)
    bits_per_variable = int(bits_per_variable)
    chromosome_length = 2 * bits_per_variable
    if mutation_rate is None:
        mutation_rate = 1.0 / chromosome_length
    mutation_rate = float(mutation_rate)
    if not 0.0 <= mutation_rate <= 1.0:
        raise ValueError("Mutation rate harus berada pada 0 sampai 1.")

    x_bounds = (float(x_min), float(x_max))
    y_bounds = (float(y_min), float(y_max))
    rng = random.Random(random_state)

    def random_chromosome():
        return "".join(rng.choice("01") for _ in range(chromosome_length))

    population = [random_chromosome() for _ in range(population_size)]
    history_frames = []
    best_history = []
    best_seen_objective = float("inf")
    best_seen_row = None
    stagnant_generations = 0
    stop_reason = "Mencapai maksimum generasi"
    converged = False

    # Generation 0 is the randomly initialized population.
    for generation in range(generations + 1):
        current = evaluate_population(
            population, x_bounds, y_bounds, bits_per_variable, generation
        )
        history_frames.append(current)
        current_best = current.loc[current["f(x, y)"].idxmin()]
        current_best_objective = float(current_best["f(x, y)"])

        if current_best_objective < best_seen_objective:
            best_seen_objective = current_best_objective
            best_seen_row = current_best.to_dict()
            stagnant_generations = 0
        else:
            stagnant_generations += 1

        best_history.append({
            "Generasi": generation,
            "Fitness terbaik": float(current["Fitness"].max()),
            "Fitness rata-rata": float(current["Fitness"].mean()),
            "f(x, y) terbaik": current_best_objective,
            "x terbaik": float(current_best["x (dec)"]),
            "y terbaik": float(current_best["y (dec)"]),
        })

        if best_seen_objective <= float(target_objective):
            converged = True
            stop_reason = "Target fungsi objektif tercapai"
            break
        if generation >= generations:
            stop_reason = "Mencapai maksimum generasi"
            break
        if stagnant_generations >= int(stagnation_limit):
            stop_reason = f"Tidak ada perbaikan selama {stagnation_limit} generasi"
            break

        # Generational replacement: offspring form the next whole population.
        # Elitism: copy the best configured number of current individuals unchanged.
        ranked = current.sort_values("Fitness", ascending=False)
        next_population = [
            row["Kromosom (x)"] + row["Kromosom (y)"]
            for _, row in ranked.head(int(elitism_count)).iterrows()
        ]
        fitness_values = current["Fitness"].tolist()

        while len(next_population) < population_size:
            parent1 = roulette_wheel_selection(population, fitness_values, rng)
            parent2 = roulette_wheel_selection(population, fitness_values, rng)
            child1, child2 = one_point_crossover(
                parent1, parent2, float(crossover_rate), rng
            )
            child1 = bit_flip_mutation(child1, mutation_rate, rng)
            child2 = bit_flip_mutation(child2, mutation_rate, rng)
            next_population.append(child1)
            if len(next_population) < population_size:
                next_population.append(child2)
        population = next_population

    all_history = pd.concat(history_frames, ignore_index=True)
    best_history_df = pd.DataFrame(best_history)
    final_population = history_frames[-1].drop(columns=["Generasi"]).copy()

    return {
        "history": all_history,
        "best_history": best_history_df,
        "final_population": final_population,
        "best_individual": best_seen_row,
        "generations_completed": int(best_history_df["Generasi"].iloc[-1]),
        "converged": converged,
        "stop_reason": stop_reason,
        "population_size": population_size,
        "bits_per_variable": bits_per_variable,
        "chromosome_length": chromosome_length,
        "mutation_rate": mutation_rate,
        "elitism_count": int(elitism_count),
        "x_bounds": x_bounds,
        "y_bounds": y_bounds,
    }
