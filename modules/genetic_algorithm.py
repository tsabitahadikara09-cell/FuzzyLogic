"""Genetic Algorithm backend for optimizing x and y with binary encoding."""
from __future__ import annotations

import random
import math
import pandas as pd


def objective_function(x: float, y: float) -> float:
    """Objective: minimize (x + 2y - 7)^2 + (2x + y - 5)^2."""
    return (x + 2.0 * y - 7.0) ** 2 + (2.0 * x + y - 5.0) ** 2


def decode_chromosome(chromosome: str, x_bounds, y_bounds, bits_per_variable: int):
    """Decode a concatenated binary chromosome [x_bits | y_bits] to real values."""
    if len(chromosome) != 2 * bits_per_variable or set(chromosome) - {"0", "1"}:
        raise ValueError("Kromosom harus berupa string biner dengan panjang yang sesuai.")
    max_value = (1 << bits_per_variable) - 1
    x_integer = int(chromosome[:bits_per_variable], 2)
    y_integer = int(chromosome[bits_per_variable:], 2)
    x = x_bounds[0] + (x_integer / max_value) * (x_bounds[1] - x_bounds[0])
    y = y_bounds[0] + (y_integer / max_value) * (y_bounds[1] - y_bounds[0])
    return float(x), float(y)


def evaluate_population(population, x_bounds, y_bounds, bits_per_variable):
    rows = []
    for index, chromosome in enumerate(population, start=1):
        x, y = decode_chromosome(chromosome, x_bounds, y_bounds, bits_per_variable)
        objective = objective_function(x, y)
        fitness = 1.0 / (1.0 + objective)
        rows.append({
            "Individu": index,
            "Kromosom (x)": chromosome[:bits_per_variable],
            "Kromosom (y)": chromosome[bits_per_variable:],
            "Kromosom": chromosome,
            "x (dec)": x,
            "y (dec)": y,
            "f(x, y)": objective,
            "Fitness": fitness,
        })
    return pd.DataFrame(rows)


def roulette_wheel_selection(population, fitness_values, rng):
    total = sum(fitness_values)
    if total <= 0 or not math.isfinite(total):
        return rng.choice(population)
    pick = rng.random() * total
    cumulative = 0.0
    for chromosome, fitness in zip(population, fitness_values):
        cumulative += fitness
        if cumulative >= pick:
            return chromosome
    return population[-1]


def one_point_crossover(parent1: str, parent2: str, crossover_rate: float, rng):
    if len(parent1) != len(parent2):
        raise ValueError("Panjang kromosom parent harus sama.")
    if len(parent1) < 2 or rng.random() >= crossover_rate:
        return parent1, parent2
    point = rng.randint(1, len(parent1) - 1)
    child1 = parent1[:point] + parent2[point:]
    child2 = parent2[:point] + parent1[point:]
    return child1, child2


def bit_flip_mutation(chromosome: str, mutation_rate: float, rng):
    bits = list(chromosome)
    for index in range(len(bits)):
        if rng.random() < mutation_rate:
            bits[index] = "1" if bits[index] == "0" else "0"
    return "".join(bits)


def run_genetic_algorithm(
    population_size=50,
    generations=100,
    crossover_rate=0.8,
    mutation_rate=0.02,
    x_min=-10.0,
    x_max=10.0,
    y_min=-10.0,
    y_max=10.0,
    bits_per_variable=16,
    target_objective=1e-6,
    random_state=42,
    elitism=True,
):
    """Run binary-coded GA and retain the complete population at every generation.

    Each chromosome is [binary x | binary y]. Selection uses roulette wheel,
    crossover uses one-point crossover, mutation uses bit-flip, and replacement
    optionally preserves the best individual (elitism).
    """
    if isinstance(population_size, bool) or int(population_size) < 2:
        raise ValueError("Ukuran populasi minimal 2.")
    if isinstance(generations, bool) or int(generations) < 1:
        raise ValueError("Jumlah generasi minimal 1.")
    if not 0.0 <= float(crossover_rate) <= 1.0:
        raise ValueError("Crossover rate harus berada pada 0 sampai 1.")
    if not 0.0 <= float(mutation_rate) <= 1.0:
        raise ValueError("Mutation rate harus berada pada 0 sampai 1.")
    if not float(x_min) < float(x_max) or not float(y_min) < float(y_max):
        raise ValueError("Batas minimum setiap variabel harus lebih kecil dari maksimum.")
    if isinstance(bits_per_variable, bool) or not 2 <= int(bits_per_variable) <= 24:
        raise ValueError("Panjang gen per variabel harus 2 sampai 24 bit.")
    if float(target_objective) < 0:
        raise ValueError("Target fungsi objektif tidak boleh negatif.")

    population_size = int(population_size)
    generations = int(generations)
    bits_per_variable = int(bits_per_variable)
    crossover_rate = float(crossover_rate)
    mutation_rate = float(mutation_rate)
    x_bounds = (float(x_min), float(x_max))
    y_bounds = (float(y_min), float(y_max))
    rng = random.Random(random_state)
    chromosome_length = bits_per_variable * 2

    def random_chromosome():
        return "".join(rng.choice("01") for _ in range(chromosome_length))

    population = [random_chromosome() for _ in range(population_size)]
    history = []
    best_history = []
    converged = False
    generations_completed = 0

    for generation in range(1, generations + 1):
        population_df = evaluate_population(
            population, x_bounds, y_bounds, bits_per_variable
        )
        population_df.insert(0, "Generasi", generation)
        history.append(population_df)

        best_row = population_df.loc[population_df["f(x, y)"].idxmin()]
        best_history.append({
            "Generasi": generation,
            "Fitness terbaik": float(best_row["Fitness"]),
            "f(x, y) terbaik": float(best_row["f(x, y)"]),
            "x terbaik": float(best_row["x (dec)"]),
            "y terbaik": float(best_row["y (dec)"]),
        })
        generations_completed = generation

        if float(best_row["f(x, y)"]) <= float(target_objective):
            converged = True
            break
        if generation == generations:
            break

        fitness_values = population_df["Fitness"].tolist()
        next_population = []

        if elitism:
            elite_index = population_df["Fitness"].idxmax()
            next_population.append(population[int(elite_index)])

        while len(next_population) < population_size:
            parent1 = roulette_wheel_selection(population, fitness_values, rng)
            parent2 = roulette_wheel_selection(population, fitness_values, rng)
            child1, child2 = one_point_crossover(
                parent1, parent2, crossover_rate, rng
            )
            child1 = bit_flip_mutation(child1, mutation_rate, rng)
            child2 = bit_flip_mutation(child2, mutation_rate, rng)
            next_population.append(child1)
            if len(next_population) < population_size:
                next_population.append(child2)

        population = next_population

    all_generations = pd.concat(history, ignore_index=True)
    best_per_generation = pd.DataFrame(best_history)
    best_individual = all_generations.loc[all_generations["f(x, y)"].idxmin()].to_dict()
    final_population = history[-1].drop(columns=["Generasi"]).copy()

    return {
        "history": all_generations,
        "best_history": best_per_generation,
        "final_population": final_population,
        "best_individual": best_individual,
        "generations_completed": generations_completed,
        "converged": converged,
        "population_size": population_size,
        "bits_per_variable": bits_per_variable,
        "x_bounds": x_bounds,
        "y_bounds": y_bounds,
    }
