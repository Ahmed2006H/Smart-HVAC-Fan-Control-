"""
AI312 - Computational Intelligence
Task: Optimization of a Fuzzy Logic Smart Fan Controller using GA, PSO and ACO

No third-party packages are required.
Run: python smart_fan_optimization.py

The original Mamdani controller structure and nine rules are retained.
The six optimized parameters are the transition/peak locations of the
temperature and humidity membership functions.
"""

import math
import random
import csv

# ------------------------- Fuzzy membership functions -------------------------

def triangular(x, a, b, c):
    if x < a or x > c:
        return 0.0
    if x == b:
        return 1.0
    if x < b:
        return 0.0 if b == a else (x - a) / (b - a)
    return 0.0 if c == b else (c - x) / (c - b)


def trapezoidal(x, a, b, c, d):
    if x < a or x > d:
        return 0.0
    if b <= x <= c:
        return 1.0
    if x < b:
        return 1.0 if b == a else (x - a) / (b - a)
    return 1.0 if d == c else (d - x) / (d - c)


# Parameter vector:
# [temperature_cold_end, temperature_comfort_peak, temperature_hot_start,
#  humidity_low_end, humidity_medium_peak, humidity_high_start]
LOWER = [12.0, 20.0, 24.0, 24.0, 42.0, 50.0]
UPPER = [20.0, 28.0, 32.0, 38.0, 58.0, 66.0]
DEFAULT = [15.0, 24.0, 26.0, 30.0, 50.0, 55.0]


def memberships_temperature(temp, p):
    cold_end, comfort_peak, hot_start = p[0:3]
    cold = trapezoidal(temp, 0, 0, cold_end, cold_end + 7)
    comfortable = triangular(temp, comfort_peak - 6, comfort_peak, comfort_peak + 6)
    hot = trapezoidal(temp, hot_start, hot_start + 7, 40, 40)
    return cold, comfortable, hot


def memberships_humidity(humidity, p):
    low_end, medium_peak, high_start = p[3:6]
    low = trapezoidal(humidity, 0, 0, low_end, low_end + 15)
    medium = triangular(humidity, medium_peak - 15, medium_peak, medium_peak + 15)
    high = trapezoidal(humidity, high_start, high_start + 17, 100, 100)
    return low, medium, high


def output_memberships(speed):
    slow = trapezoidal(speed, 0, 0, 25, 45)
    medium = triangular(speed, 30, 50, 70)
    fast = trapezoidal(speed, 55, 75, 100, 100)
    return slow, medium, fast


def fuzzy_fan(temp, humidity, p):
    cold, comfortable, hot = memberships_temperature(temp, p)
    low, normal, high = memberships_humidity(humidity, p)

    # Original nine rules from Task (1)
    rules = [
        (min(cold, low), "slow"),
        (min(cold, normal), "slow"),
        (min(cold, high), "medium"),
        (min(comfortable, low), "slow"),
        (min(comfortable, normal), "medium"),
        (min(comfortable, high), "medium"),
        (min(hot, low), "medium"),
        (min(hot, normal), "fast"),
        (min(hot, high), "fast"),
    ]

    aggregate = []
    for speed in range(0, 101, 2):
        slow, medium, fast = output_memberships(speed)
        clipped = []
        for strength, consequent in rules:
            mf = {"slow": slow, "medium": medium, "fast": fast}[consequent]
            clipped.append(min(strength, mf))
        aggregate.append(max(clipped))

    denominator = sum(aggregate)
    if denominator == 0:
        return 0.0
    return sum((2 * i) * mu for i, mu in enumerate(aggregate)) / denominator


# ----------------------------- Fitness function ------------------------------

def reference_fan_speed(temp, humidity):
    """
    Synthetic benchmark target used only to compare optimization methods.
    It represents a smooth demand curve: temperature has 70% influence,
    humidity has 30% influence. It is not measured real-room data.
    """
    return 100.0 * (0.70 * (temp / 40.0) + 0.30 * (humidity / 100.0))


# Fixed, deterministic grid spanning the stated input ranges.
DATA = [(t, h) for t in range(0, 41, 10) for h in range(0, 101, 20)]


def repair(p):
    p = [max(LOWER[i], min(UPPER[i], p[i])) for i in range(6)]
    # Preserve ordered fuzzy regions while allowing the overlap used in Task (1).
    p[1] = max(p[1], p[0] + 1.0)
    p[2] = max(p[2], p[1] - 2.0)
    p[2] = min(p[2], UPPER[2])
    p[1] = min(p[1], p[2] + 2.0)
    p[0] = min(p[0], p[1] - 1.0)
    p[4] = max(p[4], p[3] + 1.0)
    p[5] = max(p[5], p[4] - 2.0)
    p[5] = min(p[5], UPPER[5])
    p[4] = min(p[4], p[5] + 2.0)
    p[3] = min(p[3], p[4] - 1.0)
    return [float(max(LOWER[i], min(UPPER[i], p[i]))) for i in range(6)]


def fitness(p):
    p = repair(p)
    mse = sum((fuzzy_fan(t, h, p) - reference_fan_speed(t, h)) ** 2
              for t, h in DATA) / len(DATA)
    return math.sqrt(mse)  # RMSE in fan-speed percentage points


# ----------------------------------- GA ---------------------------------------

def genetic_algorithm(seed=17, population_size=12, generations=15):
    rng = random.Random(seed)
    pop = [repair([rng.uniform(LOWER[i], UPPER[i]) for i in range(6)])
           for _ in range(population_size)]
    best_history = []

    def tournament():
        candidates = rng.sample(pop, 3)
        return min(candidates, key=fitness)[:]

    best = min(pop, key=fitness)[:]
    for _ in range(generations):
        new_pop = [best[:]]  # elitism
        while len(new_pop) < population_size:
            a, b = tournament(), tournament()
            child = []
            for i in range(6):
                alpha = rng.random()
                child.append(alpha * a[i] + (1 - alpha) * b[i])
                if rng.random() < 0.20:
                    child[-1] += rng.gauss(0, (UPPER[i] - LOWER[i]) * 0.08)
            new_pop.append(repair(child))
        pop = new_pop
        candidate = min(pop, key=fitness)
        if fitness(candidate) < fitness(best):
            best = candidate[:]
        best_history.append(fitness(best))
    return best, best_history


# ----------------------------------- PSO --------------------------------------

def particle_swarm(seed=23, swarm_size=12, iterations=15):
    rng = random.Random(seed)
    positions = [repair([rng.uniform(LOWER[i], UPPER[i]) for i in range(6)])
                 for _ in range(swarm_size)]
    velocities = [[0.0] * 6 for _ in range(swarm_size)]
    personal = [x[:] for x in positions]
    pbest = [fitness(x) for x in personal]
    g_idx = min(range(swarm_size), key=lambda i: pbest[i])
    global_best = personal[g_idx][:]
    history = []

    w, c1, c2 = 0.72, 1.49, 1.49
    for _ in range(iterations):
        for i in range(swarm_size):
            for d in range(6):
                r1, r2 = rng.random(), rng.random()
                velocities[i][d] = (
                    w * velocities[i][d]
                    + c1 * r1 * (personal[i][d] - positions[i][d])
                    + c2 * r2 * (global_best[d] - positions[i][d])
                )
                velocities[i][d] = max(-4.0, min(4.0, velocities[i][d]))
                positions[i][d] += velocities[i][d]
            positions[i] = repair(positions[i])
            score = fitness(positions[i])
            if score < pbest[i]:
                personal[i] = positions[i][:]
                pbest[i] = score
        g_idx = min(range(swarm_size), key=lambda i: pbest[i])
        if pbest[g_idx] < fitness(global_best):
            global_best = personal[g_idx][:]
        history.append(fitness(global_best))
    return global_best, history


# ----------------------------------- ACO --------------------------------------

def ant_colony(seed=31, ants=12, iterations=15, alpha=1.0, beta=2.0,
               evaporation=0.5, q=10.0):
    """Lecture-8-style discrete ACO adapted to selecting fuzzy parameters.

    Each parameter/value pair is a construction choice. Pheromone tau stores
    learned desirability; eta is a static heuristic derived from the candidate
    value's one-coordinate RMSE when the other parameters are kept at DEFAULT.
    Ants sample choices by roulette wheel using tau**alpha * eta**beta.
    """
    rng = random.Random(seed)
    levels = []
    for i in range(6):
        step = 1.0 if i < 3 else 2.0
        count = int(round((UPPER[i] - LOWER[i]) / step))
        levels.append([LOWER[i] + j * step for j in range(count + 1)])

    # Static heuristic information: larger eta means a more promising choice.
    heuristic = []
    for d, vals in enumerate(levels):
        row = []
        for value in vals:
            candidate = DEFAULT[:]
            candidate[d] = value
            candidate = repair(candidate)
            row.append(1.0 / (1.0 + fitness(candidate)))
        heuristic.append(row)

    pheromone = [[1.0 for _ in vals] for vals in levels]
    best = repair(DEFAULT[:])
    best_score = fitness(best)
    history = []

    for _ in range(iterations):
        solutions = []
        for _ant in range(ants):
            candidate, selected = [], []
            for d, vals in enumerate(levels):
                weights = [(pheromone[d][j] ** alpha) *
                           (heuristic[d][j] ** beta)
                           for j in range(len(vals))]
                total = sum(weights)
                draw = rng.random() * total  # roulette-wheel sampling
                cumulative, idx = 0.0, len(vals) - 1
                for j, weight in enumerate(weights):
                    cumulative += weight
                    if cumulative >= draw:
                        idx = j
                        break
                candidate.append(vals[idx])
                selected.append(idx)
            candidate = repair(candidate)
            score = fitness(candidate)
            solutions.append((score, candidate, selected))
            if score < best_score:
                best_score, best = score, candidate[:]

        # Pheromone evaporation, followed by reinforcement from ant solutions.
        for d in range(6):
            for j in range(len(pheromone[d])):
                pheromone[d][j] *= (1.0 - evaporation)
        for score, candidate, selected in solutions:
            deposit = q / (1.0 + score)
            for d, idx in enumerate(selected):
                pheromone[d][idx] += deposit
        history.append(best_score)
    return best, history


def main():
    print("FUZZY SMART FAN - PARAMETER OPTIMIZATION")
    print("Benchmark: deterministic synthetic target; lower RMSE is better.")
    print("Initial parameters:", DEFAULT, "RMSE =", round(fitness(DEFAULT), 4))

    methods = [
        ("GA", genetic_algorithm),
        ("PSO", particle_swarm),
        ("ACO", ant_colony),
    ]
    results = {}
    for name, method in methods:
        params, history = method()
        score = fitness(params)
        results[name] = (params, score, history)
        print(f"\n{name} best RMSE: {score:.4f}")
        print("Parameters:", [round(x, 3) for x in params])

    print("\nCOMPARISON")
    for name, (params, score, _) in results.items():
        print(f"{name:>3}: RMSE={score:.4f}, parameters={[round(x, 2) for x in params]}")

    # Export convergence history for plotting/reporting.
    with open("optimization_history.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["iteration", "GA_RMSE", "PSO_RMSE", "ACO_RMSE"])
        for i in range(len(results["GA"][2])):
            writer.writerow([i + 1] + [results[k][2][i] for k in ("GA", "PSO", "ACO")])

    print("\nSaved optimization_history.csv")


if __name__ == "__main__":
    main()
