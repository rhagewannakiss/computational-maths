"""Задача 23: T_t = (T² T_x)_x + T³. Неявный Эйлер и метод Ньютона."""

import csv
from pathlib import Path

import numpy as np


HALF_LENGTH = np.pi * np.sqrt(3) / 2
BLOWUP_TIME = 3 / 4


def exact_solution(x, t):
    """Точное решение для начального профиля cos(x / sqrt(3)), t < 3/4."""
    return np.cos(np.asarray(x) / np.sqrt(3)) / np.sqrt(1 - 4 * np.asarray(t) / 3)


def heat_operator(temperature, h, averaging):
    """Правая часть во внутренних узлах и три диагонали её якобиана."""
    left = temperature[:-1]
    right = temperature[1:]
    jump = right - left

    if averaging == "arithmetic":
        conductivity = (left**2 + right**2) / 2
        flux_left = left * jump - conductivity
        flux_right = right * jump + conductivity
    elif averaging == "midpoint":
        midpoint = (left + right) / 2
        conductivity = midpoint**2
        flux_left = midpoint * jump - conductivity
        flux_right = midpoint * jump + conductivity
    else:
        raise ValueError("averaging должен быть 'arithmetic' или 'midpoint'")

    # Поток через грань равен k(T) * (T_right - T_left) / h.
    flux = conductivity * jump / h
    interior = temperature[1:-1]
    rhs = (flux[1:] - flux[:-1]) / h + interior**3
    lower = -flux_left[1:-1] / h**2
    diagonal = (flux_left[1:] - flux_right[:-1]) / h**2 + 3 * interior**2
    upper = flux_right[1:-1] / h**2
    return rhs, lower, diagonal, upper


def solve_tridiagonal(lower, diagonal, upper, rhs):
    """Метод прогонки; входные массивы не изменяются."""
    diagonal = diagonal.copy()
    result = rhs.copy()
    for i in range(1, len(diagonal)):
        if abs(diagonal[i - 1]) < 1e-14:
            raise np.linalg.LinAlgError("Нулевой ведущий элемент в прогонке")
        factor = lower[i - 1] / diagonal[i - 1]
        diagonal[i] -= factor * upper[i - 1]
        result[i] -= factor * result[i - 1]

    if np.any(np.abs(diagonal) < 1e-14):
        raise np.linalg.LinAlgError("Нулевой ведущий элемент в прогонке")
    result[-1] /= diagonal[-1]
    for i in range(len(diagonal) - 2, -1, -1):
        result[i] = (result[i] - upper[i] * result[i + 1]) / diagonal[i]
    return result


def implicit_step(previous, h, dt, averaging):
    """Решить T_new - T_old - dt * F(T_new) = 0 методом Ньютона."""
    temperature = previous.copy()
    for _ in range(30):
        rhs, lower, diagonal, upper = heat_operator(temperature, h, averaging)
        residual = temperature[1:-1] - previous[1:-1] - dt * rhs
        norm = np.linalg.norm(residual, ord=np.inf)
        if not np.isfinite(norm):
            raise RuntimeError("Получена неконечная невязка; уменьшите шаг времени")
        if norm <= 1e-11:
            return temperature

        correction = solve_tridiagonal(
            -dt * lower, 1 - dt * diagonal, -dt * upper, -residual
        )
        # Уменьшаем поправку, если полный шаг Ньютона не уменьшает невязку.
        damping = 1.0
        for _ in range(20):
            candidate = temperature.copy()
            candidate[1:-1] += damping * correction
            candidate_rhs = heat_operator(candidate, h, averaging)[0]
            candidate_residual = candidate[1:-1] - previous[1:-1] - dt * candidate_rhs
            if (np.all(candidate >= 0)
                    and np.linalg.norm(candidate_residual, ord=np.inf) < norm):
                temperature = candidate
                break
            damping /= 2
        else:
            raise RuntimeError("Шаг Ньютона не найден; уменьшите шаг времени")

    raise RuntimeError("Метод Ньютона не сошёлся за 30 итераций")


def solve(intervals=40, steps=400, final_time=0.3, averaging="arithmetic", *,
          half_length=HALF_LENGTH, initial_profile=None, stop_temperature=None):
    """Вернуть x, t и T формы (len(t), intervals + 1).

    По умолчанию решается пример с точным решением. Для другого профиля
    initial_profile(x) можно задать half_length и порог остановки.
    steps — число шагов до final_time, даже если порог достигнут раньше.
    """
    if not isinstance(intervals, int) or intervals < 2:
        raise ValueError("intervals должно быть целым числом не меньше 2")
    if not isinstance(steps, int) or steps < 1:
        raise ValueError("steps должно быть положительным целым числом")
    if not np.isfinite(final_time) or final_time <= 0:
        raise ValueError("final_time должно быть конечным и положительным")
    if not np.isfinite(half_length) or half_length <= 0:
        raise ValueError("half_length должно быть конечным и положительным")
    if initial_profile is None and (final_time >= BLOWUP_TIME or half_length != HALF_LENGTH):
        raise ValueError("Точный пример требует исходную область и final_time < 3/4")
    if stop_temperature is not None and (not np.isfinite(stop_temperature)
                                         or stop_temperature <= 0):
        raise ValueError("stop_temperature должно быть конечным и положительным")
    if averaging not in ("arithmetic", "midpoint"):
        raise ValueError("averaging должен быть 'arithmetic' или 'midpoint'")

    x = np.linspace(-half_length, half_length, intervals + 1)
    t = np.linspace(0, final_time, steps + 1)
    temperature = np.zeros((steps + 1, intervals + 1))
    if initial_profile is None:
        temperature[0, 1:-1] = exact_solution(x[1:-1], 0)
    else:
        initial = np.asarray(initial_profile(x), dtype=float)
        if initial.shape != x.shape or not np.all(np.isfinite(initial)) or np.any(initial < 0):
            raise ValueError("Начальный профиль должен быть конечным, неотрицательным и формы x")
        if np.any(np.abs(initial[[0, -1]]) > 1e-12):
            raise ValueError("Начальный профиль должен обращаться в ноль на концах")
        temperature[0, 1:-1] = initial[1:-1]
    if stop_temperature is not None and np.max(temperature[0]) >= stop_temperature:
        raise ValueError("Порог должен быть выше начального максимума")
    h = 2 * half_length / intervals
    dt = final_time / steps
    for n in range(steps):
        temperature[n + 1] = implicit_step(temperature[n], h, dt, averaging)
        if stop_temperature is not None and np.max(temperature[n + 1]) >= stop_temperature:
            # Возвращаем также первый слой выше порога для интерполяции времени.
            return x, t[:n + 2].copy(), temperature[:n + 2].copy()
    return x, t, temperature


def two_hotspots(x, distance=3.0, imbalance=0.0, width=2.5):
    """Два очага cos² с интегралом 2*width; правый в 1+imbalance раз сильнее."""
    if not np.isfinite(distance) or distance <= 0:
        raise ValueError("Расстояние должно быть конечным и положительным")
    if not np.isfinite(width) or width <= 0:
        raise ValueError("Полуширина должна быть конечной и положительной")
    if not np.isfinite(imbalance) or imbalance <= -1:
        raise ValueError("Относительная добавка справа должна быть больше -1")
    x = np.asarray(x)

    def bump(center):
        coordinate = (x - center) / width
        return np.cos(np.pi * np.clip(coordinate, -1, 1) / 2)**2 * (abs(coordinate) < 1)

    # Сумма весов равна двум: асимметрия не добавляет начального тепла.
    left_weight = 2 / (2 + imbalance)
    return left_weight * (bump(-distance / 2) + (1 + imbalance) * bump(distance / 2))


def crossing_time(t, values, threshold):
    """Первое пересечение порога снизу; None, если его не достигли."""
    indices = np.flatnonzero(values >= threshold)
    if not len(indices):
        return None
    index = indices[0]
    if index == 0:
        return float(t[0])
    fraction = (threshold - values[index - 1]) / (values[index] - values[index - 1])
    return float(t[index - 1] + fraction * (t[index] - t[index - 1]))


def main():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    output = Path(__file__).resolve().parent / "results"
    output.mkdir(exist_ok=True)
    fig, ax = plt.subplots(figsize=(6, 4), layout="constrained")
    labels = {
        "arithmetic": "Среднее значений k(T)",
        "midpoint": "k от средней температуры",
    }
    print("Уточнение сетки: dt уменьшается в 4 раза при уменьшении h в 2 раза.")
    print(f"{'Усреднение':<12} {'N':>4} {'Шагов':>6} {'Ошибка при t=0.3':>18} {'Порядок':>9}")
    for averaging, label in labels.items():
        errors = []
        spacings = []
        for intervals in (20, 40, 80):
            steps = intervals**2 // 4
            x, t, temperature = solve(intervals, steps, averaging=averaging)
            error = np.max(np.abs(temperature[-1] - exact_solution(x, t[-1])))
            order = f"{np.log2(errors[-1] / error):.3f}" if errors else "—"
            print(f"{averaging:<12} {intervals:4d} {steps:6d} {error:18.6e} {order:>9}")
            errors.append(error)
            spacings.append(x[1] - x[0])
        ax.loglog(spacings, errors, "o-", label=label)
        if averaging == "arithmetic":
            plot_solution(x, t, temperature, output)

    ax.set(xlabel="Шаг по пространству h", ylabel="Максимальная ошибка",
           title="Сходимость при dt ∝ h²")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.savefig(output / "convergence.png", dpi=150)
    plt.close(fig)
    study_hotspots(output)
    print(f"Графики сохранены в {output}")


def plot_solution(x, t, temperature, output):
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(11, 4), layout="constrained")
    field = axes[0].pcolormesh(x, t, temperature, shading="auto", cmap="inferno")
    fig.colorbar(field, ax=axes[0], label="T(x, t)")
    axes[0].set(xlabel="x", ylabel="t", title="Температура в пространстве и времени")
    for index in np.linspace(0, len(t) - 1, 4, dtype=int):
        line, = axes[1].plot(x, temperature[index], label=f"t = {t[index]:.2f}")
        axes[1].plot(x, exact_solution(x, t[index]), "--", color=line.get_color())
    axes[1].set(xlabel="x", ylabel="T", title="Профили; пунктир — точное решение")
    axes[1].grid(alpha=0.3)
    axes[1].legend()
    fig.savefig(output / "temperature.png", dpi=150)
    plt.close(fig)


def hotspot_run(distance, imbalance=0.0, intervals=400, steps=5000, half_length=10.0):
    """Считать до T_max=5 или до t=1; шаг времени равен 1/steps."""
    return solve(
        intervals=intervals, steps=steps, final_time=1.0, half_length=half_length,
        initial_profile=lambda x: two_hotspots(x, distance, imbalance),
        stop_temperature=5.0,
    )


def hotspot_metrics(x, t, temperature):
    peak = np.max(temperature, axis=1)
    event_time = crossing_time(t, peak, 5.0)
    left = np.max(temperature[:, x <= 0], axis=1)
    right = np.max(temperature[:, x >= 0], axis=1)
    return {
        "initial_heat": float(np.trapz(temperature[0], x)),
        "t5": event_time,
        "right_left_ratio": (float(np.interp(event_time, t, right / left))
                             if event_time is not None else None),
    }


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def study_hotspots(output):
    """Расстояние между очагами, асимметрия и проверка шага сетки."""
    summary = []
    selected = {}
    print("\nДва очага: интеграл T(0,x) равен 5; остановка при T_max >= 5.")
    for distance, imbalance in [(d, 0.0) for d in (3.0, 3.5, 4.0, 5.0, 6.0)] + [(6.0, 0.01)]:
        x, t, temperature = hotspot_run(distance, imbalance)
        metrics = hotspot_metrics(x, t, temperature)
        summary.append({"distance": distance, "imbalance": imbalance, **metrics})
        print(f"d={distance:g}, добавка справа={imbalance:.0%}: {metrics}", flush=True)
        if distance in (3.0, 6.0):
            selected[(distance, imbalance)] = (x, t, temperature)
    write_csv(output / "hotspots_summary.csv", summary)

    # Пространство и время уточняем отдельно; затем проверяем более мелкую сетку.
    validation = []
    for distance, imbalance in ((3.0, 0.0), (6.0, 0.0), (6.0, 0.01)):
        for intervals, steps, half_length in ((200, 5000, 10.0), (400, 2500, 10.0),
                                               (400, 5000, 10.0), (800, 10000, 10.0),
                                               (600, 5000, 15.0)):
            if (intervals, steps, half_length) == (400, 5000, 10.0):
                x, t, temperature = selected[(distance, imbalance)]
            else:
                x, t, temperature = hotspot_run(distance, imbalance, intervals, steps, half_length)
            metrics = hotspot_metrics(x, t, temperature)
            validation.append({"distance": distance, "imbalance": imbalance,
                               "half_length": half_length, "intervals": intervals,
                               "h": 2 * half_length / intervals, "dt": 1 / steps, **metrics})
            print(f"Проверка d={distance:g}, добавка={imbalance:g}, "
                  f"N={intervals}, dt={1 / steps:g}, L={half_length:g}: "
                  f"t5={metrics['t5']:.6f}", flush=True)
    write_csv(output / "hotspots_validation.csv", validation)
    plot_hotspots(selected, summary, output)

    # Поля сохраняем прореженными по времени; последний слой оставляем всегда.
    fields = {}
    histories = []
    for (distance, imbalance), (x, t, temperature) in selected.items():
        name = f"d{distance:g}_eps{imbalance:g}"
        indices = np.unique(np.r_[np.arange(0, len(t), 10), len(t) - 1])
        fields[name + "_x"] = x
        fields[name + "_t"] = t[indices]
        fields[name + "_T"] = temperature[indices]
        left = temperature[:, x <= 0].max(axis=1)
        right = temperature[:, x >= 0].max(axis=1)
        for i in indices:
            histories.append({"distance": distance, "imbalance": imbalance,
                              "t": t[i], "left_max": left[i], "right_max": right[i]})
    np.savez_compressed(output / "hotspots_fields.npz", **fields)
    write_csv(output / "hotspots_histories.csv", histories)


def plot_hotspots(selected, summary, output):
    import matplotlib.pyplot as plt
    from matplotlib.colors import Normalize

    plt.rcParams.update({"font.size": 11, "axes.titlesize": 12})
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 3.7), layout="constrained")
    for ax, distance in zip(axes, (3.0, 6.0)):
        x, t, temperature = selected[(distance, 0.0)]
        indices = np.unique(np.r_[np.arange(0, len(t), 10), len(t) - 1])
        field = ax.pcolormesh(x, t[indices], temperature[indices], shading="auto",
                             cmap="inferno", norm=Normalize(0, 5), rasterized=True)
        # Линии показывают положения максимумов в левой и правой половинах.
        for side in (x <= 0, x >= 0):
            positions = x[side][np.argmax(temperature[indices][:, side], axis=1)]
            ax.plot(positions, t[indices], color="cyan", linewidth=1.3)
        ax.set(xlim=(-6.5, 6.5), ylim=(0, t[-1]), xlabel="Координата x", ylabel="Время t",
               title=f"d = {distance:g}: " + ("очаги сливаются" if distance == 3 else "два очага сохраняются"))
    fig.colorbar(field, ax=axes, label="Температура T", shrink=0.9)
    fig.savefig(output / "hotspots.png", dpi=180)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 3.7), layout="constrained")
    symmetric = [row for row in summary if row["imbalance"] == 0]
    distances = [row["distance"] for row in symmetric]
    times = [row["t5"] for row in symmetric]
    axes[0].plot(distances, times, "o-", color="#294B6C", linewidth=2)
    for distance, time in zip(distances, times):
        axes[0].annotate(f"{time:.3f}", (distance, time), xytext=(0, 9),
                         textcoords="offset points", ha="center", fontsize=10)
    axes[0].set(xlabel="Расстояние d", ylabel="Время достижения T_max = 5",
                ylim=(0.68, 0.97), title="Близкие очаги разогреваются быстрее")
    x, t, temperature = selected[(6.0, 0.01)]
    left = temperature[:, x <= 0].max(axis=1)
    right = temperature[:, x >= 0].max(axis=1)
    axes[1].plot(t, right / left, color="#A64731", linewidth=2,
                 label="Правый очаг изначально горячее на 1%")
    axes[1].axhline(1, color="#294B6C", linestyle="--", label="Равные очаги: отношение 1")
    event_time = crossing_time(t, np.maximum(left, right), 5)
    ratio = np.interp(event_time, t, right / left)
    axes[1].plot(event_time, ratio, "o", color="#A64731")
    axes[1].annotate(f"{ratio:.3f}", (event_time, ratio), xytext=(-10, -5),
                     textcoords="offset points", ha="right", va="top")
    axes[1].set(xlabel="Время t", ylabel="Максимум справа / максимум слева",
                title="d = 6: разница между очагами растёт")
    axes[1].legend(fontsize=8, loc="upper left")
    for ax in axes:
        ax.grid(alpha=0.25)
    fig.savefig(output / "hotspots_comparison.png", dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    main()
