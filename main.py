# -*- coding: utf-8 -*-
"""
Ознакомительная практика. Вариант 25.
ЛР1: x/(2+x) - ln(x) = 0 — простая итерация и Ньютон, eps=0.01.
ЛР2: AX=B — метод Зейделя, eps=0.01.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

EPSILON = 0.01

# --- ЛР1: нелинейное уравнение, вариант 25 ---

def f_variant_25(x: float) -> float:
    return x / (2.0 + x) - math.log(x)


def phi_variant_25(x: float) -> float:
    return math.exp(x / (2.0 + x))


def df_variant_25(x: float) -> float:
    return 2.0 / (2.0 + x) ** 2 - 1.0 / x


@dataclass
class IterationStep:
    number: int
    value_prev: float
    value_next: float
    delta: float


def simple_iteration(x0: float, eps: float, max_iter: int = 200) -> tuple[float, list[IterationStep]]:
    steps: list[IterationStep] = []
    x_prev = x0

    for k in range(1, max_iter + 1):
        x_next = phi_variant_25(x_prev)
        delta = abs(x_next - x_prev)
        steps.append(IterationStep(k, x_prev, x_next, delta))
        if delta < eps:
            return x_next, steps
        x_prev = x_next

    raise RuntimeError("Метод простой итерации не сошелся.")


def newton_method(x0: float, eps: float, max_iter: int = 50) -> tuple[float, list[IterationStep]]:
    steps: list[IterationStep] = []
    x_prev = x0

    for k in range(1, max_iter + 1):
        derivative = df_variant_25(x_prev)
        if derivative == 0:
            raise RuntimeError("Производная равна нулю.")

        x_next = x_prev - f_variant_25(x_prev) / derivative
        delta = abs(x_next - x_prev)
        steps.append(IterationStep(k, x_prev, x_next, delta))
        if delta < eps:
            return x_next, steps
        x_prev = x_next

    raise RuntimeError("Метод Ньютона не сошелся.")


# --- ЛР2: система AX=B, вариант 25 ---

MATRIX_A = [
    [5.0, 1.0, -1.0],
    [-1.0, 3.0, 1.0],
    [-1.0, 0.0, 2.0],
]
VECTOR_B = [8.0, 0.0, -5.0]


@dataclass
class SeidelStep:
    number: int
    x_prev: list[float]
    x_next: list[float]
    delta: float


def validate_system(a: list[list[float]], b: list[float]) -> None:
    n = len(b)
    if len(a) != n or any(len(row) != n for row in a):
        raise ValueError("Матрица A должна быть квадратной 3x3.")
    for i in range(n):
        if a[i][i] == 0:
            raise ValueError("Диагональный элемент не может быть равен нулю.")
        off_diag = sum(abs(a[i][j]) for j in range(n) if j != i)
        if abs(a[i][i]) <= off_diag:
            raise ValueError(f"Строка {i + 1}: нет диагонального преобладания.")


def seidel_method(
    a: list[list[float]],
    b: list[float],
    x0: list[float],
    eps: float,
    max_iter: int = 200,
) -> tuple[list[float], list[SeidelStep]]:
    validate_system(a, b)
    n = len(b)
    steps: list[SeidelStep] = []
    x_prev = x0[:]

    for k in range(1, max_iter + 1):
        x_next = x_prev[:]
        for i in range(n):
            s = b[i]
            for j in range(n):
                if j == i:
                    continue
                s -= a[i][j] * (x_next[j] if j < i else x_prev[j])
            x_next[i] = s / a[i][i]

        delta = max(abs(x_next[i] - x_prev[i]) for i in range(n))
        steps.append(SeidelStep(k, x_prev, x_next, delta))
        if delta < eps:
            return x_next, steps
        x_prev = x_next

    raise RuntimeError("Метод Зейделя не сошелся.")


def print_scalar_steps(title: str, steps: list[IterationStep]) -> None:
    print(title)
    print(" k |      x_k      |    x_(k+1)    |  |dx|")
    print("---+---------------+---------------+---------")
    for step in steps:
        print(f"{step.number:2d} | {step.value_prev:13.6f} | {step.value_next:13.6f} | {step.delta:7.6f}")
    print()


def print_seidel_steps(steps: list[SeidelStep]) -> None:
    print("Метод Зейделя:")
    print(" k |      x1       |      x2       |      x3       | max|dx|")
    print("---+---------------+---------------+---------------+---------")
    for step in steps:
        print(
            f"{step.number:2d} | {step.x_next[0]:13.6f} | {step.x_next[1]:13.6f} | "
            f"{step.x_next[2]:13.6f} | {step.delta:7.6f}"
        )
    print()


def main() -> None:
    print("=== ЛР1, вариант 25: x/(2+x) - ln(x) = 0 ===")
    print("Отделение корня: f(1)>0, f(2)<0 => корень на [1, 2].")
    print(f"Точность: eps = {EPSILON}\n")

    x_iter, iter_steps = simple_iteration(x0=1.0, eps=EPSILON)
    x_newton, newton_steps = newton_method(x0=1.5, eps=EPSILON)

    print_scalar_steps("Метод простой итерации:", iter_steps)
    print_scalar_steps("Метод Ньютона:", newton_steps)

    print(f"Корень (простая итерация): x = {x_iter:.6f} -> {x_iter:.2f}")
    print(f"Корень (Ньютон):           x = {x_newton:.6f} -> {x_newton:.2f}\n")

    print("=== ЛР2, вариант 25: AX=B, метод Зейделя ===")
    print("A = [[5, 1, -1], [-1, 3, 1], [-1, 0, 2]]")
    print("B = [8, 0, -5]")
    print(f"Точность: eps = {EPSILON}\n")

    solution, seidel_steps = seidel_method(MATRIX_A, VECTOR_B, x0=[0.0, 0.0, 0.0], eps=EPSILON)
    print_seidel_steps(seidel_steps)

    print(f"x1 = {solution[0]:.6f} -> {solution[0]:.2f}")
    print(f"x2 = {solution[1]:.6f} -> {solution[1]:.2f}")
    print(f"x3 = {solution[2]:.6f} -> {solution[2]:.2f}")

    residual = [
        sum(MATRIX_A[i][j] * solution[j] for j in range(3)) - VECTOR_B[i]
        for i in range(3)
    ]
    print(f"Невязка AX-B: [{residual[0]:.6f}, {residual[1]:.6f}, {residual[2]:.6f}]")


if __name__ == "__main__":
    main()
