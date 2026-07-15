"""Тригонометрический базис Фурье: анализ и синтез дискретных сигналов.

Дискретный сигнал x(i), i = 0..N-1, представляется рядом

    x(i) = Xч(0) + sum_{m=1}^{N/2-1} [Xч(m)·cos(2πmi/N) + Xн(m)·sin(2πmi/N)]
           + Xч(N/2)·cos(πi),

где Xч(m) — чётные (косинусные), Xн(m) — нечётные (синусные)
спектральные коэффициенты. Всего коэффициентов ровно N; в векторе
спектра они располагаются в порядке

    Xч(0), Xч(1), Xн(1), Xч(2), Xн(2), ..., Xч(N/2-1), Xн(N/2-1), Xч(N/2),

совпадающем с порядком столбцов матрицы ядра Фурье в статье
Сюзева В.В., Смирновой Е.В., Гуренко В.В.
"""

from __future__ import annotations

import numpy as np

from ops.core.bases import log2_int

#: Метки чётной и нечётной составляющих спектра.
EVEN = "ч"
ODD = "н"


def trig_labels(N: int) -> list[tuple[str, int]]:
    """Возвращает подписи компонент тригонометрического спектра.

    :param N: размерность преобразования, степень двойки.
    :return: список из N пар (составляющая, номер гармоники), где
        составляющая — "ч" (чётная) или "н" (нечётная).
    """
    log2_int(N)
    labels: list[tuple[str, int]] = [(EVEN, 0)]
    for m in range(1, N // 2):
        labels.append((EVEN, m))
        labels.append((ODD, m))
    labels.append((EVEN, N // 2))
    return labels


def trig_label_strings(N: int) -> list[str]:
    """Возвращает текстовые подписи компонент спектра, например "Xч(2)".

    :param N: размерность преобразования, степень двойки.
    """
    return [f"X{comp}({m})" for comp, m in trig_labels(N)]


def synthesis_matrix(N: int) -> np.ndarray:
    """Строит матрицу синтеза C: x = C @ X_trig.

    Столбцы матрицы — базисные функции cos(2πmi/N) и sin(2πmi/N)
    в порядке trig_labels(N).

    :param N: размерность преобразования, степень двойки.
    :return: вещественная матрица N × N.
    """
    i = np.arange(N)
    C = np.empty((N, N), dtype=np.float64)
    for col, (comp, m) in enumerate(trig_labels(N)):
        arg = 2.0 * np.pi * m * i / N
        C[:, col] = np.cos(arg) if comp == EVEN else np.sin(arg)
    return C


def analysis_matrix(N: int) -> np.ndarray:
    """Строит матрицу анализа A: X_trig = A @ x, причём A @ C = E.

    Строки матрицы в порядке trig_labels(N):
    Xч(0) = (1/N)·Σ x(i); Xч(N/2) = (1/N)·Σ x(i)·cos(πi);
    Xч(m) = (2/N)·Σ x(i)·cos(2πmi/N), Xн(m) = (2/N)·Σ x(i)·sin(2πmi/N)
    для 1 <= m <= N/2 - 1.

    :param N: размерность преобразования, степень двойки.
    :return: вещественная матрица N × N.
    """
    i = np.arange(N)
    A = np.empty((N, N), dtype=np.float64)
    for row, (comp, m) in enumerate(trig_labels(N)):
        arg = 2.0 * np.pi * m * i / N
        base = np.cos(arg) if comp == EVEN else np.sin(arg)
        scale = 1.0 / N if m in (0, N // 2) else 2.0 / N
        A[row] = scale * base
    return A


def trig_spectrum(x: np.ndarray) -> np.ndarray:
    """Вычисляет тригонометрический спектр Фурье сигнала.

    Для одномерного сигнала возвращается вектор коэффициентов длиной N
    в порядке trig_labels(N). Для двумерного сигнала N × N анализ
    выполняется по строкам и столбцам: X = A @ x @ A^T.

    :param x: одномерный (длина N) или двумерный (N × N) сигнал.
    :raises ValueError: при недопустимой размерности сигнала.
    :return: массив спектральных коэффициентов той же формы, что и x.
    """
    x = np.asarray(x, dtype=np.float64)
    if x.ndim == 1:
        A = analysis_matrix(x.shape[0])
        return A @ x
    if x.ndim == 2:
        if x.shape[0] != x.shape[1]:
            raise ValueError(
                f"Двумерный сигнал должен быть квадратным, получено {x.shape}"
            )
        A = analysis_matrix(x.shape[0])
        return A @ x @ A.T
    raise ValueError(f"Поддерживаются только 1D и 2D сигналы, получено {x.ndim}D")
