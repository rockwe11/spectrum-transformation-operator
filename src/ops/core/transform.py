"""Сквозное преобразование спектров: от сигнала до целевого спектра.

Последовательность вычислений (по ТЗ, п. 4.1.1):

1. прямое дискретное преобразование Фурье сигнала с разделением
   спектра на чётную и нечётную составляющие;
2. построение матрицы ядра преобразования в выбранный целевой базис;
3. выделение независимых групп ненулевых элементов ядра;
4. вычисление коэффициентов целевого спектра с использованием групп;
5. оценка вычислительной сложности и контроль погрешности
   относительно прямого вычисления спектра в целевом базисе.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from ops.core.bases import BASIS_NAMES, basis_matrix, log2_int
from ops.core.complexity import ComplexityReport, estimate
from ops.core.kernel import Group, extract_groups, group_map, kernel_matrix
from ops.core.trig import trig_label_strings, trig_spectrum

#: Допустимый диапазон показателя степени n (N = 2^n) по ТЗ, п. 4.1.1.
N_EXP_MIN = 1
N_EXP_MAX = 10


@dataclass
class TransformResult:
    """Полный результат преобразования спектра сигнала.

    :ivar basis_id: идентификатор целевого базиса.
    :ivar basis_name: русскоязычное название целевого базиса.
    :ivar N: размерность преобразования.
    :ivar n: показатель степени, N = 2^n.
    :ivar is_2d: признак двумерного сигнала.
    :ivar signal: исходный сигнал (вектор N или матрица N × N).
    :ivar trig_labels: подписи компонент тригонометрического спектра.
    :ivar X_trig: тригонометрический спектр Фурье сигнала.
    :ivar Phi: матрица ядра преобразования N × N.
    :ivar groups: независимые группы ненулевых элементов ядра.
    :ivar gmap: карта принадлежности элементов ядра группам (-1 — нуль).
    :ivar X_target: спектр в целевом базисе, вычисленный по группам.
    :ivar max_error: максимальное отклонение X_target от спектра,
        вычисленного напрямую по определению целевого базиса.
    :ivar complexity: показатели вычислительной сложности.
    """

    basis_id: str
    basis_name: str
    N: int
    n: int
    is_2d: bool
    signal: np.ndarray
    trig_labels: list[str]
    X_trig: np.ndarray
    Phi: np.ndarray
    groups: list[Group]
    gmap: np.ndarray
    X_target: np.ndarray
    max_error: float
    complexity: ComplexityReport = field(repr=False)


def validate_signal(signal: np.ndarray) -> tuple[np.ndarray, int, bool]:
    """Проверяет корректность сигнала и определяет его параметры.

    :param signal: одномерный или двумерный массив отсчётов.
    :raises ValueError: если сигнал пуст, не квадратный (для 2D),
        содержит нечисловые значения либо N вне диапазона 2^1..2^10.
    :return: кортеж (сигнал float64, N, признак двумерности).
    """
    x = np.asarray(signal, dtype=np.float64)
    if x.ndim not in (1, 2):
        raise ValueError(f"Поддерживаются только 1D и 2D сигналы, получено {x.ndim}D")
    if x.ndim == 2 and x.shape[0] != x.shape[1]:
        raise ValueError(f"Двумерный сигнал должен быть квадратным, получено {x.shape}")
    if not np.isfinite(x).all():
        raise ValueError("Сигнал содержит нечисловые значения (NaN или бесконечность)")

    N = x.shape[0]
    n = log2_int(N)
    if not (N_EXP_MIN <= n <= N_EXP_MAX):
        raise ValueError(
            f"Показатель степени n = {n} вне допустимого диапазона "
            f"{N_EXP_MIN}..{N_EXP_MAX} (N = {N})"
        )
    return x, N, x.ndim == 2


def apply_via_groups(Phi: np.ndarray, groups: list[Group], X_trig: np.ndarray) -> np.ndarray:
    """Умножает ядро на вектор спектра, используя только группы.

    Вычисления выполняются отдельно для каждой независимой группы по
    подматрице Phi[rows, cols], что исключает операции с нулевыми
    элементами ядра.

    :param Phi: матрица ядра N × N.
    :param groups: независимые группы ненулевых элементов.
    :param X_trig: вектор тригонометрического спектра длиной N.
    :return: вектор целевого спектра длиной N.
    """
    dtype = np.result_type(Phi.dtype, X_trig.dtype)
    result = np.zeros(Phi.shape[0], dtype=dtype)
    for g in groups:
        rows = list(g.rows)
        cols = list(g.cols)
        result[rows] = Phi[np.ix_(rows, cols)] @ X_trig[cols]
    return result


def direct_target_spectrum(B: np.ndarray, x: np.ndarray) -> np.ndarray:
    """Вычисляет спектр сигнала в целевом базисе напрямую по определению.

    Используется для контроля погрешности: X(k) = (1/N)·Σ conj(B[k,i])·x(i);
    для двумерного сигнала анализ применяется по строкам и столбцам.

    :param B: матрица целевого базиса N × N.
    :param x: сигнал (вектор N или матрица N × N).
    :return: спектр той же формы, что и сигнал.
    """
    N = B.shape[0]
    Bc = np.conj(B)
    if x.ndim == 1:
        return (Bc @ x) / N
    return (Bc @ x @ Bc.T) / (N * N)


def transform(signal: np.ndarray, basis_id: str) -> TransformResult:
    """Выполняет полное преобразование спектра сигнала в целевой базис.

    :param signal: одномерный (длина N) или двумерный (N × N) сигнал,
        N = 2^n, 1 <= n <= 10.
    :param basis_id: идентификатор целевого базиса из BASIS_IDS.
    :raises ValueError: при недопустимом сигнале или базисе.
    :return: результат TransformResult со всеми промежуточными данными.
    """
    x, N, is_2d = validate_signal(signal)
    B = basis_matrix(basis_id, N)
    Phi = kernel_matrix(B)
    groups = extract_groups(Phi)
    gmap = group_map(Phi, groups)

    X_trig = trig_spectrum(x)
    if is_2d:
        # Ядро применяется к столбцам, затем к строкам спектральной матрицы.
        cols = np.stack(
            [apply_via_groups(Phi, groups, X_trig[:, j]) for j in range(N)], axis=1
        )
        X_target = np.stack(
            [apply_via_groups(Phi, groups, cols[k, :]) for k in range(N)], axis=0
        )
    else:
        X_target = apply_via_groups(Phi, groups, X_trig)

    reference = direct_target_spectrum(B, x)
    max_error = float(np.abs(X_target - reference).max())

    return TransformResult(
        basis_id=basis_id,
        basis_name=BASIS_NAMES[basis_id],
        N=N,
        n=log2_int(N),
        is_2d=is_2d,
        signal=x,
        trig_labels=trig_label_strings(N),
        X_trig=X_trig,
        Phi=Phi,
        groups=groups,
        gmap=gmap,
        X_target=X_target,
        max_error=max_error,
        complexity=estimate(Phi, groups, is_2d=is_2d, basis_id=basis_id),
    )
