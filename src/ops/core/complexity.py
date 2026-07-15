"""Оценка вычислительной сложности преобразования спектров.

Сравниваются два способа вычисления X_target = Φ @ X_trig:

* наивный — полное умножение матрицы ядра на вектор: N² умножений и
  N·(N−1) сложений;
* оптимизированный — вычисления только внутри независимых групп
  ненулевых элементов: число умножений равно числу ненулевых элементов
  ядра, число сложений — Σ_k (nnz_k − 1) по строкам с nnz_k >= 1.

Для двумерного сигнала ядро применяется к каждому из N столбцов и
каждой из N строк спектральной матрицы, поэтому все показатели
умножаются на 2N.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ops.core.kernel import ZERO_TOL, Group


@dataclass(frozen=True)
class ComplexityReport:
    """Показатели вычислительной сложности преобразования спектров.

    :ivar naive_mults: число умножений наивного алгоритма.
    :ivar naive_adds: число сложений наивного алгоритма.
    :ivar grouped_mults: число умножений алгоритма по группам.
    :ivar grouped_adds: число сложений алгоритма по группам.
    :ivar gain_mults: относительный выигрыш по числу умножений.
    :ivar theoretical_nonzeros: теоретическое число ненулевых элементов
        ядра (N² + 2) / 3 для базисов Уолша–Адамара; None для базисов,
        к которым эта оценка неприменима.
    """

    naive_mults: int
    naive_adds: int
    grouped_mults: int
    grouped_adds: int
    gain_mults: float
    theoretical_nonzeros: int | None

    @property
    def gain_percent(self) -> float:
        """Сокращение числа умножений в процентах."""
        if self.naive_mults == 0:
            return 0.0
        return 100.0 * (1.0 - self.grouped_mults / self.naive_mults)


def estimate(
    Phi: np.ndarray,
    groups: list[Group],
    is_2d: bool = False,
    basis_id: str | None = None,
    tol: float = ZERO_TOL,
) -> ComplexityReport:
    """Подсчитывает показатели сложности для матрицы ядра.

    :param Phi: матрица ядра N × N.
    :param groups: независимые группы ненулевых элементов.
    :param is_2d: True для двумерного сигнала (показатели умножаются
        на 2N).
    :param basis_id: идентификатор целевого базиса; для базисов
        Уолша–Адамара добавляется теоретическая оценка (N² + 2) / 3.
    :param tol: порог отнесения элемента к нулевым.
    :return: заполненный отчёт ComplexityReport.
    """
    N = Phi.shape[0]
    nz = np.abs(Phi) > tol
    nnz_total = int(nz.sum())
    nnz_rows = nz.sum(axis=1)
    grouped_adds = int(np.maximum(nnz_rows - 1, 0).sum())

    scale = 2 * N if is_2d else 1
    naive_mults = N * N * scale
    naive_adds = N * (N - 1) * scale
    grouped_mults = nnz_total * scale
    grouped_adds *= scale

    theoretical = None
    if basis_id in ("hadamard", "walsh", "vkf_hadamard", "vkf_paley"):
        theoretical = (N * N + 2) // 3

    gain = naive_mults / grouped_mults if grouped_mults else float("inf")
    return ComplexityReport(
        naive_mults=naive_mults,
        naive_adds=naive_adds,
        grouped_mults=grouped_mults,
        grouped_adds=grouped_adds,
        gain_mults=gain,
        theoretical_nonzeros=theoretical,
    )
