"""Матрица ядра Фурье и выделение независимых групп ненулевых элементов.

Ядро Фурье Φ связывает тригонометрический спектр X_trig с целевым
спектром X_target: X_target = Φ @ X_trig. Элемент Φ[k, col] равен

    φ(k, m) = (1/N) · Σ_i conj(B[k, i]) · c_col(i),

где B — матрица целевого базиса, c_col — тригонометрическая базисная
функция (cos или sin), соответствующая столбцу col.

Матрица ядра разрежена; её ненулевые элементы разбиваются на
независимые группы по правилу из статьи Сюзева В.В. и др.: каждый
помещаемый в группу ненулевой элемент вводит в неё всю строку и весь
столбец ненулевых элементов, которым он принадлежит. Формально группы —
это связные компоненты двудольного графа «строки — столбцы», рёбра
которого задаются ненулевыми элементами ядра.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ops.core.trig import synthesis_matrix

#: Порог, ниже которого элемент ядра считается нулевым.
ZERO_TOL = 1e-12


@dataclass(frozen=True)
class Group:
    """Независимая группа ненулевых элементов матрицы ядра.

    :ivar rows: номера строк ядра (коэффициентов целевого спектра).
    :ivar cols: номера столбцов ядра (тригонометрических коэффициентов).
    """

    rows: tuple[int, ...]
    cols: tuple[int, ...]

    @property
    def size(self) -> int:
        """Число коэффициентов целевого спектра в группе."""
        return len(self.rows)


def kernel_matrix(B: np.ndarray) -> np.ndarray:
    """Строит матрицу ядра Фурье для перехода из базиса Фурье в базис B.

    :param B: матрица целевого базиса N × N (строки — базисные функции).
    :return: матрица ядра N × N (вещественная для вещественных базисов).
    """
    N = B.shape[0]
    C = synthesis_matrix(N)
    Phi = (np.conj(B) @ C) / N
    if np.iscomplexobj(Phi) and np.abs(Phi.imag).max() < ZERO_TOL:
        Phi = Phi.real.copy()
    return Phi


def extract_groups(Phi: np.ndarray, tol: float = ZERO_TOL) -> list[Group]:
    """Выделяет независимые группы ненулевых элементов матрицы ядра.

    Обход в ширину двудольного графа, вершины которого — строки и
    столбцы ядра, а рёбра — ненулевые элементы. Каждая связная
    компонента образует независимую группу. Группы возвращаются в
    порядке возрастания размера (при равенстве — по минимальному номеру
    строки), что соответствует нумерации групп в статье.

    :param Phi: матрица ядра N × N.
    :param tol: порог отнесения элемента к нулевым.
    :return: список групп; строки и столбцы внутри группы упорядочены.
    """
    nz = np.abs(Phi) > tol
    N = Phi.shape[0]
    row_seen = np.zeros(N, dtype=bool)
    col_seen = np.zeros(Phi.shape[1], dtype=bool)
    groups: list[Group] = []

    for start in range(N):
        if row_seen[start] or not nz[start].any():
            continue
        rows: list[int] = []
        cols: list[int] = []
        queue: list[tuple[str, int]] = [("r", start)]
        row_seen[start] = True
        while queue:
            kind, idx = queue.pop()
            if kind == "r":
                rows.append(idx)
                for c in np.nonzero(nz[idx])[0]:
                    if not col_seen[c]:
                        col_seen[c] = True
                        queue.append(("c", int(c)))
            else:
                cols.append(idx)
                for r in np.nonzero(nz[:, idx])[0]:
                    if not row_seen[r]:
                        row_seen[r] = True
                        queue.append(("r", int(r)))
        groups.append(Group(tuple(sorted(rows)), tuple(sorted(cols))))

    groups.sort(key=lambda g: (g.size, g.rows[0]))
    return groups


def group_map(Phi: np.ndarray, groups: list[Group], tol: float = ZERO_TOL) -> np.ndarray:
    """Строит карту принадлежности элементов ядра группам.

    :param Phi: матрица ядра N × N.
    :param groups: группы, полученные функцией extract_groups.
    :param tol: порог отнесения элемента к нулевым.
    :return: целочисленная матрица N × N, где -1 — нулевой элемент,
        а неотрицательное значение — номер группы ненулевого элемента.
    """
    gmap = np.full(Phi.shape, -1, dtype=np.int64)
    nz = np.abs(Phi) > tol
    for g_idx, g in enumerate(groups):
        block = np.ix_(g.rows, g.cols)
        gmap[block] = np.where(nz[block], g_idx, -1)
    return gmap
