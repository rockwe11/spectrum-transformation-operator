"""Построение тепловой карты матрицы ядра с выделением групп.

Модуль не зависит от tkinter и может использоваться без графического
интерфейса (например, для сохранения PNG из тестов или скриптов).
"""

from __future__ import annotations

import numpy as np
from matplotlib import colormaps
from matplotlib.colors import ListedColormap
from matplotlib.figure import Figure
from matplotlib.patches import Patch

from ops.core.transform import TransformResult

#: Цвет нулевых элементов ядра.
ZERO_COLOR = "#e8e8e8"

#: Максимальная размерность, при которой подписываются значения элементов.
ANNOTATE_MAX_N = 16

#: Максимальная размерность, при которой подписываются оси метками коэффициентов.
TICK_MAX_N = 32


def draw_kernel_heatmap(fig: Figure, result: TransformResult) -> None:
    """Рисует тепловую карту ядра преобразования на фигуре matplotlib.

    Нулевые элементы отображаются серым цветом, ненулевые окрашиваются
    в цвет своей независимой группы (ТЗ, п. 4.1.1.11).

    :param fig: фигура matplotlib (очищается перед рисованием).
    :param result: результат преобразования спектра.
    """
    fig.clear()
    ax = fig.add_subplot(111)

    n_groups = len(result.groups)
    palette = colormaps["tab20"].colors
    group_colors = [palette[i % len(palette)] for i in range(n_groups)]
    cmap = ListedColormap([ZERO_COLOR] + group_colors)

    N = result.N
    ax.imshow(
        result.gmap + 1,
        cmap=cmap,
        vmin=0,
        vmax=n_groups,
        interpolation="nearest",
    )

    if N <= TICK_MAX_N:
        ax.set_xticks(range(N), result.trig_labels, rotation=90, fontsize=8)
        ax.set_yticks(range(N), [f"X({k})" for k in range(N)], fontsize=8)
        ax.set_xticks(np.arange(N + 1) - 0.5, minor=True)
        ax.set_yticks(np.arange(N + 1) - 0.5, minor=True)
        ax.grid(which="minor", color="white", linewidth=0.8)
        ax.tick_params(which="minor", length=0)

    if N <= ANNOTATE_MAX_N:
        for k in range(N):
            for m in range(N):
                if result.gmap[k, m] >= 0:
                    ax.text(
                        m, k, f"{np.real(result.Phi[k, m]):.3g}",
                        ha="center", va="center", fontsize=7,
                    )

    if n_groups <= 12:
        handles = [
            Patch(facecolor=group_colors[i], label=f"Группа {i + 1}")
            for i in range(n_groups)
        ]
        handles.append(Patch(facecolor=ZERO_COLOR, label="Нулевые"))
        ax.legend(
            handles=handles,
            loc="center left",
            bbox_to_anchor=(1.02, 0.5),
            fontsize=8,
            frameon=False,
        )

    ax.set_xlabel("Тригонометрические коэффициенты")
    ax.set_ylabel("Коэффициенты целевого спектра")
    ax.set_title(
        f"Ядро Фурье → базис {result.basis_name}, N = {result.N} "
        f"(групп: {n_groups})"
    )
    fig.tight_layout()


def save_heatmap_png(path: str, result: TransformResult, dpi: int = 150) -> None:
    """Сохраняет тепловую карту ядра в файл PNG.

    Размер изображения не ниже 1024 × 768 точек (ТЗ, п. 4.5.2).

    :param path: путь к файлу PNG.
    :param result: результат преобразования спектра.
    :param dpi: разрешение изображения (точек на дюйм).
    :raises OSError: при ошибке записи файла.
    """
    fig = Figure(figsize=(10.24, 7.68), dpi=dpi)
    draw_kernel_heatmap(fig, result)
    fig.savefig(path, dpi=dpi)
