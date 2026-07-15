"""Программная система «Оператор преобразования спектров» (ОПС).

Вычисление спектральных коэффициентов одномерных и двумерных дискретных
сигналов при переходе из тригонометрического базиса Фурье в базисы
Адамара, Уолша, Хартли и Виленкина–Крестенсона с автоматическим
выделением независимых групп ненулевых элементов матрицы ядра
преобразования.

Основано на методе, описанном в статье:
Сюзев В.В., Смирнова Е.В., Гуренко В.В. «Свойства операторов взаимного
преобразования спектров».
"""

from ops.core.bases import BASIS_IDS, BASIS_NAMES, basis_matrix
from ops.core.kernel import Group, extract_groups, group_map, kernel_matrix
from ops.core.transform import TransformResult, transform
from ops.core.trig import analysis_matrix, synthesis_matrix, trig_label_strings

__version__ = "0.1.0"

__all__ = [
    "BASIS_IDS",
    "BASIS_NAMES",
    "Group",
    "TransformResult",
    "analysis_matrix",
    "basis_matrix",
    "extract_groups",
    "group_map",
    "kernel_matrix",
    "synthesis_matrix",
    "transform",
    "trig_label_strings",
    "__version__",
]
