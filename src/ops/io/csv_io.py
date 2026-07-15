"""Загрузка сигналов и экспорт результатов в формате CSV.

Формат файлов (ТЗ, п. 4.5.2): разделитель — запятая, десятичный
разделитель — точка, кодировка — UTF-8. При загрузке дополнительно
допускаются разделители «точка с запятой» и пробельные символы, строки
комментариев, начинающиеся с «#», и пустые строки.
"""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np

from ops.core.transform import TransformResult

_SPLIT_RE = re.compile(r"[,;\s\t]+")


def _parse_line(line: str) -> list[float]:
    """Разбирает строку CSV в список чисел.

    :param line: строка файла.
    :raises ValueError: если строка содержит нечисловое значение.
    """
    items = [tok for tok in _SPLIT_RE.split(line.strip()) if tok]
    values = []
    for tok in items:
        try:
            values.append(float(tok))
        except ValueError as exc:
            raise ValueError(f"Нечисловое значение в файле: {tok!r}") from exc
    return values


def load_signal_csv(path: str | Path) -> np.ndarray:
    """Загружает сигнал из файла CSV.

    Файл с одной строкой или одним столбцом чисел трактуется как
    одномерный сигнал, файл с M строками по M чисел — как двумерный.

    :param path: путь к файлу CSV.
    :raises ValueError: при пустом файле, нечисловых значениях или
        строках разной длины.
    :raises OSError: при ошибке чтения файла.
    :return: массив отсчётов сигнала (1D или 2D).
    """
    text = Path(path).read_text(encoding="utf-8-sig")
    rows: list[list[float]] = []
    for line in text.splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        values = _parse_line(stripped)
        if values:
            rows.append(values)

    if not rows:
        raise ValueError("Файл не содержит числовых данных")

    lengths = {len(r) for r in rows}
    if len(lengths) != 1:
        raise ValueError(f"Строки файла имеют разную длину: {sorted(lengths)}")
    width = lengths.pop()

    if len(rows) == 1:
        return np.asarray(rows[0], dtype=np.float64)
    if width == 1:
        return np.asarray([r[0] for r in rows], dtype=np.float64)
    return np.asarray(rows, dtype=np.float64)


def _fmt(value: complex | float) -> str:
    """Форматирует число для записи в CSV (точка — десятичный разделитель)."""
    if isinstance(value, complex) or np.iscomplexobj(np.asarray(value)):
        value = complex(value)
        if abs(value.imag) < 1e-15:
            return f"{value.real:.12g}"
        return f"{value.real:.12g}{value.imag:+.12g}j"
    return f"{float(value):.12g}"


def _write_matrix(lines: list[str], matrix: np.ndarray, row_labels, col_labels) -> None:
    """Добавляет матрицу с подписями строк и столбцов в список строк CSV."""
    lines.append("," + ",".join(str(c) for c in col_labels))
    for label, row in zip(row_labels, np.atleast_2d(matrix)):
        lines.append(str(label) + "," + ",".join(_fmt(v) for v in row))


def export_results_csv(path: str | Path, result: TransformResult) -> None:
    """Сохраняет матрицу ядра, перечень групп и целевой спектр в CSV.

    Файл состоит из секций [Параметры], [Ядро], [Группы],
    [Спектр Фурье], [Целевой спектр] (ТЗ, пп. 4.1.1.13, 4.1.3.8).

    :param path: путь к результирующему файлу.
    :param result: результат преобразования спектра.
    :raises OSError: при ошибке записи файла.
    """
    r = result
    lines: list[str] = []
    lines.append("# Программная система ОПС — результаты преобразования спектров")
    lines.append("[Параметры]")
    lines.append(f"Целевой базис,{r.basis_name}")
    lines.append(f"Размерность N,{r.N}")
    lines.append(f"Показатель n,{r.n}")
    lines.append(f"Размерность сигнала,{'двумерный' if r.is_2d else 'одномерный'}")
    lines.append(f"Максимальная погрешность,{r.max_error:.3e}")

    lines.append("")
    lines.append("[Ядро]")
    _write_matrix(lines, r.Phi, [f"X({k})" for k in range(r.N)], r.trig_labels)

    lines.append("")
    lines.append("[Группы]")
    lines.append("Номер группы,Число коэффициентов,Коэффициенты целевого спектра,Тригонометрические коэффициенты")
    for g_idx, g in enumerate(r.groups, start=1):
        target = " ".join(f"X({k})" for k in g.rows)
        trig = " ".join(r.trig_labels[c] for c in g.cols)
        lines.append(f"{g_idx},{g.size},{target},{trig}")

    lines.append("")
    lines.append("[Спектр Фурье]")
    if r.is_2d:
        _write_matrix(lines, r.X_trig, r.trig_labels, r.trig_labels)
    else:
        lines.append("Коэффициент,Значение")
        for label, value in zip(r.trig_labels, r.X_trig):
            lines.append(f"{label},{_fmt(value)}")

    lines.append("")
    lines.append("[Целевой спектр]")
    if r.is_2d:
        _write_matrix(
            lines,
            r.X_target,
            [f"X({k})" for k in range(r.N)],
            [f"X({k})" for k in range(r.N)],
        )
    else:
        lines.append("k,X(k)")
        for k, value in enumerate(r.X_target):
            lines.append(f"{k},{_fmt(value)}")

    Path(path).write_text("\n".join(lines) + "\n", encoding="utf-8")


def export_signal_csv(path: str | Path, signal: np.ndarray) -> None:
    """Сохраняет сигнал в файл CSV (одна строка для 1D, матрица для 2D).

    :param path: путь к файлу.
    :param signal: массив отсчётов сигнала.
    :raises OSError: при ошибке записи файла.
    """
    x = np.atleast_2d(np.asarray(signal, dtype=np.float64))
    lines = [",".join(_fmt(v) for v in row) for row in x]
    Path(path).write_text("\n".join(lines) + "\n", encoding="utf-8")
