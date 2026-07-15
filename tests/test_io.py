"""Тесты загрузки сигналов и экспорта результатов в CSV."""

import numpy as np
import pytest

from ops.core.transform import transform
from ops.io.csv_io import export_results_csv, export_signal_csv, load_signal_csv


def test_load_one_row(tmp_path):
    """Одна строка чисел загружается как одномерный сигнал."""
    f = tmp_path / "sig.csv"
    f.write_text("1, 2.5, -3, 4e-1", encoding="utf-8")
    x = load_signal_csv(f)
    assert x.ndim == 1
    assert np.allclose(x, [1.0, 2.5, -3.0, 0.4])


def test_load_one_column(tmp_path):
    """Один столбец чисел загружается как одномерный сигнал."""
    f = tmp_path / "sig.csv"
    f.write_text("# комментарий\n1\n2\n\n3\n4\n", encoding="utf-8")
    x = load_signal_csv(f)
    assert x.ndim == 1
    assert np.allclose(x, [1, 2, 3, 4])


def test_load_matrix(tmp_path):
    """Прямоугольная таблица чисел загружается как двумерный сигнал."""
    f = tmp_path / "sig.csv"
    f.write_text("1;2\n3;4\n", encoding="utf-8")
    x = load_signal_csv(f)
    assert x.shape == (2, 2)
    assert np.allclose(x, [[1, 2], [3, 4]])


def test_load_errors(tmp_path):
    """Пустой файл, нечисловые данные и рваные строки дают ValueError."""
    f = tmp_path / "bad.csv"
    f.write_text("", encoding="utf-8")
    with pytest.raises(ValueError):
        load_signal_csv(f)
    f.write_text("1,abc,3", encoding="utf-8")
    with pytest.raises(ValueError):
        load_signal_csv(f)
    f.write_text("1,2\n3\n", encoding="utf-8")
    with pytest.raises(ValueError):
        load_signal_csv(f)


def test_signal_roundtrip(tmp_path):
    """Сигнал сохраняется и загружается без потери точности."""
    f = tmp_path / "sig.csv"
    x = np.array([0.1, -2.75, 3.5e-3, 1e6])
    export_signal_csv(f, x)
    assert np.allclose(load_signal_csv(f), x)


def test_export_results_sections(tmp_path):
    """Файл результатов содержит все обязательные секции ТЗ."""
    result = transform(np.array([1.0, 2.0, 0.0, -1.0, 3.0, 2.0, 1.0, 0.0]), "hadamard")
    f = tmp_path / "out.csv"
    export_results_csv(f, result)
    text = f.read_text(encoding="utf-8")
    for section in ("[Параметры]", "[Ядро]", "[Группы]", "[Спектр Фурье]", "[Целевой спектр]"):
        assert section in text
    assert "Xч(0)" in text
