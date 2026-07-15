"""Тесты матрицы ядра Фурье и выделения независимых групп.

Эталонные значения взяты из статьи Сюзева В.В., Смирновой Е.В.,
Гуренко В.В. «Свойства операторов взаимного преобразования спектров»
(рис. 1, табл. 1) для перехода Фурье -> Адамар при N = 8.
"""

import numpy as np
import pytest

from ops.core.bases import basis_matrix
from ops.core.kernel import extract_groups, group_map, kernel_matrix
from ops.core.trig import trig_label_strings


@pytest.fixture()
def kernel_n8():
    """Ядро Фурье -> Адамар для N = 8 и индексы его столбцов."""
    Phi = kernel_matrix(basis_matrix("hadamard", 8))
    col = {label: idx for idx, label in enumerate(trig_label_strings(8))}
    return Phi, col


def test_kernel_n8_unit_elements(kernel_n8):
    """Единичные элементы ядра: φч(0,0) = 1 и φч(1,4) = 1 (рис. 1)."""
    Phi, col = kernel_n8
    assert Phi[0, col["Xч(0)"]] == pytest.approx(1.0)
    assert Phi[1, col["Xч(4)"]] == pytest.approx(1.0)


def test_kernel_n8_half_elements(kernel_n8):
    """Элементы третьей группы: φч(2,2) = φн(2,2) = φч(3,2) = 0.5, φн(3,2) = -0.5."""
    Phi, col = kernel_n8
    assert Phi[2, col["Xч(2)"]] == pytest.approx(0.5)
    assert Phi[2, col["Xн(2)"]] == pytest.approx(0.5)
    assert Phi[3, col["Xч(2)"]] == pytest.approx(0.5)
    assert Phi[3, col["Xн(2)"]] == pytest.approx(-0.5)


def test_kernel_n8_sqrt2_elements(kernel_n8):
    """Элементы четвёртой группы: 4 значения (√2+1)/4, 4 значения (√2-1)/4
    и 8 значений 1/4 по модулю (рис. 1 статьи)."""
    Phi, col = kernel_n8
    a = (np.sqrt(2.0) + 1.0) / 4.0
    b = (np.sqrt(2.0) - 1.0) / 4.0
    rows = [4, 5, 6, 7]
    cols = [col["Xч(1)"], col["Xн(1)"], col["Xч(3)"], col["Xн(3)"]]
    block = np.abs(Phi[np.ix_(rows, cols)]).ravel()
    expected = np.sort(np.array([b] * 4 + [0.25] * 8 + [a] * 4))
    assert np.allclose(np.sort(block), expected, atol=1e-12)
    # В каждой строке группы — по одному элементу (√2+1)/4 и (√2-1)/4
    # и два элемента 1/4.
    for k in rows:
        row = np.abs(Phi[k, cols])
        assert np.isclose(row, a).sum() == 1
        assert np.isclose(row, b).sum() == 1
        assert np.isclose(row, 0.25).sum() == 2


def test_kernel_n8_zero_structure(kernel_n8):
    """Ядро для N = 8 содержит 42 нулевых и 22 ненулевых элемента."""
    Phi, _ = kernel_n8
    nz = np.abs(Phi) > 1e-12
    assert int(nz.sum()) == 22
    assert int((~nz).sum()) == 42


@pytest.mark.parametrize("basis_id", ["hadamard", "walsh", "vkf_hadamard", "vkf_paley"])
@pytest.mark.parametrize("N", [4, 8, 16, 32, 64])
def test_nonzero_count_formula(basis_id, N):
    """Число ненулевых элементов ядра равно (N² + 2) / 3 (вывод статьи)."""
    Phi = kernel_matrix(basis_matrix(basis_id, N))
    nz = int((np.abs(Phi) > 1e-12).sum())
    assert nz == (N * N + 2) // 3


def test_groups_n8_match_article_table1(kernel_n8):
    """Группы для N = 8 совпадают с таблицей 1 статьи."""
    Phi, col = kernel_n8
    groups = extract_groups(Phi)
    described = [(g.rows, g.cols) for g in groups]
    assert described == [
        ((0,), (col["Xч(0)"],)),
        ((1,), (col["Xч(4)"],)),
        ((2, 3), tuple(sorted((col["Xч(2)"], col["Xн(2)"])))),
        ((4, 5, 6, 7), tuple(sorted((col["Xч(1)"], col["Xн(1)"], col["Xч(3)"], col["Xн(3)"])))),
    ]
    assert [g.size for g in groups] == [1, 1, 2, 4]


def test_groups_cover_all_nonzeros(kernel_n8):
    """Каждый ненулевой элемент ядра принадлежит ровно одной группе."""
    Phi, _ = kernel_n8
    groups = extract_groups(Phi)
    gmap = group_map(Phi, groups)
    nz = np.abs(Phi) > 1e-12
    assert ((gmap >= 0) == nz).all()


def test_groups_rows_cols_disjoint():
    """Строки и столбцы разных групп не пересекаются (свойство из статьи)."""
    Phi = kernel_matrix(basis_matrix("hadamard", 32))
    groups = extract_groups(Phi)
    all_rows = [r for g in groups for r in g.rows]
    all_cols = [c for g in groups for c in g.cols]
    assert len(all_rows) == len(set(all_rows))
    assert len(all_cols) == len(set(all_cols))
