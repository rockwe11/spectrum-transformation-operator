"""Тесты систем базисных функций."""

import numpy as np
import pytest

from ops.core.bases import (
    basis_matrix,
    hadamard_matrix,
    hartley_matrix,
    paley_matrix,
    vkf_matrix,
    walsh_matrix,
)


@pytest.mark.parametrize("N", [2, 4, 8, 32, 128])
def test_hadamard_orthogonality(N):
    """Матрица Адамара ортогональна: H @ H^T = N * E."""
    H = hadamard_matrix(N)
    assert np.array_equal(H @ H.T, N * np.eye(N))


def test_hadamard_n2():
    """Матрица Адамара 2 x 2 совпадает с классической."""
    assert np.array_equal(hadamard_matrix(2), [[1, 1], [1, -1]])


@pytest.mark.parametrize("N", [4, 8, 16, 64])
def test_walsh_sequency_ordering(N):
    """k-я функция Уолша имеет ровно k перемен знака (секвентность)."""
    W = walsh_matrix(N)
    sign_changes = (np.diff(W, axis=1) != 0).sum(axis=1)
    assert np.array_equal(sign_changes, np.arange(N))


@pytest.mark.parametrize("N", [4, 8, 16])
def test_walsh_paley_are_row_permutations_of_hadamard(N):
    """Матрицы Уолша и Пэли — перестановки строк матрицы Адамара."""
    H = hadamard_matrix(N)
    for M in (walsh_matrix(N), paley_matrix(N)):
        matched = set()
        for row in M:
            hits = np.nonzero((H == row).all(axis=1))[0]
            assert len(hits) == 1
            matched.add(int(hits[0]))
        assert matched == set(range(N))


@pytest.mark.parametrize("N", [2, 8, 64])
def test_vkf_p2_equals_walsh_systems(N):
    """При p = 2 функции ВКФ совпадают с системами Адамара и Пэли."""
    assert np.array_equal(vkf_matrix(N, 2, "hadamard"), hadamard_matrix(N))
    assert np.array_equal(vkf_matrix(N, 2, "paley"), paley_matrix(N))


def test_vkf_p3_unitary():
    """Функции ВКФ по основанию p = 3 ортонормированы: (1/N) V* V^T = E."""
    N, p = 9, 3
    V = vkf_matrix(N, p, "hadamard")
    gram = np.conj(V) @ V.T / N
    assert np.allclose(gram, np.eye(N), atol=1e-12)


@pytest.mark.parametrize("N", [4, 8, 64])
def test_hartley_orthogonality(N):
    """Базис Хартли ортогонален: (1/N) * Hc @ Hc^T = E."""
    Hc = hartley_matrix(N)
    assert np.allclose(Hc @ Hc.T / N, np.eye(N), atol=1e-12)


def test_basis_matrix_rejects_unknown_id():
    """Неизвестный идентификатор базиса приводит к ошибке ValueError."""
    with pytest.raises(ValueError):
        basis_matrix("fourier", 8)


@pytest.mark.parametrize("N", [3, 6, 0, 1])
def test_basis_matrix_rejects_bad_n(N):
    """Размерность, не являющаяся степенью двойки, отвергается."""
    with pytest.raises(ValueError):
        basis_matrix("hadamard", N)
