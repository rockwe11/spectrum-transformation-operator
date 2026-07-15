"""Тесты сквозного преобразования спектров и оценки сложности."""

import numpy as np
import pytest

from ops.core.bases import BASIS_IDS, basis_matrix
from ops.core.transform import transform, validate_signal


@pytest.mark.parametrize("basis_id", BASIS_IDS)
@pytest.mark.parametrize("N", [2, 4, 8, 64, 256])
def test_grouped_transform_matches_direct_1d(basis_id, N):
    """Спектр, вычисленный по группам, совпадает с прямым вычислением."""
    rng = np.random.default_rng(N)
    x = rng.standard_normal(N)
    result = transform(x, basis_id)
    assert result.max_error < 1e-9


@pytest.mark.parametrize("basis_id", ["hadamard", "hartley"])
def test_precision_n1024(basis_id):
    """Требование ТЗ п. 4.2.6: погрешность не выше 1e-9 при N = 1024."""
    rng = np.random.default_rng(42)
    x = rng.uniform(-100.0, 100.0, 1024)
    result = transform(x, basis_id)
    assert result.max_error < 1e-9


@pytest.mark.parametrize("basis_id", BASIS_IDS)
@pytest.mark.parametrize("N", [4, 8, 16])
def test_grouped_transform_matches_direct_2d(basis_id, N):
    """Двумерное преобразование по группам совпадает с прямым."""
    rng = np.random.default_rng(N + 100)
    x = rng.standard_normal((N, N))
    result = transform(x, basis_id)
    assert result.is_2d
    assert result.max_error < 1e-9


def test_target_spectrum_reconstructs_signal():
    """Сигнал восстанавливается из целевого спектра: x = B^T @ X."""
    rng = np.random.default_rng(7)
    N = 16
    x = rng.standard_normal(N)
    for basis_id in BASIS_IDS:
        result = transform(x, basis_id)
        B = basis_matrix(basis_id, N)
        restored = B.T @ result.X_target
        assert np.allclose(np.real(restored), x, atol=1e-9), basis_id


def test_complexity_hadamard_n8():
    """Показатели сложности для Фурье -> Адамар, N = 8."""
    result = transform(np.arange(8, dtype=float), "hadamard")
    c = result.complexity
    assert c.naive_mults == 64
    assert c.naive_adds == 56
    assert c.grouped_mults == 22
    assert c.theoretical_nonzeros == 22
    assert c.gain_mults == pytest.approx(64 / 22)
    # Сложения: по строкам ядра nnz = [1,1,2,2,4,4,4,4] -> сумма (nnz-1) = 14.
    assert c.grouped_adds == 14


def test_complexity_2d_scales_by_2n():
    """Для двумерного сигнала показатели умножаются на 2N."""
    x2 = np.arange(64, dtype=float).reshape(8, 8)
    c1 = transform(np.arange(8, dtype=float), "hadamard").complexity
    c2 = transform(x2, "hadamard").complexity
    assert c2.naive_mults == 16 * c1.naive_mults
    assert c2.grouped_mults == 16 * c1.grouped_mults


def test_validate_signal_rejects_bad_input():
    """Валидация отвергает неверные размерности и нечисловые значения."""
    with pytest.raises(ValueError):
        validate_signal(np.zeros(6))  # не степень двойки
    with pytest.raises(ValueError):
        validate_signal(np.zeros(2048))  # n > 10
    with pytest.raises(ValueError):
        validate_signal(np.zeros((4, 8)))  # не квадратная матрица
    with pytest.raises(ValueError):
        validate_signal(np.array([1.0, np.nan, 0.0, 2.0]))
