"""Тесты тригонометрического базиса Фурье."""

import numpy as np
import pytest

from ops.core.trig import analysis_matrix, synthesis_matrix, trig_label_strings, trig_spectrum


@pytest.mark.parametrize("N", [2, 4, 8, 16, 256])
def test_analysis_is_inverse_of_synthesis(N):
    """Матрицы анализа и синтеза взаимно обратны: A @ C = E."""
    A = analysis_matrix(N)
    C = synthesis_matrix(N)
    assert np.allclose(A @ C, np.eye(N), atol=1e-11)


def test_labels_order_matches_article():
    """Порядок компонент спектра для N = 8 совпадает с рис. 1 статьи."""
    assert trig_label_strings(8) == [
        "Xч(0)", "Xч(1)", "Xн(1)", "Xч(2)", "Xн(2)", "Xч(3)", "Xн(3)", "Xч(4)",
    ]


def test_spectrum_of_pure_cosine():
    """Спектр сигнала cos(2π·2i/N) содержит единственный коэффициент Xч(2)."""
    N = 16
    i = np.arange(N)
    x = np.cos(2 * np.pi * 2 * i / N)
    X = trig_spectrum(x)
    labels = trig_label_strings(N)
    expected = np.zeros(N)
    expected[labels.index("Xч(2)")] = 1.0
    assert np.allclose(X, expected, atol=1e-12)


def test_spectrum_roundtrip_2d():
    """Двумерный спектр обратим: C @ X @ C^T восстанавливает сигнал."""
    rng = np.random.default_rng(1)
    N = 8
    x = rng.standard_normal((N, N))
    X = trig_spectrum(x)
    C = synthesis_matrix(N)
    assert np.allclose(C @ X @ C.T, x, atol=1e-11)
