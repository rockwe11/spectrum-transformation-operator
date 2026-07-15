"""Дымовые тесты графической подсистемы (без взаимодействия с пользователем)."""

import numpy as np
import pytest

from ops.core.transform import transform
from ops.gui.heatmap import save_heatmap_png


def test_heatmap_png_size(tmp_path):
    """PNG тепловой карты создаётся с разрешением не ниже 1024 x 768 (ТЗ 4.5.2)."""
    result = transform(np.array([1.0, 2.0, 0.0, -1.0, 3.0, 2.0, 1.0, 0.0]), "hadamard")
    path = tmp_path / "heatmap.png"
    save_heatmap_png(path, result)
    data = path.read_bytes()
    assert data[:8] == b"\x89PNG\r\n\x1a\n"
    width = int.from_bytes(data[16:20], "big")
    height = int.from_bytes(data[20:24], "big")
    assert width >= 1024 and height >= 768


def test_app_computes_example():
    """Главное окно создаётся, вычисляет пример и заполняет вкладки."""
    tk = pytest.importorskip("tkinter")
    from ops.gui.app import OpsApp

    try:
        app = OpsApp()
    except tk.TclError:
        pytest.skip("Дисплей недоступен (headless-окружение)")
    try:
        app.fill_example()
        app.compute()
        assert app.result is not None
        assert app.result.N == 8
        assert len(app.tab_groups.tree.get_children()) == len(app.result.groups)
        assert app.result.max_error < 1e-9
    finally:
        app.destroy()
