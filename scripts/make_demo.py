"""Генерация демонстрационного тестового набора для N = 8 (ТЗ, п. 4.6.2).

Создаёт в каталоге examples/:

* demo_signal_n8.csv — тестовый одномерный сигнал длиной 8;
* reference_kernel_hadamard_n8.csv — эталонная матрица ядра Фурье -> Адамар;
* reference_spectrum_hadamard_n8.csv — эталонный спектр сигнала в базисе
  Адамара и полный набор результатов (группы, спектр Фурье, сложность).

Запуск: python scripts/make_demo.py
"""

from pathlib import Path

import numpy as np

from ops.core.transform import transform
from ops.io.csv_io import export_results_csv, export_signal_csv

EXAMPLES = Path(__file__).resolve().parent.parent / "examples"

#: Тестовый сигнал из руководства пользователя: сумма гармоник и константы.
DEMO_SIGNAL = np.array([1.0, 2.0, 0.0, -1.0, 3.0, 2.0, 1.0, 0.0])


def main() -> None:
    """Формирует демонстрационные файлы в каталоге examples."""
    EXAMPLES.mkdir(exist_ok=True)
    export_signal_csv(EXAMPLES / "demo_signal_n8.csv", DEMO_SIGNAL)

    result = transform(DEMO_SIGNAL, "hadamard")
    export_results_csv(EXAMPLES / "reference_spectrum_hadamard_n8.csv", result)

    kernel_lines = ["# Эталонная матрица ядра Фурье -> Адамар, N = 8"]
    kernel_lines.append("," + ",".join(result.trig_labels))
    for k in range(result.N):
        row = ",".join(f"{v:.12g}" for v in result.Phi[k])
        kernel_lines.append(f"X({k})," + row)
    (EXAMPLES / "reference_kernel_hadamard_n8.csv").write_text(
        "\n".join(kernel_lines) + "\n", encoding="utf-8"
    )

    print(f"Демонстрационные файлы записаны в {EXAMPLES}")
    print(f"Максимальная погрешность эталонного спектра: {result.max_error:.2e}")


if __name__ == "__main__":
    main()
