"""Системы базисных функций целевых спектров.

Каждая базисная система задаётся матрицей ``B`` размера ``N × N``:
строка ``k`` содержит значения ``k``-й базисной функции на отсчётах
``i = 0, 1, ..., N - 1``. Спектр сигнала ``x`` в базисе вычисляется как

    X(k) = (1 / N) * sum_i x(i) * conj(B[k, i]),

а восстановление сигнала — как ``x(i) = sum_k X(k) * B[k, i]``.

Поддерживаются базисы Адамара, Уолша (упорядочение по секвентности),
Хартли и Виленкина–Крестенсона в упорядочениях Адамара и Пэли.
"""

from __future__ import annotations

import numpy as np

#: Идентификаторы поддерживаемых базисных систем.
BASIS_IDS: tuple[str, ...] = (
    "hadamard",
    "walsh",
    "hartley",
    "vkf_hadamard",
    "vkf_paley",
)

#: Отображение идентификатора базиса в его русскоязычное название.
BASIS_NAMES: dict[str, str] = {
    "hadamard": "Адамара",
    "walsh": "Уолша",
    "hartley": "Хартли",
    "vkf_hadamard": "Виленкина–Крестенсона (Адамара)",
    "vkf_paley": "Виленкина–Крестенсона (Пэли)",
}


def log2_int(N: int) -> int:
    """Возвращает n такое, что N = 2**n.

    :param N: размерность преобразования, степень двойки, N >= 2.
    :raises ValueError: если N не является степенью двойки или N < 2.
    """
    if N < 2 or N & (N - 1) != 0:
        raise ValueError(
            f"Размерность N = {N} не является степенью двойки (N = 2^n, n >= 1)"
        )
    return N.bit_length() - 1


def _bit_reverse(k: np.ndarray, n: int) -> np.ndarray:
    """Возвращает числа k с обращённым порядком n младших битов."""
    result = np.zeros_like(k)
    for bit in range(n):
        result |= ((k >> bit) & 1) << (n - 1 - bit)
    return result


def _gray(k: np.ndarray) -> np.ndarray:
    """Возвращает код Грея чисел k."""
    return k ^ (k >> 1)


def hadamard_matrix(N: int) -> np.ndarray:
    """Строит матрицу функций Адамара had(k, i) = (-1)^(sum k_v * i_v).

    Естественное (адамарово) упорядочение; k_v и i_v — разряды двоичных
    кодов номеров функции и отсчёта.

    :param N: размерность, степень двойки.
    :return: вещественная матрица N × N со значениями ±1.
    """
    log2_int(N)
    idx = np.arange(N)
    K, I = np.meshgrid(idx, idx, indexing="ij")
    parity = np.bitwise_count(K & I) & 1
    return np.where(parity == 0, 1.0, -1.0)


def paley_matrix(N: int) -> np.ndarray:
    """Строит матрицу функций Уолша в упорядочении Пэли.

    Строка k совпадает со строкой bitrev(k) матрицы Адамара.

    :param N: размерность, степень двойки.
    :return: вещественная матрица N × N со значениями ±1.
    """
    n = log2_int(N)
    perm = _bit_reverse(np.arange(N), n)
    return hadamard_matrix(N)[perm]


def walsh_matrix(N: int) -> np.ndarray:
    """Строит матрицу функций Уолша в упорядочении по секвентности.

    Строка k имеет ровно k перемен знака; связь с матрицей Адамара:
    wal(k, i) = had(bitrev(gray(k)), i).

    :param N: размерность, степень двойки.
    :return: вещественная матрица N × N со значениями ±1.
    """
    n = log2_int(N)
    perm = _bit_reverse(_gray(np.arange(N)), n)
    return hadamard_matrix(N)[perm]


def hartley_matrix(N: int) -> np.ndarray:
    """Строит матрицу дискретного базиса Хартли cas(2*pi*k*i / N).

    cas(x) = cos(x) + sin(x).

    :param N: размерность, степень двойки.
    :return: вещественная матрица N × N.
    """
    log2_int(N)
    idx = np.arange(N)
    arg = 2.0 * np.pi * np.outer(idx, idx) / N
    return np.cos(arg) + np.sin(arg)


def vkf_matrix(N: int, p: int = 2, ordering: str = "hadamard") -> np.ndarray:
    """Строит матрицу функций Виленкина–Крестенсона по основанию p.

    Для N = p^n элемент матрицы равен exp(j * 2*pi/p * sum_v k_v * i_v),
    где k_v и i_v — разряды p-ичных кодов номеров функции и отсчёта.
    В упорядочении Пэли разряды номера функции берутся в обратном
    порядке. При p = 2 функции вещественны (совпадают с функциями
    Уолша–Адамара или Уолша–Пэли) и матрица возвращается вещественной.

    :param N: размерность, целая степень основания p.
    :param p: основание системы счисления, p >= 2.
    :param ordering: "hadamard" или "paley".
    :raises ValueError: при недопустимых N, p или ordering.
    :return: матрица N × N (вещественная при p = 2, иначе комплексная).
    """
    if p < 2:
        raise ValueError(f"Основание системы счисления p = {p} должно быть >= 2")
    if ordering not in ("hadamard", "paley"):
        raise ValueError(f"Неизвестное упорядочение ВКФ: {ordering!r}")

    n = 0
    size = 1
    while size < N:
        size *= p
        n += 1
    if size != N or N < 2:
        raise ValueError(f"Размерность N = {N} не является степенью основания p = {p}")

    idx = np.arange(N)
    digits = np.empty((n, N), dtype=np.int64)
    rest = idx.copy()
    for v in range(n):
        digits[v] = rest % p
        rest //= p

    k_digits = digits[::-1] if ordering == "paley" else digits
    # S[k, i] = sum_v k_v * i_v (mod p)
    S = np.einsum("vk,vi->ki", k_digits, digits) % p
    if p == 2:
        return np.where(S == 0, 1.0, -1.0)
    return np.exp(2j * np.pi * S / p)


def basis_matrix(basis_id: str, N: int) -> np.ndarray:
    """Строит матрицу базиса по его идентификатору.

    :param basis_id: один из идентификаторов BASIS_IDS.
    :param N: размерность преобразования, степень двойки.
    :raises ValueError: при неизвестном идентификаторе базиса.
    :return: матрица N × N базисных функций.
    """
    if basis_id == "hadamard":
        return hadamard_matrix(N)
    if basis_id == "walsh":
        return walsh_matrix(N)
    if basis_id == "hartley":
        return hartley_matrix(N)
    if basis_id == "vkf_hadamard":
        return vkf_matrix(N, p=2, ordering="hadamard")
    if basis_id == "vkf_paley":
        return vkf_matrix(N, p=2, ordering="paley")
    raise ValueError(f"Неизвестный идентификатор базиса: {basis_id!r}")
