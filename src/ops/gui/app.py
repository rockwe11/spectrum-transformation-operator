"""Главное окно графического интерфейса программной системы ОПС.

Реализует функции ТЗ (п. 4.1.1): ввод сигнала вручную и из CSV, выбор
размерности N = 2^n и целевого базиса, запуск преобразования,
табличное отображение всех результатов, тепловую карту ядра с
выделением групп, экспорт в CSV и PNG, встроенную справку.
"""

from __future__ import annotations

import tkinter as tk
from tkinter import filedialog, messagebox, ttk

import numpy as np

import matplotlib

matplotlib.use("TkAgg")

from matplotlib.backends.backend_tkagg import (  # noqa: E402
    FigureCanvasTkAgg,
    NavigationToolbar2Tk,
)
from matplotlib.figure import Figure  # noqa: E402

from ops import __version__  # noqa: E402
from ops.core.bases import BASIS_IDS, BASIS_NAMES  # noqa: E402
from ops.core.transform import (  # noqa: E402
    N_EXP_MAX,
    N_EXP_MIN,
    TransformResult,
    transform,
)
from ops.gui.heatmap import draw_kernel_heatmap, save_heatmap_png  # noqa: E402
from ops.gui.help_text import ABOUT_TEXT, HELP_TEXT  # noqa: E402
from ops.io.csv_io import export_results_csv, load_signal_csv  # noqa: E402

#: Максимальная размерность, при которой матрицы выводятся таблицей.
MAX_TABLE_N = 64


def _fmt(value) -> str:
    """Форматирует число для отображения в таблице."""
    if np.iscomplexobj(np.asarray(value)):
        c = complex(value)
        if abs(c.imag) < 1e-12:
            return f"{c.real:.6g}"
        return f"{c.real:.6g}{c.imag:+.6g}j"
    return f"{float(value):.6g}"


class Table(ttk.Frame):
    """Таблица на основе ttk.Treeview с полосами прокрутки."""

    def __init__(self, parent: tk.Misc) -> None:
        """Создаёт пустую таблицу внутри родительского виджета."""
        super().__init__(parent)
        self.tree = ttk.Treeview(self, show="headings", selectmode="browse")
        ysb = ttk.Scrollbar(self, orient="vertical", command=self.tree.yview)
        xsb = ttk.Scrollbar(self, orient="horizontal", command=self.tree.xview)
        self.tree.configure(yscrollcommand=ysb.set, xscrollcommand=xsb.set)
        self.tree.grid(row=0, column=0, sticky="nsew")
        ysb.grid(row=0, column=1, sticky="ns")
        xsb.grid(row=1, column=0, sticky="ew")
        self.rowconfigure(0, weight=1)
        self.columnconfigure(0, weight=1)

    def fill(self, columns: list[str], rows: list[list[str]], width: int = 90) -> None:
        """Заполняет таблицу заголовками и строками данных.

        :param columns: заголовки столбцов.
        :param rows: строки таблицы (списки строковых значений).
        :param width: ширина столбца в пикселях.
        """
        self.tree.delete(*self.tree.get_children())
        self.tree.configure(columns=list(range(len(columns))))
        for idx, title in enumerate(columns):
            self.tree.heading(idx, text=title)
            self.tree.column(idx, width=width, minwidth=60, stretch=False, anchor="e")
        for row in rows:
            self.tree.insert("", "end", values=row)

    def show_message(self, text: str) -> None:
        """Выводит в таблицу единственную строку-сообщение."""
        self.fill(["Сообщение"], [[text]], width=600)


class HelpWindow(tk.Toplevel):
    """Окно встроенной справочной системы."""

    def __init__(self, parent: tk.Misc) -> None:
        """Создаёт окно справки с прокручиваемым текстом."""
        super().__init__(parent)
        self.title("ОПС — Справка")
        self.geometry("760x600")
        text = tk.Text(self, wrap="word", padx=12, pady=12)
        ysb = ttk.Scrollbar(self, orient="vertical", command=text.yview)
        text.configure(yscrollcommand=ysb.set)
        text.insert("1.0", HELP_TEXT)
        text.configure(state="disabled")
        text.pack(side="left", fill="both", expand=True)
        ysb.pack(side="right", fill="y")


class OpsApp(tk.Tk):
    """Главное окно программной системы ОПС."""

    def __init__(self) -> None:
        """Создаёт главное окно, меню, панель параметров и вкладки."""
        super().__init__()
        self.title(f"ОПС — Оператор преобразования спектров v{__version__}")
        self.geometry("1200x760")
        self.minsize(960, 600)

        self.result: TransformResult | None = None
        self._loaded_signal: np.ndarray | None = None
        self._text_snapshot: str | None = None

        self._build_menu()
        self._build_layout()
        self._set_status("Готово. Задайте параметры и введите сигнал.")

    # ------------------------------------------------------------------
    # Построение интерфейса
    # ------------------------------------------------------------------

    def _build_menu(self) -> None:
        """Создаёт главное меню окна."""
        menubar = tk.Menu(self)

        file_menu = tk.Menu(menubar, tearoff=0)
        file_menu.add_command(
            label="Загрузить сигнал из CSV…", command=self.load_csv, accelerator="Ctrl+O"
        )
        file_menu.add_separator()
        file_menu.add_command(
            label="Сохранить результаты в CSV…", command=self.export_csv, accelerator="Ctrl+S"
        )
        file_menu.add_command(
            label="Сохранить тепловую карту в PNG…", command=self.export_png
        )
        file_menu.add_separator()
        file_menu.add_command(label="Выход", command=self.destroy)
        menubar.add_cascade(label="Файл", menu=file_menu)

        help_menu = tk.Menu(menubar, tearoff=0)
        help_menu.add_command(label="Справка", command=self.show_help, accelerator="F1")
        help_menu.add_command(label="О программе", command=self.show_about)
        menubar.add_cascade(label="Справка", menu=help_menu)

        self.config(menu=menubar)
        self.bind("<F1>", lambda _e: self.show_help())
        self.bind("<Control-o>", lambda _e: self.load_csv())
        self.bind("<Control-s>", lambda _e: self.export_csv())

    def _build_layout(self) -> None:
        """Создаёт панель параметров, вкладки результатов и строку состояния."""
        params = ttk.LabelFrame(self, text="Параметры", padding=8)
        params.pack(side="left", fill="y", padx=8, pady=8)

        ttk.Label(params, text="Показатель n (N = 2ⁿ):").pack(anchor="w")
        self.n_var = tk.IntVar(value=3)
        spin = ttk.Spinbox(
            params,
            from_=N_EXP_MIN,
            to=N_EXP_MAX,
            textvariable=self.n_var,
            width=6,
            command=self._update_n_label,
        )
        spin.pack(anchor="w", pady=(0, 2))
        self.n_label = ttk.Label(params, text="N = 8")
        self.n_label.pack(anchor="w", pady=(0, 8))

        ttk.Label(params, text="Размерность сигнала:").pack(anchor="w")
        self.dim_var = tk.StringVar(value="1d")
        ttk.Radiobutton(
            params, text="Одномерный (N)", variable=self.dim_var, value="1d"
        ).pack(anchor="w")
        ttk.Radiobutton(
            params, text="Двумерный (N × N)", variable=self.dim_var, value="2d"
        ).pack(anchor="w", pady=(0, 8))

        ttk.Label(params, text="Целевой базис:").pack(anchor="w")
        self.basis_var = tk.StringVar(value=BASIS_NAMES["hadamard"])
        self.basis_combo = ttk.Combobox(
            params,
            textvariable=self.basis_var,
            values=[BASIS_NAMES[b] for b in BASIS_IDS],
            state="readonly",
            width=32,
        )
        self.basis_combo.pack(anchor="w", pady=(0, 8))

        ttk.Label(params, text="Отсчёты сигнала:").pack(anchor="w")
        self.signal_text = tk.Text(params, width=36, height=12, wrap="none")
        self.signal_text.pack(anchor="w", pady=(0, 4))

        buttons = ttk.Frame(params)
        buttons.pack(anchor="w", pady=(0, 8), fill="x")
        ttk.Button(buttons, text="Загрузить из CSV…", command=self.load_csv).pack(
            side="left", padx=(0, 4)
        )
        ttk.Button(buttons, text="Пример", command=self.fill_example).pack(side="left")

        ttk.Button(params, text="Вычислить", command=self.compute).pack(
            fill="x", pady=(4, 0)
        )

        right = ttk.Frame(self)
        right.pack(side="right", fill="both", expand=True, padx=(0, 8), pady=8)

        self.notebook = ttk.Notebook(right)
        self.notebook.pack(fill="both", expand=True)

        self.tab_signal = Table(self.notebook)
        self.tab_fourier = Table(self.notebook)
        self.tab_kernel = Table(self.notebook)
        self.tab_groups = Table(self.notebook)
        self.tab_target = Table(self.notebook)
        self.tab_complexity = Table(self.notebook)
        self.notebook.add(self.tab_signal, text="Сигнал")
        self.notebook.add(self.tab_fourier, text="Спектр Фурье")
        self.notebook.add(self.tab_kernel, text="Ядро")
        self.notebook.add(self.tab_groups, text="Группы")
        self.notebook.add(self.tab_target, text="Целевой спектр")
        self.notebook.add(self.tab_complexity, text="Сложность")

        heat_frame = ttk.Frame(self.notebook)
        self.notebook.add(heat_frame, text="Тепловая карта")
        self.figure = Figure(figsize=(7, 5), dpi=100)
        self.canvas = FigureCanvasTkAgg(self.figure, master=heat_frame)
        self.canvas.get_tk_widget().pack(fill="both", expand=True)
        NavigationToolbar2Tk(self.canvas, heat_frame)

        self.status = ttk.Label(self, relief="sunken", anchor="w", padding=(6, 2))
        self.status.pack(side="bottom", fill="x")

    # ------------------------------------------------------------------
    # Вспомогательные методы
    # ------------------------------------------------------------------

    def _set_status(self, text: str) -> None:
        """Выводит сообщение в строку состояния."""
        self.status.configure(text=text)

    def _update_n_label(self) -> None:
        """Обновляет подпись значения N при изменении n."""
        try:
            self.n_label.configure(text=f"N = {2 ** self.n_var.get()}")
        except tk.TclError:
            self.n_label.configure(text="N = ?")

    def _basis_id(self) -> str:
        """Возвращает идентификатор выбранного целевого базиса."""
        name = self.basis_var.get()
        for basis_id, basis_name in BASIS_NAMES.items():
            if basis_name == name:
                return basis_id
        return "hadamard"

    def _set_signal_text(self, signal: np.ndarray) -> None:
        """Помещает сигнал в поле ввода (если он не слишком велик)."""
        self.signal_text.delete("1.0", "end")
        if signal.size <= 4096:
            rows = np.atleast_2d(signal)
            content = "\n".join(" ".join(_fmt(v) for v in row) for row in rows)
            self.signal_text.insert("1.0", content)
            self._text_snapshot = self.signal_text.get("1.0", "end")
        else:
            self._text_snapshot = self.signal_text.get("1.0", "end")

    def _read_signal(self) -> np.ndarray:
        """Читает сигнал из поля ввода либо из загруженного файла.

        :raises ValueError: при пустом поле или нечисловых значениях.
        """
        text = self.signal_text.get("1.0", "end")
        if (
            self._loaded_signal is not None
            and self._text_snapshot is not None
            and text == self._text_snapshot
        ):
            return self._loaded_signal

        lines = [ln for ln in text.splitlines() if ln.strip()]
        if not lines:
            raise ValueError(
                "Сигнал не задан. Введите отсчёты или загрузите файл CSV."
            )
        rows: list[list[float]] = []
        for ln in lines:
            tokens = ln.replace(",", " ").replace(";", " ").split()
            try:
                rows.append([float(t) for t in tokens])
            except ValueError as exc:
                raise ValueError(f"Нечисловое значение в поле ввода: {exc}") from exc

        if self.dim_var.get() == "2d":
            lengths = {len(r) for r in rows}
            if len(lengths) != 1:
                raise ValueError("Строки двумерного сигнала имеют разную длину")
            return np.asarray(rows, dtype=np.float64)
        return np.asarray([v for r in rows for v in r], dtype=np.float64)

    # ------------------------------------------------------------------
    # Обработчики команд
    # ------------------------------------------------------------------

    def fill_example(self) -> None:
        """Заполняет поле ввода демонстрационным тестовым сигналом."""
        N = 2 ** self.n_var.get()
        i = np.arange(N)
        if self.dim_var.get() == "2d":
            base = np.cos(2 * np.pi * i / N)
            signal = np.outer(base, base) + 0.5 * np.outer(
                np.sin(2 * np.pi * 2 * i / N), base
            )
        elif N == 8:
            # Демонстрационный сигнал из комплекта поставки (ТЗ, п. 4.6.2).
            signal = np.array([1.0, 2.0, 0.0, -1.0, 3.0, 2.0, 1.0, 0.0])
        else:
            signal = np.cos(2 * np.pi * i / N) + 0.5 * np.sin(6 * np.pi * i / N) + 0.25
        self._loaded_signal = signal
        self._set_signal_text(signal)
        self._set_status(f"Поле ввода заполнено тестовым сигналом (N = {N}).")

    def load_csv(self) -> None:
        """Загружает сигнал из файла CSV (ТЗ, п. 4.1.1.2)."""
        path = filedialog.askopenfilename(
            title="Загрузить сигнал из CSV",
            filetypes=[("Файлы CSV", "*.csv"), ("Все файлы", "*")],
        )
        if not path:
            return
        try:
            signal = load_signal_csv(path)
            n = int(np.log2(signal.shape[0]))
            if 2**n != signal.shape[0]:
                raise ValueError(
                    f"Длина сигнала {signal.shape[0]} не является степенью двойки"
                )
        except (OSError, ValueError) as exc:
            # ТЗ, п. 4.2.3: диагностика без аварийного завершения.
            messagebox.showerror("Ошибка чтения файла", str(exc))
            return
        self.n_var.set(n)
        self._update_n_label()
        self.dim_var.set("2d" if signal.ndim == 2 else "1d")
        self._loaded_signal = signal
        self._set_signal_text(signal)
        self._set_status(
            f"Сигнал загружен из файла: {path} "
            f"({'двумерный' if signal.ndim == 2 else 'одномерный'}, N = {signal.shape[0]})."
        )

    def compute(self) -> None:
        """Выполняет преобразование спектра и обновляет все вкладки."""
        try:
            signal = self._read_signal()
            expected_n = 2 ** self.n_var.get()
            if signal.shape[0] != expected_n:
                raise ValueError(
                    f"Число отсчётов сигнала ({signal.shape[0]}) не совпадает "
                    f"с заданной размерностью N = {expected_n}. "
                    f"Измените параметр n или сигнал."
                )
            if (signal.ndim == 2) != (self.dim_var.get() == "2d"):
                raise ValueError(
                    "Размерность введённого сигнала не совпадает с выбранным "
                    "режимом (одномерный/двумерный)."
                )
            result = transform(signal, self._basis_id())
        except ValueError as exc:
            # ТЗ, пп. 4.2.1–4.2.2: контроль данных и блокировка запуска.
            messagebox.showerror("Некорректные данные", str(exc))
            return

        self.result = result
        self._populate_tables(result)
        draw_kernel_heatmap(self.figure, result)
        self.canvas.draw()
        self._set_status(
            f"Преобразование выполнено: базис {result.basis_name}, N = {result.N}, "
            f"групп: {len(result.groups)}, погрешность: {result.max_error:.2e}."
        )

    # ------------------------------------------------------------------
    # Заполнение вкладок
    # ------------------------------------------------------------------

    def _populate_tables(self, r: TransformResult) -> None:
        """Заполняет все таблицы результатами преобразования."""
        # Сигнал
        if r.is_2d:
            self._fill_matrix(
                self.tab_signal,
                r.signal,
                [str(j) for j in range(r.N)],
                [str(i) for i in range(r.N)],
                corner="i \\ j",
            )
        else:
            self.tab_signal.fill(
                ["Индекс i", "x(i)"],
                [[str(i), _fmt(v)] for i, v in enumerate(r.signal)],
                width=140,
            )

        # Спектр Фурье
        if r.is_2d:
            self._fill_matrix(
                self.tab_fourier, r.X_trig, r.trig_labels, r.trig_labels
            )
        else:
            self.tab_fourier.fill(
                ["Коэффициент", "Значение"],
                [[lbl, _fmt(v)] for lbl, v in zip(r.trig_labels, r.X_trig)],
                width=140,
            )

        # Ядро
        if r.N <= MAX_TABLE_N:
            self._fill_matrix(
                self.tab_kernel,
                r.Phi,
                r.trig_labels,
                [f"X({k})" for k in range(r.N)],
                corner="Ядро",
            )
        else:
            self.tab_kernel.show_message(
                f"Матрица ядра {r.N} × {r.N} слишком велика для таблицы — "
                f"используйте тепловую карту или экспорт в CSV."
            )

        # Группы
        self.tab_groups.fill(
            [
                "Номер группы",
                "Число коэффициентов",
                "Коэффициенты целевого спектра",
                "Тригонометрические коэффициенты",
            ],
            [
                [
                    str(g_idx),
                    str(g.size),
                    " ".join(f"X({k})" for k in g.rows),
                    " ".join(r.trig_labels[c] for c in g.cols),
                ]
                for g_idx, g in enumerate(r.groups, start=1)
            ],
            width=260,
        )

        # Целевой спектр
        if r.is_2d:
            self._fill_matrix(
                self.tab_target,
                r.X_target,
                [str(j) for j in range(r.N)],
                [f"X({k})" for k in range(r.N)],
            )
        else:
            self.tab_target.fill(
                ["k", "X(k)"],
                [[str(k), _fmt(v)] for k, v in enumerate(r.X_target)],
                width=140,
            )

        # Сложность
        c = r.complexity
        nz = int((np.abs(r.Phi) > 1e-12).sum())
        rows = [
            ["Целевой базис", r.basis_name],
            ["Размерность N", str(r.N)],
            ["Размерность сигнала", "двумерный" if r.is_2d else "одномерный"],
            ["Ненулевых элементов ядра", str(nz)],
            ["Нулевых элементов ядра", str(r.N * r.N - nz)],
            ["Число независимых групп", str(len(r.groups))],
            ["Умножения (наивный алгоритм)", str(c.naive_mults)],
            ["Умножения (по группам)", str(c.grouped_mults)],
            ["Сложения (наивный алгоритм)", str(c.naive_adds)],
            ["Сложения (по группам)", str(c.grouped_adds)],
            ["Выигрыш по умножениям", f"×{c.gain_mults:.3f} ({c.gain_percent:.1f} %)"],
            ["Максимальная погрешность", f"{r.max_error:.3e}"],
        ]
        if c.theoretical_nonzeros is not None:
            rows.insert(
                5,
                ["Теоретически ненулевых, (N²+2)/3", str(c.theoretical_nonzeros)],
            )
        self.tab_complexity.fill(["Показатель", "Значение"], rows, width=300)

    def _fill_matrix(
        self,
        table: Table,
        matrix: np.ndarray,
        col_labels: list[str],
        row_labels: list[str],
        corner: str = "",
    ) -> None:
        """Выводит матрицу в таблицу с подписями строк и столбцов.

        При размерности больше MAX_TABLE_N выводится сообщение вместо
        данных.
        """
        if matrix.shape[0] > MAX_TABLE_N:
            table.show_message(
                f"Матрица {matrix.shape[0]} × {matrix.shape[1]} слишком велика "
                f"для таблицы — используйте экспорт в CSV."
            )
            return
        rows = [
            [row_labels[i]] + [_fmt(v) for v in matrix[i]]
            for i in range(matrix.shape[0])
        ]
        table.fill([corner] + list(col_labels), rows)

    # ------------------------------------------------------------------
    # Экспорт и справка
    # ------------------------------------------------------------------

    def export_csv(self) -> None:
        """Сохраняет результаты преобразования в файл CSV (ТЗ, п. 4.1.1.13)."""
        if self.result is None:
            messagebox.showwarning(
                "Нет результатов", "Сначала выполните преобразование."
            )
            return
        path = filedialog.asksaveasfilename(
            title="Сохранить результаты в CSV",
            defaultextension=".csv",
            filetypes=[("Файлы CSV", "*.csv")],
        )
        if not path:
            return
        try:
            export_results_csv(path, self.result)
        except OSError as exc:
            # ТЗ, п. 4.2.4: диагностика, данные сеанса сохраняются.
            messagebox.showerror("Ошибка записи файла", str(exc))
            return
        self._set_status(f"Результаты сохранены: {path}")

    def export_png(self) -> None:
        """Сохраняет тепловую карту ядра в файл PNG (ТЗ, п. 4.1.1.14)."""
        if self.result is None:
            messagebox.showwarning(
                "Нет результатов", "Сначала выполните преобразование."
            )
            return
        path = filedialog.asksaveasfilename(
            title="Сохранить тепловую карту в PNG",
            defaultextension=".png",
            filetypes=[("Изображения PNG", "*.png")],
        )
        if not path:
            return
        try:
            save_heatmap_png(path, self.result)
        except OSError as exc:
            messagebox.showerror("Ошибка записи файла", str(exc))
            return
        self._set_status(f"Тепловая карта сохранена: {path}")

    def show_help(self) -> None:
        """Открывает окно встроенной справочной системы (ТЗ, п. 5.2)."""
        HelpWindow(self)

    def show_about(self) -> None:
        """Показывает сведения о программе."""
        messagebox.showinfo("О программе", ABOUT_TEXT)


def main() -> None:
    """Точка входа графического интерфейса ОПС."""
    app = OpsApp()
    app.mainloop()


if __name__ == "__main__":
    main()
