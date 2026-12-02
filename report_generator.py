"""Генерація чотирипанельного графічного звіту за результатами бенчмарку.

Модуль працює в headless-режимі (бекенд Agg): графік не відкривається у
вікні, а зберігається у файл PNG.
"""

import matplotlib

matplotlib.use("Agg")  # без графічного вікна; потрібно до імпорту pyplot

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

import config  # noqa: E402

COLOR_BASELINE = "#e63946"
COLOR_OPTIMIZED = "#2a9d8f"
COLORS_SPEEDUP = ("#1a73e8", "#9334e6", "#f9ab00")


def _mean(values):
    return float(np.mean(values)) if len(values) else 0.0


def _improvement(baseline, optimized):
    return (1.0 - optimized / baseline) * 100.0 if baseline else 0.0


class BenchmarkVisualizer:
    """Будує зведений звіт за словником статистики ``ProfilingSuite``."""

    def generate_visual_report(self, stats,
                               output_path=config.REPORT_FILENAME):
        """Зберігає у ``output_path`` PNG із чотирма панелями.

        1) середній час DCD; 2) пікова пам'ять DCD; 3) прискорення за
        дескрипторами; 4) компроміс «час - похибка» для оптимізованого DCD.
        """
        if not stats.get("baseline_time"):
            print("Немає даних для побудови звіту.")
            return

        with plt.style.context("bmh"):
            fig, axes = plt.subplots(2, 2, figsize=(14, 10))
            fig.suptitle(
                "MPEG-7 Color Descriptor Optimization — Benchmark Report",
                fontsize=16, fontweight="bold")
            self._bar_pair(
                axes[0, 0],
                _mean(stats["baseline_time"]) * 1000,
                _mean(stats["optimized_time"]) * 1000,
                "DCD: середній час вилучення (мс)\n*менше — краще",
                "Мілісекунди", "{:.2f} ms")
            self._bar_pair(
                axes[0, 1],
                _mean(stats["baseline_ram"]),
                _mean(stats["optimized_ram"]),
                "DCD: пікова пам’ять (МБ)\n*менше — краще",
                "Мегабайти", "{:.3f} MB")
            self._speedup_panel(axes[1, 0], stats)
            self._tradeoff_panel(axes[1, 1], stats)
            fig.tight_layout(rect=(0, 0, 1, 0.96))
            fig.savefig(output_path, dpi=150)
            plt.close(fig)

    @staticmethod
    def _bar_pair(ax, baseline, optimized, title, ylabel, label_format):
        bars = ax.bar(["Baseline\nK-Means", "Optimized\nMiniBatch"],
                      [baseline, optimized],
                      color=[COLOR_BASELINE, COLOR_OPTIMIZED])
        for bar, value in zip(bars, (baseline, optimized)):
            ax.annotate(label_format.format(value),
                        (bar.get_x() + bar.get_width() / 2, value),
                        ha="center", va="bottom", fontweight="bold",
                        xytext=(0, 3), textcoords="offset points")
        ax.set_title(title)
        ax.set_ylabel(ylabel)

    @staticmethod
    def _speedup_panel(ax, stats):
        values = [
            _improvement(_mean(stats["baseline_time"]),
                         _mean(stats["optimized_time"])),
            _improvement(_mean(stats["cld_base_time"]),
                         _mean(stats["cld_opt_time"])),
            _improvement(_mean(stats["scd_base_time"]),
                         _mean(stats["scd_opt_time"])),
        ]
        bars = ax.bar(["DCD", "CLD", "SCD"], values, color=COLORS_SPEEDUP)
        for bar, value in zip(bars, values):
            ax.annotate("%.1f%%" % value,
                        (bar.get_x() + bar.get_width() / 2, value),
                        ha="center", va="bottom", fontweight="bold",
                        xytext=(0, 3), textcoords="offset points")
        ax.set_ylim(0, 105)
        ax.set_title("Прискорення оптимізації за дескрипторами")
        ax.set_ylabel("% прискорення")

    @staticmethod
    def _tradeoff_panel(ax, stats):
        times_ms = np.array(stats["optimized_time"]) * 1000
        ax.scatter(times_ms, stats["accuracy_error"], color=COLOR_OPTIMIZED,
                   edgecolors="black", linewidths=0.5)
        ax.set_title("Компроміс «час ↔ похибка» (опт. DCD)")
        ax.set_xlabel("Час, мс")
        ax.set_ylabel("Похибка центроїдів (RGB)")
