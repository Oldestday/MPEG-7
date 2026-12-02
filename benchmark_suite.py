"""Підсистема бенчмаркінгу та CLI-інтерфейс пакетного порівняння.

Клас ProfilingSuite послідовно запускає базові й оптимізовані екстрактори
всіх трьох дескрипторів на одних і тих самих зображеннях каталогу,
вимірює час та пік пам'яті й обчислює похибку DCD. Запуск із командного
рядка::

    python benchmark_suite.py --dataset ./dataset --samples 50 --clusters 5
"""

import argparse
import logging
import sys

import numpy as np

import config
import profiling
from core_engine import (BaselineDCDExtractor, BaseCLDExtractor,
                         BaseSCDExtractor, OptimizedCLDExtractor,
                         OptimizedDCDExtractor, OptimizedSCDExtractor)
from data_pipeline import ImageDataLoader
from report_generator import BenchmarkVisualizer

STAT_KEYS = (
    "baseline_time", "optimized_time", "baseline_ram", "optimized_ram",
    "accuracy_error", "delta_e_error",
    "cld_base_time", "cld_opt_time", "cld_base_ram", "cld_opt_ram",
    "scd_base_time", "scd_opt_time", "scd_base_ram", "scd_opt_ram",
)


def new_stats():
    """Порожній словник статистики: ключ -> список значень по зображеннях."""
    return {key: [] for key in STAT_KEYS}


def improvement(baseline, optimized):
    """Відсоток покращення оптимізованої версії: (1 - opt / base) * 100."""
    if not baseline:
        return float("nan")
    return (1.0 - optimized / baseline) * 100.0


class ProfilingSuite:
    """Оркестратор порівняння базових та оптимізованих екстракторів."""

    def __init__(self, loader=None, clusters=config.TARGET_CLUSTERS,
                 repeats=config.DEFAULT_REPEATS):
        self.loader = loader or ImageDataLoader()
        self.repeats = repeats
        self.dcd_base = BaselineDCDExtractor(clusters)
        self.dcd_opt = OptimizedDCDExtractor(clusters)
        self.cld_base = BaseCLDExtractor()
        self.cld_opt = OptimizedCLDExtractor()
        self.scd_base = BaseSCDExtractor()
        self.scd_opt = OptimizedSCDExtractor()

    def _measure(self, extractor, *args):
        _, seconds, peak = profiling.measure(
            lambda: extractor.extract_descriptor(*args), self.repeats)
        return seconds, peak

    def process_image(self, image, pixels):
        """Порівнює всі версії на одному зображенні; повертає словник
        ``ключ -> значення`` (ключі збігаються з ключами статистики)."""
        row = {}
        base_result, row["baseline_time"], row["baseline_ram"] = (
            profiling.measure(
                lambda: self.dcd_base.extract_descriptor(pixels),
                self.repeats))
        opt_result, row["optimized_time"], row["optimized_ram"] = (
            profiling.measure(
                lambda: self.dcd_opt.extract_descriptor(pixels),
                self.repeats))
        row["accuracy_error"] = profiling.centroid_error(
            base_result[0], opt_result[0])
        row["delta_e_error"] = profiling.delta_e_error(
            base_result[0], opt_result[0])

        for prefix, base, opt, args in (
                ("cld", self.cld_base, self.cld_opt, (pixels, image)),
                ("scd", self.scd_base, self.scd_opt, (pixels,))):
            t_base, ram_base = self._measure(base, *args)
            t_opt, ram_opt = self._measure(opt, *args)
            row[prefix + "_base_time"] = t_base
            row[prefix + "_opt_time"] = t_opt
            row[prefix + "_base_ram"] = ram_base
            row[prefix + "_opt_ram"] = ram_opt
        return row

    def run_benchmark(self, dataset_dir, max_samples=config.DEFAULT_SAMPLES):
        """Бенчмарк за каталогом зображень; повертає словник статистики."""
        stats = new_stats()
        for index, (name, (image, pixels)) in enumerate(
                self.loader.load_directory_generator(dataset_dir)):
            if index >= max_samples:
                break
            try:
                row = self.process_image(image, pixels)
            except Exception as exc:  # одне погане зображення не зупиняє решту
                logging.getLogger(__name__).warning(
                    "Помилка обробки %s: %s", name, exc)
                continue
            for key, value in row.items():
                stats[key].append(value)
        return stats


def _mean(values):
    return float(np.mean(values)) if len(values) else float("nan")


def format_report(stats):
    """Текстовий звіт: прискорення, економія пам'яті та похибка."""
    count = len(stats["baseline_time"])
    if count == 0:
        return "Немає даних: жодного зображення не оброблено."
    lines = ["Оброблено зображень: %d" % count, ""]

    def block(title, t_base, t_opt, r_base, r_opt):
        mean_t_base = _mean(stats[t_base]) * 1000
        mean_t_opt = _mean(stats[t_opt]) * 1000
        mean_r_base = _mean(stats[r_base])
        mean_r_opt = _mean(stats[r_opt])
        lines.append(title)
        lines.append("  час, мс:     базовий %.2f | оптимізований %.2f | "
                     "прискорення %.1f %%" % (
                         mean_t_base, mean_t_opt,
                         improvement(mean_t_base, mean_t_opt)))
        saving = improvement(mean_r_base, mean_r_opt)
        verdict = ("економія %.1f %%" % saving if saving >= 0
                   else "більше на %.1f %%" % -saving)
        lines.append("  пам'ять, МБ: базова  %.3f | оптимізована  %.3f | %s"
                     % (mean_r_base, mean_r_opt, verdict))

    block("DCD (K-means -> MiniBatch K-means)",
          "baseline_time", "optimized_time", "baseline_ram", "optimized_ram")
    lines.append("  похибка центроїдів (RGB):   %.2f" %
                 _mean(stats["accuracy_error"]))
    lines.append("  перцептивна похибка ΔE:     %.2f" %
                 _mean(stats["delta_e_error"]))
    block("CLD (наївне DCT -> векторизоване DCT)",
          "cld_base_time", "cld_opt_time", "cld_base_ram", "cld_opt_ram")
    block("SCD (цикл Python -> np.histogramdd)",
          "scd_base_time", "scd_opt_time", "scd_base_ram", "scd_opt_ram")
    return "\n".join(lines)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description="Пакетний бенчмаркінг колірних дескрипторів MPEG-7 "
                    "(DCD, CLD, SCD): базові й оптимізовані реалізації.")
    parser.add_argument("--dataset", required=True,
                        help="шлях до каталогу із зображеннями")
    parser.add_argument("--samples", type=int, default=config.DEFAULT_SAMPLES,
                        help="максимальна кількість зображень "
                             "(за замовчуванням %(default)s)")
    parser.add_argument("--clusters", type=int, default=config.TARGET_CLUSTERS,
                        help="кількість кластерів DCD "
                             "(за замовчуванням %(default)s)")
    parser.add_argument("--repeats", type=int, default=config.DEFAULT_REPEATS,
                        help="кількість повторів вимірювання часу, береться "
                             "медіана (за замовчуванням %(default)s)")
    parser.add_argument("--no-charts", action="store_true",
                        help="не будувати графіки (лише текстовий звіт)")
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    logging.basicConfig(level=logging.INFO,
                        format="%(levelname)s: %(message)s")
    suite = ProfilingSuite(clusters=args.clusters, repeats=args.repeats)
    stats = suite.run_benchmark(args.dataset, args.samples)
    print(format_report(stats))
    if stats["baseline_time"] and not args.no_charts:
        BenchmarkVisualizer().generate_visual_report(stats)
        print("\nГрафічний звіт збережено: %s" % config.REPORT_FILENAME)
    return 0 if stats["baseline_time"] else 1


if __name__ == "__main__":
    sys.exit(main())
