"""Профілювання (час, пам'ять) та метрики якості дескрипторів.

* ``profile()`` - контекст-менеджер, що замірює час (time.perf_counter) і
  піковий обсяг пам'яті (tracemalloc) і прибирає дублювання цих викликів
  у решті коду.
* ``measure()`` - зручна обгортка: час береться з прогонів без
  tracemalloc (він сповільнює Python-код), а пам'ять - з окремого прогону
  під ``profile()``.
* ``centroid_error()`` - евклідова похибка положення центроїдів у RGB із
  коректним зіставленням (угорський алгоритм).
* ``delta_e_error()`` - перцептивна похибка ΔE у просторі CIELAB.
"""

import statistics
import time
import tracemalloc
from contextlib import contextmanager

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist

try:  # scikit-image потрібен лише для перцептивної метрики ΔE
    from skimage.color import rgb2lab
except ImportError:  # pragma: no cover
    rgb2lab = None

BYTES_IN_MB = 1024 * 1024


@contextmanager
def profile():
    """Контекст-менеджер замірів: ``with profile() as p: ...``.

    Після виходу з блоку словник ``p`` містить ``time`` (секунди) та
    ``peak_ram`` (піковий обсяг пам'яті, виділеної всередині блоку, МБ).
    """
    result = {"time": 0.0, "peak_ram": 0.0}
    already_tracing = tracemalloc.is_tracing()
    if not already_tracing:
        tracemalloc.start()
    tracemalloc.reset_peak()
    baseline = tracemalloc.get_traced_memory()[0]
    start = time.perf_counter()
    try:
        yield result
    finally:
        result["time"] = time.perf_counter() - start
        peak = tracemalloc.get_traced_memory()[1]
        result["peak_ram"] = max(peak - baseline, 0) / BYTES_IN_MB
        if not already_tracing:
            tracemalloc.stop()


def measure(func, repeats=1):
    """Виконує ``func()`` і повертає (результат, секунди, пік пам'яті, МБ).

    ``func`` повертає кортеж, останнім елементом якого є час виконання,
    виміряний самим екстрактором. Час - медіана за ``repeats`` прогонів
    без tracemalloc (перед першим вимірюванням робиться один прогрів);
    пам'ять - пік в окремому прогоні під ``profile()``.
    """
    func()  # прогрів: перше виконання зазвичай повільніше за наступні
    timings = []
    result = None
    for _ in range(max(1, int(repeats))):
        result = func()
        timings.append(result[-1])
    with profile() as prof:
        func()
    return result, statistics.median(timings), prof["peak_ram"]


def _matched_distances(first, second):
    """Відстані між оптимально зіставленими парами (угорський алгоритм)."""
    first = np.asarray(first, dtype=np.float64)
    second = np.asarray(second, dtype=np.float64)
    cost = cdist(first, second)
    rows, cols = linear_sum_assignment(cost)
    return cost[rows, cols]


def centroid_error(centroids_a, centroids_b):
    """Середня евклідова відстань між центроїдами в RGB (0..255).

    Центроїди зіставляються задачею про мінімальне призначення
    (``scipy.optimize.linear_sum_assignment``), а не покомпонентним
    сортуванням, тому порядок кластерів у двох результатах не впливає
    на похибку. Для однакових наборів повертає 0.
    """
    return float(np.mean(_matched_distances(centroids_a, centroids_b)))


def _rgb_to_lab(centroids):
    rgb = np.clip(np.asarray(centroids, dtype=np.float64), 0, 255) / 255.0
    return rgb2lab(rgb.reshape(1, -1, 3)).reshape(-1, 3)


def delta_e_error(centroids_a, centroids_b):
    """Середня перцептивна різниця ΔE (CIE76) між центроїдами у CIELAB.

    Зіставлення центроїдів виконується вже у просторі Lab. Якщо
    scikit-image не встановлено, повертає NaN (інтерфейс показує «n/a»).
    """
    if rgb2lab is None:
        return float("nan")
    lab_a = _rgb_to_lab(centroids_a)
    lab_b = _rgb_to_lab(centroids_b)
    return float(np.mean(_matched_distances(lab_a, lab_b)))
