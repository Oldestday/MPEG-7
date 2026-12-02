"""Ядро системи: базові та оптимізовані екстрактори дескрипторів MPEG-7.

Для кожного з трьох колірних дескрипторів реалізовано пару версій:

=========  ==============================  ==============================
Дескриптор  Базова (еталонна) версія        Оптимізована версія
=========  ==============================  ==============================
DCD        класичний K-means (n_init=10)   MiniBatch K-means
CLD        наївне 2D-DCT за визначенням    векторизоване 2D-DCT (SciPy)
SCD        поелементний цикл Python        np.histogramdd (C-рівень)
=========  ==============================  ==============================

Усі екстрактори одного дескриптора мають однакову сигнатуру
``extract_descriptor`` і повертають результат разом із часом виконання
в секундах, тому підсистема бенчмаркінгу працює з ними поліморфно
(шаблон «Стратегія»).
"""

import colorsys
import math
import time
import warnings
from abc import ABC, abstractmethod

import numpy as np
from PIL import Image
from sklearn.cluster import KMeans, MiniBatchKMeans
from sklearn.exceptions import ConvergenceWarning

import config

try:  # SciPy: оптимізований C-бекенд дискретного косинусного перетворення
    from scipy.fftpack import dct
except ImportError:  # pragma: no cover - у нових версіях SciPy
    from scipy.fft import dct

# Вагові коефіцієнти перетворення RGB -> яскравість Y (ITU-R BT.601).
LUMA_WEIGHTS = (0.299, 0.587, 0.114)


# ---------------------------------------------------------------------------
# DCD - дескриптор домінантних кольорів
# ---------------------------------------------------------------------------
class BaseDCDExtractor(ABC):
    """Абстрактний базовий клас екстракторів DCD (інтерфейс «Стратегії»)."""

    def __init__(self, target_clusters=config.TARGET_CLUSTERS):
        self.target_clusters = int(target_clusters)

    @abstractmethod
    def extract_descriptor(self, pixel_data):
        """Повертає кортеж (centroids, weights, execution_time).

        centroids - масив форми (K, 3) з RGB-координатами домінантних
        кольорів, weights - вектор їх відносних внесків (сума дорівнює 1),
        execution_time - час кластеризації в секундах.
        """

    def _weights_from_labels(self, labels):
        """Відносні внески кластерів за мітками пікселів."""
        counts = np.bincount(labels, minlength=self.target_clusters)
        return counts / len(labels)


class BaselineDCDExtractor(BaseDCDExtractor):
    """Еталонний DCD: повний K-means із кількома ініціалізаціями."""

    def __init__(self, target_clusters=config.TARGET_CLUSTERS,
                 n_init=config.KMEANS_N_INIT):
        super().__init__(target_clusters)
        self.n_init = n_init

    def extract_descriptor(self, pixel_data):
        start = time.perf_counter()
        model = KMeans(n_clusters=self.target_clusters, n_init=self.n_init,
                       random_state=config.RANDOM_STATE)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", ConvergenceWarning)
            model.fit(pixel_data)
        elapsed = time.perf_counter() - start
        weights = self._weights_from_labels(model.labels_)
        return model.cluster_centers_, weights, elapsed


class OptimizedDCDExtractor(BaseDCDExtractor):
    """Оптимізований DCD: MiniBatch K-means замість повного K-means.

    На кожній ітерації алгоритм оновлює центроїди за невеликим
    випадковим пакетом пікселів, тому вартість ітерації падає з O(N*K)
    до O(b*K), де b - розмір пакета, b << N.
    """

    def __init__(self, target_clusters=config.TARGET_CLUSTERS,
                 batch_size=config.BATCH_SIZE):
        super().__init__(target_clusters)
        self.batch_size = batch_size

    def extract_descriptor(self, pixel_data):
        start = time.perf_counter()
        model = MiniBatchKMeans(n_clusters=self.target_clusters,
                                batch_size=self.batch_size,
                                n_init="auto",
                                random_state=config.RANDOM_STATE)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", ConvergenceWarning)
            model.fit(pixel_data)
        elapsed = time.perf_counter() - start
        weights = self._weights_from_labels(model.labels_)
        return model.cluster_centers_, weights, elapsed


# ---------------------------------------------------------------------------
# CLD - дескриптор розташування кольорів
# ---------------------------------------------------------------------------
class BaseCLDExtractor:
    """Еталонний CLD: усереднення блоків циклами та наївне 2D-DCT.

    Зображення ділиться на сітку ``grid_size x grid_size`` блоків, колір
    кожного блоку усереднюється вкладеними циклами Python, після чого
    двовимірне DCT обчислюється безпосередньо за визначенням (чотири
    вкладені цикли). З матриці коефіцієнтів беруться верхні
    ``coeffs x coeffs`` низькочастотних значень.

    Реалізація навмисно наївна: усі обчислення виконуються поелементно
    (доступ до окремих елементів масиву NumPy й скалярні виклики
    ``np.cos`` у циклах), без векторизації. Це «показово повільний
    еталон», з яким порівнюється оптимізована версія.
    """

    def __init__(self, grid_size=config.CLD_GRID, coeffs=config.CLD_COEFFS):
        self.grid_size = int(grid_size)
        self.coeffs = int(coeffs)

    def _block_luma(self, image):
        """Матриця яскравості Y усередненого кольору кожного блоку."""
        array = np.asarray(image.convert("RGB"), dtype=np.float64)
        height, width = array.shape[:2]
        block_h = height // self.grid_size
        block_w = width // self.grid_size
        area = block_w * block_h
        wr, wg, wb = LUMA_WEIGHTS
        luma = np.zeros((self.grid_size, self.grid_size))
        for by in range(self.grid_size):
            for bx in range(self.grid_size):
                sum_r = sum_g = sum_b = 0.0
                for y in range(by * block_h, (by + 1) * block_h):
                    for x in range(bx * block_w, (bx + 1) * block_w):
                        sum_r += array[y, x, 0]
                        sum_g += array[y, x, 1]
                        sum_b += array[y, x, 2]
                luma[by, bx] = (wr * sum_r + wg * sum_g + wb * sum_b) / area
        return luma

    def _naive_2d_dct(self, block):
        """Ортонормоване 2D-DCT-II за визначенням (O(N^4)).

        C(u, v) = a(u) a(v) * sum_x sum_y f(x, y) *
                  cos((2x+1) u pi / 2N) * cos((2y+1) v pi / 2N)
        """
        n = block.shape[0]
        result = np.zeros((n, n))
        for u in range(n):
            alpha_u = math.sqrt(1.0 / n) if u == 0 else math.sqrt(2.0 / n)
            for v in range(n):
                alpha_v = math.sqrt(1.0 / n) if v == 0 else math.sqrt(2.0 / n)
                total = 0.0
                for x in range(n):
                    for y in range(n):
                        total += (block[x, y]
                                  * np.cos((2 * x + 1) * u * np.pi / (2 * n))
                                  * np.cos((2 * y + 1) * v * np.pi / (2 * n)))
                result[u, v] = alpha_u * alpha_v * total
        return result

    def extract_descriptor(self, pixel_data, image):
        """Повертає (вектор із coeffs*coeffs DCT-коефіцієнтів, час, с).

        ``pixel_data`` не використовується CLD і збережений лише для
        єдиного контракту екстракторів; працюємо із самим зображенням.
        """
        start = time.perf_counter()
        coefficients = self._naive_2d_dct(self._block_luma(image))
        vector = coefficients[:self.coeffs, :self.coeffs].ravel()
        return vector, time.perf_counter() - start


class OptimizedCLDExtractor:
    """Оптимізований CLD: ресемплінг Pillow + векторизоване DCT (SciPy).

    Замість ручного усереднення зображення масштабується до сітки
    ``grid_size x grid_size`` фільтром BOX (це точне усереднення блоків,
    виконане в C-коді Pillow), а перетворення в яскравість Y і двовимірне
    DCT виконуються без жодного циклу Python.
    """

    def __init__(self, grid_size=config.CLD_GRID, coeffs=config.CLD_COEFFS):
        self.grid_size = int(grid_size)
        self.coeffs = int(coeffs)

    def _vectorized_2d_dct(self, block):
        """Ортонормоване 2D-DCT-II через C-бекенд SciPy (по осях 0 і 1)."""
        return dct(dct(block, axis=0, norm="ortho"), axis=1, norm="ortho")

    def extract_descriptor(self, pixel_data, image):
        """Повертає (вектор із coeffs*coeffs DCT-коефіцієнтів, час, с)."""
        start = time.perf_counter()
        small = image.convert("RGB").resize(
            (self.grid_size, self.grid_size), Image.Resampling.BOX)
        luma = np.asarray(small, dtype=np.float64) @ np.array(LUMA_WEIGHTS)
        coefficients = self._vectorized_2d_dct(luma)
        vector = coefficients[:self.coeffs, :self.coeffs].ravel()
        return vector, time.perf_counter() - start


# ---------------------------------------------------------------------------
# SCD - масштабований колірний дескриптор
# ---------------------------------------------------------------------------
def _rgb_to_hsv(rgb):
    """Векторизоване RGB (0..255) -> HSV (0..1); формули як у colorsys."""
    rgb = np.asarray(rgb, dtype=np.float64) / 255.0
    r, g, b = rgb[:, 0], rgb[:, 1], rgb[:, 2]
    maxc = rgb.max(axis=1)
    delta = maxc - rgb.min(axis=1)
    safe_delta = np.where(delta > 0, delta, 1.0)
    saturation = np.divide(delta, maxc, out=np.zeros_like(maxc),
                           where=maxc > 0)
    rc = (maxc - r) / safe_delta
    gc = (maxc - g) / safe_delta
    bc = (maxc - b) / safe_delta
    hue = np.where(r == maxc, bc - gc,
                   np.where(g == maxc, 2.0 + rc - bc, 4.0 + gc - rc))
    hue = np.where(delta > 0, (hue / 6.0) % 1.0, 0.0)
    return np.stack([hue, saturation, maxc], axis=1)


def _normalize(histogram):
    """Нормування гістограми діленням на суму (порожню лишає нульовою)."""
    total = histogram.sum()
    if total > 0:
        return histogram / total
    return histogram


class BaseSCDExtractor:
    """Еталонний SCD: гістограма HSV, накопичена циклом по пікселях.

    Реалізація навмисно наївна: кожен піксель обробляється окремо
    (поелементний доступ до масиву NumPy, скалярне перетворення в HSV
    через ``colorsys``, інкремент одного біна) без векторизації.
    """

    def __init__(self, bins=config.SCD_BINS):
        self.bins = tuple(bins)

    def extract_descriptor(self, pixel_data):
        """Повертає (нормована плоска гістограма HSV, час, с)."""
        start = time.perf_counter()
        bins_h, bins_s, bins_v = self.bins
        counts = np.zeros(self.bins, dtype=np.float64)
        for pixel in np.asarray(pixel_data):
            h, s, v = colorsys.rgb_to_hsv(
                pixel[0] / 255.0, pixel[1] / 255.0, pixel[2] / 255.0)
            index_h = min(int(h * bins_h), bins_h - 1)
            index_s = min(int(s * bins_s), bins_s - 1)
            index_v = min(int(v * bins_v), bins_v - 1)
            counts[index_h, index_s, index_v] += 1
        histogram = _normalize(counts.ravel())
        return histogram, time.perf_counter() - start


class OptimizedSCDExtractor:
    """Оптимізований SCD: усю гістограму рахує один виклик np.histogramdd."""

    def __init__(self, bins=config.SCD_BINS):
        self.bins = tuple(bins)

    def extract_descriptor(self, pixel_data):
        """Повертає (нормована плоска гістограма HSV, час, с)."""
        start = time.perf_counter()
        hsv = _rgb_to_hsv(pixel_data)
        counts, _ = np.histogramdd(hsv, bins=self.bins,
                                   range=((0.0, 1.0),) * 3)
        histogram = _normalize(counts.ravel())
        return histogram, time.perf_counter() - start
