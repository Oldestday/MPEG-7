"""Модульні тести ядра системи (pytest).

Вісім тестів відповідають таблиці 4.1 кваліфікаційної роботи.
"""

import numpy as np
import pytest
from PIL import Image

import config
import profiling
from core_engine import (BaselineDCDExtractor, BaseCLDExtractor,
                         BaseSCDExtractor, OptimizedCLDExtractor,
                         OptimizedDCDExtractor, OptimizedSCDExtractor)
from data_pipeline import ImageDataLoader

CLUSTERS = 3


@pytest.fixture(scope="module")
def sample():
    """Синтетичне зображення з чотирма кольоровими смугами та шумом."""
    rng = np.random.default_rng(0)
    bands = np.array([[200, 60, 60], [60, 200, 60],
                      [60, 60, 200], [220, 220, 80]], dtype=np.float64)
    array = np.repeat(bands, 16, axis=0)[:, None, :].repeat(64, axis=1)
    array = np.clip(array + rng.normal(0, 8, array.shape), 0, 255)
    image = Image.fromarray(array.astype(np.uint8), "RGB")
    pixels = np.asarray(image).reshape(-1, 3)
    return image, pixels


def test_loader_shape(tmp_path):
    for index in range(2):
        Image.new("RGB", (100 + index * 20, 80), (10, 120, 200)).save(
            tmp_path / ("img%d.png" % index))
    loader = ImageDataLoader()
    items = list(loader.load_directory_generator(str(tmp_path)))
    assert len(items) == 2
    name, (image, pixels) = items[0]
    width, height = config.TARGET_RESOLUTION
    assert pixels.shape == (width * height, 3)
    assert image.size == config.TARGET_RESOLUTION


def test_dcd_baseline_cluster_count(sample):
    _, pixels = sample
    centroids, weights, elapsed = BaselineDCDExtractor(
        CLUSTERS).extract_descriptor(pixels)
    assert centroids.shape == (CLUSTERS, 3)
    assert len(weights) == CLUSTERS
    assert weights.sum() == pytest.approx(1.0)
    assert elapsed > 0


def test_dcd_opt_shape_matches_baseline(sample):
    _, pixels = sample
    base = BaselineDCDExtractor(CLUSTERS).extract_descriptor(pixels)
    opt = OptimizedDCDExtractor(CLUSTERS).extract_descriptor(pixels)
    assert opt[0].shape == base[0].shape
    assert opt[1].shape == base[1].shape


def test_centroid_error_zero_for_identical(sample):
    _, pixels = sample
    centroids = BaselineDCDExtractor(CLUSTERS).extract_descriptor(pixels)[0]
    assert profiling.centroid_error(centroids, centroids) == 0
    # порядок кластерів не впливає на похибку (угорське зіставлення)
    assert profiling.centroid_error(centroids, centroids[::-1]) == \
        pytest.approx(0.0)


def test_centroid_error_nonnegative(sample):
    _, pixels = sample
    base = BaselineDCDExtractor(CLUSTERS).extract_descriptor(pixels)[0]
    opt = OptimizedDCDExtractor(CLUSTERS).extract_descriptor(pixels)[0]
    assert profiling.centroid_error(base, opt) >= 0


def test_cld_baseline_vs_optimized_shape(sample):
    image, pixels = sample
    base, _ = BaseCLDExtractor().extract_descriptor(pixels, image)
    opt, _ = OptimizedCLDExtractor().extract_descriptor(pixels, image)
    assert base.shape == opt.shape == (config.CLD_COEFFS ** 2,)
    assert opt.reshape(config.CLD_COEFFS, config.CLD_COEFFS).shape == (3, 3)


def test_scd_normalized(sample):
    _, pixels = sample
    histogram, _ = OptimizedSCDExtractor().extract_descriptor(pixels)
    assert histogram.size == int(np.prod(config.SCD_BINS))
    assert histogram.sum() == pytest.approx(1.0)
    assert (histogram >= 0).all()


def test_scd_baseline_matches_optimized_sum(sample):
    _, pixels = sample
    base, _ = BaseSCDExtractor().extract_descriptor(pixels)
    opt, _ = OptimizedSCDExtractor().extract_descriptor(pixels)
    assert base.sum() == pytest.approx(opt.sum())
    assert base.size == opt.size
