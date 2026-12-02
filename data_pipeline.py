"""Завантаження та попередня обробка зображень (шар даних).

Клас ImageDataLoader читає зображення JPEG/PNG/BMP, переводить їх у
простір RGB, масштабує до уніфікованої роздільної здатності та формує
матрицю пікселів форми (N, 3). Для каталогів передбачено генератор, що
віддає зображення по одному, тому весь набір ніколи не завантажується
в пам'ять одночасно.
"""

import logging
import os

import numpy as np
from PIL import Image, UnidentifiedImageError

import config

logger = logging.getLogger(__name__)


class ImageDataLoader:
    """Завантажувач та препроцесор зображень."""

    def __init__(self, target_resolution=config.TARGET_RESOLUTION):
        self.target_resolution = tuple(target_resolution)

    def load_and_preprocess(self, source):
        """Завантажує одне зображення і повертає (PIL.Image, ndarray (N, 3)).

        ``source`` - шлях до файлу або файлоподібний об'єкт (наприклад,
        файл, завантажений через веб-інтерфейс). Зображення переводиться
        в RGB і масштабується до ``target_resolution``.
        """
        with Image.open(source) as opened:
            image = opened.convert("RGB")
        image = image.resize(self.target_resolution, Image.Resampling.BILINEAR)
        pixels = np.asarray(image, dtype=np.uint8).reshape(-1, 3)
        return image, pixels

    def load_directory_generator(self, directory):
        """Потоково обходить каталог і віддає (ім'я, (зображення, пікселі)).

        Некоректні ситуації не призводять до аварійного завершення:
        неіснуючий або порожній каталог, файли непідтримуваних форматів
        і пошкоджені зображення пропускаються з діагностичним
        повідомленням, а обробка решти файлів триває.
        """
        if not os.path.isdir(directory):
            logger.warning("Каталог не знайдено: %s", directory)
            return

        names = sorted(os.listdir(directory))
        found = False
        for name in names:
            path = os.path.join(directory, name)
            if not os.path.isfile(path):
                continue
            extension = os.path.splitext(name)[1].lower()
            if extension not in config.SUPPORTED_EXTENSIONS:
                logger.warning("Непідтримуваний формат, файл пропущено: %s",
                               name)
                continue
            try:
                item = self.load_and_preprocess(path)
            except (UnidentifiedImageError, OSError, ValueError) as exc:
                logger.warning("Пошкоджене зображення %s пропущено: %s",
                               name, exc)
                continue
            found = True
            yield name, item

        if not found:
            logger.warning("У каталозі немає придатних зображень: %s",
                           directory)
