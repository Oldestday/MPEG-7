# Інструкція з використання

Програмний комплекс для вилучення, оптимізації та порівняння колірних дескрипторів MPEG-7 (DCD, CLD, SCD).

## 1. Вимоги

- Python 3.10 або новіший, pip.
- Windows, Linux або macOS.
- Близько 500 МБ вільного місця для віртуального середовища із залежностями.
- Мережа потрібна лише для `pip install`; сама програма працює локально й нічого не завантажує.

## 2. Встановлення

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows
source .venv/bin/activate       # Linux / macOS
pip install -r requirements.txt
```

Перевірка установки:

```bash
pytest -q
```

Очікуваний результат: `8 passed`.

## 3. Веб-застосунок

```bash
streamlit run app.py
```

1. Відкрийте `http://localhost:8501` (браузер зазвичай відкривається сам).
2. На бічній панелі **Configuration** оберіть дескриптор: DCD, CLD або SCD.
3. Перетягніть у поле **Upload images to profile...** одне чи кілька зображень (JPG, JPEG, PNG, BMP).
4. Для кожного зображення відобразяться три колонки:
   - **Input** - вхідне зображення;
   - базова реалізація (Standard K-Means / Naive 2D-DCT / Python loop);
   - оптимізована реалізація (Optimized Mini-Batch / Vectorized 2D-DCT / np.histogramdd).
5. У колонках показано **Time** (час) і **RAM** (пік пам'яті). Під оптимізованою версією - зміна відносно базової: від'ємне значення означає виграш (зелений колір).
6. Для DCD під колонками відображається палітра домінантних кольорів із відсотками внеску, відсортована за спаданням. Для CLD і SCD - стовпчаста діаграма значень дескриптора.
7. Кнопка **Export … as MPEG-7 XML** зберігає дескриптор у XML.

Час у веб-застосунку - медіана кількох прогонів (див. `DEFAULT_REPEATS` у `config.py`), тому окремі значення можуть трохи відрізнятися від запуску до запуску.

## 4. Пакетний бенчмаркінг

```bash
python benchmark_suite.py --dataset ./dataset --samples 50 --clusters 5
```

| Параметр | Опис | За замовчуванням |
|----------|------|------------------|
| `--dataset` | каталог із зображеннями (обов'язково) | — |
| `--samples` | максимальна кількість зображень | 50 |
| `--clusters` | кількість кластерів DCD | 5 |
| `--repeats` | кількість повторів вимірювання часу, береться медіана | 3 |
| `--no-charts` | лише текстовий звіт, без PNG | вимкнено |

Що робить програма для кожного зображення:

1. Завантажує зображення і масштабує до `TARGET_RESOLUTION` (за замовчуванням 64×64).
2. Для DCD, CLD і SCD послідовно запускає базову й оптимізовану версії, вимірює час і пік пам'яті.
3. Для DCD обчислює похибку положення центроїдів (RGB та ΔE у CIELAB).

Результат: текстовий звіт у консолі та файл `mpeg7_optimization_report.png` (чотири панелі: час DCD, пам'ять DCD, прискорення за дескрипторами, компроміс «час-похибка»).

Відсоток виграшу рахується за середніми значеннями: `(1 - середнє_опт / середнє_база) * 100`.

Код завершення: `0` - оброблено хоча б одне зображення, `1` - жодного (наприклад, невірний шлях).

### Демонстраційні зображення

Якщо власних зображень немає:

```bash
python generate_demo_dataset.py --output ./dataset --count 20
```

Створюються 20 синтетичних PNG (128-256 пікселів) з різними палітрами та шумом; з однаковим `--seed` набір завжди той самий. Це лише заміна для швидкої перевірки, для наукових висновків потрібні реальні зображення.

## 5. Налаштування (`config.py`)

| Параметр | Значення за замовчуванням | Призначення |
|----------|---------------------------|-------------|
| `TARGET_RESOLUTION` | `(64, 64)` | роздільна здатність після масштабування |
| `TARGET_CLUSTERS` | `5` | кількість домінантних кольорів (K) |
| `KMEANS_N_INIT` | `10` | ініціалізації базового K-means |
| `BATCH_SIZE` | `256` | розмір пакета MiniBatch K-means |
| `RANDOM_STATE` | `42` | зерно для відтворюваності |
| `CLD_GRID` | `8` | сітка блоків CLD (8×8) |
| `CLD_COEFFS` | `3` | беруться коефіцієнти 3×3 (9 значень) |
| `SCD_BINS` | `(16, 4, 4)` | біни гістограми HSV (256) |
| `DEFAULT_SAMPLES` | `50` | максимум зображень у бенчмарку |
| `DEFAULT_REPEATS` | `3` | повтори вимірювання часу |

## 6. Використання як бібліотеки

```python
from data_pipeline import ImageDataLoader
from core_engine import (BaselineDCDExtractor, OptimizedDCDExtractor,
                         OptimizedCLDExtractor, OptimizedSCDExtractor)
import mpeg7_export, profiling

image, pixels = ImageDataLoader().load_and_preprocess("photo.jpg")

# DCD: (центроїди (K, 3), ваги (K,), час, с)
centroids, weights, seconds = OptimizedDCDExtractor(5).extract_descriptor(pixels)

# CLD і SCD: (вектор, час, с)
cld, _ = OptimizedCLDExtractor().extract_descriptor(pixels, image)
scd, _ = OptimizedSCDExtractor().extract_descriptor(pixels)

xml_text = mpeg7_export.dcd_to_xml(centroids, weights)

base_centroids = BaselineDCDExtractor(5).extract_descriptor(pixels)[0]
print(profiling.centroid_error(base_centroids, centroids))
print(profiling.delta_e_error(base_centroids, centroids))
```

Для CLD другий аргумент `extract_descriptor` - зображення PIL (його повертає `load_and_preprocess`), для DCD і SCD достатньо матриці пікселів.

## 7. Додавання нового дескриптора

Створіть пару класів у `core_engine.py` з однаковою сигнатурою `extract_descriptor`, що повертає результат із часом виконання останнім елементом, і підключіть їх у `ProfilingSuite.__init__` (`benchmark_suite.py`). Наявні компоненти змінювати не потрібно.

## 8. Тести

```bash
pytest -q
```

Вісім тестів у `tests/test_core.py` перевіряють завантажувач, DCD (кількість центроїдів, суму ваг, збіг форм базової й оптимізованої версій), метрику похибки центроїдів, CLD (збіг розмірностей) та SCD (нормованість, збіг сум).

## 9. Типові проблеми

| Симптом | Причина / рішення |
|---------|-------------------|
| `ModuleNotFoundError: No module named ...` | Не активовано `.venv` або не виконано `pip install -r requirements.txt` |
| `streamlit: command not found` | Запустіть `python -m streamlit run app.py` |
| ΔE виводиться як `nan` | Не встановлено `scikit-image` |
| `Каталог не знайдено` | Невірний шлях у `--dataset`; перевірте його |
| `Непідтримуваний формат` / `Пошкоджене зображення` | Такі файли пропускаються, обробка решти триває |
| У PowerShell не активується `.venv` | `Set-ExecutionPolicy -Scope Process RemoteSigned` |
| Порт 8501 зайнятий | `streamlit run app.py --server.port 8502` |
| Часи сильно «стрибають» | Закрийте важкі програми, збільште `--repeats` |

## 10. Відомі обмеження

- CLD і SCD реалізовано в спрощеному вигляді (див. розділ «Спрощення та обмеження» у `README.md`).
- Експортований XML не перевірявся проти повної XSD-схеми стандарту.
- Абсолютні значення часу залежать від апаратури; порівнюйте відносні величини.
