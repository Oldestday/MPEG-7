"""Інтерактивний веб-застосунок (презентаційний шар) на основі Streamlit.

Запуск::

    streamlit run app.py

Користувач обирає тип дескриптора на бічній панелі та завантажує одне чи
кілька зображень. Для кожного зображення застосунок запускає базову й
оптимізовану реалізацію обраного дескриптора і показує результати поряд
(«порівняння поряд»): час, пік пам'яті, відсоток виграшу, а для DCD -
палітру домінантних кольорів. Під кожним результатом доступний експорт
дескриптора у XML стандарту MPEG-7.
"""

import io
import os

import streamlit as st
from PIL import Image

import config
import mpeg7_export
import profiling
from core_engine import (BaselineDCDExtractor, BaseCLDExtractor,
                         BaseSCDExtractor, OptimizedCLDExtractor,
                         OptimizedDCDExtractor, OptimizedSCDExtractor)
from data_pipeline import ImageDataLoader

# Підпис у бічній панелі -> ключ дескриптора.
DESCRIPTORS = {
    "DCD (Dominant Color)": "dcd",
    "CLD (Color Layout)": "cld",
    "SCD (Scalable Color)": "scd",
}

# Заголовки колонок «базова / оптимізована» для кожного дескриптора.
TITLES = {
    "dcd": ("Standard K-Means", "Optimized Mini-Batch"),
    "cld": ("Naive 2D-DCT", "Vectorized 2D-DCT"),
    "scd": ("Python loop", "np.histogramdd"),
}

UPLOAD_TYPES = [ext.lstrip(".") for ext in config.SUPPORTED_EXTENSIONS]


def build_extractors(kind):
    """Пара (базовий, оптимізований) екстрактор для обраного дескриптора."""
    if kind == "dcd":
        return BaselineDCDExtractor(), OptimizedDCDExtractor()
    if kind == "cld":
        return BaseCLDExtractor(), OptimizedCLDExtractor()
    return BaseSCDExtractor(), OptimizedSCDExtractor()


def run_comparison(kind, pixels, image, repeats=config.DEFAULT_REPEATS):
    """Запускає обидві реалізації і повертає їх результати та заміри.

    Повертає два словники з ключами ``output`` (результат екстрактора без
    часу), ``time`` (с) і ``ram`` (МБ): для базової та оптимізованої версій.
    """
    base, optimized = build_extractors(kind)
    args = (pixels, image) if kind == "cld" else (pixels,)
    runs = []
    for extractor in (base, optimized):
        result, seconds, peak = profiling.measure(
            lambda extractor=extractor: extractor.extract_descriptor(*args),
            repeats)
        runs.append({"output": result[:-1], "time": seconds, "ram": peak})
    return runs[0], runs[1]


def format_time(seconds):
    """Час у секундах; дуже короткі інтервали - у мікросекундах."""
    if seconds >= 0.001:
        return "%.4f s" % seconds
    return "%.1f µs" % (seconds * 1e6)


def gain_percent(baseline, optimized):
    """Відсоток виграшу оптимізованої версії відносно базової."""
    if not baseline:
        return 0.0
    return (1.0 - optimized / baseline) * 100.0


def palette_html(centroids, weights):
    """HTML-палітра домінантних кольорів, відсортована за спаданням внеску."""
    cells = []
    for index in sorted(range(len(weights)), key=lambda i: -weights[i]):
        red, green, blue = (int(round(min(max(c, 0), 255)))
                            for c in centroids[index])
        cells.append(
            '<div style="display:inline-block;text-align:center;'
            'margin-right:6px">'
            '<div style="width:56px;height:56px;border-radius:4px;'
            'background:rgb(%d,%d,%d)"></div>'
            '<small>%.0f%%</small></div>'
            % (red, green, blue, weights[index] * 100))
    return "".join(cells)


def to_xml(kind, output):
    """Серіалізує результат екстрактора у MPEG-7 XML."""
    if kind == "dcd":
        return mpeg7_export.dcd_to_xml(output[0], output[1])
    if kind == "cld":
        return mpeg7_export.cld_to_xml(output[0])
    return mpeg7_export.scd_to_xml(output[0])


def render_run(kind, run, other, title, key, stem, is_optimized):
    """Малює одну колонку результату (метрики, візуалізація, експорт)."""
    st.subheader(title)
    time_delta = ram_delta = None
    if is_optimized:
        time_delta = "%+.1f%%" % -gain_percent(other["time"], run["time"])
        ram_delta = "%+.1f%%" % -gain_percent(other["ram"], run["ram"])
    left, right = st.columns(2)
    with left:
        st.metric("Time", format_time(run["time"]), delta=time_delta,
                  delta_color="inverse")
    with right:
        st.metric("RAM", "%.3f MB" % run["ram"], delta=ram_delta,
                  delta_color="inverse")

    output = run["output"]
    if kind == "dcd":
        st.markdown(palette_html(output[0], output[1]),
                    unsafe_allow_html=True)
    else:
        st.bar_chart(list(output[0]))
    st.download_button(
        "Export %s as MPEG-7 XML" % kind.upper(),
        data=to_xml(kind, output),
        file_name="%s_%s_%s.xml" % (stem, kind, "opt" if is_optimized
                                    else "base"),
        mime="application/xml",
        key=key)


def process_upload(kind, index, uploaded, loader):
    """Обробляє одне завантажене зображення і виводить порівняння."""
    data = uploaded.getvalue()
    try:
        image, pixels = loader.load_and_preprocess(io.BytesIO(data))
        original = Image.open(io.BytesIO(data)).convert("RGB")
    except Exception as exc:  # пошкоджений файл не зупиняє застосунок
        st.error("Cannot read %s: %s" % (uploaded.name, exc))
        return

    base_run, opt_run = run_comparison(kind, pixels, image)
    stem = os.path.splitext(uploaded.name)[0]
    title_base, title_opt = TITLES[kind]
    col_input, col_base, col_opt = st.columns(3)
    with col_input:
        st.subheader("Input")
        st.image(original, caption=uploaded.name)
    with col_base:
        render_run(kind, base_run, opt_run, title_base,
                   "%s-%d-base" % (kind, index), stem, False)
    with col_opt:
        render_run(kind, opt_run, base_run, title_opt,
                   "%s-%d-opt" % (kind, index), stem, True)
    st.divider()


def main():
    st.set_page_config(page_title="MPEG-7 Profiling Framework",
                       page_icon="⚙️", layout="wide")
    st.title("⚙️ MPEG-7 Profiling Framework")
    st.caption("Resource Optimization & Algorithm Benchmarking")

    st.sidebar.header("Configuration")
    choice = st.sidebar.radio("Descriptor", list(DESCRIPTORS))
    st.sidebar.caption(
        "This framework compares standard vs optimized implementations.")
    kind = DESCRIPTORS[choice]

    uploads = st.file_uploader("Upload images to profile...",
                               type=UPLOAD_TYPES, accept_multiple_files=True)
    if not uploads:
        st.info("Upload one or more images to start profiling.")
        return

    loader = ImageDataLoader()
    for index, uploaded in enumerate(uploads):
        process_upload(kind, index, uploaded, loader)


if __name__ == "__main__":
    main()
