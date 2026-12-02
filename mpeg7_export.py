"""Експорт дескрипторів у XML-розмітку, узгоджену зі стандартом MPEG-7.

Кожна функція повертає рядок із готовим XML-документом:

* ``dcd_to_xml``  - DominantColorDescriptor (елементи Percentage та
  ColorValueIndex для кожного домінантного кольору);
* ``cld_to_xml``  - ColorLayoutDescriptor (DCT-коефіцієнти яскравості);
* ``scd_to_xml``  - ScalableColorDescriptor (коефіцієнти гістограми).

Розмітка відтворює структуру та назви елементів MPEG-7, але не
перевіряється проти повної XSD-схеми ISO/IEC 15938-3.
"""

import xml.etree.ElementTree as ET

MPEG7_NAMESPACE = "urn:mpeg:mpeg7:schema:2001"


def _document(descriptor):
    """Загортає дескриптор у кореневий елемент Mpeg7 і серіалізує його."""
    root = ET.Element("Mpeg7", {"xmlns": MPEG7_NAMESPACE})
    description = ET.SubElement(root, "Description")
    content = ET.SubElement(description, "MultimediaContent")
    image = ET.SubElement(content, "Image")
    visual = ET.SubElement(image, "VisualDescriptor")
    visual.append(descriptor)
    ET.indent(root, space="  ")
    body = ET.tostring(root, encoding="unicode")
    return '<?xml version="1.0" encoding="UTF-8"?>\n' + body + "\n"


def dcd_to_xml(centroids, weights):
    """DCD -> XML: ``centroids`` (K, 3) в RGB 0..255, ``weights`` (K,)."""
    descriptor = ET.Element("DominantColorDescriptor")
    ET.SubElement(descriptor, "ColorSpace").text = "RGB"
    for color, weight in zip(centroids, weights):
        value = ET.SubElement(descriptor, "Value")
        percentage = float(weight) * 100
        ET.SubElement(value, "Percentage").text = "%.2f" % percentage
        index = ", ".join(str(int(round(min(max(c, 0), 255)))) for c in color)
        ET.SubElement(value, "ColorValueIndex").text = index
    return _document(descriptor)


def cld_to_xml(vector):
    """CLD -> XML: ``vector`` - DCT-коефіцієнти яскравості."""
    descriptor = ET.Element("ColorLayoutDescriptor")
    ET.SubElement(descriptor, "YACCoeff").text = " ".join(
        "%.4f" % float(c) for c in vector)
    return _document(descriptor)


def scd_to_xml(histogram):
    """SCD -> XML: ``histogram`` - нормована гістограма HSV."""
    descriptor = ET.Element("ScalableColorDescriptor",
                            {"numOfBitplanesDiscarded": "0",
                             "numOfCoeff": str(len(histogram))})
    ET.SubElement(descriptor, "Coeff").text = " ".join(
        "%.6f" % float(c) for c in histogram)
    return _document(descriptor)
