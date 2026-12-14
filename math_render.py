"""Typeset math rendering for the GUI math panel.

Equation LaTeX strings produced by :mod:`math_explanations` are rendered to
small raster images with matplotlib's mathtext engine and embedded into the
panel's ``QTextDocument``. Rendering is cached and kept off the animation hot
path: images are only produced when the formula text or theme colour changes.

Everything degrades gracefully -- if matplotlib is missing or a string fails to
parse, the caller falls back to the plaintext view.
"""

from __future__ import annotations

import html as _html
from typing import Any

from PyQt6.QtGui import QImage

try:  # matplotlib is already a project dependency (visualizer), but stay defensive.
    import matplotlib

    matplotlib.use("Agg", force=False)
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    _MPL_AVAILABLE = True
except Exception:  # pragma: no cover - exercised only without matplotlib.
    _MPL_AVAILABLE = False


def rendering_available() -> bool:
    return _MPL_AVAILABLE


# Cache keyed by (latex, hex_colour, dpi) -> QImage. Bounded so a long session
# browsing every mode cannot grow it without limit.
_CACHE: dict[tuple[str, str, int], QImage | None] = {}
_CACHE_LIMIT = 512


def _hex(color: Any) -> str:
    """Normalise a colour-ish value to a ``#rrggbb`` string."""

    if color is None:
        return "#000000"
    name = getattr(color, "name", None)
    if callable(name):  # QColor
        return color.name()
    return str(color)


def render_latex_to_qimage(latex: str, color: Any = "#000000", dpi: int = 150) -> QImage | None:
    """Render a single LaTeX math string to a transparent-background QImage.

    Returns ``None`` if rendering is unavailable or the string fails to parse.
    """

    if not _MPL_AVAILABLE:
        return None

    key = (latex, _hex(color), int(dpi))
    if key in _CACHE:
        return _CACHE[key]

    image = _render_uncached(latex, _hex(color), int(dpi))

    if len(_CACHE) >= _CACHE_LIMIT:
        _CACHE.clear()
    _CACHE[key] = image
    return image


def _render_uncached(latex: str, color: str, dpi: int) -> QImage | None:
    import io

    try:
        fig = Figure()
        fig.patch.set_alpha(0.0)
        fig.text(0.0, 0.0, f"${latex}$", fontsize=13, color=color)
        canvas = FigureCanvasAgg(fig)
        buffer = io.BytesIO()
        # bbox_inches='tight' crops to the glyph extent (including descenders),
        # so no manual bounding-box math and nothing gets clipped.
        fig.savefig(
            buffer,
            format="png",
            dpi=dpi,
            transparent=True,
            bbox_inches="tight",
            pad_inches=0.02,
        )
        data = buffer.getvalue()
        image = QImage()
        if not image.loadFromData(data, "PNG"):
            return None
        return image
    except Exception:
        return None


def build_panel_html(
    blocks: list,
    document: Any,
    color: Any = "#000000",
    dpi: int = 150,
    max_width: int | None = None,
) -> str:
    """Build an HTML document for the math panel from formula blocks.

    Equation blocks are rendered to images registered as resources on
    ``document``; headings/text become styled HTML lines. Equations that fail to
    render fall back inline to their plaintext form. Images wider than
    ``max_width`` are scaled down so long equations stay inside the panel.
    """

    from PyQt6.QtCore import Qt, QUrl
    from PyQt6.QtGui import QTextDocument

    color_hex = _hex(color)
    # No explicit font-family: inherit the widget's default font so text matches
    # the rest of the GUI and stays available on any platform.
    parts: list[str] = [f"<div style='font-size:10pt; color:{color_hex};'>"]
    eq_counter = 0
    for block in blocks:
        kind = block[0]
        if kind == "blank":
            parts.append("<div style='height:6px;'></div>")
        elif kind == "h":
            parts.append(
                "<div style='font-weight:600; margin-top:4px;'>"
                f"{_html.escape(block[1])}</div>"
            )
        elif kind == "t":
            parts.append(
                "<div style='white-space:pre; margin-left:4px;'>"
                f"{_html.escape(block[1])}</div>"
            )
        elif kind == "eq":
            latex, plain = block[1], block[2]
            image = render_latex_to_qimage(latex, color_hex, dpi)
            if image is not None and not image.isNull():
                eq_counter += 1
                if max_width and image.width() > max_width:
                    image = image.scaledToWidth(
                        int(max_width), Qt.TransformationMode.SmoothTransformation
                    )
                url = QUrl(f"matheq://{eq_counter}")
                document.addResource(QTextDocument.ResourceType.ImageResource, url, image)
                parts.append(
                    "<div style='margin:3px 0 3px 12px;'>"
                    f"<img src='{url.toString()}' width='{image.width()}'"
                    f" height='{image.height()}'></div>"
                )
            else:
                parts.append(
                    "<div style='white-space:pre; margin-left:12px;"
                    " font-family:Consolas, monospace;'>"
                    f"{_html.escape(plain)}</div>"
                )
    parts.append("</div>")
    return "".join(parts)
