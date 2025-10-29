"""
extract_diagram
================

This module provides a convenience function for extracting a diagram from a
specific page of a PDF file.  The function uses the PyMuPDF (``fitz``)
library to analyse the layout of the page, locate the central block of
content (where diagrams and flow charts typically live), and then render
only that portion of the page as a PNG image.  A small margin is added
around the detected region to avoid clipping arrows or text.

The code first attempts to import ``docling`` (a PDF processing library
mentioned by the user).  If ``docling`` is installed, you could extend
this function to use it for region detection.  In our environment ``docling``
is not available, so the fallback is PyMuPDF which is a widely used
library for PDF rendering and analysis.

Usage example
-------------

Run this file as a script to extract the diagram on page 5 (zero‑indexed
page 4) of ``thymic.pdf`` and save it to ``diagram.png``::

    python extract_diagram.py --input thymic.pdf --page 4 --output diagram.png

The function is written as a standalone helper which you may import and
re‑use in your own code.
"""

import argparse
from pathlib import Path

try:
    # ``docling`` is mentioned by the user, but it is often not installed.
    # We attempt to import it here so that consumers can extend this module
    # to use ``docling`` if it becomes available.
    import docling  # type: ignore  # noqa: F401
    _HAVE_DOCLING = True
except Exception:
    _HAVE_DOCLING = False

# PyMuPDF is our fallback for PDF parsing and rendering.
import fitz  # type: ignore

def extract_diagram(
    pdf_path: str,
    page_index: int,
    *,
    zoom: float = 2.0,
    margin: float = 5.0,
    y_range: tuple[float, float] | None = (0.15, 0.65),
    output_path: str | None = None,
    
) -> str:
    """Extract a rectangular diagram from a given page of a PDF.

    The function analyses the text blocks on the specified page and
    heuristically determines the portion of the page that contains the
    main diagram or flowchart.  It does so by collecting all text blocks
    whose vertical positions fall within a configurable fraction of the
    page height (between ``y_range[0]`` and ``y_range[1]``).  These blocks
    are then unioned together to form a bounding rectangle, which is
    expanded by ``margin`` points on all sides.  The resulting rectangle
    is used as a clip when rendering the page to an image using the
    specified ``zoom`` factor (e.g. ``2`` renders at ~144 DPI).

    Parameters
    ----------
    pdf_path:
        Path to the input PDF file.
    page_index:
        Zero‑based index of the page to process.
    zoom:
        Scale factor for rendering.  A value of 2.0 renders at roughly
        144 DPI, which yields a crisp diagram.
    margin:
        Number of points to add around the detected rectangle to avoid
        clipping important elements.
    y_range:
        A tuple (min_frac, max_frac) defining the vertical range of the
        page to consider when collecting text blocks.  Values should be
        between 0 and 1, representing fractions of the page height.  If
        ``None``, all blocks on the page will be considered.
    output_path:
        Path where the extracted diagram PNG should be saved.  If
        ``None``, a filename will be generated in the same directory as
        ``pdf_path``.

    Returns
    -------
    str
        The path of the saved PNG file.

    Raises
    ------
    FileNotFoundError
        If the input PDF does not exist.
    ValueError
        If no candidate text blocks could be found on the page.
    """
    pdf_file = Path(pdf_path)
    if not pdf_file.is_file():
        raise FileNotFoundError(f"PDF file not found: {pdf_path}")

    doc = fitz.open(str(pdf_file))
    # Validate the page index
    if not (0 <= page_index < len(doc)):
        raise IndexError(f"Page index {page_index} is out of bounds for document with {len(doc)} pages")

    page = doc[page_index]
    page_rect = page.rect
    page_height = page_rect.height

    # Collect text blocks from the page.  Each block is a tuple
    # (x0, y0, x1, y1, text, block_no, block_type).  We select blocks
    # whose vertical position lies within the desired fraction of the page.
    boxes: list[fitz.Rect] = []
    for block in page.get_text("blocks"):
        x0, y0, x1, y1, _text, _block_no, _block_type = block
        if y_range is not None:
            lo_frac, hi_frac = y_range
            if not (lo_frac * page_height <= y0 <= hi_frac * page_height):
                continue
        boxes.append(fitz.Rect(x0, y0, x1, y1))

    if not boxes:
        raise ValueError(
            "No candidate blocks were found; consider adjusting the y_range or checking the page index."
        )

    # Union all candidate boxes into one rectangle
    union_rect: fitz.Rect = boxes[0]
    for rect in boxes[1:]:
        union_rect |= rect

    # Expand by margin and clip to the page boundaries
    expanded = fitz.Rect(
        max(page_rect.x0, union_rect.x0 - margin),
        max(page_rect.y0, union_rect.y0 - margin),
        min(page_rect.x1, union_rect.x1 + margin),
        min(page_rect.y1, union_rect.y1 + margin),
    )

    # Render the clipped portion of the page
    mat = fitz.Matrix(zoom, zoom)
    pix = page.get_pixmap(matrix=mat, clip=expanded)

    # Determine output filename
    if output_path is None:
        output_path = str(pdf_file.with_suffix("")) + f"_page{page_index}_diagram.png"
    out_file = Path(output_path)
    pix.save(out_file.as_posix())
    return out_file.as_posix()


def _main() -> None:
    parser = argparse.ArgumentParser(description="Extract diagrams from a PDF page using PyMuPDF.")
    parser.add_argument("--input", required=True, help="Input PDF file path")
    parser.add_argument("--page", type=int, required=True, help="Zero‑based page index to process")
    parser.add_argument("--output", help="Filename for the extracted diagram (PNG)")
    parser.add_argument("--zoom", type=float, default=2.0, help="Scale factor for rendering (default: 2.0)")
    parser.add_argument(
        "--margin",
        type=float,
        default=5.0,
        help="Margin in points to add around detected diagram (default: 5)",
    )
    parser.add_argument(
        "--y-range",
        type=str,
        default="0.15,0.65",
        help="Comma separated fraction of page height to consider (e.g. '0.15,0.65')",
    )
    args = parser.parse_args()
    y_range = None
    if args.y_range:
        try:
            parts = [float(p) for p in args.y_range.split(",")]
            if len(parts) == 2:
                y_range = (parts[0], parts[1])
            else:
                raise ValueError
        except ValueError:
            parser.error("--y-range must be two comma separated numbers, e.g. 0.15,0.65")
    out = extract_diagram(
        args.input,
        args.page,
        zoom=args.zoom,
        margin=args.margin,
        y_range=y_range,
        output_path=args.output,
    )
    print(f"Diagram saved to: {out}")


if __name__ == "__main__":
    _main()