"""
diagram_detector.py
====================

This module implements a simple heuristic‐based detector for identifying flow
diagrams within PDF documents.  It relies on the PyMuPDF (``fitz``) library to
parse the vector drawing instructions on each page.  The guiding intuition is
that pages containing flow charts or diagrams typically contain many
diagonally oriented line segments (for example, arrows pointing from one box to
another), whereas text‐only pages or pages with simple tables mostly consist
of horizontal or vertical lines (such as table borders).

The ``detect_diagrams`` function below iterates over the pages of a PDF,
extracts all line drawing commands and measures their orientation.  A line is
considered "diagonal" if its angle deviates from horizontal or vertical by more
than a small tolerance (default ±10°).  The ratio of diagonal lines to all
lines is then compared against a threshold to decide whether a given page
contains a diagram.  For pages classified as diagrams, the detector also
computes a bounding box around all diagonal line segments to approximate the
location of the diagram within the page.

This approach is intentionally lightweight and does not rely on any external
machine–learning models or heavy image processing.  It has been tuned on the
provided ``ampullary.pdf`` document where pages 6–9 contain flow diagrams and
pages 0–5 do not.  While this threshold (0.14) worked well on the sample
document, users can adjust the ``diag_ratio_threshold`` parameter as needed
when applying the detector to other PDFs.

Example usage:

    from diagram_detector import detect_diagrams

    pdf_path = "ampullary.pdf"
    diagrams = detect_diagrams(pdf_path)
    for page_no, bbox in diagrams:
        print(f"Page {page_no} has a diagram at {bbox}")

Output:

    Page 6 has a diagram at Rect(185.91, 264.42, 762.34, 475.61)
    Page 7 has a diagram at Rect(111.84, 211.36, 768.01, 615.59)
    Page 8 has a diagram at Rect(196.35, 251.79, 755.22, 555.86)
    Page 9 has a diagram at Rect(196.35, 251.79, 755.22, 555.86)

"""

from __future__ import annotations

import base64
import io
import math
from dataclasses import dataclass
from typing import Dict, Iterable, List, Tuple

import fitz
import numpy as np


@dataclass
class DiagramRegion:
    """Represents a detected diagram region on a PDF page.

    Attributes
    ----------
    page_number : int
        Zero‐based index of the page containing the detected diagram.
    bbox : fitz.Rect
        Bounding box enclosing the diagram region.  Coordinates are in the
        coordinate system used by PyMuPDF, where the origin (0, 0) is at the
        top‐left of the page and ``bbox.x1 > bbox.x0`` and ``bbox.y1 > bbox.y0``.
    diag_ratio : float
        Fraction of diagonal lines on the page.  This may be useful for
        inspecting how confident the detector was in its decision.
    """

    page_number: int
    bbox: fitz.Rect
    diag_ratio: float


def _extract_lines(page: fitz.Page) -> List[Tuple[float, float, float, float]]:
    """Return a list of all line segments drawn on a page.

    Parameters
    ----------
    page : fitz.Page
        The page from which to extract line segments.

    Returns
    -------
    lines : list of (x0, y0, x1, y1)
        A list of line segments, represented by their start and end points.

    Notes
    -----
    PyMuPDF represents drawings as a collection of path instructions.  We
    traverse these instructions and extract the ones whose operator is
    ``'l'``, which denotes a straight line from the current point to a new
    point.  Each extracted line is stored as a tuple of coordinates.
    """
    lines: List[Tuple[float, float, float, float]] = []
    for drawing in page.get_drawings():
        for item in drawing["items"]:
            op = item[0]
            if op == "l":
                # item is ('l', Point(x0, y0), Point(x1, y1))
                p0, p1 = item[1], item[2]
                lines.append((p0.x, p0.y, p1.x, p1.y))
    return lines


def _classify_lines(
    lines: Iterable[Tuple[float, float, float, float]], angle_tolerance: float = 10.0
) -> Tuple[int, int]:
    """Count diagonal vs. total lines based on orientation.

    Parameters
    ----------
    lines : iterable of (x0, y0, x1, y1)
        The line segments to classify.
    angle_tolerance : float, optional
        Degrees within which a line is considered horizontal or vertical.

    Returns
    -------
    diag_count : int
        Number of lines considered diagonal.
    total_count : int
        Total number of lines.

    Notes
    -----
    The orientation of a line is computed using `atan2(dy, dx)` where ``dx`` and
    ``dy`` are the differences in x- and y-coordinates between the line's
    endpoints.  Angles are normalized to the range [0°, 180°).  A line is
    treated as horizontal if its angle is within ``angle_tolerance`` degrees
    of 0° or 180°, and vertical if its angle is within ``angle_tolerance``
    degrees of 90°.  Otherwise, it is marked as diagonal.
    """
    diag_count = 0
    total_count = 0
    for x0, y0, x1, y1 in lines:
        dx = x1 - x0
        dy = y1 - y0
        # Skip zero length lines to avoid division by zero
        if dx == 0 and dy == 0:
            continue
        # Compute angle in degrees (absolute value within 0..180)
        angle = abs(math.degrees(math.atan2(dy, dx)))
        if angle > 180:
            angle = 360 - angle
        total_count += 1
        # Horizontal: near 0° or near 180° (within tolerance)
        if angle <= angle_tolerance or angle >= 180 - angle_tolerance:
            continue
        # Vertical: near 90°
        if 90 - angle_tolerance <= angle <= 90 + angle_tolerance:
            continue
        # Otherwise, diagonal
        diag_count += 1
    return diag_count, total_count


def detect_diagrams(
    pdf_path: str,
    diag_ratio_threshold: float = 0.14,
    angle_tolerance: float = 10.0,
    zoom: float = 2.0,
    return_images: bool = True,
    save_annotated: bool = False,
) -> List[dict]:
    """Detect pages that likely contain diagrams in a PDF and return base64-encoded images.

    The function iterates through all pages of the given PDF and classifies
    pages based on the ratio of diagonal line segments to the total number
    of line segments.  For pages exceeding ``diag_ratio_threshold``, a
    bounding box around all diagonal lines is computed to approximate the
    diagram's extent. The detected regions are then extracted as base64-encoded 
    images with metadata.

    Parameters
    ----------
    pdf_path : str
        Path to the PDF file to analyze.
    diag_ratio_threshold : float, optional
        Minimum fraction of diagonal lines required to classify a page as
        containing a diagram.  A value between 0 and 1.0.  Empirically, a
        threshold of 0.14 worked well on the provided sample document.
    angle_tolerance : float, optional
        Tolerance for distinguishing horizontal or vertical lines from
        diagonal ones, in degrees.  The default of ±10° makes the
        classifier robust to slightly skewed lines.
    zoom : float, optional
        Scale factor for rendering the extracted diagrams as images.
    return_images : bool, optional
        Whether to include base64-encoded images in the output.
    save_annotated : bool, optional
        Whether to save annotated PNG files showing detected regions.

    Returns
    -------
    diagrams : list of dict
        A list of detected diagrams with base64-encoded images and metadata.
        Each dictionary contains: 'page', 'coordinates', 'image_base64', 
        'width', 'height', 'diag_ratio', 'type', 'area'.
    """
    
    diagrams: List[dict] = []
    diagram_regions: List[DiagramRegion] = []
    
    doc = fitz.open(pdf_path)
    
    # First pass: detect diagram regions
    for page_number in range(len(doc)):
        page = doc[page_number]
        lines = _extract_lines(page)
        diag_count, total_count = _classify_lines(lines, angle_tolerance)
        # Avoid division by zero; treat pages with no lines as non-diagrams
        diag_ratio = (diag_count / total_count) if total_count else 0.0
        if diag_ratio >= diag_ratio_threshold:
            # Compute bounding box around all diagonal lines
            if diag_count == 0:
                continue  # Shouldn't happen when ratio >= threshold
            xs: List[float] = []
            ys: List[float] = []
            for x0, y0, x1, y1 in lines:
                # Recompute angle to filter to diagonal lines only
                dx = x1 - x0
                dy = y1 - y0
                if dx == 0 and dy == 0:
                    continue
                angle = abs(math.degrees(math.atan2(dy, dx)))
                if angle > 180:
                    angle = 360 - angle
                # Skip horizontal and vertical lines (within tolerance)
                if angle <= angle_tolerance or angle >= 180 - angle_tolerance:
                    continue
                if 90 - angle_tolerance <= angle <= 90 + angle_tolerance:
                    continue
                xs.extend([x0, x1])
                ys.extend([y0, y1])
            if xs and ys:
                x0, x1 = min(xs), max(xs)
                y0, y1 = min(ys), max(ys)
                bbox = fitz.Rect(x0, y0, x1, y1)
            else:
                # Fallback to full page if no diagonal lines found (rare)
                bbox = page.rect
            region = DiagramRegion(page_number=page_number, bbox=bbox, diag_ratio=diag_ratio)
            diagram_regions.append(region)
    
    # Print detection summary
    if not diagram_regions:
        print("No diagrams detected.")
        doc.close()
        return diagrams
    
    print(f"Detected diagrams on {len(diagram_regions)} page(s).")
    
    # Second pass: extract images and create output format
    for region in diagram_regions:
        page = doc[region.page_number]
        
        # Print region information
        print(f"Page {region.page_number} | ratio={region.diag_ratio:.3f} | bbox={region.bbox}")
        
        if return_images:
            # Extract region as base64-encoded image
            mat = fitz.Matrix(zoom, zoom)
            pix = page.get_pixmap(matrix=mat, clip=region.bbox)
            
            # Convert to PNG bytes
            png_data = pix.tobytes("png")
            
            # Encode as base64
            image_base64 = base64.b64encode(png_data).decode('utf-8')
            
            # Create diagram dictionary in the same format as the original script
            diagram_data = {
                'page': region.page_number,
                'coordinates': (region.bbox.x0, region.bbox.y0, region.bbox.x1, region.bbox.y1),
                'image_base64': image_base64,
                'width': pix.width,
                'height': pix.height,
                'diag_ratio': region.diag_ratio,
                'type': 'drawing_based',
                'area': region.bbox.width * region.bbox.height
            }
            
            diagrams.append(diagram_data)
            
            # Optionally save annotated page (only if requested)
            if save_annotated:
                try:
                    from PIL import Image, ImageDraw

                    img = Image.frombytes("RGB", (pix.width, pix.height), pix.samples)
                    draw = ImageDraw.Draw(img)
                    # Convert PDF coordinates to image coordinates
                    rect = region.bbox
                    x_scale = pix.width / page.rect.width
                    y_scale = pix.height / page.rect.height
                    x0 = rect.x0 * x_scale
                    y0 = rect.y0 * y_scale
                    x1 = rect.x1 * x_scale
                    y1 = rect.y1 * y_scale
                    # Draw rectangle (red, thickness=3)
                    for offset in range(3):
                        draw.rectangle(
                            [(x0 - offset, y0 - offset), (x1 + offset, y1 + offset)], outline=(255, 0, 0)
                        )
                    out_path = f"page{region.page_number}_annotated.png"
                    img.save(out_path)
                    print(f"Annotated page saved to {out_path}")
                except ImportError:
                    # PIL not installed; skip annotation
                    print("PIL not available for saving annotated images")
                    pass
        else:
            # Just return basic metadata without images
            diagram_data = {
                'page': region.page_number,
                'coordinates': (region.bbox.x0, region.bbox.y0, region.bbox.x1, region.bbox.y1),
                'diag_ratio': region.diag_ratio,
                'type': 'drawing_based',
                'area': region.bbox.width * region.bbox.height
            }
            diagrams.append(diagram_data)
    
    doc.close()
    return diagrams


def display_diagrams(
    diagrams: List[Dict],
    max_cols: int = 3,
    thumbnail_size: Tuple[int, int] = (150, 150),
    figsize_per_diagram: Tuple[float, float] = (3, 3)
) -> None:
    """
    Display a list of diagrams in a grid layout.
    
    Args:
        diagrams: List of diagram dictionaries with base64 images
        max_cols: Maximum number of columns in the grid
        thumbnail_size: Size for thumbnail images (width, height)
        figsize_per_diagram: Figure size for each diagram (width, height)
    """
    try:
        import matplotlib.pyplot as plt
        from PIL import Image
    except ImportError:
        print("Error: matplotlib and PIL are required to display images.")
        print("Install with: pip install matplotlib pillow")
        return
    
    if not diagrams:
        print("No diagrams to display.")
        return
    
    n_diagrams = len(diagrams)
    n_cols = min(max_cols, n_diagrams)
    n_rows = (n_diagrams + n_cols - 1) // n_cols
    
    fig, axes = plt.subplots(
        n_rows, n_cols, 
        figsize=(figsize_per_diagram[0] * n_cols, figsize_per_diagram[1] * n_rows)
    )
    
    # Handle single diagram case
    if n_diagrams == 1:
        axes = [axes]
    elif n_rows == 1:
        axes = axes if isinstance(axes, list) else [axes]
    else:
        axes = axes.flatten()
    
    for i, diagram in enumerate(diagrams):
        ax = axes[i]
        
        # Get image data
        image_b64 = diagram.get('image_base64', '')
        if not image_b64:
            ax.text(0.5, 0.5, 'No Image Data', ha='center', va='center')
            ax.set_title(f"Diagram {i+1}")
            ax.axis('off')
            continue
        
        try:
            # Decode and display image
            image_data = base64.b64decode(image_b64)
            image = Image.open(io.BytesIO(image_data))
            
            # Create thumbnail
            image_copy = image.copy()
            image_copy.thumbnail(thumbnail_size, Image.Resampling.LANCZOS)
            
            # Convert PIL image to numpy array for matplotlib
            image_array = np.array(image_copy)
            ax.imshow(image_array)
            
            # Create title with metadata
            page_num = diagram.get('page', 'unknown')
            diagram_type = diagram.get('type', 'diagram')
            title = f"Diagram {i+1}\nPage {page_num} ({diagram_type})"
            
            # Add drawing info if available
            if 'element_count' in diagram:
                title += f"\n{diagram['element_count']} elements"
            
            ax.set_title(title, fontsize=10)
            ax.axis('off')
            
        except Exception as e:
            ax.text(0.5, 0.5, f'Error loading image:\n{str(e)}', 
                   ha='center', va='center', fontsize=8)
            ax.set_title(f"Diagram {i+1} (Error)")
            ax.axis('off')
    
    # Hide empty subplots
    for i in range(n_diagrams, len(axes)):
        axes[i].axis('off')
    
    plt.tight_layout()
    plt.show()


def schema_analysis(pdf_path):  # pragma: no cover
    """Demonstration of the diagram detector on the sample PDF.

    When executed as a script, this function runs the detector on
    ``ampullary.pdf`` located in the current working directory and prints
    information about detected diagrams.  For each detected diagram, the
    function also renders the page and draws a red rectangle around the
    detected region, saving the result as ``pageX_annotated.png`` in the
    working directory.
    """
    
    # The detect_diagrams function now handles all the detection, printing, and extraction
    diagrams = detect_diagrams(pdf_path, save_annotated=True)
    
    # Display summary of extracted diagrams
    if diagrams:
        print(f"\nExtracted {len(diagrams)} diagram(s) as base64-encoded images:")
        for i, diagram in enumerate(diagrams):
            print(f"Diagram {i+1}:")
            print(f"  📄 Page: {diagram.get('page', 'unknown')}")
            print(f"  📐 Coordinates: {diagram.get('coordinates', 'unknown')}")
            print(f"  📏 Size: {diagram.get('width', 0)}x{diagram.get('height', 0)} pixels")
            print(f"  🏷️  Type: {diagram.get('type', 'unknown')}")
            print(f"  📊 Area: {diagram.get('area', 0):.0f} square units")
            print(f"  🎯 Diagonal ratio: {diagram.get('diag_ratio', 0):.3f}")
            
            # Base64 info
            image_b64 = diagram.get('image_base64', '')
            if isinstance(image_b64, str) and image_b64:
                print(f"  💾 Base64 length: {len(image_b64)} characters")
            print("-" * 50)
        
        # Display the diagrams visually
        print("\nDisplaying diagrams visually...")
        try:
            display_diagrams(diagrams)
        except Exception as e:
            print(f"Could not display diagrams visually: {e}")


if __name__ == "__main__":  # pragma: no cover
    import dotenv
    dotenv.load_dotenv()
    import os
    
    REPO_PATH = os.getenv("REPO_PATH", "")
    pdf_name = "ampullary.pdf"

    pdf_path = f"{REPO_PATH}/data/clinical_guidelines/NCCN/{pdf_name}"
    schema_analysis(pdf_path)