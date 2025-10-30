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


def _find_main_diagram_cluster(
    diagonal_lines: List[Tuple[float, float, float, float]], 
    page_rect: fitz.Rect
) -> List[Tuple[float, float, float, float]]:
    """
    Find the main cluster of diagonal lines, excluding isolated lines in margins.
    
    This function groups diagonal lines by proximity and returns the largest cluster,
    which is most likely to represent the main diagram content.
    """
    if not diagonal_lines:
        return []
    
    # Less restrictive margin filtering - only exclude clear header/footer areas
    top_margin = page_rect.height * 0.05  # Top 5% of page
    bottom_margin = page_rect.height * 0.95  # Bottom 5% of page
    
    # Filter out only clearly marginal lines
    content_lines = []
    for x0, y0, x1, y1 in diagonal_lines:
        # Get center point of line
        center_y = (y0 + y1) / 2
        
        # Only skip lines that are clearly in header/footer margins
        if center_y < top_margin or center_y > bottom_margin:
            # But keep them if they're long enough (might be part of diagram)
            line_length = math.sqrt((x1 - x0)**2 + (y1 - y0)**2)
            if line_length < 30:  # Skip only very short lines in margins
                continue
        
        content_lines.append((x0, y0, x1, y1))
    
    if not content_lines:
        return diagonal_lines  # Return all if filtering removes everything
    
    # Use more generous clustering to capture entire diagrams
    clusters = []
    used = set()
    
    for i, line in enumerate(content_lines):
        if i in used:
            continue
            
        cluster = [line]
        used.add(i)
        
        # Expand cluster iteratively to include nearby lines
        changed = True
        while changed:
            changed = False
            for j, other_line in enumerate(content_lines):
                if j in used:
                    continue
                    
                # Check if this line is close to any line in the current cluster
                for cluster_line in cluster:
                    if _lines_are_nearby(cluster_line, other_line, max_distance=200):
                        cluster.append(other_line)
                        used.add(j)
                        changed = True
                        break
        
        clusters.append(cluster)
    
    # Return the largest cluster, or all lines if we have few clusters
    if clusters:
        if len(clusters) == 1:
            return content_lines  # Only one cluster, return all content lines
        else:
            main_cluster = max(clusters, key=len)
            # If main cluster is much larger than others, use it; otherwise use all
            if len(main_cluster) >= len(content_lines) * 0.6:  # Main cluster has 60%+ of lines
                return main_cluster
            else:
                return content_lines  # Multiple similar clusters, use all
    else:
        return content_lines


def _lines_are_nearby(
    line1: Tuple[float, float, float, float], 
    line2: Tuple[float, float, float, float], 
    max_distance: float
) -> bool:
    """Check if two lines are close enough to be part of the same diagram."""
    x0_1, y0_1, x1_1, y1_1 = line1
    x0_2, y0_2, x1_2, y1_2 = line2
    
    # Check multiple distance measures to be more flexible
    
    # 1. Distance between centers
    center1_x, center1_y = (x0_1 + x1_1) / 2, (y0_1 + y1_1) / 2
    center2_x, center2_y = (x0_2 + x1_2) / 2, (y0_2 + y1_2) / 2
    center_distance = math.sqrt((center2_x - center1_x)**2 + (center2_y - center1_y)**2)
    
    if center_distance <= max_distance:
        return True
    
    # 2. Minimum distance between any endpoints
    points1 = [(x0_1, y0_1), (x1_1, y1_1)]
    points2 = [(x0_2, y0_2), (x1_2, y1_2)]
    
    min_endpoint_distance = float('inf')
    for p1 in points1:
        for p2 in points2:
            dist = math.sqrt((p2[0] - p1[0])**2 + (p2[1] - p1[1])**2)
            min_endpoint_distance = min(min_endpoint_distance, dist)
    
    return min_endpoint_distance <= max_distance * 0.7  # Slightly more restrictive for endpoints


def _inflate_box(bbox: fitz.Rect, page_rect: fitz.Rect,
                 grow_pct: float = 0.0, min_px: float = 20.0) -> fitz.Rect:
    """Inflate the bounding box by a percentage of its size plus minimum pixels."""
    dx = max(min_px, bbox.width * grow_pct)
    dy = max(min_px, bbox.height * grow_pct)
    return fitz.Rect(
        max(page_rect.x0, bbox.x0 - dx),
        max(page_rect.y0, bbox.y0 - dy),
        min(page_rect.x1, bbox.x1 + dx),
        min(page_rect.y1, bbox.y1 + dy),
    )


def _union_nearby_text_blocks(page: fitz.Page, bbox: fitz.Rect, halo: float = 15.0) -> fitz.Rect:
    """Union only small text blocks that are clearly diagram labels, excluding headers/footers."""
    def expand(r: fitz.Rect, h: float) -> fitz.Rect:
        return fitz.Rect(r.x0 - h, r.y0 - h, r.x1 + h, r.y1 + h)

    eb = expand(bbox, halo)
    blocks = page.get_text("blocks")  # list of (x0, y0, x1, y1, text, ...)
    
    # Define header/footer regions (top 10% and bottom 15% of page)
    header_y = page.rect.height * 0.10
    footer_y = page.rect.height * 0.85
    
    for b in blocks:
        br = fitz.Rect(b[0], b[1], b[2], b[3])
        
        # Skip header/footer blocks
        if br.y0 < header_y or br.y0 > footer_y:
            continue
        
        # Only include small text blocks that are likely diagram labels
        block_width = br.width
        block_height = br.height
        
        # Skip very large text blocks (likely paragraphs, not labels)
        if block_width > bbox.width * 0.8 or block_height > bbox.height * 0.3:
            continue
            
        # Only include if the block is actually close to the diagram
        if eb.intersects(br):
            # Limit how much we can expand
            new_bbox = fitz.Rect(
                min(bbox.x0, br.x0), min(bbox.y0, br.y0),
                max(bbox.x1, br.x1), max(bbox.y1, br.y1)
            )
            
            # Only accept if the expansion is reasonable
            if (new_bbox.width <= bbox.width * 1.3 and 
                new_bbox.height <= bbox.height * 1.3):
                bbox = new_bbox
    return bbox


def _union_nearby_vectors(page: fitz.Page, bbox: fitz.Rect, halo: float = 15.0) -> fitz.Rect:
    """Include only small orthogonal shapes that are clearly part of the diagram."""
    def center(x0, y0, x1, y1): 
        return (0.5*(x0+x1), 0.5*(y0+y1))
    
    eb = fitz.Rect(bbox.x0 - halo, bbox.y0 - halo, bbox.x1 + halo, bbox.y1 + halo)
    original_bbox = bbox
    
    for dr in page.get_drawings():
        for it in dr["items"]:
            op = it[0]
            if op == "l":  # line segment
                x0, y0, x1, y1 = it[1].x, it[1].y, it[2].x, it[2].y
                cx, cy = center(x0, y0, x1, y1)
                
                # Only include lines that are clearly within the diagram area
                if eb.contains(fitz.Point(cx, cy)):
                    # Skip very long lines that might be page borders
                    line_length = math.sqrt((x1-x0)**2 + (y1-y0)**2)
                    if line_length > max(bbox.width, bbox.height) * 0.8:
                        continue
                        
                    new_bbox = fitz.Rect(min(bbox.x0, x0, x1), min(bbox.y0, y0, y1),
                                       max(bbox.x1, x0, x1), max(bbox.y1, y0, y1))
                    
                    # Only accept reasonable expansions
                    if (new_bbox.width <= original_bbox.width * 1.2 and 
                        new_bbox.height <= original_bbox.height * 1.2):
                        bbox = new_bbox
                        
            elif op == "re":  # rectangle path
                r = it[1] if isinstance(it[1], fitz.Rect) else None
                if r and eb.intersects(r):
                    # Skip very large rectangles
                    if r.width > bbox.width * 0.5 or r.height > bbox.height * 0.5:
                        continue
                        
                    new_bbox = fitz.Rect(min(bbox.x0, r.x0), min(bbox.y0, r.y0),
                                       max(bbox.x1, r.x1), max(bbox.y1, r.y1))
                    
                    # Only accept reasonable expansions  
                    if (new_bbox.width <= original_bbox.width * 1.2 and 
                        new_bbox.height <= original_bbox.height * 1.2):
                        bbox = new_bbox
    return bbox


def detect_diagrams(
    pdf_path: str,
    diag_ratio_threshold: float = 0.14,
    angle_tolerance: float = 10.0,
    zoom: float = 1.0,
    save_annotated: bool = False,
    min_area: float = 6736.0,  # 1684 * 4 square units minimum
    display: bool = True,
) -> List[dict]:
    """Detect pages that likely contain diagrams in a PDF and return full-page base64-encoded images with diagram text.

    The function iterates through all pages of the given PDF and classifies
    pages based on the ratio of diagonal line segments to the total number
    of line segments.  For pages exceeding ``diag_ratio_threshold``, a
    bounding box around all diagonal lines is computed to approximate the
    diagram's extent. Each detected diagram returns a full-page base64-encoded 
    image (excluding borders) and text extracted from the diagram bbox area only.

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
    save_annotated : bool, optional
        Whether to save annotated PNG files showing detected regions.
    min_area : float, optional
        Minimum area in square units for a region to be considered a valid diagram.
        Default is 6736.0 (1684 * 4) square units.
    display : bool, optional
        Whether to print progress and detection information. Default is True.

    Returns
    -------
    diagrams : list of dict
        A list of detected diagrams with base64-encoded full-page images and metadata.
        Each dictionary contains: 'page', 'coordinates', 'image_base64', 
        'width', 'height', 'diag_ratio', 'type', 'area', 'diagram_text', 'raw_diagram_text'.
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
            
            # First, collect all diagonal lines
            diagonal_lines = []
            for x0, y0, x1, y1 in lines:
                # Recompute angle to filter to diagonal lines only
                dx = x1 - x0
                dy = y1 - y0
                if dx == 0 and dy == 0:
                    continue
                angle = abs(math.degrees(math.atan2(dy, dx)))
                # Skip horizontal and vertical lines (within tolerance)
                if angle <= angle_tolerance or angle >= 180 - angle_tolerance:
                    continue
                if 90 - angle_tolerance <= angle <= 90 + angle_tolerance:
                    continue
                diagonal_lines.append((x0, y0, x1, y1))
            
            if diagonal_lines:
                # Find the main cluster of diagonal lines (exclude isolated lines in margins)
                main_cluster_lines = _find_main_diagram_cluster(diagonal_lines, page.rect)
                
                if main_cluster_lines:
                    xs = []
                    ys = []
                    for x0, y0, x1, y1 in main_cluster_lines:
                        xs.extend([x0, x1])
                        ys.extend([y0, y1])
                    
                    x0, x1 = min(xs), max(xs)
                    y0, y1 = min(ys), max(ys)
                    
                    # Create initial bbox from diagonal lines
                    bbox = fitz.Rect(x0, y0, x1, y1)
                    
                    # Apply very conservative bbox improvements
                    original_bbox = bbox

                    # Start with minimal inflation to avoid hitting page boundaries
                    bbox = _inflate_box(bbox, page.rect, grow_pct=0.075, min_px=10)

                    # Only add nearby text blocks if they're clearly diagram labels
                    text_expanded_bbox = _union_nearby_text_blocks(page, bbox, halo=12)
                    
                    # Only accept text expansion if it's reasonable (max 30% growth)
                    if (text_expanded_bbox.width <= original_bbox.width * 1.3 and 
                        text_expanded_bbox.height <= original_bbox.height * 1.3):
                        bbox = text_expanded_bbox
                    
                    # Final check: if bbox captures more than 85% of page width, use minimal expansion
                    if bbox.width > page.rect.width * 0.85:
                        # For very wide diagrams, use minimal padding to avoid full-page capture
                        padding = 10
                        bbox = fitz.Rect(
                            max(0, original_bbox.x0 - padding),
                            max(0, original_bbox.y0 - padding), 
                            min(page.rect.width, original_bbox.x1 + padding),
                            min(page.rect.height, original_bbox.y1 + padding)
                        )
                else:
                    # Fallback to full page if no main cluster found
                    bbox = page.rect
            else:
                # Fallback to full page if no diagonal lines found (rare)
                bbox = page.rect
            
            # Check if the detected region meets minimum area requirement
            region_area = bbox.width * bbox.height
            if region_area >= min_area:
                region = DiagramRegion(page_number=page_number, bbox=bbox, diag_ratio=diag_ratio)
                diagram_regions.append(region)
            else:
                if display:
                    print(f"Page {page_number} region too small ({region_area:.0f} < {min_area:.0f}), skipping")
    
    # Print detection summary
    if not diagram_regions:
        if display:
            print("No diagrams detected.")
        doc.close()
        return diagrams
    
    if display:
        print(f"Detected diagrams on {len(diagram_regions)} page(s).")
    
    # Second pass: extract images and create output format
    for region in diagram_regions:
        page = doc[region.page_number]
        
        # Print region information
        if display:
            print(f"Page {region.page_number} | ratio={region.diag_ratio:.3f} | bbox={region.bbox}")
        
        # Extract full page as base64-encoded image (excluding borders)
        # Define border margins to exclude (typical page margins)
        border_margin = 20  # pixels to exclude from edges
        page_clip = fitz.Rect(
            border_margin, 
            border_margin, 
            page.rect.width - border_margin, 
            page.rect.height - border_margin
        )
        
        mat = fitz.Matrix(zoom, zoom)
        pix = page.get_pixmap(matrix=mat, clip=page_clip)
        
        # Convert to PNG bytes
        png_data = pix.tobytes("png")
        
        # Encode as base64
        image_base64 = base64.b64encode(png_data).decode('utf-8')
        
        # Extract text only from the diagram bbox area
        diagram_text = page.get_text("text", clip=region.bbox).strip()
        
        # Also get structured text blocks from diagram area for better formatting
        diagram_blocks = page.get_text("blocks", clip=region.bbox)
        structured_text = []
        for block in diagram_blocks:
            if len(block) >= 5:  # Ensure block has text content
                text_content = block[4].strip()
                if text_content:  # Only include non-empty blocks
                    structured_text.append(text_content)
        
        # Join structured text with newlines for better readability
        formatted_diagram_text = '\n'.join(structured_text) if structured_text else diagram_text
        
        # Create diagram dictionary with full page image and diagram text
        diagram_data = {
            'page': region.page_number,
            'coordinates': (region.bbox.x0, region.bbox.y0, region.bbox.x1, region.bbox.y1),
            'image_base64': image_base64,  # Full page image (excluding borders)
            'width': pix.width,
            'height': pix.height,
            'diag_ratio': region.diag_ratio,
            'type': 'drawing_based',
            'area': region.bbox.width * region.bbox.height,
            'diagram_text': formatted_diagram_text,  # Text from diagram bbox only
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
                if display:
                    print(f"Annotated page saved to {out_path}")
            except ImportError:
                # PIL not installed; skip annotation
                if display:
                    print("PIL not available for saving annotated images")
                pass
    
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
            title = f"Diagram {i+1}\nPage {page_num+1} ({diagram_type})"
            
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


def schema_analysis(pdf_path, save_annotated=False, display=False):  # pragma: no cover
    """Demonstration of the diagram detector on the sample PDF.

    When executed as a script, this function runs the detector on
    ``ampullary.pdf`` located in the current working directory and prints
    information about detected diagrams.  For each detected diagram, the
    function also renders the page and draws a red rectangle around the
    detected region, saving the result as ``pageX_annotated.png`` in the
    working directory.
    """
    
    # The detect_diagrams function now handles all the detection, printing, and extraction
    diagrams = detect_diagrams(pdf_path, save_annotated=save_annotated, display=display)
    
    # Display summary of extracted diagrams
    if diagrams:
        print(f"\nExtracted {len(diagrams)} diagram(s) as base64-encoded images:")
        if display:
            for i, diagram in enumerate(diagrams):
                print(f"Diagram {i+1}:")
                print(f"  📄 Page: {diagram.get('page', 'unknown')}")
                print(f"  📐 Diagram bbox: {diagram.get('coordinates', 'unknown')}")
                print(f"  📏 Full page image size: {diagram.get('width', 0)}x{diagram.get('height', 0)} pixels")
                print(f"  🏷️  Type: {diagram.get('type', 'unknown')}")
                print(f"  📊 Diagram area: {diagram.get('area', 0):.0f} square units")
                print(f"  🎯 Diagonal ratio: {diagram.get('diag_ratio', 0):.3f}")
                
                # Base64 info (now full page)
                image_b64 = diagram.get('image_base64', '')
                if isinstance(image_b64, str) and image_b64:
                    print(f"  💾 Full page base64 length: {len(image_b64)} characters")
                
                # Text extraction info
                diagram_text = diagram.get('diagram_text', '')
                if diagram_text:
                    text_lines = diagram_text.split('\n')
                    non_empty_lines = [line for line in text_lines if line.strip()]
                    print(f"  📝 Extracted text: {len(non_empty_lines)} lines from diagram bbox")
                    if non_empty_lines:
                        # Show first few lines as preview
                        preview_lines = non_empty_lines[:3]
                        for j, line in enumerate(preview_lines):
                            short_line = line[:50] + '...' if len(line) > 50 else line
                            print(f"     Line {j+1}: {short_line}")
                        if len(non_empty_lines) > 3:
                            print(f"     ... and {len(non_empty_lines)-3} more lines")
                else:
                    print(f"  📝 No text found in diagram bbox")
                print("-" * 50)
        
        # Display the diagrams visually
        if display:
            print("\nDisplaying diagrams visually...")
            try:
                display_diagrams(diagrams)
            except Exception as e:
                print(f"Could not display diagrams visually: {e}")
        return diagrams


if __name__ == "__main__":  # pragma: no cover
    import dotenv
    dotenv.load_dotenv()
    import os
    
    REPO_PATH = os.getenv("REPO_PATH", "")
    pdf_name = "bladder.pdf"

    pdf_path = f"{REPO_PATH}/data/clinical_guidelines/NCCN/{pdf_name}"
    
    
    pdf_path = f"{REPO_PATH}/data/clinical_guidelines/diabetes.pdf"

    diagrams_info = schema_analysis(pdf_path, False, True)