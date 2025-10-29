"""
PDF Diagram Extractor
====================

This module provides functionality to automatically detect and extract diagrams
from PDF files. It analyzes the layout of each page to identify regions that
likely contain diagrams or flowcharts, extracts them as images, and returns
them as base64-encoded strings along with their metadata.

The detection algorithm works by:
1. Analyzing text blocks on each page
2. Identifying regions with concentrated text/visual elements
3. Extracting those regions as separate images
4. Returning coordinates, page numbers, and base64-encoded image data

Usage example:
--------------
    from pdf_diagram_extractor import extract_all_diagrams
    
    diagrams = extract_all_diagrams("document.pdf")
    for i, diagram in enumerate(diagrams):
        print(f"Diagram {i+1}: Page {diagram['page']}, "
              f"Coords: {diagram['coordinates']}")
        # Save base64 image or process further
"""

import base64
import io
import math
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

import fitz  # type: ignore


def _detect_drawing_elements(page: fitz.Page) -> Dict[str, List[Dict]]:
    """
    Detect drawing elements (lines, arrows, shapes) from PDF drawing commands.
    
    Args:
        page: PyMuPDF page object
        
    Returns:
        Dictionary with 'lines', 'curves', and 'arrows' keys containing detected elements
    """
    drawing_elements = {
        'lines': [],
        'curves': [],
        'arrows': [],
        'shapes': []
    }
    
    try:
        # Get drawing paths from the page
        paths = page.get_drawings()
        
        for path in paths:
            # Analyze each path for different types of elements
            path_type, element_data = _analyze_path(path)
            if path_type and element_data:
                drawing_elements[path_type].append(element_data)
                
    except Exception as e:
        # If drawing extraction fails, continue without drawing elements
        pass
    
    return drawing_elements


def _analyze_path(path: Dict) -> Tuple[Optional[str], Optional[Dict]]:
    """
    Analyze a drawing path to determine if it's a line, arrow, curve, or shape.
    
    Args:
        path: Drawing path dictionary from PyMuPDF
        
    Returns:
        Tuple of (element_type, element_data) or (None, None)
    """
    try:
        items = path.get('items', [])
        if not items:
            return None, None
        
        # Extract coordinates from path items
        points = []
        for item in items:
            if item[0] in ['l', 'm']:  # line_to, move_to
                points.append((item[1].x, item[1].y))
            elif item[0] == 'c':  # curve_to
                # For curves, we'll take the end point
                points.append((item[3].x, item[3].y))
        
        if len(points) < 2:
            return None, None
        
        # Calculate path properties
        total_length = 0
        angles = []
        
        for i in range(1, len(points)):
            x1, y1 = points[i-1]
            x2, y2 = points[i]
            
            # Calculate segment length
            length = math.sqrt((x2 - x1)**2 + (y2 - y1)**2)
            total_length += length
            
            # Calculate angle
            if length > 0:
                angle = math.atan2(y2 - y1, x2 - x1)
                angles.append(angle)
        
        if total_length < 10:  # Skip very short paths
            return None, None
        
        # Determine bounding box
        x_coords = [p[0] for p in points]
        y_coords = [p[1] for p in points]
        bbox = fitz.Rect(min(x_coords), min(y_coords), max(x_coords), max(y_coords))
        
        element_data = {
            'points': points,
            'length': total_length,
            'bbox': bbox,
            'angles': angles,
            'stroke_width': path.get('width', 1.0),
            'color': path.get('stroke', None)
        }
        
        # Classify the path
        if _is_arrow_path(path, points, angles):
            return 'arrows', element_data
        elif _is_straight_line(points, angles):
            return 'lines', element_data
        elif len(points) > 2 and _has_curves(items):
            return 'curves', element_data
        elif _is_shape(points, angles):
            return 'shapes', element_data
        
        return None, None
        
    except Exception:
        return None, None


def _is_arrow_path(path: Dict, points: List[Tuple[float, float]], angles: List[float]) -> bool:
    """Check if a path represents an arrow."""
    try:
        # Look for arrow markers or specific path patterns
        items = path.get('items', [])
        
        # Check for arrowhead markers (common in PDF drawing)
        if any('arrow' in str(item).lower() for item in items):
            return True
        
        # Check for arrowhead-like angle patterns at the end
        if len(angles) >= 3:
            # Look for sharp angle changes at the end (typical arrowhead pattern)
            last_angles = angles[-3:]
            angle_changes = []
            for i in range(1, len(last_angles)):
                change = abs(last_angles[i] - last_angles[i-1])
                # Normalize angle difference
                if change > math.pi:
                    change = 2 * math.pi - change
                angle_changes.append(change)
            
            # If there are sharp angle changes (> 120 degrees), might be arrowhead
            if any(change > math.pi * 2/3 for change in angle_changes):
                return True
        
        return False
    except Exception:
        return False


def _is_straight_line(points: List[Tuple[float, float]], angles: List[float]) -> bool:
    """Check if points form approximately straight lines."""
    if len(points) < 2:
        return False
    
    if len(angles) <= 1:
        return True
    
    # Check if all angles are similar (straight line)
    first_angle = angles[0]
    angle_threshold = math.pi / 12  # 15 degrees
    
    return all(abs(angle - first_angle) < angle_threshold or 
              abs(abs(angle - first_angle) - math.pi) < angle_threshold 
              for angle in angles)


def _has_curves(items: List) -> bool:
    """Check if path contains curve commands."""
    return any(item[0] == 'c' for item in items)


def _is_shape(points: List[Tuple[float, float]], angles: List[float]) -> bool:
    """Check if points form a closed shape."""
    if len(points) < 3:
        return False
    
    # Check if path is closed (first and last points are close)
    first_point = points[0]
    last_point = points[-1]
    distance = math.sqrt((first_point[0] - last_point[0])**2 + 
                        (first_point[1] - last_point[1])**2)
    
    return distance < 5  # Close enough to be considered closed


def _detect_regions_with_drawing_elements(
    page: fitz.Page,
    drawing_elements: Dict[str, List[Dict]],
    margin: float = 10.0,
    min_area: float = 500.0,
    min_elements: int = 2
) -> List[Dict]:
    """
    Detect diagram regions based on concentration of drawing elements.
    
    Args:
        page: PyMuPDF page object
        drawing_elements: Dictionary of detected drawing elements
        margin: Margin around detected regions
        min_area: Minimum area for a region
        min_elements: Minimum number of drawing elements for a region
        
    Returns:
        List of detected regions
    """
    regions = []
    page_rect = page.rect
    
    # Combine all drawing elements
    all_elements = []
    for element_type, elements in drawing_elements.items():
        for element in elements:
            element['type'] = element_type
            all_elements.append(element)
    
    if len(all_elements) < min_elements:
        return regions
    
    # Group nearby drawing elements
    element_clusters = _cluster_drawing_elements(all_elements, max_distance=100.0)
    
    for cluster in element_clusters:
        if len(cluster) >= min_elements:
            # Create bounding box for cluster
            all_bboxes = [elem['bbox'] for elem in cluster]
            union_bbox = all_bboxes[0]
            for bbox in all_bboxes[1:]:
                union_bbox |= bbox
            
            # Expand with margin
            expanded = fitz.Rect(
                max(page_rect.x0, union_bbox.x0 - margin),
                max(page_rect.y0, union_bbox.y0 - margin),
                min(page_rect.x1, union_bbox.x1 + margin),
                min(page_rect.y1, union_bbox.y1 + margin),
            )
            
            area = expanded.width * expanded.height
            if area >= min_area:
                # Count different types of elements
                element_counts = {}
                total_length = 0
                for elem in cluster:
                    elem_type = elem['type']
                    element_counts[elem_type] = element_counts.get(elem_type, 0) + 1
                    total_length += elem.get('length', 0)
                
                regions.append({
                    'rect': expanded,
                    'area': area,
                    'type': 'drawing_based',
                    'element_count': len(cluster),
                    'element_types': element_counts,
                    'total_drawing_length': total_length,
                    'drawing_density': total_length / area if area > 0 else 0
                })
    
    return regions


def _cluster_drawing_elements(elements: List[Dict], max_distance: float = 100.0) -> List[List[Dict]]:
    """
    Cluster nearby drawing elements.
    
    Args:
        elements: List of drawing elements with bbox
        max_distance: Maximum distance for clustering
        
    Returns:
        List of clusters
    """
    if not elements:
        return []
    
    clusters = []
    used = set()
    
    for i, element in enumerate(elements):
        if i in used:
            continue
        
        cluster = [element]
        used.add(i)
        
        # Find nearby elements
        elem_center = (
            (element['bbox'].x0 + element['bbox'].x1) / 2,
            (element['bbox'].y0 + element['bbox'].y1) / 2
        )
        
        for j, other_element in enumerate(elements):
            if j in used:
                continue
            
            other_center = (
                (other_element['bbox'].x0 + other_element['bbox'].x1) / 2,
                (other_element['bbox'].y0 + other_element['bbox'].y1) / 2
            )
            
            distance = math.sqrt(
                (elem_center[0] - other_center[0])**2 + 
                (elem_center[1] - other_center[1])**2
            )
            
            if distance <= max_distance:
                cluster.append(other_element)
                used.add(j)
        
        if len(cluster) >= 1:  # Keep all clusters
            clusters.append(cluster)
    
    return clusters


def detect_diagram_regions(
    page: fitz.Page,
    min_blocks: int = 3,
    y_range: Optional[Tuple[float, float]] = None,
    margin: float = 5.0,
    min_area: float = 1000.0,
    *,
    min_area_ratio: float = 0.01,  # new: minimum fraction of page area
    max_chars: int = 200,          # new: maximum text characters per region
    include_drawing_elements: bool = True,  # new: include arrow/line detection
    min_drawing_elements: int = 2   # new: minimum drawing elements for region
) -> List[Dict]:
    """
    Detect potential diagram regions on a PDF page.
    Now includes detection of drawing elements (arrows, lines, curves).
    """
    page_rect = page.rect
    page_area = page_rect.width * page_rect.height

    regions = []

    # Original text-based detection
    blocks = page.get_text("blocks")
    text_regions = []
    
    if blocks:
        # Filter blocks by vertical range and remove trivial ones
        filtered_blocks = []
        for blk in blocks:
            x0, y0, x1, y1, text, block_no, block_type = blk
            if y_range is not None:
                lo, hi = y_range
                if not (lo * page_rect.height <= y0 <= hi * page_rect.height):
                    continue
            if text.strip() and (x1 - x0) > 10 and (y1 - y0) > 5:
                filtered_blocks.append({
                    'rect': fitz.Rect(x0, y0, x1, y1),
                    'text': text.strip(),
                    'block_no': block_no
                })

        if len(filtered_blocks) >= min_blocks:
            # Group nearby blocks into clusters
            clusters = _cluster_blocks(filtered_blocks, max_distance=50.0)
            for cluster in clusters:
                if len(cluster) >= min_blocks:
                    # union the rectangles
                    union_rect = cluster[0]['rect']
                    for blk in cluster[1:]:
                        union_rect |= blk['rect']

                    # count characters in cluster
                    char_count = sum(len(blk['text']) for blk in cluster)

                    # expand with margin, clip to page
                    expanded = fitz.Rect(
                        max(page_rect.x0, union_rect.x0 - margin),
                        max(page_rect.y0, union_rect.y0 - margin),
                        min(page_rect.x1, union_rect.x1 + margin),
                        min(page_rect.y1, union_rect.y1 + margin),
                    )
                    area = expanded.width * expanded.height
                    area_ratio = area / page_area if page_area else 0.0

                    # apply filters
                    if (
                        area >= min_area and
                        area_ratio >= min_area_ratio and
                        char_count <= max_chars
                    ):
                        text_regions.append({
                            'rect': expanded,
                            'block_count': len(cluster),
                            'area': area,
                            'type': 'text_based',
                            'char_count': char_count
                        })

            # also find isolated large blocks (e.g. figures)
            text_regions.extend(
                _find_isolated_regions(
                    filtered_blocks,
                    page_rect,
                    margin,
                    min_area,
                    min_area_ratio=min_area_ratio
                )
            )

    regions.extend(text_regions)

    # New drawing-based detection
    if include_drawing_elements:
        drawing_elements = _detect_drawing_elements(page)
        
        # Count total drawing elements
        total_drawing_elements = sum(len(elements) for elements in drawing_elements.values())
        
        if total_drawing_elements >= min_drawing_elements:
            drawing_regions = _detect_regions_with_drawing_elements(
                page,
                drawing_elements,
                margin=margin,
                min_area=min_area,
                min_elements=min_drawing_elements
            )
            regions.extend(drawing_regions)

    return _remove_overlapping_regions(regions)


def _cluster_blocks(blocks: List[Dict], max_distance: float = 50.0) -> List[List[Dict]]:
    """
    Cluster nearby text blocks that might belong to the same diagram.
    
    Args:
        blocks: List of block dictionaries with 'rect' key
        max_distance: Maximum distance between blocks to consider them in same cluster
        
    Returns:
        List of clusters, where each cluster is a list of blocks
    """
    if not blocks:
        return []
    
    clusters = []
    used = set()
    
    for i, block in enumerate(blocks):
        if i in used:
            continue
            
        cluster = [block]
        used.add(i)
        
        # Find all blocks close to this one
        for j, other_block in enumerate(blocks):
            if j in used:
                continue
                
            # Calculate distance between block centers
            center1 = (block['rect'].x0 + block['rect'].x1) / 2, (block['rect'].y0 + block['rect'].y1) / 2
            center2 = (other_block['rect'].x0 + other_block['rect'].x1) / 2, (other_block['rect'].y0 + other_block['rect'].y1) / 2
            
            distance = ((center1[0] - center2[0]) ** 2 + (center1[1] - center2[1]) ** 2) ** 0.5
            
            if distance <= max_distance:
                cluster.append(other_block)
                used.add(j)
        
        if len(cluster) >= 2:  # Only keep clusters with multiple blocks
            clusters.append(cluster)
    
    return clusters



def _remove_overlapping_regions(regions: List[Dict]) -> List[Dict]:
    """
    Remove overlapping regions, keeping the larger ones.
    
    Args:
        regions: List of region dictionaries with 'rect' and 'area' keys
        
    Returns:
        Filtered list of non-overlapping regions
    """
    if len(regions) <= 1:
        return regions
    
    # Sort by area (descending) to prioritize larger regions
    sorted_regions = sorted(regions, key=lambda r: r['area'], reverse=True)
    
    filtered = []
    
    for region in sorted_regions:
        overlaps = False
        
        for existing in filtered:
            # Check if regions overlap significantly (>30% overlap)
            intersection = region['rect'] & existing['rect']
            if intersection:
                overlap_area = intersection.width * intersection.height
                smaller_area = min(region['area'], existing['area'])
                
                if overlap_area > 0.3 * smaller_area:
                    overlaps = True
                    break
        
        if not overlaps:
            filtered.append(region)
    
    return filtered

def extract_all_diagrams(
    pdf_path: str,
    zoom: float = 2.0,
    margin: float = 5.0,
    min_blocks: int = 3,
    min_area: float = 1000.0,
    y_range_full: Optional[Tuple[float, float]] = None,
    include_full_page_scan: bool = False,  # changed default to False
    *,
    min_area_ratio: float = 0.01,
    max_chars: int = 200,
    include_drawing_elements: bool = True,
    min_drawing_elements: int = 2
) -> List[Dict]:
    """
    Extract all diagrams from a PDF file and return them as base64-encoded images.
    Now includes detection of drawing elements (arrows, lines, curves).
    """
    pdf_file = Path(pdf_path)
    if not pdf_file.is_file():
        raise FileNotFoundError(f"PDF file not found: {pdf_path}")
    doc = fitz.open(str(pdf_file))

    all_diagrams = []
    for page_num in range(len(doc)):
        page = doc[page_num]
        regions = detect_diagram_regions(
            page,
            min_blocks=min_blocks,
            y_range=y_range_full,
            margin=margin,
            min_area=min_area,
            min_area_ratio=min_area_ratio,
            max_chars=max_chars,
            include_drawing_elements=include_drawing_elements,
            min_drawing_elements=min_drawing_elements
        )
        for region in regions:
            # Extract the rect safely
            region_rect = region.get('rect')
            if isinstance(region_rect, fitz.Rect):
                diagram_data = _extract_region_as_base64(page, region_rect, zoom, page_num)
                # Add metadata safely
                area_val = region.get('area', 0)
                if isinstance(area_val, (int, float)):
                    diagram_data['area'] = area_val
                
                block_count_val = region.get('block_count', 0)
                if isinstance(block_count_val, int):
                    diagram_data['block_count'] = block_count_val
                
                type_val = region.get('type', 'diagram')
                if isinstance(type_val, str):
                    diagram_data['type'] = type_val
                
                # Add drawing-specific metadata if present
                element_count = region.get('element_count')
                if isinstance(element_count, int):
                    diagram_data['element_count'] = element_count
                    
                element_types = region.get('element_types')
                if element_types is not None:
                    diagram_data['element_types'] = str(element_types)
                    
                total_drawing_length = region.get('total_drawing_length')
                if isinstance(total_drawing_length, (int, float)):
                    diagram_data['total_drawing_length'] = total_drawing_length
                    
                drawing_density = region.get('drawing_density')
                if isinstance(drawing_density, (int, float)):
                    diagram_data['drawing_density'] = drawing_density
                    
                all_diagrams.append(diagram_data)

        # optionally fall back to full page
        if include_full_page_scan and not regions:
            full_page_data = _extract_region_as_base64(page, page.rect, zoom, page_num)
            full_page_data['area'] = page.rect.width * page.rect.height
            full_page_data['block_count'] = 0
            full_page_data['type'] = 'full_page'
            all_diagrams.append(full_page_data)

    doc.close()
    return all_diagrams


def _find_isolated_regions(
    blocks: List[Dict],
    page_rect: fitz.Rect,
    margin: float,
    min_area: float,
    *,
    min_area_ratio: float = 0.01
) -> List[Dict]:
    """
    Find isolated content regions that might be tables or figures.
    """
    regions = []
    if not blocks:
        return regions

    avg_w = sum(b['rect'].width for b in blocks) / len(blocks)
    avg_h = sum(b['rect'].height for b in blocks) / len(blocks)

    for blk in blocks:
        rect = blk['rect']
        if rect.width > avg_w * 2 or rect.height > avg_h * 3:
            expanded = fitz.Rect(
                max(page_rect.x0, rect.x0 - margin),
                max(page_rect.y0, rect.y0 - margin),
                min(page_rect.x1, rect.x1 + margin),
                min(page_rect.y1, rect.y1 + margin),
            )
            area = expanded.width * expanded.height
            area_ratio = area / (page_rect.width * page_rect.height) if page_rect.width * page_rect.height else 0.0
            if area >= min_area and area_ratio >= min_area_ratio:
                regions.append({
                    'rect': expanded,
                    'block_count': 1,
                    'area': area,
                    'type': 'isolated'
                })
    return regions

def _extract_region_as_base64(
    page: fitz.Page, 
    rect: fitz.Rect, 
    zoom: float, 
    page_num: int
) -> Dict:
    """
    Extract a specific region from a page as a base64-encoded image.
    
    Args:
        page: PyMuPDF page object
        rect: Rectangle defining the region to extract
        zoom: Scale factor for rendering
        page_num: Page number (0-indexed)
        
    Returns:
        Dictionary with image data and metadata
    """
    # Render the region
    mat = fitz.Matrix(zoom, zoom)
    pix = page.get_pixmap(matrix=mat, clip=rect)
    
    # Convert to PNG bytes
    png_data = pix.tobytes("png")
    
    # Encode as base64
    image_base64 = base64.b64encode(png_data).decode('utf-8')
    
    return {
        'page': page_num,
        'coordinates': (rect.x0, rect.y0, rect.x1, rect.y1),
        'image_base64': image_base64,
        'width': pix.width,
        'height': pix.height
    }


def count_diagrams(pdf_path: str, **kwargs) -> int:
    """
    Count the total number of diagrams in a PDF file.
    
    Args:
        pdf_path: Path to the PDF file
        **kwargs: Additional arguments passed to extract_all_diagrams
        
    Returns:
        Total number of detected diagrams
    """
    diagrams = extract_all_diagrams(pdf_path, **kwargs)
    return len(diagrams)


def save_diagrams_to_files(
    pdf_path: str,
    output_dir: Optional[str] = None,
    **kwargs
) -> List[str]:
    """
    Extract diagrams and save them as individual PNG files.
    
    Args:
        pdf_path: Path to the PDF file
        output_dir: Directory to save extracted images (default: same as PDF)
        **kwargs: Additional arguments passed to extract_all_diagrams
        
    Returns:
        List of saved file paths
    """
    if output_dir is None:
        output_dir = str(Path(pdf_path).parent)
    
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    diagrams = extract_all_diagrams(pdf_path, **kwargs)
    saved_files = []
    
    pdf_name = Path(pdf_path).stem
    
    for i, diagram in enumerate(diagrams):
        # Create filename with page and coordinates info
        page_num = diagram.get('page', 0)
        diagram_type = diagram.get('type', 'diagram')
        filename = f"{pdf_name}_page{page_num}_diagram{i}_{diagram_type}.png"
        file_path = output_path / filename
        
        # Decode base64 and save
        image_b64 = diagram.get('image_base64', '')
        if isinstance(image_b64, str):
            image_data = base64.b64decode(image_b64)
            file_path.write_bytes(image_data)
        
        saved_files.append(str(file_path))
    
    return saved_files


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


def save_diagram_images_to_temp(diagrams: List[Dict]) -> List[str]:
    """
    Save diagram images to temporary files for display.
    
    Args:
        diagrams: List of diagram dictionaries with base64 images
        
    Returns:
        List of temporary file paths
    """
    import tempfile
    temp_files = []
    
    for i, diagram in enumerate(diagrams):
        image_b64 = diagram.get('image_base64', '')
        if isinstance(image_b64, str) and image_b64:
            try:
                # Decode base64 to image data
                image_data = base64.b64decode(image_b64)
                
                # Create temporary file
                temp_file = tempfile.NamedTemporaryFile(
                    suffix=f'_diagram_{i+1}.png', 
                    delete=False
                )
                temp_file.write(image_data)
                temp_file.close()
                
                temp_files.append(temp_file.name)
                
            except Exception as e:
                print(f"Error saving diagram {i+1}: {e}")
    
    return temp_files


def display_diagrams_inline(diagrams: List[Dict]) -> None:
    """
    Display diagrams inline in Jupyter notebooks or save to files.
    
    Args:
        diagrams: List of diagram dictionaries with base64 images
    """
    if not diagrams:
        print("No diagrams to display.")
        return
    
    try:
        # Check if we're in a Jupyter environment
        from IPython.display import Image as IPImage
        from IPython.display import display
        IN_JUPYTER = True
    except ImportError:
        IN_JUPYTER = False
    
    if IN_JUPYTER:
        # Display inline in Jupyter
        for i, diagram in enumerate(diagrams):
            image_b64 = diagram.get('image_base64', '')
            if isinstance(image_b64, str) and image_b64:
                print(f"Diagram {i+1} (Page {diagram.get('page', 'unknown')}, Type: {diagram.get('type', 'unknown')})")
                display(IPImage(data=base64.b64decode(image_b64)))
                print("-" * 50)
    else:
        # Fall back to saving temporary files and showing paths
        print("Saving diagrams to temporary files for viewing...")
        temp_files = save_diagram_images_to_temp(diagrams)
        
        for i, (diagram, temp_file) in enumerate(zip(diagrams, temp_files)):
            print(f"Diagram {i+1}:")
            print(f"  Page: {diagram.get('page', 'unknown')}")
            print(f"  Type: {diagram.get('type', 'unknown')}")  
            print(f"  Saved to: {temp_file}")
            print(f"  You can view this image by opening: {temp_file}")
            print("-" * 50)


def display_diagrams_summary(
    diagrams: List[Dict],
    show_images: bool = True
) -> None:
    """
    Display a comprehensive summary of detected diagrams with optional images.
    
    Args:
        diagrams: List of diagram dictionaries
        show_images: Whether to display the actual images
    """
    if not diagrams:
        print("No diagrams detected.")
        return
    
    print(f"Found {len(diagrams)} diagram(s):")
    print("=" * 60)
    
    for i, diagram in enumerate(diagrams):
        print(f"\nDiagram {i+1}:")
        print(f"  📄 Page: {diagram.get('page', 'unknown')}")
        print(f"  📐 Coordinates: {diagram.get('coordinates', 'unknown')}")
        print(f"  📏 Size: {diagram.get('width', 0)}x{diagram.get('height', 0)} pixels")
        print(f"  🏷️  Type: {diagram.get('type', 'unknown')}")
        
        # Area and block info
        area = diagram.get('area', 0)
        if area > 0:
            print(f"  📊 Area: {area:.0f} square units")
        
        block_count = diagram.get('block_count', 0)
        if block_count > 0:
            print(f"  📝 Text blocks: {block_count}")
        
        # Drawing-specific info
        if 'element_count' in diagram:
            print(f"  ✏️  Drawing elements: {diagram['element_count']}")
        
        if 'element_types' in diagram:
            print(f"  🎨 Element types: {diagram['element_types']}")
        
        if 'total_drawing_length' in diagram:
            print(f"  📏 Total drawing length: {diagram['total_drawing_length']:.1f}")
        
        if 'drawing_density' in diagram:
            print(f"  🔍 Drawing density: {diagram['drawing_density']:.4f}")
        
        # Base64 info
        image_b64 = diagram.get('image_base64', '')
        if isinstance(image_b64, str) and image_b64:
            print(f"  💾 Base64 length: {len(image_b64)} characters")
        
        print("-" * 50)
    
    if show_images:
        print("\nDisplaying extracted diagrams...")
        try:
            display_diagrams(diagrams)
        except Exception as e:
            print(f"Matplotlib display failed ({e}). Trying alternative display...")
            display_diagrams_inline(diagrams)


# Example usage and testing
if __name__ == "__main__":
    import dotenv
    dotenv.load_dotenv()
    import os
    import sys
    REPO_PATH = os.getenv("REPO_PATH")
    
    # Try to import display libraries
    try:
        import matplotlib.image as mpimg
        import matplotlib.pyplot as plt
        import numpy as np
        from PIL import Image
        DISPLAY_AVAILABLE = True
    except ImportError:
        print("Warning: matplotlib and/or PIL not available. Images will not be displayed.")
        DISPLAY_AVAILABLE = False
    
    pdf_path = f"{REPO_PATH}/data/clinical_guidelines/NCCN/ampullary.pdf"
    diagrams = extract_all_diagrams(pdf_path)

    print(f"Extracted {len(diagrams)} diagrams from {pdf_path}")
    
    # Use the comprehensive display function
    display_diagrams_summary(diagrams, show_images=True)
        
    