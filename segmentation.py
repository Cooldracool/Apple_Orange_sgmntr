"""Stage B & Stage C: Background Segmentation and Watershed Instance Separation."""

from dataclasses import dataclass
import cv2
import numpy as np


def estimate_background_lab(
    lab_image: np.ndarray, border_fraction: float = 0.05
) -> np.ndarray:
    """Estimate the white/neutral background LAB colour from image border strips.

    Sampling the outer border avoids hardcoding coordinates. Filtering to the
    brighter half of border pixels before taking the per-channel median keeps
    the estimate locked onto the background even if a fruit touches an edge.
    """
    if lab_image.ndim != 3 or lab_image.shape[2] != 3:
        raise ValueError(
            f"Expected a 3-channel LAB image, got shape {lab_image.shape}."
        )
    if not (0.0 < border_fraction < 0.5):
        raise ValueError(
            f"border_fraction must be between 0 and 0.5, got {border_fraction}."
        )

    height, width = lab_image.shape[:2]
    margin_y = max(2, int(round(height * border_fraction)))
    margin_x = max(2, int(round(width * border_fraction)))

    border_mask = np.zeros((height, width), dtype=bool)
    border_mask[:margin_y, :] = True
    border_mask[-margin_y:, :] = True
    border_mask[:, :margin_x] = True
    border_mask[:, -margin_x:] = True

    border_pixels = lab_image[border_mask].astype(np.float32)

    # Keep pixels in the upper half of lightness (L channel) so any foreground
    # object or shadow intersecting the border does not skew the white estimate.
    l_median = np.median(border_pixels[:, 0])
    bright_border_pixels = border_pixels[border_pixels[:, 0] >= l_median]
    if bright_border_pixels.size == 0:
        bright_border_pixels = border_pixels

    bg_lab = np.median(bright_border_pixels, axis=0)
    return bg_lab.astype(np.float32)


def compute_lab_features(
    lab_image: np.ndarray,
    bg_lab: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute per-pixel chromaticity distance and luminance drop from background.

    Chromaticity distance sqrt((A - A_bg)^2 + (B - B_bg)^2) stays near zero on
    both white paper and neutral grey cast shadows, while remaining high on
    coloured fruit skin. Luminance drop (L_bg - L) distinguishes bright pale
    fruit highlights (small L drop) from darker shadow crevices between fruits.
    """
    if lab_image.ndim != 3 or lab_image.shape[2] != 3:
        raise ValueError(
            f"Expected a 3-channel LAB image, got shape {lab_image.shape}."
        )

    lab_float = lab_image.astype(np.float32)
    diff = lab_float - bg_lab.reshape(1, 1, 3)

    chroma_distance = np.sqrt(diff[:, :, 1] ** 2 + diff[:, :, 2] ** 2)
    luminance_drop = np.maximum(0.0, float(bg_lab[0]) - lab_float[:, :, 0])
    return chroma_distance, luminance_drop


def create_foreground_mask(
    chroma_distance: np.ndarray,
    luminance_drop: np.ndarray,
    threshold: float | None = None,
    chroma_otsu_scale: float = 0.42,
    bright_chroma_scale: float = 0.34,
    bright_luminance_margin: float = 40.0,
) -> tuple[np.ndarray, float, float]:
    """Create a binary foreground mask using chromaticity and luminance cues.

    Otsu thresholding on chromaticity alone places the threshold near the
    midpoint between neutral background (~0-3) and saturated fruit skin
    (~50-85), cutting off pale cream apple patches and glossy highlights.
    Scaling the Otsu chromaticity threshold places the cut in the valley above
    cast shadows (~1-10), and relaxing it slightly in bright regions (where
    dark cast shadows cannot exist) fills pale fruit highlights cleanly.
    """
    if threshold is not None:
        base_thresh = float(threshold)
        bright_thresh = base_thresh * (bright_chroma_scale / chroma_otsu_scale)
    else:
        chroma_u8 = np.clip(np.round(chroma_distance), 0, 255).astype(np.uint8)
        otsu_thresh, _ = cv2.threshold(
            chroma_u8, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU
        )
        base_thresh = max(12.0, float(otsu_thresh) * chroma_otsu_scale)
        bright_thresh = max(10.0, float(otsu_thresh) * bright_chroma_scale)

    is_chromatic_fg = chroma_distance > base_thresh
    is_bright_highlight_fg = (luminance_drop < bright_luminance_margin) & (
        chroma_distance > bright_thresh
    )

    mask = (is_chromatic_fg | is_bright_highlight_fg).astype(np.uint8) * 255
    return mask, base_thresh, bright_thresh


def clean_foreground_mask(
    binary_mask: np.ndarray,
    open_kernel_size: int = 3,
    close_kernel_size: int = 5,
) -> np.ndarray:
    """Clean the binary mask with gentle elliptical opening and closing.

    Using smaller elliptical kernels (3x3 open, 5x5 close) removes isolated
    speckles and small specular pinholes inside fruits while preserving narrow
    concavities and real background crevices between touching fruits.
    """
    if open_kernel_size <= 0 or open_kernel_size % 2 == 0:
        raise ValueError(
            f"open_kernel_size must be a positive odd integer, got {open_kernel_size}."
        )
    if close_kernel_size <= 0 or close_kernel_size % 2 == 0:
        raise ValueError(
            f"close_kernel_size must be a positive odd integer, got {close_kernel_size}."
        )

    open_kernel = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE, (open_kernel_size, open_kernel_size)
    )
    close_kernel = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE, (close_kernel_size, close_kernel_size)
    )

    opened = cv2.morphologyEx(binary_mask, cv2.MORPH_OPEN, open_kernel)
    cleaned = cv2.morphologyEx(opened, cv2.MORPH_CLOSE, close_kernel)
    return cleaned


def segment_background(
    lab_image: np.ndarray,
    border_fraction: float = 0.05,
    threshold: float | None = None,
    open_kernel_size: int = 3,
    close_kernel_size: int = 5,
) -> dict[str, np.ndarray | float]:
    """Run Stage B background segmentation and morphological mask cleaning."""
    bg_lab = estimate_background_lab(lab_image, border_fraction=border_fraction)
    chroma_distance, luminance_drop = compute_lab_features(lab_image, bg_lab)
    raw_mask, chroma_threshold, bright_threshold = create_foreground_mask(
        chroma_distance,
        luminance_drop,
        threshold=threshold,
    )
    cleaned_mask = clean_foreground_mask(
        raw_mask,
        open_kernel_size=open_kernel_size,
        close_kernel_size=close_kernel_size,
    )

    return {
        "bg_lab": bg_lab,
        "chroma_distance": chroma_distance,
        "luminance_drop": luminance_drop,
        "threshold": chroma_threshold,
        "bright_threshold": bright_threshold,
        "raw_mask": raw_mask,
        "cleaned_mask": cleaned_mask,
    }


@dataclass(frozen=True)
class WatershedConfig:
    """Configurable parameters for Stage C distance-transform watershed separation."""

    boundary_blur_kernel: int = 11
    boundary_grad_percentile: float = 84.0
    max_internal_hole_area: int = 250
    distance_mask_size: int = 5
    fg_threshold_ratio: float = 0.45
    seed_open_kernel_size: int = 5
    min_seed_area: int = 80
    peak_tighten_ratio: float = 0.65
    bg_dilate_kernel_size: int = 3
    bg_dilate_iterations: int = 2
    post_open_kernel_size: int = 7
    min_instance_area: int = 400
    use_boundary_cues: bool = True


def _fill_small_enclosed_holes(
    binary_mask: np.ndarray, max_hole_area: int
) -> np.ndarray:
    """Fill small enclosed background holes (e.g., fruit stem dots) inside foreground."""
    if max_hole_area <= 0:
        return binary_mask.copy()

    filled = binary_mask.copy()
    height, width = filled.shape
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(255 - filled)
    for idx in range(1, num_labels):
        x, y, bw, bh, area = stats[idx]
        touches_border = (
            x == 0 or y == 0 or (x + bw) >= width or (y + bh) >= height
        )
        if not touches_border and area <= max_hole_area:
            filled[labels == idx] = 255
    return filled


def compute_boundary_separated_mask(
    bgr_image: np.ndarray,
    cleaned_mask: np.ndarray,
    blur_kernel_size: int = 11,
    grad_percentile: float = 84.0,
    max_hole_area: int = 250,
) -> np.ndarray:
    """Suppress strong inter-fruit colour gradients inside the foreground mask.

    In a dense 2D cluster of touching fruits, a binary distance transform peaks
    only at the cluster center rather than at each fruit center. Subtracting the
    strongest smoothed LAB gradients lets the distance transform peak inside
    each individual fruit before watershed flooding restores full boundaries.
    """
    if blur_kernel_size <= 0 or blur_kernel_size % 2 == 0:
        raise ValueError(
            f"blur_kernel_size must be a positive odd integer, got {blur_kernel_size}."
        )

    smoothed = cv2.GaussianBlur(
        bgr_image, (blur_kernel_size, blur_kernel_size), sigmaX=0
    )
    lab_smooth = cv2.cvtColor(smoothed, cv2.COLOR_BGR2LAB).astype(np.float32)

    grad_sq = np.zeros(lab_smooth.shape[:2], dtype=np.float32)
    for ch in range(3):
        gx = cv2.Scharr(lab_smooth[:, :, ch], cv2.CV_32F, 1, 0)
        gy = cv2.Scharr(lab_smooth[:, :, ch], cv2.CV_32F, 0, 1)
        grad_sq += gx ** 2 + gy ** 2
    grad_mag = np.sqrt(grad_sq)

    fg_pixels = cleaned_mask > 0
    if not np.any(fg_pixels):
        return cleaned_mask.copy()

    edge_thresh = np.percentile(grad_mag[fg_pixels], grad_percentile)
    separated = cleaned_mask.copy()
    separated[(grad_mag > edge_thresh) & fg_pixels] = 0

    return _fill_small_enclosed_holes(separated, max_hole_area=max_hole_area)


def identify_sure_foreground(
    distance_map: np.ndarray,
    fg_threshold_ratio: float = 0.45,
    seed_open_kernel_size: int = 5,
    min_seed_area: int = 80,
    peak_tighten_ratio: float = 0.65,
) -> np.ndarray:
    """Extract compact per-fruit foreground seed markers from the distance transform."""
    max_dist = float(distance_map.max())
    if max_dist <= 0.0:
        return np.zeros(distance_map.shape, dtype=np.uint8)

    _, init_fg = cv2.threshold(
        distance_map, fg_threshold_ratio * max_dist, 255, cv2.THRESH_BINARY
    )
    init_fg = init_fg.astype(np.uint8)

    if seed_open_kernel_size > 1:
        open_kernel = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE, (seed_open_kernel_size, seed_open_kernel_size)
        )
        init_fg = cv2.morphologyEx(init_fg, cv2.MORPH_OPEN, open_kernel)

    # Tighten each seed around its own local distance peak so large un-textured
    # fruits do not keep tails extending toward inter-fruit shadow pockets.
    num_seeds, labels, stats, _ = cv2.connectedComponentsWithStats(init_fg)
    sure_fg = np.zeros_like(init_fg)
    for idx in range(1, num_seeds):
        if stats[idx, cv2.CC_STAT_AREA] < min_seed_area:
            continue
        comp_mask = labels == idx
        local_peak = float(distance_map[comp_mask].max())
        sure_fg[comp_mask & (distance_map >= peak_tighten_ratio * local_peak)] = 255

    return sure_fg


def extract_fruit_instances(
    watershed_markers: np.ndarray,
    cleaned_mask: np.ndarray,
    num_markers: int,
    post_open_kernel_size: int = 7,
    min_instance_area: int = 400,
) -> list[dict[str, object]]:
    """Extract individual fruit masks, bounding boxes, and areas after watershed."""
    open_kernel = None
    if post_open_kernel_size > 1:
        open_kernel = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE, (post_open_kernel_size, post_open_kernel_size)
        )

    instances: list[dict[str, object]] = []
    fg_bool = cleaned_mask > 0

    for marker_label in range(2, num_markers + 1):
        raw_inst = ((watershed_markers == marker_label) & fg_bool).astype(
            np.uint8
        ) * 255
        if not np.any(raw_inst):
            continue

        if open_kernel is not None:
            opened = cv2.morphologyEx(raw_inst, cv2.MORPH_OPEN, open_kernel)
            n_comp, comp_labels, comp_stats, _ = cv2.connectedComponentsWithStats(
                opened
            )
            if n_comp <= 1:
                continue
            largest_idx = 1 + int(np.argmax(comp_stats[1:, cv2.CC_STAT_AREA]))
            inst_mask = ((comp_labels == largest_idx) & fg_bool).astype(np.uint8) * 255
        else:
            inst_mask = raw_inst

        area = int(np.count_nonzero(inst_mask))
        if area < min_instance_area:
            continue

        ys, xs = np.where(inst_mask > 0)
        x_min, x_max = int(xs.min()), int(xs.max())
        y_min, y_max = int(ys.min()), int(ys.max())
        bbox = (x_min, y_min, x_max - x_min + 1, y_max - y_min + 1)
        centroid = (float(xs.mean()), float(ys.mean()))

        instances.append(
            {
                "marker_label": marker_label,
                "mask": inst_mask,
                "bbox": bbox,
                "area": area,
                "centroid": centroid,
            }
        )

    # Order instances consistently from top-to-bottom, left-to-right.
    instances.sort(key=lambda item: (item["bbox"][1], item["bbox"][0]))
    for idx, item in enumerate(instances, start=1):
        item["id"] = idx

    return instances


def separate_fruit_instances(
    preprocessed_bgr: np.ndarray,
    cleaned_mask: np.ndarray,
    config: WatershedConfig | None = None,
) -> dict[str, object]:
    """Run Stage C: distance transform + marker-controlled watershed separation."""
    cfg = config or WatershedConfig()

    if cfg.use_boundary_cues:
        seed_source_mask = compute_boundary_separated_mask(
            preprocessed_bgr,
            cleaned_mask,
            blur_kernel_size=cfg.boundary_blur_kernel,
            grad_percentile=cfg.boundary_grad_percentile,
            max_hole_area=cfg.max_internal_hole_area,
        )
    else:
        seed_source_mask = cleaned_mask

    # 1. Distance transform (Euclidean L2 distance to nearest zero pixel).
    distance_map = cv2.distanceTransform(
        seed_source_mask, cv2.DIST_L2, cfg.distance_mask_size
    )

    # 2. Foreground seed regions via configurable distance thresholding.
    sure_fg = identify_sure_foreground(
        distance_map,
        fg_threshold_ratio=cfg.fg_threshold_ratio,
        seed_open_kernel_size=cfg.seed_open_kernel_size,
        min_seed_area=cfg.min_seed_area,
        peak_tighten_ratio=cfg.peak_tighten_ratio,
    )

    # 3. Sure background via morphological dilation of the cleaned mask.
    dilate_kernel = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE, (cfg.bg_dilate_kernel_size, cfg.bg_dilate_kernel_size)
    )
    sure_bg = cv2.dilate(
        cleaned_mask, dilate_kernel, iterations=cfg.bg_dilate_iterations
    )

    # 4. Unknown region = sure_bg minus sure_fg.
    unknown_region = cv2.subtract(sure_bg, sure_fg)

    # 5. Connected components on sure_fg -> watershed markers (0=unknown, 1=bg, >=2=fruits).
    num_components, initial_markers = cv2.connectedComponents(sure_fg)
    markers = initial_markers + 1
    markers[unknown_region == 255] = 0

    # 6. Apply cv2.watershed() on a 3-channel preprocessed image copy.
    watershed_markers = markers.copy()
    cv2.watershed(preprocessed_bgr.copy(), watershed_markers)

    # 7 & 8. Extract individual fruit regions, bounding boxes, and filter noise.
    instances = extract_fruit_instances(
        watershed_markers=watershed_markers,
        cleaned_mask=cleaned_mask,
        num_markers=num_components,
        post_open_kernel_size=cfg.post_open_kernel_size,
        min_instance_area=cfg.min_instance_area,
    )

    return {
        "seed_source_mask": seed_source_mask,
        "distance_map": distance_map,
        "sure_fg": sure_fg,
        "sure_bg": sure_bg,
        "unknown_region": unknown_region,
        "initial_markers": markers,
        "watershed_markers": watershed_markers,
        "instances": instances,
    }
