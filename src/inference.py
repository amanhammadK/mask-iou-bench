import numpy as np
from typing import List, Tuple, Dict, Any

def preprocess_image(image_array: np.ndarray, target_size: Tuple[int, int] = (256, 256)) -> np.ndarray:
    """Apply standard preprocessing: grayscale, resize, normalize."""
    if len(image_array.shape) == 3 and image_array.shape[2] == 3:
        gray = np.mean(image_array[:, :, :3], axis=2)
    elif len(image_array.shape) == 2:
        gray = image_array.astype(float)
    else:
        raise ValueError(f"Unexpected image shape: {image_array.shape}")
    resized = resize_nearest(gray, target_size)
    normalized = resized / 255.0 if resized.max() > 1 else resized
    return normalized

def resize_nearest(arr: np.ndarray, target_size: Tuple[int, int]) -> np.ndarray:
    """Nearest-neighbor resize without PIL."""
    h, w = arr.shape
    th, tw = target_size
    row_idx = (np.arange(th) * h / th).astype(int)
    col_idx = (np.arange(tw) * w / tw).astype(int)
    return arr[np.ix_(row_idx, col_idx)]

def edge_detection(image: np.ndarray, method: str = "sobel") -> np.ndarray:
    """Simple edge detection using Sobel or Prewitt kernels."""
    if method == "sobel":
        kx = np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]])
        ky = np.array([[-1, -2, -1], [0, 0, 0], [1, 2, 1]])
    elif method == "prewitt":
        kx = np.array([[-1, 0, 1], [-1, 0, 1], [-1, 0, 1]])
        ky = np.array([[-1, -1, -1], [0, 0, 0], [1, 1, 1]])
    else:
        raise ValueError(f"Unknown method: {method}")
    padded = np.pad(image, 1, mode="edge")
    gx = convolve2d(padded, kx)
    gy = convolve2d(padded, ky)
    magnitude = np.sqrt(gx ** 2 + gy ** 2)
    return np.clip(magnitude, 0, 1)

def convolve2d(arr: np.ndarray, kernel: np.ndarray) -> np.ndarray:
    """2D convolution without scipy."""
    kh, kw = kernel.shape
    ah, aw = arr.shape
    oh, ow = ah - kh + 1, aw - kw + 1
    out = np.zeros((oh, ow))
    for i in range(oh):
        for j in range(ow):
            out[i, j] = np.sum(arr[i:i+kh, j:j+kw] * kernel)
    return out

def threshold(image: np.ndarray, method: str = "otsu") -> np.ndarray:
    """Apply thresholding: otsu or adaptive."""
    if method == "otsu":
        return otsu_threshold(image)
    elif method == "adaptive":
        return adaptive_threshold(image)
    else:
        raise ValueError(f"Unknown method: {method}")

def otsu_threshold(image: np.ndarray) -> np.ndarray:
    """Otsu's method for automatic threshold selection."""
    hist, bins = np.histogram(image.flatten(), bins=256, range=(0, 1))
    total = image.size
    sum_total = np.sum(np.arange(256) * hist)
    sum_bg = 0
    weight_bg = 0
    max_var = 0
    best_t = 0
    for t in range(256):
        weight_bg += hist[t]
        if weight_bg == 0:
            continue
        weight_fg = total - weight_bg
        if weight_fg == 0:
            break
        sum_bg += t * hist[t]
        mean_bg = sum_bg / weight_bg
        mean_fg = (sum_total - sum_bg) / weight_fg
        var_between = weight_bg * weight_fg * (mean_bg - mean_fg) ** 2
        if var_between > max_var:
            max_var = var_between
            best_t = t
    threshold_val = best_t / 255.0
    return (image > threshold_val).astype(float)

def adaptive_threshold(image: np.ndarray, block_size: int = 11, c: float = 0.01) -> np.ndarray:
    """Simple adaptive thresholding using local mean."""
    h, w = image.shape
    pad = block_size // 2
    padded = np.pad(image, pad, mode="edge")
    output = np.zeros_like(image)
    for i in range(h):
        for j in range(w):
            block = padded[i:i+block_size, j:j+block_size]
            local_mean = np.mean(block)
            output[i, j] = 1.0 if image[i, j] > local_mean - c else 0.0
    return output

def morphological_erosion(image: np.ndarray, kernel_size: int = 3) -> np.ndarray:
    """Erosion morphological operation."""
    pad = kernel_size // 2
    padded = np.pad(image, pad, mode="constant", constant_values=1)
    h, w = image.shape
    output = np.zeros_like(image)
    for i in range(h):
        for j in range(w):
            output[i, j] = np.min(padded[i:i+kernel_size, j:j+kernel_size])
    return output

def morphological_dilation(image: np.ndarray, kernel_size: int = 3) -> np.ndarray:
    """Dilation morphological operation."""
    pad = kernel_size // 2
    padded = np.pad(image, pad, mode="constant", constant_values=0)
    h, w = image.shape
    output = np.zeros_like(image)
    for i in range(h):
        for j in range(w):
            output[i, j] = np.max(padded[i:i+kernel_size, j:j+kernel_size])
    return output

def generate_mask(image: np.ndarray, method: str = "otsu") -> np.ndarray:
    """Generate segmentation mask from preprocessed image."""
    preprocessed = preprocess_image(image)
    edges = edge_detection(preprocessed, method="sobel")
    binary = threshold(preprocessed, method=method)
    mask = morphological_dilation(morphological_erosion(binary, 3), 3)
    return mask

def segment_image(image_array: np.ndarray) -> Dict[str, Any]:
    """Full segmentation pipeline."""
    preprocessed = preprocess_image(image_array)
    edges = edge_detection(preprocessed, method="sobel")
    mask = generate_mask(image_array, method="otsu")
    return {
        "preprocessed_shape": list(preprocessed.shape),
        "edge_pixels": int(np.sum(edges > 0.1)),
        "foreground_pixels": int(np.sum(mask > 0.5)),
        "total_pixels": mask.size,
        "foreground_ratio": float(np.mean(mask > 0.5))
    }
