import sys
import math
import statistics
from collections import Counter


def preprocess_image(image_array, target_size=(256, 256)):
    import numpy as np

    if len(image_array.shape) == 3 and image_array.shape[2] == 3:
        gray = np.mean(image_array[:, :, :3], axis=2)
    elif len(image_array.shape) == 2:
        gray = image_array.astype(float)
    else:
        raise ValueError(f"Unexpected image shape: {image_array.shape}")

    resized = resize_nearest(gray, target_size)

    p2, p98 = np.percentile(resized, [2, 98])
    if p98 - p2 > 0:
        contrast_normed = (resized - p2) / (p98 - p2)
        contrast_normed = np.clip(contrast_normed, 0, 1)
    else:
        contrast_normed = resized / 255.0 if resized.max() > 1 else resized

    block_size = 16
    equalized = _adaptive_histogram_equalization(contrast_normed, block_size)

    denoised = _median_filter(equalized, kernel_size=3)

    mean_val = np.mean(denoised)
    std_val = np.std(denoised)
    if std_val > 0:
        normalized = (denoised - mean_val) / std_val
        normalized = (normalized - normalized.min()) / (normalized.max() - normalized.min() + 1e-10)
    else:
        normalized = denoised

    return (normalized * 255).astype(float) if normalized.max() <= 1 else normalized.astype(float)


def _adaptive_histogram_equalization(image, block_size):
    import numpy as np

    h, w = image.shape
    result = np.zeros_like(image, dtype=float)
    pad = block_size // 2

    padded = np.pad(image, pad, mode='reflect')

    for i in range(h):
        for j in range(w):
            block = padded[i:i + block_size, j:j + block_size]
            local_min = np.min(block)
            local_max = np.max(block)
            if local_max - local_min > 0:
                result[i, j] = (image[i, j] - local_min) / (local_max - local_min)
            else:
                result[i, j] = image[i, j]

    return np.clip(result, 0, 1)


def _median_filter(image, kernel_size=3):
    import numpy as np

    h, w = image.shape
    pad = kernel_size // 2
    padded = np.pad(image, pad, mode='reflect')
    result = np.zeros_like(image, dtype=float)

    for i in range(h):
        for j in range(w):
            region = padded[i:i + kernel_size, j:j + kernel_size]
            result[i, j] = np.median(region.flatten())

    return result


def resize_nearest(arr, target_size):
    import numpy as np

    h, w = arr.shape
    th, tw = target_size

    row_idx = (np.arange(th) * h / th).astype(int)
    col_idx = (np.arange(tw) * w / tw).astype(int)

    row_idx = np.clip(row_idx, 0, h - 1)
    col_idx = np.clip(col_idx, 0, w - 1)

    return arr[np.ix_(row_idx, col_idx)]


def edge_detection(image, method="sobel"):
    import numpy as np

    if method == "sobel":
        kx = np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=float)
        ky = np.array([[-1, -2, -1], [0, 0, 0], [1, 2, 1]], dtype=float)
    elif method == "prewitt":
        kx = np.array([[-1, 0, 1], [-1, 0, 1], [-1, 0, 1]], dtype=float)
        ky = np.array([[-1, -1, -1], [0, 0, 0], [1, 1, 1]], dtype=float)
    elif method == "roberts":
        kx = np.array([[1, 0], [0, -1]], dtype=float)
        ky = np.array([[0, 1], [-1, 0]], dtype=float)
    else:
        raise ValueError(f"Unknown method: {method}")

    padded = np.pad(image, 1, mode='reflect')
    h, w = image.shape
    gx = np.zeros_like(image, dtype=float)
    gy = np.zeros_like(image, dtype=float)

    for i in range(h):
        for j in range(w):
            region = padded[i:i + kx.shape[0], j:j + kx.shape[1]]
            if region.shape == kx.shape:
                gx[i, j] = np.sum(region * kx)
                gy[i, j] = np.sum(region * ky)

    magnitude = np.sqrt(gx ** 2 + gy ** 2)
    return np.clip(magnitude, 0, 1) if magnitude.max() > 1 else magnitude


def threshold(image, method="otsu"):
    if method == "otsu":
        return otsu_threshold(image)
    elif method == "adaptive":
        return adaptive_threshold(image)
    else:
        raise ValueError(f"Unknown method: {method}")


def otsu_threshold(image):
    import numpy as np

    flat = image.flatten()
    if flat.max() > 1:
        flat = flat / 255.0

    hist, bin_edges = np.histogram(flat, bins=256, range=(0, 1))
    hist = hist.astype(float)
    total = flat.size

    sum_total = np.sum(np.arange(256) * hist)
    sum_bg = 0.0
    weight_bg = 0.0
    max_variance = 0.0
    best_threshold = 0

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

        variance = weight_bg * weight_fg * (mean_bg - mean_fg) ** 2
        if variance > max_variance:
            max_variance = variance
            best_threshold = t

    threshold_val = best_threshold / 255.0
    return (image > threshold_val).astype(float)


def adaptive_threshold(image, block_size=11, c=0.01):
    import numpy as np

    h, w = image.shape
    pad = block_size // 2
    padded = np.pad(image, pad, mode='reflect')
    result = np.zeros_like(image, dtype=float)

    for i in range(h):
        for j in range(w):
            block = padded[i:i + block_size, j:j + block_size]
            local_mean = np.mean(block)
            result[i, j] = 1.0 if image[i, j] > local_mean - c else 0.0

    return result


def morphological_erosion(image, kernel_size=3):
    import numpy as np

    h, w = image.shape
    pad = kernel_size // 2
    padded = np.pad(image, pad, mode='constant', constant_values=1)
    result = np.zeros_like(image, dtype=float)

    for i in range(h):
        for j in range(w):
            block = padded[i:i + kernel_size, j:j + kernel_size]
            result[i, j] = np.min(block)

    return result


def morphological_dilation(image, kernel_size=3):
    import numpy as np

    h, w = image.shape
    pad = kernel_size // 2
    padded = np.pad(image, pad, mode='constant', constant_values=0)
    result = np.zeros_like(image, dtype=float)

    for i in range(h):
        for j in range(w):
            block = padded[i:i + kernel_size, j:j + kernel_size]
            result[i, j] = np.max(block)

    return result


def generate_mask(image, method="otsu"):
    preprocessed = preprocess_image(image)
    edges = edge_detection(preprocessed, method="sobel")
    binary = threshold(preprocessed, method=method)
    mask = morphological_dilation(morphological_erosion(binary, 3), 3)
    return mask


def segment_image(image_array):
    import numpy as np

    preprocessed = preprocess_image(image_array)
    edges = edge_detection(preprocessed, method="sobel")
    mask = generate_mask(image_array, method="otsu")

    edge_pixels = int(np.sum(edges > 0.1))
    foreground_pixels = int(np.sum(mask > 0.5))
    total_pixels = mask.size

    return {
        "processed_shape": list(preprocessed.shape),
        "edge_pixels": edge_pixels,
        "foreground_pixels": foreground_pixels,
        "total_pixels": total_pixels,
        "foreground_ratio": round(float(np.mean(mask > 0.5)), 3),
    }


def extract_features(image_array):
    import numpy as np

    preprocessed = preprocess_image(image_array)

    flat = preprocessed.flatten()
    hist, _ = np.histogram(flat, bins=256, range=(0, 255))
    hist_norm = hist / (flat.size + 1e-10)

    mean_intensity = float(np.mean(preprocessed))
    std_intensity = float(np.std(preprocessed))
    skewness = float(np.mean(((preprocessed - mean_intensity) / (std_intensity + 1e-10)) ** 3))
    kurtosis = float(np.mean(((preprocessed - mean_intensity) / (std_intensity + 1e-10)) ** 4) - 3)

    edges = edge_detection(preprocessed, method="sobel")
    edge_density = float(np.mean(edges > 0.1))

    glcm_features = _compute_glcm_features(preprocessed)

    return {
        "intensity_mean": round(mean_intensity, 3),
        "intensity_std": round(std_intensity, 3),
        "skewness": round(skewness, 3),
        "kurtosis": round(kurtosis, 3),
        "edge_density": round(edge_density, 3),
        "histogram_entropy": round(_entropy(hist_norm), 3),
        "glcm_features": glcm_features,
    }


def _compute_glcm_features(image):
    import numpy as np

    quantized = (image / 16).astype(int)
    quantized = np.clip(quantized, 0, 15)

    h, w = quantized.shape
    glcm = np.zeros((16, 16), dtype=float)

    for i in range(h - 1):
        for j in range(w - 1):
            row = quantized[i, j]
            col = quantized[i, j + 1]
            glcm[row, col] += 1

    total = glcm.sum()
    if total > 0:
        glcm /= total

    i_idx, j_idx = np.meshgrid(range(16), range(16), indexing='ij')

    contrast = float(np.sum(glcm * (i_idx - j_idx) ** 2))
    correlation = float(np.sum(glcm * i_idx * j_idx)) - float(np.sum(glcm * i_idx)) * float(np.sum(glcm * j_idx))
    energy = float(np.sum(glcm ** 2))

    nonzero = glcm[glcm > 0]
    entropy = float(-np.sum(nonzero * np.log2(nonzero))) if nonzero.size > 0 else 0

    return {
        "contrast": round(contrast, 3),
        "correlation": round(correlation, 3),
        "energy": round(energy, 3),
        "entropy": round(entropy, 3),
    }


def _entropy(probs):
    import numpy as np

    nonzero = probs[probs > 0]
    return float(-np.sum(nonzero * np.log2(nonzero))) if nonzero.size > 0 else 0


def assess_quality(image_array):
    import numpy as np

    preprocessed = preprocess_image(image_array)

    laplacian = edge_detection(preprocessed, method="prewitt")
    blur_score = float(np.var(laplacian))

    mean_val = np.mean(preprocessed)
    std_val = np.std(preprocessed)
    snr = float(mean_val / (std_val + 1e-10))

    noise_est = float(np.std(preprocessed[:10, :10]) if preprocessed.size > 100 else 0)

    edges = edge_detection(preprocessed, method="sobel")
    edge_count = float(np.sum(edges > 0.1))
    edge_ratio = edge_count / max(1, preprocessed.size)

    quality = (
        min(1.0, blur_score / 100) * 0.3 +
        min(1.0, snr / 5) * 0.2 +
        max(0, 1.0 - noise_est / 50) * 0.25 +
        min(1.0, edge_ratio * 10) * 0.25
    )

    return {
        "blur_score": round(blur_score, 3),
        "snr": round(snr, 3),
        "noise_estimate": round(noise_est, 3),
        "edge_ratio": round(edge_ratio, 3),
        "quality_score": round(max(0, min(1, quality)), 3),
    }


def generate_annotations(image_array):
    import numpy as np

    mask = generate_mask(image_array, method="otsu")
    h, w = mask.shape

    labeled = np.zeros_like(mask, dtype=int)
    label_id = 1
    visited = np.zeros_like(mask, dtype=bool)

    for i in range(h):
        for j in range(w):
            if mask[i, j] > 0.5 and not visited[i, j]:
                stack = [(i, j)]
                region_pixels = []
                while stack:
                    ci, cj = stack.pop()
                    if 0 <= ci < h and 0 <= cj < w and not visited[ci, cj] and mask[ci, cj] > 0.5:
                        visited[ci, cj] = True
                        labeled[ci, cj] = label_id
                        region_pixels.append((ci, cj))
                        for di, dj in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
                            stack.append((ci + di, cj + dj))
                if len(region_pixels) > 50:
                    label_id += 1

    annotations = []
    for lid in range(1, label_id):
        pixels = [(i, j) for i in range(h) for j in range(w) if labeled[i, j] == lid]
        if not pixels:
            continue
        min_i = min(p[0] for p in pixels)
        max_i = max(p[0] for p in pixels)
        min_j = min(p[1] for p in pixels)
        max_j = max(p[1] for p in pixels)

        annotations.append({
            "bbox": [int(min_j), int(min_i), int(max_j), int(max_i)],
            "area": len(pixels),
            "center": [
                int((min_j + max_j) / 2),
                int((min_i + max_i) / 2),
            ],
        })

    return annotations


if __name__ == "__main__":
    import numpy as np

    arr = np.random.rand(256, 256) * 255
    result = segment_image(arr)
    print(result)
