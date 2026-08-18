#!/usr/bin/env python3
"""Medical Image Segmentation"""
import sys
import numpy as np
from src.inference import preprocess_image, edge_detection, threshold, generate_mask, segment_image

def main():
    import os
    if len(sys.argv) > 1 and os.path.exists(sys.argv[1]):
        from PIL import Image
        img = Image.open(sys.argv[1]).convert("L")
        arr = np.array(img).astype(float)
    else:
        print("No image provided, using synthetic test data")
        arr = np.random.rand(256, 256) * 255
    result = segment_image(arr)
    print(f"Segmentation complete:")
    print(f"  Preprocessed shape: {result['preprocessed_shape']}")
    print(f"  Edge pixels: {result['edge_pixels']}")
    print(f"  Foreground pixels: {result['foreground_pixels']}")
    print(f"  Foreground ratio: {result['foreground_ratio']:.3f}")

if __name__ == "__main__":
    main()
