"""
Experiment 15: Implement image segmentation using Python and demonstrate
the segmentation results.
"""

import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from skimage import data, color, filters, measure, morphology
from sklearn.cluster import KMeans

OUT_DIR = os.path.dirname(os.path.abspath(__file__))


def main():
    img = data.coins()  # built-in grayscale image (offline)
    h, w = img.shape

    # 1. Otsu thresholding segmentation
    thresh_otsu = filters.threshold_otsu(img)
    binary_otsu = img > thresh_otsu
    cleaned = morphology.remove_small_objects(binary_otsu, min_size=120)
    labels_cc = measure.label(cleaned)
    n_objects = labels_cc.max()

    # 2. K-Means intensity clustering segmentation (k=3)
    pixels = img.reshape(-1, 1).astype(float)
    kmeans = KMeans(n_clusters=3, random_state=42, n_init=10)
    km_labels = kmeans.fit_predict(pixels).reshape(h, w)
    centers = np.sort(kmeans.cluster_centers_.ravel())

    # 3. Sobel edge magnitude + multi-Otsu
    edges = filters.sobel(img)
    thresholds = filters.threshold_multiotsu(img, classes=3)
    multi_otsu = np.digitize(img, bins=thresholds)

    print("=== Experiment 15: Image Segmentation ===")
    print(f"Image: skimage.data.coins | Shape: {img.shape} | Dtype: {img.dtype}")
    print(f"Otsu threshold value     : {thresh_otsu:.2f}")
    print(f"Foreground pixel ratio   : {binary_otsu.mean()*100:.2f}%")
    print(f"Connected components     : {n_objects} segmented regions (after noise removal)")
    print(f"K-Means (K=3) centers    : {np.round(centers, 2)}")
    print(f"Multi-Otsu thresholds    : {np.round(thresholds, 2)}")
    for c in range(3):
        ratio = np.mean(km_labels == c) * 100
        print(f"  K-Means Cluster {c} area : {ratio:.2f}%")

    fig, axes = plt.subplots(2, 2, figsize=(10.5, 8))
    axes[0, 0].imshow(img, cmap="gray")
    axes[0, 0].set_title("Original Image (Coins)")
    axes[0, 0].axis("off")

    axes[0, 1].imshow(cleaned, cmap="gray")
    axes[0, 1].set_title(f"Otsu Segmentation (t={thresh_otsu:.0f}, {n_objects} objects)")
    axes[0, 1].axis("off")

    axes[1, 0].imshow(km_labels, cmap="viridis")
    axes[1, 0].set_title("K-Means Segmentation (K=3)")
    axes[1, 0].axis("off")

    axes[1, 1].imshow(edges, cmap="magma")
    axes[1, 1].set_title("Sobel Edge Map")
    axes[1, 1].axis("off")

    plt.suptitle("Experiment 15: Image Segmentation Results", fontsize=13)
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "output.png"), dpi=150)
    plt.close()


if __name__ == "__main__":
    main()
