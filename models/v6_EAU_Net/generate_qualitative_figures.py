import os
import glob
import numpy as np
import cv2
import matplotlib.pyplot as plt
from scipy import ndimage

def run_fast_pipeline(img_paths):
    num_imgs = len(img_paths)
    # Restoring exactly the original 1-image sizing, just scaling the height
    fig, axes = plt.subplots(num_imgs, 5, figsize=(22, 5 * num_imgs))
    
    for row_idx, img_path in enumerate(img_paths):
        print(f"Processing {row_idx + 1}/{num_imgs}: {img_path}")
        
        # 1. Load Real Clinical Image
        raw_img = cv2.imread(img_path)
        if raw_img is None:
            print(f"ERROR: Could not load image at {img_path}.")
            continue
        
        raw_img = cv2.cvtColor(raw_img, cv2.COLOR_BGR2RGB)
        img_resized = cv2.resize(raw_img, (256, 256))
        
        # 2. Simulate EAU-Net Semantic Heatmap
        gray = cv2.cvtColor(img_resized, cv2.COLOR_RGB2GRAY)
        inverted = 255 - gray
        blurred = cv2.GaussianBlur(inverted, (15, 15), 0)
        
        # Normalize to 0-1 range to mimic Softmax Probabilities
        pseudo_prob_map = blurred.astype(np.float32) / 255.0
        
        # Threshold to get the Binary Mask
        _, binary_mask = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

        # 3. Topographical Post-Processing
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        opening = cv2.morphologyEx(binary_mask, cv2.MORPH_OPEN, kernel, iterations=1)
        sure_bg = cv2.dilate(opening, kernel, iterations=2)
        
        # Distance Transform
        dist_transform = cv2.distanceTransform(opening, cv2.DIST_L2, 5)
        
        # Peak Thresholding (Multiplier 0.4)
        max_val = dist_transform.max()
        threshold_mult = 0.4 
        _, sure_fg = cv2.threshold(dist_transform, threshold_mult * max_val, 255, 0)
        sure_fg = np.uint8(sure_fg)
        
        unknown = cv2.subtract(sure_bg, sure_fg)
        _, markers = cv2.connectedComponents(sure_fg)
        
        markers = markers + 1
        markers[unknown == 255] = 0
        
        dummy_img = cv2.cvtColor(opening, cv2.COLOR_GRAY2BGR)
        labels = cv2.watershed(dummy_img, markers)
        
        # 4. Plotting the 5-Stage Qualitative Pipeline
        ax_row = axes[row_idx] if num_imgs > 1 else axes
        
        ax_row[0].imshow(img_resized)
        if row_idx == 0: ax_row[0].set_title("1. Raw\nClinical Image", fontsize=15, pad=12, fontweight='bold')
        ax_row[0].axis('off')

        ax_row[1].imshow(pseudo_prob_map, cmap='magma')
        if row_idx == 0: ax_row[1].set_title("2. Semantic\nProbability Heatmap", fontsize=15, pad=12, fontweight='bold')
        ax_row[1].axis('off')

        ax_row[2].imshow(dist_transform, cmap='jet')
        if row_idx == 0: ax_row[2].set_title("3. Euclidean\nDistance Transform", fontsize=15, pad=12, fontweight='bold')
        ax_row[2].axis('off')

        ax_row[3].imshow(dist_transform, cmap='jet')
        peak_y, peak_x = np.where(sure_fg == 255)
        ax_row[3].scatter(peak_x, peak_y, color='red', marker='+', s=50, linewidths=2)
        if row_idx == 0: ax_row[3].set_title("4. Peak Thresholding\n(Markers)", fontsize=15, pad=12, fontweight='bold')
        ax_row[3].axis('off')

        cmap = plt.get_cmap('nipy_spectral')
        labels_rgb = np.zeros((256, 256, 3))
        for i in range(2, labels.max() + 1):
            color = cmap(i / labels.max())[:3]
            labels_rgb[labels == i] = color
            
        ax_row[4].imshow(labels_rgb)
        if row_idx == 0: ax_row[4].set_title("5. Final Watershed\nSeparation", fontsize=15, pad=12, fontweight='bold')
        ax_row[4].axis('off')

    # Reverted to exact original spacing
    plt.tight_layout(w_pad=2.0)
    
    save_path = 'qualitative_pipeline_results_5x5.png'
    plt.savefig(save_path, dpi=300, bbox_inches='tight', facecolor='white')
    print(f"✅ Success! Saved 5x5 detailed figure to {save_path}")
    plt.show()


if __name__ == "__main__":
    base_path = r"D:\Library\Lokesh\Education\PostGrad\IIITM-G\Academics\Thesis-MTP\Data-Sets\TXL-PBC"
    
    image_files = glob.glob(os.path.join(base_path, "**", "*.png"), recursive=True)

    if len(image_files) < 5:
        print(f"ERROR: Could not find at least 5 .png images inside {base_path} or its subfolders!")
    else:
        # To get good variety, let's just pick the first 5 or manually pick evenly spaced ones
        # We will pick evenly spaced ones to show different cell variations
        step = max(1, len(image_files) // 5)
        selected_images = [image_files[i * step] for i in range(5)]
        
        run_fast_pipeline(selected_images)
