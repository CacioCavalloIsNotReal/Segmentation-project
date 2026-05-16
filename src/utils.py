
import os
import numpy as np
import cv2
from tqdm import tqdm
from PIL import Image
import matplotlib.pyplot as plt

def load_data_from_names(root_dir, fnames, shape=(256, 256), as_mask=False):
    images = []
    for img_name in tqdm(fnames):
        x = Image.open(os.path.join(root_dir, img_name))
        if not as_mask:
            x = x.convert("RGB")
        x = cv2.resize(np.array(x), shape)
        images.append(x)
    return np.array(images)

def one_hot_encoding(x, num_classes: int = 7) -> np.ndarray:
    return np.eye(num_classes, dtype=np.float32)[x.astype(int)]

def show(images: list, titles: list = None):
    n = len(images)
    plt.figure(figsize=(7 * n, 8))
    for i, img in enumerate(images):
        plt.subplot(1, n, i + 1)
        plt.imshow(img)
        if titles:
            plt.title(titles[i])
    plt.show()

