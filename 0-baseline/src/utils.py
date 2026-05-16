# import os
# from tqdm import tqdm
# from PIL import Image
# import numpy as np
import matplotlib.pyplot as plt

# import torch
# import torch.nn.functional as F

# def load_data_from_names(root_dir, fnames, crop_size=(128, 128), as_mask=False):
#     images = []
#     ch, cw = crop_size
#     for img_name in tqdm(fnames):
#         x = Image.open(os.path.join(root_dir, img_name))
#         if not as_mask:
#             x = x.convert("RGB")
#         x = np.array(x)
#         h, w = x.shape[:2]
#         for i in range(h // ch):
#             for j in range(w // cw):
#                 images.append(x[i*ch:(i+1)*ch, j*cw:(j+1)*cw])
#     return np.array(images)

# def one_hot_encoding(x: torch.Tensor, num_classes: int = 7) -> torch.Tensor:
#     if isinstance(x, np.ndarray):
#         x = torch.from_numpy(x)
#     x = x.long()
#     # output: (B, H, W, num_classes)
#     one_hot = F.one_hot(x, num_classes=num_classes)
#     # (B, num_classes, H, W)
#     return one_hot.permute(0, 3, 1, 2).float()

def show(images: list, titles: list = None):
    n = len(images)
    plt.figure(figsize=(7 * n, 8))
    for i, img in enumerate(images):
        plt.subplot(1, n, i + 1)
        plt.imshow(img)
        if titles:
            plt.title(titles[i])
    plt.show()