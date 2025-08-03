import numpy as np
import cv2
import os
from mahotas.features import haralick

folder = 'data/train_images'
features_list = []

for filename in os.listdir(folder):
    if filename.endswith('.jpg') or filename.endswith('.png'):
        path = os.path.join(folder, filename)
        img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
        if img is not None:
            features = haralick(img).mean(axis=0)
            features_list.append(features)

features_array = np.array(features_list)
os.makedirs('descriptors', exist_ok=True)
np.save('descriptors/haralick_features.npy', features_array)
print("✅ haralick_features.npy créé avec succès.")
