import numpy as np
import cv2
import os

def extract_bit_features(image):
    chans = cv2.split(image)
    features = []
    for chan in chans:
        hist = cv2.calcHist([chan], [0], None, [64], [0, 256])
        hist = cv2.normalize(hist, hist).flatten()
        features.extend(hist)
    return np.array(features)

folder = 'data/train_images'
features_list = []

for filename in os.listdir(folder):
    if filename.endswith('.jpg') or filename.endswith('.png'):
        path = os.path.join(folder, filename)
        img = cv2.imread(path)
        if img is not None:
            features = extract_bit_features(img)
            features_list.append(features)

features_array = np.array(features_list)
os.makedirs('descriptors', exist_ok=True)
np.save('descriptors/bit_features.npy', features_array)
print("✅ bit_features.npy créé avec succès.")
