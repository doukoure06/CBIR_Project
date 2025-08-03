import numpy as np
import cv2
import os
from skimage.feature import greycomatrix, greycoprops

def extract_glcm_features(image):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    glcm = greycomatrix(gray, [1], [0], 256, symmetric=True, normed=True)
    contrast = greycoprops(glcm, 'contrast')[0, 0]
    correlation = greycoprops(glcm, 'correlation')[0, 0]
    energy = greycoprops(glcm, 'energy')[0, 0]
    homogeneity = greycoprops(glcm, 'homogeneity')[0, 0]
    return np.array([contrast, correlation, energy, homogeneity])

folder = 'data/train_images'
features_list = []

for filename in os.listdir(folder):
    if filename.endswith('.jpg') or filename.endswith('.png'):
        path = os.path.join(folder, filename)
        img = cv2.imread(path)
        if img is not None:
            features = extract_glcm_features(img)
            features_list.append(features)

features_array = np.array(features_list)
os.makedirs('descriptors', exist_ok=True)
np.save('descriptors/glcm_features.npy', features_array)
print("glcm_features.npy créé avec succès.")
