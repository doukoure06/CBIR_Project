# utils/features.py

import numpy as np
import cv2
from skimage.feature import greycomatrix, greycoprops
import mahotas

def extract_glcm(img):
    gray = cv2.cvtColor(np.array(img), cv2.COLOR_RGB2GRAY)
    glcm = greycomatrix(gray, distances=[1], angles=[0], levels=256, symmetric=True, normed=True)
    contrast = greycoprops(glcm, 'contrast')[0, 0]
    correlation = greycoprops(glcm, 'correlation')[0, 0]
    return np.array([contrast, correlation])

def extract_haralick(img):
    gray = cv2.cvtColor(np.array(img), cv2.COLOR_RGB2GRAY)
    return mahotas.features.haralick(gray).mean(axis=0)

def extract_bit(img):
    # BiT = Bio-Inspired Texture descriptor (version simplifiée ici)
    img = cv2.resize(np.array(img), (32, 32))
    hist = cv2.calcHist([img], [0], None, [64], [0, 256])
    return hist.flatten()

def extract_features(img, descriptor_name):
    if descriptor_name == "GLCM_RGB":
        return extract_glcm(img)
    elif descriptor_name == "Haralick_RGB":
        return extract_haralick(img)
    elif descriptor_name == "BiT_RGB":
        return extract_bit(img)
    elif descriptor_name == "Concat":
        return np.concatenate([extract_glcm(img), extract_haralick(img), extract_bit(img)])
