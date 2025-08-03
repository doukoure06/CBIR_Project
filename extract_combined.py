import numpy as np
import os

glcm = np.load('descriptors/glcm_features.npy')
haralick = np.load('descriptors/haralick_features.npy')
bit = np.load('descriptors/bit_features.npy')

assert glcm.shape[0] == haralick.shape[0] == bit.shape[0], "Les tailles des features ne correspondent pas !"

combined = np.concatenate([glcm, haralick, bit], axis=1)
np.save('descriptors/combined_features.npy', combined)
print("✅ combined_features.npy créé avec succès.")
