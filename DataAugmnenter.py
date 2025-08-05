# import cv2
# import numpy as np
#
#
# def add_gaussian_noise(X_img):
#     # gaussian_noise_imgs = []
#     row, col, _ = X_img.shape
#     # Gaussian distribution parameters
#     mu = 0
#     var = 0.2
#     sigma = var
#
#     # for X_img in X_imgs:
#     gaussian = np.random.normal(mu, sigma, (row, col, 1)).astype(np.float32)
#     # gaussian = np.random.random((row, col, 1)).astype(np.float32)
#     # gaussian = 0.25 * np.concatenate((gaussian, gaussian, gaussian), axis=2)
#     gaussian = np.concatenate((gaussian, gaussian, gaussian), axis=2)
#     gaussian_img = cv2.addWeighted(X_img, 0.75, gaussian, 0.25, 0)
#     # gaussian_noise_imgs.append(gaussian_img)
#     # gaussian_noise_imgs = np.array(gaussian_noise_imgs, dtype=np.float32)
#     return gaussian_img
