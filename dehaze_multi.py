import os
import cv2
import math
import numpy as np
import sys

def apply_mask(matrix, mask, fill_value):
    masked = np.ma.array(matrix, mask=mask, fill_value=fill_value)
    return masked.filled()

def apply_threshold(matrix, low_value, high_value):
    low_mask = matrix < low_value
    matrix = apply_mask(matrix, low_mask, low_value)

    high_mask = matrix > high_value
    matrix = apply_mask(matrix, high_mask, high_value)

    return matrix

def simplest_cb(img, percent):
    assert img.shape[2] == 3
    assert percent > 0 and percent < 100

    half_percent = percent / 200.0

    channels = cv2.split(img)

    out_channels = []
    for channel in channels:
        assert len(channel.shape) == 2

        height, width = channel.shape
        vec_size = width * height
        flat = channel.reshape(vec_size)
        assert len(flat.shape) == 1

        flat = np.sort(flat)

        n_cols = flat.shape[0]

        low_val  = flat[math.floor(n_cols * half_percent)]
        high_val = flat[math.ceil( n_cols * (1.0 - half_percent))]

        thresholded = apply_threshold(channel, low_val, high_val)
        normalized = cv2.normalize(thresholded, thresholded.copy(), 0, 255, cv2.NORM_MINMAX)
        out_channels.append(normalized)

    return cv2.merge(out_channels)

directory = "C:/Users/Akash/Downloads/Image-and-Video-Dehazing-master/C005"
output_directory = os.path.join(directory, "C:/Users/Akash/Downloads/Image-and-Video-Dehazing-master/Output Images")
os.makedirs(output_directory, exist_ok=True)  # Create the output directory if it doesn't exist

files = os.listdir(directory)
filepaths = [os.path.join(directory, i) for i in files]

for filepath in filepaths:
    img = cv2.imread(filepath)
    if img is None:  # If the image couldn't be read, continue with the next file
        continue
    if img.shape[2] != 3:  # If the image doesn't have 3 channels, continue with the next file
        continue

    out = simplest_cb(img, 1)
    cv2.imwrite(os.path.join(output_directory, os.path.basename(filepath).split(".")[0] + "_dehazed.jpg"), out)

    cv2.imshow("Before", img)
    cv2.imshow("After", out)
    cv2.waitKey(0)


