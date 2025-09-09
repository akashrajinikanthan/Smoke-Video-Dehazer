import streamlit as st
import cv2
import numpy as np
import math
import tempfile
import os
from moviepy.editor import VideoFileClip

def apply_mask(matrix, mask, fill_value):
    masked = np.ma.array(matrix, mask=mask, fill_value=fill_value)
    return masked.filled()

def apply_threshold(matrix, low_value=255, high_value=255):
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

def main():
    st.title("Video Dehazing with Streamlit")

    uploaded_file = st.file_uploader("Upload a video", type=["mp4"])

    if uploaded_file is not None:
        try:
            # Open the uploaded video file
            temp_video = tempfile.NamedTemporaryFile(delete=False)
            temp_video.write(uploaded_file.read())
            temp_video_path = temp_video.name
            temp_video.close()

            cap = cv2.VideoCapture(temp_video_path)
            if not cap.isOpened():
                st.error("Failed to open the uploaded video file.")
                return

            frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            st.write(f"Uploaded video resolution: {frame_width}x{frame_height}")

            out_file_path = "output.mp4"
            out_video = cv2.VideoWriter(out_file_path, cv2.VideoWriter_fourcc(*'mp4v'), 30, (frame_width, frame_height))

            while True:
                ret, frame = cap.read()
                if not ret:
                    break

                frame = cv2.resize(frame, (frame_width, frame_height))
                out = simplest_cb(frame, 1)
                out_video.write(out)

            out_video.release()

            # Display the output video
            video = VideoFileClip(out_file_path)
            output_binary = video.write_videofile("output.mp4", codec="libx264", logger=None)
            st.video(output_binary)

            cap.release()
            os.remove(temp_video_path)

        except Exception as e:
            st.error("Error processing the uploaded video.")
            st.error(e)

if __name__ == "__main__":
    main()
