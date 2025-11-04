from nd2reader import ND2Reader
import cv2
import os
import numpy as np 

nd2_file_path = '/home/dulab/Rui_SAM/sahil_cone_data/n6.nd2'
output_directory = '/home/dulab/Rui_SAM/sahil_cone_data/imgsN6'

# Create output directory if it doesn't exist
os.makedirs(output_directory, exist_ok=True)

with ND2Reader(nd2_file_path) as images:
    # Iterate through frames (adjust based on your ND2 structure)
    for i, frame in enumerate(images):
        # Convert NumPy array to PIL Image
        img = np.array(frame)
        img_norm = cv2.normalize(img, None, 0, 255, cv2.NORM_MINMAX)
        img_8bit = np.uint8(img_norm)
                
        # Define output path for each PNG
        output_png_path = os.path.join(output_directory, f'image_{i:04d}.png')

        # Save the image as PNG
        cv2.imwrite(output_png_path,img_8bit)
        print(f"Saved {output_png_path}")       
        