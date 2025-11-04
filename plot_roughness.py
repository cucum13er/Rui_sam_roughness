from ast import match_case
import numpy as np
import matplotlib.pyplot as plt
import cv2
import os
import glob
from matplotlib.patches import Circle
from scipy.io import savemat, loadmat


if __name__ == "__main__":
    # loda data
    mat_data_path = '/home/dulab/Rui_SAM/sahil_cone_data/imgsN6/roughness.mat'
    rough_data = loadmat(mat_data_path)
    roughness_list = rough_data['roughness'].reshape(-1)
    x = rough_data['ind'].reshape(-1)
    save_to_csv_path = os.path.join(os.path.dirname(mat_data_path) , 'roughness_layer.csv')
    
    data = data = np.column_stack((x.reshape(-1),np.array(roughness_list).reshape(-1) ) )

    np.savetxt(save_to_csv_path, data, delimiter=',', header='layers, roughness', comments='', fmt='%.4f')

    # x = np.arange(1, len(roughness_list) + 1)
    # saved_data = {'roughness':roughness_list,'ind':x}
    # savemat(os.path.join(img_dir,'roughness.mat'),saved_data)    
    plt.figure(figsize=(8, 5))
    plt.plot(x, roughness_list, 
             #marker='o', 
             #markersize=3,      # size of the marker
             linestyle='-', 
             linewidth=1,       # line width
             label='Roughness',)
    plt.xlabel('Layers')
    plt.ylabel('Roughness (µm)')
    plt.title('Roughness per image')
    plt.grid(True)
    plt.legend()
    # plt.tight_layout()
    plt.show()