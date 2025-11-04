from audioop import avg
from signal import raise_signal
import torch
from sam2.build_sam import build_sam2
from sam2.sam2_image_predictor import SAM2ImagePredictor
import numpy as np
import torch
import matplotlib.pyplot as plt
import cv2
import os
import glob
from matplotlib.patches import Circle
from scipy.io import savemat

import numpy as np

def cal_roughness_helper(contour_data, center, split_size=20):
    """
    contour_data: array of shape (N, 1, 2) or (N, 2) with integer/float [x,y] points
    center: (cx, cy)
    split_size: total window length (even). We'll use half on each side and EXCLUDE the current point.
    """
    contour = contour_data.reshape(-1, 2).astype(float)
    N = contour.shape[0]
    half = split_size // 2
    if half < 1:
        raise ValueError("split_size must be >= 2")

    center = np.asarray(center, dtype=float)

    # radius for every contour point
    radii = np.linalg.norm(contour - center, axis=1)

    roughness = np.empty(N, dtype=float)

    # precompute offsets (exclude 0 so current point not included)
    # neighbors: [-half, ..., -1, +1, ..., +half]
    neg = np.arange(-half, 0, 1)
    pos = np.arange(1, half + 1, 1)
    offsets = np.concatenate([neg, pos])  # length = 2*half = split_size

    for i in range(N):
        idx = (i + offsets) % N  # wrap-around
        avg_r = radii[idx].mean()
        roughness[i] = abs(radii[i] - avg_r) * 1.72 # pixel size = 1.72 um

    return {"roughness": roughness}


def cal_roughness_2D(binary_or_path, min_area=500):
    # Load if a path is given
    if isinstance(binary_or_path, str):
        img = cv2.imread(binary_or_path, cv2.IMREAD_GRAYSCALE)
        if img is None:
            raise ValueError("Failed to read image.")
        bin_img = img > 0
    else:
        arr = binary_or_path
        if arr.dtype != np.uint8:
            arr = (arr > 0).astype(np.uint8)  # ensure 0/1 -> uint8
        bin_img = arr

    bin_u8 = (bin_img.astype(np.uint8)) * 255
    # Optional cleanup
    bin_u8 = cv2.morphologyEx(
        bin_u8, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)))

    contours, _ = cv2.findContours(
        bin_u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)        
    boundary_xy = contours[0].reshape(-1, 2).astype(np.float32)
    # Ellipse fit for axes/orientation (needs >=5 points)
    (cx, cy), (w, h), angle = cv2.fitEllipse(contours[0])  # axes are diameters
    centered_boundary = boundary_xy - np.array([[cx, cy]], dtype=np.float32)
    # polar conversion
    rr = np.linalg.norm(centered_boundary, axis=1)

    major_len = float(max(w, h))
    minor_len = float(min(w, h))
    avg_radius = (major_len + minor_len) * 0.25    
    
    res_contour = cal_roughness_helper(contours[0], (cx,cy), split_size=20)
    res = {'roughness_list':res_contour['roughness'], 'roughness':np.mean(res_contour['roughness'])}
    
    return res

def props_opencv(binary_or_path, min_area=500):
    # Load if a path is given
    if isinstance(binary_or_path, str):
        img = cv2.imread(binary_or_path, cv2.IMREAD_GRAYSCALE)
        if img is None:
            raise ValueError("Failed to read image.")
        bin_img = img > 0
    else:
        arr = binary_or_path
        if arr.dtype != np.uint8:
            arr = (arr > 0).astype(np.uint8)  # ensure 0/1 -> uint8
        bin_img = arr

    bin_u8 = (bin_img.astype(np.uint8)) * 255
    # Optional cleanup
    bin_u8 = cv2.morphologyEx(
        bin_u8, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)))

    contours, _ = cv2.findContours(
        bin_u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)

      
    for c in contours:

        area = cv2.contourArea(c)
        if area < min_area:
            continue

        # ---- Boundary coordinates (contour) ----
        # c shape is (N,1,2) in (x,y) order
        boundary_xy = c.reshape(-1, 2).astype(np.float32)

        # Ellipse fit for axes/orientation (needs >=5 points)
        major_len = minor_len = radius = np.nan
        angle_deg = np.nan
        avg_radius = rr = avg_radius = roughness = np.nan

        (cx, cy), (w, h), angle = cv2.fitEllipse(c)  # axes are diameters
        #######################################################################
        # # below is the ellipse calculation
        # a = w / 2.0  # semi-major (per OpenCV return it's major, minor)
        # b = h / 2.0
        # theta = np.deg2rad(angle)
        # params = {
        #             "center": (float(cx), float(cy)),
        #             "axes": (float(w), float(h)),
        #             "angle_deg": float(angle),
        #             "a": float(a),
        #             "b": float(b),
        #             "theta": float(theta),
        #         }
        # dists, closest = distances_to_ellipse(boundary_xy, params)
        
        # results = {
        #     "fitted_ellipse": params,
        #     "roughness": np.mean(dists) * 1.72,            
        #     "dists": dists,
        #     }
        #######################################################################
        # below is the circle calculation
        centered_boundary = boundary_xy - np.array([[cx, cy]], dtype=np.float32)
        # polar conversion
        rr = np.linalg.norm(centered_boundary, axis=1)

        major_len = float(max(w, h))
        minor_len = float(min(w, h))
        avg_radius = (major_len + minor_len) * 0.25
        # Compute radius for each

        # r = np.mean(rr)
        # roughness = np.abs(avg_radius - r) * 1.72
        roughness = np.mean(np.abs(rr- avg_radius)) * 1.72

        results = {
                    "ring_radius": float(avg_radius),
                    "roughness": float(roughness),            
                    "center": (cx,cy),
                  }
        #######################################################################
    # results.sort(key=lambda d: d["area"], reverse=True)
    
    return results


def distances_to_ellipse(points_xy: np.ndarray, params: dict):
    """
    For each 2D point, find the closest point on the fitted ellipse and the Euclidean distance.

    Returns
    -------
    dists : (N,) array of distances
    closest_pts : (N,2) array of the closest points on the ellipse (in original coordinates)
    """
    pts = np.asarray(points_xy, dtype=float)
    cx, cy = params["center"]
    a, b, theta = params["a"], params["b"], params["theta"]

    # Rotation (world -> ellipse-local)
    c, s = np.cos(theta), np.sin(theta)
    R = np.array([[c, -s],
                  [s,  c]])
    P = (pts - np.array([cx, cy])) @ R  # to ellipse frame
    x, y = P[:, 0], P[:, 1]

    # Use symmetry to first quadrant
    sx = np.sign(x); sx[sx == 0] = 1
    sy = np.sign(y); sy[sy == 0] = 1
    xr, yr = np.abs(x), np.abs(y)

    # Initial guess for parameter t on ellipse
    t = np.arctan2(b * yr, a * xr)

    a2, b2 = a*a, b*b
    # Newton iterations to solve:
    # g(t) = (a^2-b^2) sin t cos t - a xr sin t + b yr cos t = 0
    for _ in range(8):
        st, ct = np.sin(t), np.cos(t)
        g  = (a2 - b2) * st * ct - a * xr * st + b * yr * ct
        gp = (a2 - b2) * (ct*ct - st*st) - a * xr * ct - b * yr * st
        t -= g / (gp + 1e-12)

    st, ct = np.sin(t), np.cos(t)
    qx, qy = a * ct, b * st  # closest point in first quadrant
    qx *= sx; qy *= sy       # restore signs

    # Distance and closest points (transform back to world frame)
    dx, dy = x - qx, y - qy
    dists = np.hypot(dx, dy)

    Q_local = np.stack([qx, qy], axis=1)
    Q_world = Q_local @ R.T + np.array([cx, cy])

    return dists, Q_world



def plot_layer(mask, center=None, ideal_r=None, params=None,ax=None, show=True):
    """
    Plot a binary/uint8 mask in green on black and overlay a dashed red circle.

    Parameters
    ----------
    mask : np.ndarray (H, W), dtype uint8/bool/int
        Binary image where nonzero -> green, zero -> black.
    center : tuple (cx, cy)
        Circle center in pixel coordinates (x = column, y = row).
    ideal_r : float
        Circle radius in pixels.
    params: if it is an ellipse, use this one
    ax : matplotlib.axes.Axes or None
        Optional axes to draw on. If None, a new figure/axes is created.
    show : bool
        If True, calls plt.show().

    Returns
    -------
    fig, ax : Matplotlib figure and axes.
    """
    # Normalize mask to {0,1}
    mask01 = (mask > 0).astype(float)

    # Build RGB image: green channel only
    rgb = np.zeros((mask.shape[0], mask.shape[1], 3), dtype=float)
    rgb[..., 1] = mask01  # green

    if ax is None:
        fig, ax = plt.subplots()
    else:
        fig = ax.figure

    # Show image (keep image convention: origin at top-left)
    ax.imshow(rgb, origin='upper', interpolation='nearest')

    
    if center:
        # Add dashed red circle
        cx, cy = center
        circ = Circle((cx, cy), radius=ideal_r, fill=False,
                    linestyle='--', linewidth=2.0, edgecolor='red')
        ax.add_patch(circ)

        # Nice look
        ax.set_aspect('equal')
        ax.set_xlim(0, mask.shape[1])
        ax.set_ylim(mask.shape[0], 0)  # invert y to match image coordinates
        ax.axis('off')

        if show:
            plt.show()
    elif params is not None:
        cx, cy = params["center"]
        a, b, theta = params["a"], params["b"], params["theta"]  # theta in radians

        # Sample the ellipse in its local frame
        t = np.linspace(0, 2*np.pi, 400)
        x = a * np.cos(t)
        y = b * np.sin(t)

        # Rotate by theta and translate to (cx, cy)
        c, s = np.cos(theta), np.sin(theta)
        R = np.array([[c, -s],
                    [s,  c]])
        xy = np.stack([x, y], axis=0)
        xy_rot = R @ xy
        x_ellipse = xy_rot[0] + cx
        y_ellipse = xy_rot[1] + cy

        # Draw the ellipse as a dashed red curve
        ax.plot(x_ellipse, y_ellipse, linestyle='--', linewidth=2.0, color='red')

        # Nice look (match image coordinates: y downward)
        ax.set_aspect('equal')
        ax.set_xlim(0, mask.shape[1])
        ax.set_ylim(mask.shape[0], 0)
        ax.axis('off')

        if show:
            plt.show()

    else:
        raise ValueError("Provide either (center, ideal_r) for a circle or params for an ellipse.")
            
    return fig, ax

def show_mask(mask, ax, random_color=False, borders=True):
    if random_color:
        color = np.concatenate([np.random.random(3), np.array([0.6])], axis=0)
    else:
        color = np.array([30/255, 144/255, 255/255, 0.6])
    h, w = mask.shape[-2:]
    mask = mask.astype(np.uint8)
    mask_image = mask.reshape(h, w, 1) * color.reshape(1, 1, -1)
    if borders:
        import cv2
        contours, _ = cv2.findContours(
            mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        # Try to smooth contours
        contours = [cv2.approxPolyDP(
            contour, epsilon=0.01, closed=True) for contour in contours]
        mask_image = cv2.drawContours(
            mask_image, contours, -1, (1, 1, 1, 0.5), thickness=2)
    ax.imshow(mask_image)


def show_masks(image, masks, scores, point_coords=None, box_coords=None, input_labels=None, borders=True):
    for i, (mask, score) in enumerate(zip(masks, scores)):
        plt.figure(figsize=(10, 10))
        plt.imshow(image)
        show_mask(mask, plt.gca(), borders=borders)
        if point_coords is not None:
            assert input_labels is not None
            show_points(point_coords, input_labels, plt.gca())
        if box_coords is not None:
            # boxes
            show_box(box_coords, plt.gca())
        if len(scores) > 1:
            plt.title(f"Mask {i+1}, Score: {score:.3f}", fontsize=18)
        plt.axis('off')
        plt.show()


def show_points(coords, labels, ax, marker_size=375):
    pos_points = coords[labels == 1]
    neg_points = coords[labels == 0]
    ax.scatter(pos_points[:, 0], pos_points[:, 1], color='green',
               marker='*', s=marker_size, edgecolor='white', linewidth=1.25)
    ax.scatter(neg_points[:, 0], neg_points[:, 1], color='red',
               marker='*', s=marker_size, edgecolor='white', linewidth=1.25)


def show_box(box, ax):
    x0, y0 = box[0], box[1]
    w, h = box[2] - box[0], box[3] - box[1]
    ax.add_patch(plt.Rectangle((x0, y0), w, h, edgecolor='green',
                 facecolor=(0, 0, 0, 0), lw=2))




if __name__ == "__main__":
    # the parameters need to be changed based on your data
    img_dir = '/home/dulab/Rui_SAM/sahil_cone_data/imgsN6'
    input_point = np.array([[450, 390]])
    start_img = 3 # starting img number is 0000, if give 5, meaning starting from 0005 (it is layer 6)
    
    
    # get all .png images sorted by name
    image_paths = sorted(glob.glob(os.path.join(img_dir, '*.png')))
    # image = cv2.imread('/home/dulab/Rui_SAM/sahil_cone_data/imgs/image_0043.png')
    checkpoint = "./checkpoints/sam2.1_hiera_large.pt"
    model_cfg = "configs/sam2.1/sam2.1_hiera_l.yaml"
    predictor = SAM2ImagePredictor(build_sam2(model_cfg, checkpoint))

    
    input_label = np.array([1])
    roughness_list = []   # create an empty list

    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        for path in image_paths[start_img:]: # change the starting image number
            # read each image
            image = cv2.imread(path)
            if image is None:
                print(f"⚠️ Skipped unreadable file: {path}")
                continue

            print(f"Processing {os.path.basename(path)} ...")

            predictor.set_image(image)
        # masks, scores, logits = predictor.predict()
            masks, scores, logits = predictor.predict(
                point_coords=input_point,
                point_labels=input_label,
                multimask_output=True,
            )   
            sorted_ind = np.argsort(scores)[::-1]
            masks = masks[sorted_ind]
            scores = scores[sorted_ind]
            logits = logits[sorted_ind]
       

            #show_masks(image, masks, scores, point_coords=input_point, input_labels=input_label, borders=True)
       

            # for i in range(masks.shape[0]):
            # -> (1024,1024) uint8. Only the largest score kept
            binary = (masks[0] > 0.5).astype(np.uint8) * 255

            # (Optional) ensure C-contiguous for OpenCV
            binary = np.ascontiguousarray(binary)
            ####################################################################################
            ####################### new method #########################################
            res = cal_roughness_2D(binary)
            roughness = res.get("roughness")
            roughness_list.append(roughness)

            ####################################################################################
            ####################### old method #########################################
            # Now call your OpenCV-only props function
            # res = props_opencv(binary)
            # roughness = res.get("roughness")
            # roughness_list.append(roughness)
            # fig, ax = plot_layer(binary, res.get("center"), res.get("ring_radius"))     #   print(f"Mask {0}: {len(res)} region(s)")
            # fig, ax = plot_layer(binary,params=res.get("fitted_ellipse"))
            ####################################################################################
        #   for r in res:
        #       print(
        #           "roughness:", r["roughness"]
        #           )
    # Make x-axis indices (1, 2, 3, ...)
    
    x = np.arange(start_img+1, len(roughness_list) + 1 + start_img)
    saved_data = {'roughness':roughness_list,'ind':x}
    savemat(os.path.join(img_dir,'roughness.mat'),saved_data)    
    plt.figure(figsize=(8, 5))
    plt.plot(x, roughness_list, 
             marker='o', 
             markersize=1,      # size of the marker
             linestyle='-', 
             linewidth=2,       # line width
             label='Roughness',)
    plt.xlabel('Image index')
    plt.ylabel('Roughness (µm)')
    plt.title('Roughness per image')
    plt.grid(True)
    plt.legend()
    plt.tight_layout()
    plt.show()