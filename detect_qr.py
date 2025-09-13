import os
import cv2
import argparse
import numpy as np

def crop_qr_region(image, corners, ids, shift_factor=1.0, output_size=300, debug=False):
    ids = ids.flatten()
    marker_dict = {int(mid): corners[i][0] for i, mid in enumerate(ids)}

    required = [43, 44, 101, 102]
    available = [mid for mid in required if mid in marker_dict]

    if len(available) < 2:
        return None, None
    pts = {}
    if 43 in marker_dict: pts[43] = marker_dict[43][0]
    if 44 in marker_dict: pts[44] = marker_dict[44][1]
    if 101 in marker_dict: pts[101] = marker_dict[101][3]
    if 102 in marker_dict: pts[102] = marker_dict[102][2]

    if len(available) == 3:
        missing = [m for m in required if m not in available][0]
        if missing == 43 and 44 in pts and 101 in pts and 102 in pts:
            pts[43] = pts[44] + (pts[101] - pts[102])
        elif missing == 44 and 43 in pts and 101 in pts and 102 in pts:
            pts[44] = pts[43] + (pts[102] - pts[101])
        elif missing == 101 and 43 in pts and 44 in pts and 102 in pts:
            pts[101] = pts[43] + (pts[102] - pts[44])
        elif missing == 102 and 43 in pts and 44 in pts and 101 in pts:
            pts[102] = pts[44] + (pts[101] - pts[43])

    elif len(available) == 2:
        if 43 in pts and 102 in pts:
            vec = (pts[102] - pts[43]) / 2
            pts[44] = pts[43] + np.array([vec[0], 0])
            pts[101] = pts[43] + np.array([0, vec[1]])
        elif 44 in pts and 101 in pts:
            vec = (pts[44] - pts[101]) / 2
            pts[43] = pts[101] + np.array([0, -vec[1]])
            pts[102] = pts[44] + np.array([0, -vec[1]])
        else:
            return None, None

    TL, TR, BL, BR = pts[43], pts[44], pts[101], pts[102]
    vertical_dist = np.linalg.norm(TL - BL)
    shift_vec = (TL - BL) / np.linalg.norm(TL - BL) * vertical_dist * shift_factor
    TL_shifted, TR_shifted = TL + shift_vec, TR + shift_vec

    # Perspective warp
    src_pts = np.array([TL_shifted, TR_shifted, TR, TL], dtype=np.float32)
    dst_pts = np.array([
        [0, 0],
        [output_size-1, 0],
        [output_size-1, output_size-1],
        [0, output_size-1]
    ], dtype=np.float32)

    M = cv2.getPerspectiveTransform(src_pts, dst_pts)
    warped = cv2.warpPerspective(image, M, (output_size, output_size))
    bbox = [[int(x), int(y)] for x, y in src_pts]

    return warped, bbox, M

def read_qr_from_cropped_img(cropped_img, debug=False, debug_dir=None):
    qr_detector = cv2.QRCodeDetector()
    
    def save_debug(name, img):
        path = os.path.join(debug_dir, f"{name}.png")
        cv2.imwrite(path, img)

    def try_decode(img, tag="raw"):
        if debug and debug_dir:
            save_debug(f"step_{tag}", img)
        data, points, _ = qr_detector.detectAndDecode(img)
        if data and points is not None and len(points) > 0:
            bbox = [[int(x), int(y)] for x, y in points[0]]
            return data, bbox
        return None, None
    
    # direct attempts
    gray = cv2.cvtColor(cropped_img, cv2.COLOR_BGR2GRAY)
    for candidate in [cropped_img, gray,
                    cv2.normalize(gray, None, 0, 255, cv2.NORM_MINMAX),
                    cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8)).apply(gray),
                    cv2.equalizeHist(gray)]:
        res = try_decode(candidate, tag="direct")
        if res[0]:
            return res

    # Sharpening
    blurred_gray = cv2.GaussianBlur(gray, (0, 0), 3)
    sharp = cv2.addWeighted(gray, 1.5, blurred_gray, -0.5, 0)
    if (res := try_decode(sharp, tag="sharpened"))[0]:
        return res
    
    # denoise + sharpen
    denoised_sharpened = cv2.fastNlMeansDenoising(gray, None, h=25, templateWindowSize=7, searchWindowSize=21)
    blurred_denoised = cv2.GaussianBlur(denoised_sharpened, (0, 0), 3)
    sharpened_denoised = cv2.addWeighted(denoised_sharpened, 1.5, blurred_denoised, -0.5, 0)

    for block_size in [15, 21, 31, 41]:
        for C in [5, 10]:
            th_gauss = cv2.adaptiveThreshold(
                sharpened_denoised, 255,
                cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                cv2.THRESH_BINARY,
                block_size, C
            )
            for variant in [th_gauss, cv2.bitwise_not(th_gauss)]:
                res = try_decode(variant, tag="denoised")
                if res[0]:
                    return res

    # otsu + morph
    _, th_otsu = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    for variant in [th_otsu, cv2.bitwise_not(th_otsu),
                    cv2.morphologyEx(th_otsu, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))]:
        res = try_decode(variant, tag="otsu_morph")
        if res[0]:
            return res

    # # stronger clahe
    clahe_8 = cv2.createCLAHE(clipLimit=8.0, tileGridSize=(8, 8)).apply(gray)
    if (res := try_decode(clahe_8, tag="clash_strong"))[0]:
        return res
    
    # gamma correction
    lut = np.array([((i / 255.0) ** 0.5) * 255 for i in np.arange(256)]).astype("uint8")
    gamma = cv2.LUT(gray, lut)
    if (res := try_decode(gamma, tag="gamma_correct"))[0]:
        return res
    
    # adaptive mean thresholds
    for block_size in [11, 21]:
        th_mean = cv2.adaptiveThreshold(gray, 255,
                                        cv2.ADAPTIVE_THRESH_MEAN_C,
                                        cv2.THRESH_BINARY,
                                        block_size, 2)
        for variant in [th_mean, cv2.bitwise_not(th_mean)]:
            res = try_decode(variant, tag="adpt_mean_th")
            if res[0]:
                return res
            
    # upscaling
    for candidate in [cv2.resize(gray, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC),
                    cv2.resize(clahe_8, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)]:
        res = try_decode(candidate, tag="upscaled")
        if res[0]:
            return res
    
    # # channel-wise
    for i in range(3):
        ch = cropped_img[:, :, i]
        _, th_ch = cv2.threshold(ch, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        for variant in [th_ch, cv2.bitwise_not(th_ch)]:
            res = try_decode(variant, tag="channeled")
            if res[0]:
                return res

    return None, None

def batch_process_qr_images(input_dir="images", output_dir="outputs", debug=False):
    os.makedirs(output_dir, exist_ok=True)
    if debug:
        os.makedirs('debug', exist_ok=True)
    image_files = sorted(
        [f for f in os.listdir(input_dir) if f.lower().endswith((".png", ".jpg", ".jpeg"))]
    )

    aruco_dict = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_1000)
    parameters = cv2.aruco.DetectorParameters()
    aruco_detector = cv2.aruco.ArucoDetector(aruco_dict, parameters)

    for filename in image_files:
        filepath = os.path.join(input_dir, filename)
        img = cv2.imread(filepath)

        if img is None:
            print(f"Skipping {filename}: Could not read image.")
            continue
        
        debug_dir=None
        if debug:
            debug_dir = os.path.join("debug", os.path.splitext(filename)[0])
            os.makedirs(debug_dir, exist_ok=True)
        
        corners, ids, rejected = aruco_detector.detectMarkers(img)

        decoded_text = ""
        bbox = "[]"
        result_img = img.copy()

        if ids is not None and len(ids) > 0:
            qr_crop, bbox, M = crop_qr_region(img, corners, ids, shift_factor=1.0, debug=debug)
            
            if qr_crop is not None:
                decoded_text, qr_bbox  = read_qr_from_cropped_img(qr_crop, debug=debug, debug_dir=debug_dir)
                if qr_bbox:
                    Minv = np.linalg.inv(M)
                    pts = np.array(qr_bbox, dtype=np.float32).reshape(-1, 1, 2)
                    original_pts = cv2.perspectiveTransform(pts, Minv)
                    bbox = [[int(x), int(y)] for [[x, y]] in original_pts]
                
            if not decoded_text:
                qr_crop, bbox, M = crop_qr_region(img, corners, ids, shift_factor=-1.0, debug=debug)
                if qr_crop is not None:
                    decoded_text, qr_bbox  = read_qr_from_cropped_img(qr_crop, debug=debug, debug_dir=debug_dir)
                    if qr_bbox:
                        Minv = np.linalg.inv(M)
                        pts = np.array(qr_bbox, dtype=np.float32).reshape(-1, 1, 2)
                        original_pts = cv2.perspectiveTransform(pts, Minv)
                        bbox = [[int(x), int(y)] for [[x, y]] in original_pts]
            
            if bbox and isinstance(bbox, list):
                points_array = np.array(bbox, np.int32)
                cv2.polylines(result_img, [points_array], True, (0, 255, 0), 2)
                if decoded_text:
                    cv2.putText(result_img, decoded_text, (bbox[0][0], bbox[0][1] - 10),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 2)

        print(f'{filename}, detected={"True" if decoded_text else "False"}, decoded_text="{decoded_text if decoded_text else ""}", bbox={bbox}')
        
        output_filepath = os.path.join(output_dir, f"{os.path.splitext(filename)[0]}_result.jpg")
        cv2.imwrite(output_filepath, result_img)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--input_dir", required=True)
    p.add_argument("--out_dir", required=True)
    p.add_argument("--debug", action='store_true')
    args = p.parse_args()
    batch_process_qr_images(args.input_dir, args.out_dir, args.debug)


