# draw_landmarks / number_to_rgb copied from PEAR_SMPLXF utils/draw.py (mediapipe helpers left out).
import cv2
import numpy as np

def number_to_rgb(n):
    n = int(n)
    r = (n >> 16) & 0xFF
    g = (n >> 8) & 0xFF
    b = n & 0xFF
    return (r, g, b)

# cv2.imwrite(os.path.join(save_path,f"smplx_stp_{iter_idx}_{im_idx}.png"), cv2.cvtColor(_img.copy(), cv2.COLOR_RGB2BGR))
def draw_landmarks(landmarks, image, color=(0, 255, 0), radius=4, thickness=-1, viz_index=False):
    ret_img = image.copy()
    for (idx, lmk) in enumerate(landmarks):
        if len(lmk) > 2:
            color = number_to_rgb(lmk[2]*1500)
        ret_img = cv2.circle(ret_img, (int(lmk[0]), int(lmk[1])), radius, color, thickness)
        if viz_index:
            cv2.putText(ret_img, f'{idx}', (int(lmk[0]), int(lmk[1])), cv2.FONT_HERSHEY_COMPLEX_SMALL, 0.6, ((idx*2)%255, 145, (idx*3)%255), 1)
    return ret_img

