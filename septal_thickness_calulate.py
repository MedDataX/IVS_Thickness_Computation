# @author: Wu, Kai
# @contact: wukai1990@hotmail.com
import _init_paths 
import os
import cv2
from tqdm import tqdm
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
from segmentor_yolo11 import SeptalSegmentor, YoloModel
from thickness_cal import SeptalThicknessCalculator


if __name__ == '__main__':
    # init class
    model_file = './trained_param/yolo11l_seg_v4_best_ckpt.pt'
    param_path = './utils/seg_params.yaml'
    image_dir = './test.jpg'
    segmentor = SeptalSegmentor(model_file, param_path)
    cal_thickness = SeptalThicknessCalculator()
    # predict bbox
    image_id = os.path.basename(image_dir).replace('.jpg','')
    print(image_id)
    pred_bboxes, pred_masks = segmentor.predict(image_dir)
    # draw bbox
    image = cv2.imread(image_dir, cv2.IMREAD_COLOR)
    if len(pred_bboxes) > 0 and len(pred_masks) > 0:
        pred_mask = pred_masks[0].astype(np.uint8)
        widths_list, output_img = cal_thickness(pred_mask, image)
    else:
        output_img = image
    cv2.imwrite(image_id+'_thickness.jpg', output_img)
