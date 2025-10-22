'''
Cal the thickness of interventricular septum based on the binary mask image.
'''
import cv2
import glob
import os
import cv2.ximgproc
import numpy as np
from matplotlib import pyplot as plt

class SeptalThicknessCalculator:
    '''
    Cal the thickness of interventricular septum based on the binary mask image.
    :param mask: binary mask image
    :param image: original image
    :return: the thickness of interventricular septum   
    '''
    def __init__(self):
        pass

    def __call__(self, mask, image):
        # step 0: 获取最大联通mask
        mask = self.get_largest_connected_component(mask)
        # step 0: 将左上mask截短20个像素点
        mask = self.reform_mask(mask)
        # step 1: 钝化锐角
        mask = self.passivate_angle(mask)
        # step 2: 找到中线
        skele = self.get_skeleton(mask)
        # draw_image(image, mask, skeleton=skele,file_path='mask_skeleton.jpg')
        # step 3: 找到端点
        if np.sum(skele) > 0:
            # step 4: 追踪骨架点
            ordered_points = self.order_centerlines( skele) # point: (y,x)
            #  线段平滑 (可选择)
            # self.kf = RobustKalmanFilter(initial_z=ordered_points[0])
            # ordered_points = np.array([self.kf.update(z) for z in ordered_points]).astype(int)
            # step 5: 截短左侧端点
            ordered_points = self.shorten_left_side_points(ordered_points)
            # draw_image(image, mask, centerline=smoothed_points, file_path='smoothed_points.jpg')
            # step 6: 分段拟合，计算垂线和中点
            midpoints, slops = self.fit_multi_straight_lines(ordered_points)
            # step 7: 沿垂线方向探测边界以计算带宽
            lines_width = []
            width_img = np.zeros_like(mask, dtype=np.uint8)
            for center, slope in zip(midpoints, slops):
                width_img, line_width = self.get_width_line(width_img, mask, center, slope)
                lines_width.append(line_width)
        else:
            width_img = np.zeros_like(mask, dtype=np.uint8)
            midpoints = []
            lines_width = []
        # step8: 绘制结果图
        output_img = np.zeros_like(image, dtype=np.uint8)
        # mask map
        map_img = cv2.Canny(mask.astype(np.uint8), 0, 1)
        map_img = cv2.dilate(map_img.astype(np.uint8),kernel=np.ones((2,2),np.uint8),iterations=1)
        output_img[map_img == 255] = [0, 165, 255]
        # width map
        width_img = cv2.dilate(width_img.astype(np.uint8),kernel=np.ones((1,1),np.uint8),iterations=1)
        output_img[width_img > 0] = [255, 191, 0]
        # center points
        for point in ordered_points:
            y,x = point
            cv2.circle(output_img, (x,y), 1, (0,0,236), -1)
        cv2.addWeighted(image, 1, output_img, 0.8, 0, image)
        # cv2.imwrite('thickness_map.jpg', image)
        return lines_width, image

    def get_largest_connected_component(self, mask):
        ret, labels, stats, centroids = cv2.connectedComponentsWithStats(mask.astype(np.uint8))
        max_label = 1
        max_area = 200
        for i in range(1, ret):
            if stats[i][4] > max_area:
                max_label = i
                max_area = stats[i][4]
        largest_mask = (labels == max_label).astype(np.uint8)
        return largest_mask

    def reform_mask(self, mask):
        if np.sum(mask)> 0:
            rect = self.get_min_rect(mask)         
            # 找到左侧端点
            new_bbox = self.shorten_left_side_rect(rect) 
            # 裁剪mask
            mask = self.crop_mask(mask, new_bbox)
        return mask 

    def find_endpoints(self, skeleton):
        x,y = np.where(skeleton == 1)
        # 找到最左侧的点
        start_index = np.argmin(x)
        start = (x[start_index], y[start_index])
        # 找到最右侧的点
        end_index = np.argmax(x)
        end = (x[end_index], y[end_index])
        return start, end

    def order_centerlines(self, skeleton):
        contours, hierarchy = cv2.findContours(skeleton, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        coordinates = []
        for contour in contours:
            for point in contour:
                coordinates.append((point[0][0], point[0][1]))
        
        x = [coordinate[0] for coordinate in coordinates]
        y = [coordinate[1] for coordinate in coordinates]
        # plt.plot(x, y)
        # plt.savefig('./ordered_points.jpg')
        # 多项式拟合
        x = np.array(coordinates)[:,0]
        y = np.array(coordinates)[:,1]
        degree = 5  # 多项式次数
        coefficients = np.polyfit(x, y, degree)
        polynomial = np.poly1d(coefficients)

        # 生成平滑的x值
        x_smooth = np.linspace(x.min(), x.max(), 300)
        y_smooth = polynomial(x_smooth)
        # plt.plot(x_smooth, y_smooth)
        # plt.savefig('./ordered_smoothed_points.jpg')
        ordered_points = np.stack([y_smooth,x_smooth], axis = 1)
        return ordered_points.astype(int)
    
    def passivate_angle(self, mask):
        # 转换为浮点型以便计算
        binary_float = np.float32(mask)
        # 计算Harris响应
        harris_response = cv2.cornerHarris(binary_float, blockSize=2, ksize=3, k=0.04)
        # 阈值筛选角点（可根据需要调整阈值）
        threshold = 0.01 * harris_response.max()
        corner_mask = (harris_response > threshold).astype(np.uint8) * 255
        # ------------------------- 钝化处理（高斯模糊 + 膨胀）------------------
        # 定义模糊核和膨胀核
        blur_kernel_size = 45  # 控制模糊强度
        dilate_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (45, 45))  # 控制钝化形状
        # 对二值图像应用高斯模糊（仅作用于角点区域）
        blurred = cv2.GaussianBlur(mask, (blur_kernel_size, blur_kernel_size), 0)
        # 通过膨胀扩展角点区域
        dilated_corners = cv2.dilate(corner_mask, dilate_kernel)
        # 将模糊后的角点区域与原图融合
        output = np.where(dilated_corners > 0, blurred, mask)
        return output
    
    def get_skeleton(self, mask):
        '''
        input: binary mask 
        output: skeletion_mask
        '''
        # 细化前处理
        img = mask.copy()
        img[img == 1] = 255 # binary to white image
        kernel = np.ones((25,25), np.uint8)
        # 图像闭运算
        img = cv2.morphologyEx(img, cv2.MORPH_CLOSE, kernel)
        # 细化处理
        skeleton = cv2.ximgproc.thinning(img, thinningType=cv2.ximgproc.THINNING_ZHANGSUEN)   
        skeleton[skeleton == 255] = 1
        # draw_image(image, mask, centerline=centerline)
        return skeleton
    
    def get_width_line(self, width_img, mask, center, slope):
        base_map = np.zeros_like(mask, dtype=np.uint8)
        line_map = np.zeros_like(mask, dtype=np.uint8)
        # 画直线
        h, w = mask.shape
        x0, y0 = center[1], center[0]
        
        # 确定直线方向
        if np.isinf(slope):  # 垂直线
            pt1 = (x0, 0)
            pt2 = (x0, h-1)
        else:
            angle = np.arctan(slope)
            dx = int(w * np.cos(angle))
            dy = int(h * np.sin(angle))
            pt1 = (x0 - dx, y0 - dy)
            pt2 = (x0 + dx, y0 + dy)
        
        # 绘制直线（抗锯齿关闭，确保1像素宽度）
        cv2.line(line_map, pt1, pt2, 1, 1, lineType=cv2.LINE_4)
        # 叠加
        combinded = mask + line_map
        base_map[combinded > 1] = 1
        # 计算宽度
        if np.sum(base_map) > 1:
            start, end = self.find_endpoints(base_map)
            width = np.linalg.norm(np.array(start) - np.array(end))
            # 找距离最远的两个点计算长度
        else: 
            width = 0 
            
        width_img[base_map == 1] = 1  # 标记为已绘制
        
        return width_img, width

    def fit_multi_straight_lines(self, points, window_size=25, step = 10):
        ''' points are in (y, x) format '''
        midpoints, slops = [], []
        # 多项式拟合
        for i in range(0, len(points), step):
            if  i+window_size < len(points): # quc
                ys, xs = zip(*points[i:i+window_size])
                # 计算质心
                center_x = round(np.mean(xs))
                center_y = round(np.mean(ys))
                
                # 方法一
                # 计算协方差和方差
                # cov_xy = np.cov(xs, ys, bias=True)[0, 1]  # 协方差
                # var_x = np.var(xs)                        # x方差
                
                # # 处理垂直线（方差为0时）
                # if np.isclose(var_x, 0):
                #     k = np.inf  # 无穷大表示垂直线
                #     dk = 0
                # else:
                #     k = cov_xy / var_x
                #     dk =  - 1 / k
                # 方法二：
                # 线性拟合
                coefficients = np.polyfit(xs, ys, 1)
                slope = coefficients[0]
                # intercept = coefficients[1]
                # 计算垂线的斜率
                dk = -1 / slope
                midpoints.append([center_y, center_x])
                slops.append(dk)
                
        return midpoints, slops
    
    def get_min_rect(self, mask):
        contours, hierarchy = cv2.findContours(mask, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
        cnt = contours[0]
        rect = cv2.minAreaRect(cnt)
        return rect

    def shorten_left_side_rect(self, rect, shorten_pixels=25):
        """
        rect: cv2.minAreaRect返回的元组 (center, (w, h), angle)
        shorten_pixels: 需要缩短的像素数
        """        
        bbox = cv2.boxPoints(rect) # 左下→左上 → 右上→右下
        # 解包矩形参数
        (cx, cy), (w, h), angle = rect   
        # 我只需要保证右侧两个点不动，左侧两个点缩短shorten_pixels
        # 将长度缩减,宽度不变
        new_w = w - shorten_pixels
        # 计算新矩形参数
        new_bbox = cv2.boxPoints(((cx, cy), (new_w, h), angle))               
        # 保留box的右上和右下， new_box的左下和左上
        final_box = [new_bbox[0], new_bbox[1], bbox[2], bbox[3]] # # 左下→左上 → 右上→右下
        
        # bbox_map = np.zeros([448,448,3], dtype=np.uint8)
        # bbox_map = cv2.polylines(bbox_map, [np.array(bbox).astype(int)], isClosed=True, color=[0,255,0], thickness=1)

        # bbox_map = cv2.polylines(bbox_map, [np.array(final_box).astype(int)], isClosed=True, color=[0,0,255], thickness=1)
        # cv2.imwrite('./test.jpg', bbox_map)
        return np.array(final_box).astype(int)

    def shorten_left_side_points(self,points):
        # 找到最左侧端点
        left_index = np.argmin(points[:,1])
        right_index = np.argmax(points[:,1])
        if left_index > right_index:
            points = points[::-1]

        points = points[int(len(points)*0.1):]
        return points
        

    def crop_mask(self, mask, bbox):
        rect_map = np.zeros_like(mask, dtype=np.uint8)
        rect_map = cv2.fillPoly(rect_map, [np.array(bbox).astype(int)], color=1)        
        # plt.imshow(rect_map+mask)
        # plt.savefig('rect_map.jpg')
        mask = cv2.bitwise_and(mask, rect_map)
        return mask

class RobustKalmanFilter:
    def __init__(self, initial_z, dt=1.0, sigma_a=0.5, sigma_x=0.5, sigma_y=0.5):
        # 状态初始化 [x, vx, y, vy]
        self.x = np.array([initial_z[0], 0, initial_z[1], 0])
        self.dt = dt
        
        # 状态转移矩阵
        self.F = np.array([
            [1, self.dt, 0, 0],
            [0, 1, 0, 0],
            [0, 0, 1, self.dt],
            [0, 0, 0, 1]
        ])
        
        # 观测矩阵
        self.H = np.array([[1,0,0,0], [0,0,1,0]])
        
        # 过程噪声协方差 (基于加速度噪声)
        Q_block = np.array([
            [self.dt**4/4 * sigma_a**2, self.dt**3/2 * sigma_a**2],
            [self.dt**3/2 * sigma_a**2, self.dt**2 * sigma_a**2]
        ])
        self.Q = np.block([[Q_block, np.zeros_like(Q_block)],
                           [np.zeros_like(Q_block), Q_block]])
        
        # 观测噪声协方差
        self.R = np.diag([sigma_x**2, sigma_y**2])
        
        # 初始协方差矩阵
        self.P = np.eye(4) * 10  # 适当降低初始不确定性

    def update(self, z):
        # 预测
        self.x = self.F @ self.x
        self.P = self.F @ self.P @ self.F.T + self.Q
        
        # 更新
        y = z - self.H @ self.x
        S = self.H @ self.P @ self.H.T + self.R
        K = self.P @ self.H.T @ np.linalg.inv(S)
        self.x += K @ y
        self.P = (np.eye(4) - K @ self.H) @ self.P
        return self.x[[0, 2]]  # 返回平滑后的坐标

def get_rotation_angle(start_point, end_point):
    x1, y1 = start_point
    x2, y2 = end_point
    # 计算斜率
    slope = (y2-y1)/(x2-x1)

    angle = np.rad2deg(np.arctan(slope))
    # 逆时针旋转角度
    return angle

def rotate_image(image, angle):
    '''
    Rotate the image by the given angle.
    '''
    h, w = image.shape[:2]
    center = (w/2, h/2)
    M = cv2.getRotationMatrix2D(center, angle, 1.0)
    rotated = cv2.warpAffine(image, M, (w, h))
    return rotated

def find_long_axis_midline(self,corner_coords):
    """
    根据长方形四个角的坐标，计算长方形的长轴中线。
    
    参数:
    corner_coords (list of tuples): 长方形四个角的坐标，格式为 [(x1, y1), (x2, y2), (x3, y3), (x4, y4)]
    
    返回:
    midline (tuple): 长轴中线的两个端点坐标
    """
    # 将坐标转换为numpy数组以便计算
    coords = np.array(corner_coords)
    
    # 计算所有边的长度
    edges = np.array([
        np.linalg.norm(coords[0] - coords[1]),
        np.linalg.norm(coords[1] - coords[2]),
        np.linalg.norm(coords[2] - coords[3]),
        np.linalg.norm(coords[3] - coords[0])
    ])
    
    # 找到最长的边
    max_edge_index = np.argmax(edges)
    
    # 根据最长边的端点计算中线
    if max_edge_index == 0 or max_edge_index == 2:
        # 最长边是 (0, 1) 或 (2, 3)
        midline_start = (coords[1] + coords[2]) / 2
        midline_end = (coords[0] + coords[3]) / 2
    else:
        # 最长边是 (1, 2) 或 (0, 3)
        midline_start = (coords[0] + coords[1]) / 2
        midline_end = (coords[2] + coords[3]) / 2
    
    # 确保中线是从左到右或从上到下的
    if midline_start[0] > midline_end[0] or (midline_start[0] == midline_end[0] and midline_start[1] > midline_end[1]):
        midline_start, midline_end = midline_end, midline_start
    
    return [list(midline_start.astype(int)), list(midline_end.astype(int))]

def draw_image(image, mask, bbox = None, start_point = None, end_point = None, skeleton = None, centerline=None,file_path=None):
    vis = image.copy()
    mask_img = np.zeros_like(image)
    mask_img[mask == 1] = [0,255,0]
    vis = cv2.addWeighted(vis, 1, mask_img, 0.5, 0, vis)
    if skeleton is not None:
        skeleton_img = np.zeros_like(image)
        skeleton_img[skeleton == 1] = [0,0,255]
        vis = cv2.addWeighted(vis, 0.5, skeleton_img, 1, 0, vis)

    if centerline is not None:
        for point in centerline:
            cv2.circle(vis, (int(point[1]), int(point[0])), 1, (0, 200, 255), -1)
    
    if bbox is not None:
        cv2.drawContours(vis, [bbox], 0, (255, 0, 0), 2)
        
    if start_point is not None and end_point is not None:
        cv2.line(vis, start_point, end_point, (0, 0, 200),1)
    cv2.imwrite(file_path, vis)




if __name__ == '__main__':
    image_folder = '/media/wukai/Datasets/dataset_adult_heart_lv_structural_annotation/images'
    mask_folder = '/media/wukai/Datasets/dataset_adult_heart_lv_structural_annotation/masks'
    output_folder = '/media/wukai/project/InterventricularSeptalThickness/measurement'
    # get all the mask files
    mask_files = glob.glob(os.path.join(mask_folder, '*.png'))[:10]
    cal_thickness = SeptalThicknessCalculator()

    image_files = [os.path.join(image_folder, os.path.basename(mask_file).replace('.png', '.jpg')) for mask_file in mask_files]
    for i, (mask_file, image_file) in enumerate(zip(mask_files, image_files)):
        # read the mask and image
        mask = cv2.imread(mask_file, cv2.IMREAD_GRAYSCALE)
        mask[mask > 0] = 1
        image = cv2.imread(image_file)
        widths_list, output_img = cal_thickness(mask, image)

    