# @author: Wu, Kai
# @contact: wukai1990@hotmail.com
import _init_paths 
import os
import cv2
from tqdm import tqdm
import yaml
import numpy as np
import torch
import matplotlib.pyplot as plt
import pandas as pd
from torchvision import transforms
from ultralytics.utils.ops import  non_max_suppression, scale_boxes, scale_coords, process_mask_native
from main_train_yolo11_pose import YoloModel
import torch
import torch.nn as nn

from ultralytics.nn.modules import (
    AIFI,
    C1,
    C2,
    C2PSA,
    C3,
    C3TR,
    ELAN1,
    OBB,
    PSA,
    SPP,
    SPPELAN,
    SPPF,
    AConv,
    ADown,
    Bottleneck,
    BottleneckCSP,
    C2f,
    C2fAttn,
    C2fCIB,
    C2fPSA,
    C3Ghost,
    C3k2,
    C3x,
    CBFuse,
    CBLinear,
    Classify,
    Concat,
    Conv,
    Conv2,
    ConvTranspose,
    Detect,
    DWConv,
    DWConvTranspose2d,
    Focus,
    GhostBottleneck,
    GhostConv,
    HGBlock,
    HGStem,
    ImagePoolingAttn,
    Pose,
    RepC3,
    RepConv,
    RepNCSPELAN4,
    RepVGGDW,
    ResNetLayer,
    RTDETRDecoder,
    SCDown,
    Segment,
    WorldDetect,
    v10Detect,
)

from ultralytics.utils.torch_utils import (
    fuse_conv_and_bn,
    fuse_deconv_and_bn,
    initialize_weights,
    intersect_dicts,
    model_info,
    scale_img,
    time_sync,
)

class YoloModel(nn.Module):
    """
        Perform a forward pass through the network.
        Args:
            args: yolo model args.
            profile (bool):  Print the computation time of each layer if True, defaults to False.
            visualize (bool): Save the feature maps of the model if True, defaults to False.
            embed (list, optional): A list of feature vectors/embeddings to return.
        
        forward:
            x (torch.Tensor): The input tensor to the model.

        Returns:
            (torch.Tensor): The last output of the model.
    """
    def __init__(self, args, ch=3, nc=None):
        super(YoloModel, self).__init__()
        self.profile = False
        self.visualize = False
        self.feat_path = args.output_dir
        self.embed = []
        self.yaml = deepcopy(load_yaml(args.yaml_path))
        # Define model
        ch = self.yaml["ch"] = self.yaml.get("ch", ch)  # input channels
        if nc and nc != self.yaml["nc"]:
            logger.info(f"Overriding model.yaml nc={self.yaml['nc']} with nc={nc}")
            self.yaml["nc"] = nc  # override YAML value
        self.module, self.save = parse_model(self.yaml, ch=args.input_channel)

        self.inplace = self.yaml.get("inplace", True)
        self.end2end = getattr(self.module[-1], "end2end", False)
        
        # Build strides
        m = self.module[-1]  # Detect()
        if isinstance(m, Detect):  # includes all Detect subclasses like Segment, Pose, OBB, WorldDetect
            s = 256  # 2x min stride
            m.inplace = self.inplace

            def _forward(x):
                """Performs a forward pass through the model, handling different Detect subclass types accordingly."""
                if self.end2end:
                    return self.forward(x)["one2many"]
                return self.forward(x)[0] if isinstance(m, (Segment, Pose, OBB)) else self.forward(x)

            m.stride = torch.tensor([s / x.shape[-2] for x in _forward(torch.zeros(1, ch, s, s))])  # forward
            self.stride = m.stride
            m.bias_init()  # only run once
        else:
            self.stride = torch.Tensor([32])  # default stride for i.e. RTDETR
            
        # Init weights, biases
        initialize_weights(self.module)
        
        if args.pretrained_state is not None:
            logger.info("loading pretrained state from {}".format(args.pretrained_state))
            state_dict = torch.load(args.pretrained_state, map_location='cpu')['state_dict']
            self.module.load_state_dict(state_dict, strict=False)
        self.freeze_layers(freeze_list = [])
        
    def forward(self, x):
        y, dt, embeddings = [], [], []  # outputs
        for m in self.module:
            if m.f != -1:  # if not from previous layer
                x = y[m.f] if isinstance(m.f, int) else [x if j == -1 else y[j] for j in m.f]  # from earlier layers
            
            if self.profile:
                from ultralytics.nn.tasks import BaseModel
                BaseModel._profile_one_layer(m, x, dt)
            x = m(x)  # run
            y.append(x if m.i in self.save else None)  # save output

            if self.visualize:
                from ultralytics.utils.plotting import feature_visualization
                feature_visualization(x, m.type, m.i, save_dir=self.feat_path)
            if self.embed and m.i in self.embed:
                embeddings.append(nn.functional.adaptive_avg_pool2d(x, (1, 1)).squeeze(-1).squeeze(-1))  # flatten
                if m.i == max(self.embed):
                    return torch.unbind(torch.cat(embeddings, 1), dim=0)
        return x

    def freeze_layers(self, freeze_list):
        """
        Freezes the layers in the model based on the index in the list.
        Modified from ultralytics/nn/tasks.py
        """
        # Freeze layers
        always_freeze_names = [".dfl"]  # always freeze these layers
        freeze_layer_names = [f"model.{x}." for x in freeze_list] + always_freeze_names
        for k, v in self.module.named_parameters():
            # v.register_hook(lambda x: torch.nan_to_num(x))  # NaN to 0 (commented for erratic training results)
            if any(x in k for x in freeze_layer_names):
                logger.info(f"Freezing layer '{k}'")
                v.requires_grad = False
            elif not v.requires_grad and v.dtype.is_floating_point:  # only floating point Tensor can require gradients
                logger.info(
                    f"WARNING ⚠️ setting 'requires_grad=True' for frozen layer '{k}'. "
                    "See ultralytics.engine.trainer for customization of frozen layers."
                )
                v.requires_grad = True

class SeptalSegmentor():
    def __init__(self, model_file, param_path):
        self.model_file = model_file
        with open(param_path, "r") as f:
            self.params = yaml.load(f, Loader=yaml.FullLoader)
        self.resized_shape = (self.params['input_size'], self.params['input_size'])
        self.stride = 32
        self.pad = 0.5
        self.pad_value = self.params['pad_value']
        self.iou = 0.25
        self.conf = 0.25
        self.nc = self.params['nc']
        self.device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        self.load_model()
        self.transforms = transforms.Compose((
                                    transforms.ToTensor(),
                                    transforms.ConvertImageDtype(torch.float),
                                    ))

    def load_model(self):
        self.model = torch.load(self.model_file,map_location='cpu')
        model_info(self.model)
        self.setup_model()
        print("Model loaded successfully")
        
    def setup_model(self):
        #1. fuse
        self.fuse()
        print("Model fused successfully")
        # disable grad
        for p in self.model.parameters():
                p.requires_grad = False
        self.model.eval()
        self.model.to(self.device)
        self.warmup(round=2) # warmup model by 2 rounds
        
    def fuse(self):
        """
        Fuse the `Conv2d()` and `BatchNorm2d()` layers of the model into a single layer, in order to improve the
        computation efficiency.

        Returns:
            (nn.Module): The fused model is returned.
        """
        if not self.is_fused():
            for m in self.model.modules():
                if isinstance(m, (Conv, Conv2, DWConv)) and hasattr(m, "bn"):
                    if isinstance(m, Conv2):
                        m.fuse_convs()
                    m.conv = fuse_conv_and_bn(m.conv, m.bn)  # update conv
                    delattr(m, "bn")  # remove batchnorm
                    m.forward = m.forward_fuse  # update forward
                if isinstance(m, ConvTranspose) and hasattr(m, "bn"):
                    m.conv_transpose = fuse_deconv_and_bn(m.conv_transpose, m.bn)
                    delattr(m, "bn")  # remove batchnorm
                    m.forward = m.forward_fuse  # update forward
                if isinstance(m, RepConv):
                    m.fuse_convs()
                    m.forward = m.forward_fuse  # update forward
                if isinstance(m, RepVGGDW):
                    m.fuse()
                    m.forward = m.forward_fuse
        return self

    def is_fused(self, thresh=10):
        """
        Check if the model has less than a certain threshold of BatchNorm layers.

        Args:
            thresh (int, optional): The threshold number of BatchNorm layers. Default is 10.

        Returns:
            (bool): True if the number of BatchNorm layers in the model is less than the threshold, False otherwise.
        """
        bn = tuple(v for k, v in nn.__dict__.items() if "Norm" in k)  # normalization layers, i.e. BatchNorm2d()
        return sum(isinstance(v, bn) for v in self.model.modules()) < thresh  # True if < 'thresh' BatchNorm layers in model

    def warmup(self,round):
        """
        Warm up the model by running one forward pass with a dummy input.

        Args:
            imgsz (tuple): The shape of the dummy input tensor in the format (batch_size, channels, height, width)
        """
        for _ in range(round):
            dummy_input = torch.rand([1, 3, *self.resized_shape], dtype=torch.float32, device=self.device)  # input
            output = self.model(dummy_input)  # warmup
        
    def load_image(self, image_dir):
        image = cv2.imread(image_dir, cv2.IMREAD_COLOR)
        self.ori_shape = image.shape[:2] # h, w, c
        image = self.transform_image(image)
        return image.to(self.device).unsqueeze(0)

    def load_array(self, image):
        self.ori_shape = image.shape[:2] # h, w, c
        image = self.transform_image(image)
        return image.to(self.device).unsqueeze(0)

    def predict(self, image):
        # 1. load image
        img = self.load_image(image) if isinstance(image, str) else self.load_array(image)
        # 2. predict rframe idx
        with torch.no_grad(): 
            ###########  predict ##############
            outputs = self.model(img)
            preds = self.postprocess(outputs)
            torch.cuda.empty_cache()
        return  preds

    def transform_image(self, image):
        image, ratio = self.resize_image(image, self.resized_shape)
        self.out_shape = self.cal_outshape()
        image, ratio_pad = self.pad_resize_image(image,  rect_shape = self.out_shape)
        self.ratio_pad = ratio_pad
        image = self.transforms(image)
        return image

    def resize_image(self, image, resized_shape):
        """ Resize image to resized_shape by keeping aspect ratio """
        # Resize and pad image while meeting stride-multiple constraints
        shape = image.shape[:2]  # current shape [height, width]
        # Scale ratio (new / old)
        r = min(resized_shape[0] / shape[0], resized_shape[1] / shape[1])
        # Compute padding
        new_shape = int(round(shape[0] * r)), int(round(shape[1] * r)) # h,w
        if shape != new_shape:  # resize
            image = cv2.resize(image, dsize=new_shape[::-1], interpolation=cv2.INTER_LINEAR)
        return image, r
    
    def cal_outshape(self):
        """Sets the shape of bounding boxes for YOLO detections as rectangles."""
        # Scale ratio (new / old)
        r = min(self.resized_shape[0]/self.ori_shape[0], self.resized_shape[1]/self.ori_shape[1])
        self.scaleup = False
        if not self.scaleup:  # only scale down, do not scale up (for better val mAP)
            r = min(r, 1.0)

        # Compute padding
        new_unpad = round(self.ori_shape[0] * r), round(self.ori_shape[1] * r)
        dw, dh = self.resized_shape[1] - new_unpad[1], self.resized_shape[0] - new_unpad[0]  # wh padding

        dw, dh = np.mod(dw, self.stride), np.mod(dh, self.stride)  # wh padding
        out_shape = [round(new_unpad[0] + dh), round(new_unpad[1] + dw)]  # out_shape
        return out_shape

    def pad_resize_image(self, image, rect_shape):
        """Pad and resize image to out_shape."""
        # Pad image to square resolution
        new_shape = image.shape[:2]
        ratio_rect = min(rect_shape[0] / new_shape[0], rect_shape[1] / new_shape[1])
        ratio_rect = min(ratio_rect, 1.0) # only scale down, do not scale up (for better val mAP)
        new_shape_rect = (round(new_shape[0] * ratio_rect), round(new_shape[1] * ratio_rect))
        if new_shape_rect != new_shape:  # resize
            image = cv2.resize(image, new_shape_rect[::-1], interpolation=cv2.INTER_LINEAR)
            new_shape = image.shape[:2]
        # 2. pad image on the short side with (114,114,114)
        dw, dh = rect_shape[1] - new_shape[1], rect_shape[0] - new_shape[0] 
        top, bottom = round(dh / 2 - 0.1), round(dh - dh / 2 + 0.1)
        left, right = round(dw / 2  - 0.1), round(dw - dw / 2 + 0.1)
        image = cv2.copyMakeBorder(image, top, bottom, left, right, cv2.BORDER_CONSTANT, value=self.pad_value)
        ratio_pad = [(new_shape_rect[0]/self.ori_shape[0], new_shape_rect[1]/self.ori_shape[1]),(left, top)]
        return image, ratio_pad
    
    def postprocess(self, outputs):
        """Post-processes predictions and returns a list of Results objects."""
        preds = non_max_suppression(
            outputs[0],
            conf_thres = self.conf,
            iou_thres = 0.6,
            agnostic=False,
            max_det=300,
            classes=None,
            labels=[],
            multi_label=True,
            nc=self.nc,
        )
        pred_bboxes, pred_masks = [], []
        proto = outputs[1][-1] if isinstance(outputs[1], tuple) else outputs[1]  # tuple if PyTorch model or array if exported    
        for i, pred in enumerate(preds):
            if not len(pred):
                mask = None
            else:
                # need scale bboxes before process mask
                pred[:, :4] = scale_boxes(self.out_shape, pred[:, :4], self.ori_shape, ratio_pad=self.ratio_pad)
                mask = process_mask_native(proto[i], pred[:, 6:], pred[:, :4], self.ori_shape) 
                pred_bboxes.append(pred[:, :6])
                pred_masks.append(mask)
        pred_bboxes = torch.cat(pred_bboxes, dim=0).detach().cpu().numpy() if len(pred_bboxes) > 0 else []
        pred_masks = torch.cat(pred_masks, dim=0).detach().cpu().numpy() if len(pred_masks) > 0 else []
        pred_bboxes, pred_masks = self.filter_preds(pred_bboxes, pred_masks)
        return pred_bboxes, pred_masks
    
    def filter_preds(self, pred_bboxes, pred_masks):
        """
        For septal segmentation, we only need to keep the predictions with higher scores and the label of 'Septal'.
        """
        assert len(pred_bboxes) == len(pred_masks), "The number of bboxes and masks should be the same"
        if len(pred_bboxes) >= 2:
            # filter by score
            for label in np.unique(pred_bboxes[:, 5]):
                preds = pred_bboxes[pred_bboxes[:, 5] == label] # 取出相同标签的bbox
                idx = np.argmax(preds[:, 4]) # 获取相同标签中分数最大index
                pred_bboxes = np.expand_dims(pred_bboxes[idx], axis=0)
                pred_masks = np.expand_dims(pred_masks[idx], axis=0)
            return pred_bboxes, pred_masks
        else:
            return pred_bboxes, pred_masks
        
        
    @staticmethod
    def draw_prediction(image, pred_bboxes, pred_masks, save_dir = None):
        # draw bbox 
        image = cv2.imread(image, cv2.IMREAD_COLOR) if isinstance(image, str) else image
        if len(pred_bboxes) > 0 and len(pred_masks) > 0:
            img_masks = np.zeros_like(image,dtype=np.uint8)
            for i, [bbox, mask] in enumerate(zip(pred_bboxes, pred_masks)):
                # draw bbox
                x1,y1,x2,y2,score,label = bbox
                label_name, color = get_label_color(bbox_label=label)
                cv2.rectangle(image, (round(x1), round(y1)), (round(x2), round(y2)), color=color, thickness=2)
                cv2.putText(image, label_name+':'+ str(score)[:4], (int(x1) + 1, int(y1) - 3), fontFace = cv2.FONT_HERSHEY_SIMPLEX, fontScale=0.65,color=color,thickness=2)
                # draw mask
                label_name, color = get_label_color(mask_label=0)
                img_masks[mask > 0.5] = color
            # combine image and mask
            image = cv2.addWeighted(image, 1, img_masks, 0.5, 0)
            
        else:
            print("No prediction found")
            
        if save_dir is None:
            return image
        else:
            cv2.imwrite(save_dir, image)
            print("Image saved to {}".format(save_dir))
            return None

def get_label_color(bbox_label = None, mask_label = None):
    label, color = [],[]
    bbox_dict = {0: ['Septal', '#FE9778'],}
    mask_dict = {0: ['Septal', '#B7D28D'],}
    if bbox_label is not None:
        label, color = bbox_dict.get(bbox_label)
    elif mask_label is not None:
        label, color = mask_dict.get(mask_label)
    BGR_color = (int(color[5:7], 16), int(color[3:5], 16), int(color[1:3], 16))
    return label, BGR_color


if __name__ == '__main__':
    # init class
    model_file = '/media/wukai/project/InterventricularSeptalThickness/trained_param/yolo11l_seg_v1_best_ckpt.pt'
    param_path = '/media/wukai/project/InterventricularSeptalThickness/utils/seg_params.yaml'
    output_dir = '/media/wukai/project/InterventricularSeptalThickness/output_test'
    os.makedirs(output_dir, exist_ok=True)
    segmentor = SeptalSegmentor(model_file, param_path)
    # predict bbox
    metatable = pd.read_csv('/media/wukai/Datasets/dataset_adult_heart_lv_structural_annotation/metatable_segments.csv')
    test_images_dir = metatable[metatable['flag'] == 'val']['image_path']
    for i,image_dir in tqdm(test_images_dir.items()):
        image_id = os.path.basename(image_dir).replace('.jpg','')
        print(image_id)
        pred_bboxes, pred_masks = segmentor.predict(image_dir)
        # draw bbox
        segmentor.draw_prediction(image_dir, pred_bboxes,  pred_masks, save_dir=os.path.join(output_dir,image_id+'_seg_v1.jpg'))
