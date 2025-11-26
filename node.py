#!/usr/bin/env python3
import base64
from copy import deepcopy
import logging
import cv2
from PIL import Image
import roslibpy
import numpy as np
import torch
from mmcv.parallel import collate, scatter
from mmdet3d.core.bbox import get_box_type
from mmdet3d.datasets.pipelines import Compose
from mmdet3d.apis import init_model
import time

# Configure logging
fmt = '%(asctime)s %(levelname)8s: %(message)s'
logging.basicConfig(format=fmt, level=logging.INFO)
log = logging.getLogger(__name__)

# Bridge Configuration
client = roslibpy.Ros(host='127.0.0.1', port=9090)
publisher = roslibpy.Topic(client, '/roadrunner/result', 'roadrunner_msgs/msg/RoadrunnerResult')
publisher.advertise()
model = None

image_shape = (480, 768)  # aart

def load_model():
    global model
    # config_file = "work_dirs/fusion_occ_custom/fusion_occ_custom.py"
    # config_file = "configs/fusion_occ/fusion_occ_custom.py"
    config_file = "configs/fusion_occ/fusion_occ.py"
    # checkpoint_file = "work_dirs/fusion_occ_custom/epoch_24.pth"
    checkpoint_file = "/data/models/fusion_occ_mask.pth"
    model = init_model(config_file, checkpoint_file)
    log.info("Model loaded.")

def transform_ros_to_annos(transform_stamped):
    translation = [transform_stamped['transform']['translation']["x"], 
                   transform_stamped['transform']['translation']["y"], 
                   transform_stamped['transform']['translation']["z"]]
    rotation = [transform_stamped['transform']['rotation']["x"], 
                transform_stamped['transform']['rotation']["y"], 
                transform_stamped['transform']['rotation']["z"], 
                transform_stamped['transform']['rotation']["w"]]
    return translation, rotation

def extract_annos(msg):
    annos = {
        "cams": {},
        "sweeps": []
    }
    # extract cam infos
    cam_infos = msg['cam_infos']
    cam2ego_tfs = msg['cam2ego_transforms']
    cam2lidar_tfs = msg['cam2lidar_transforms']
    
    # duplicate if only one camera for testing
    if len(cam_infos) == 1:
        cam_infos.append(cam_infos[0])
        cam2ego_tfs.append(cam2ego_tfs[0])
        cam2lidar_tfs.append(cam2lidar_tfs[0])
        

    for i, (cam_info, cam2ego_tf, cam2lidar_tf) in enumerate(zip(cam_infos, cam2ego_tfs, cam2lidar_tfs)):
        # cam_type = f"CAM_{i}"
        cam_type = "CAM_BACK" if i == 1 else "CAM_FRONT"
        annos["cams"][cam_type] = {}
        annos["cams"][cam_type]['type'] = cam_type
        annos["cams"][cam_type]['sensor2ego_translation'] = transform_ros_to_annos(cam2ego_tf)[0]
        annos["cams"][cam_type]['sensor2ego_rotation'] = transform_ros_to_annos(cam2ego_tf)[1]
        annos["cams"][cam_type]['sensor2lidar_translation'] = transform_ros_to_annos(cam2lidar_tf)[0]
        annos["cams"][cam_type]['sensor2lidar_rotation'] = transform_ros_to_annos(cam2lidar_tf)[1]
        annos["cams"][cam_type]['cam_intrinsic'] = np.array(cam_info['k']).reshape(3,3)
        annos["cams"][cam_type]['ego2global_translation'] = annos["cams"][cam_type]['sensor2lidar_translation']
        annos["cams"][cam_type]['ego2global_rotation'] = annos["cams"][cam_type]['sensor2lidar_rotation']

    annos['lidar2ego_translation'] = transform_ros_to_annos(msg['lidar2ego_transform'])[0]
    annos['lidar2ego_rotation'] = transform_ros_to_annos(msg['lidar2ego_transform'])[1]
    # TODO: Check transforms
    annos['ego2global_translation'] = annos['lidar2ego_translation']
    annos['ego2global_rotation'] = annos['lidar2ego_rotation']
    
    return annos

def extract_pointcloud(msg) -> np.ndarray:
    """Convert PointCloud2 msg to Nx3 XYZ numpy array."""

    fields = msg["fields"]
    if not fields:
        raise ValueError("PointCloud2 message has no fields.")
    
    # check if the fields contain 'x', 'y', 'z'
    if not any(field["name"] in ['x', 'y', 'z'] for field in fields):
        raise ValueError("PointCloud2 message does not contain 'x', 'y', 'z' fields.")
    
    # check that the datatype is supported
    for field in fields:
        if field["datatype"] not in [7]:  # Supported datatypes
            raise ValueError(f"Unsupported datatype {field['datatype']} for field {field['name']}.")




    data = np.frombuffer(base64.b64decode(msg['data']), dtype=np.uint8).reshape((msg["height"] * msg["width"], msg["point_step"]))

    x = np.frombuffer(data[:, 0:4].flatten(), dtype='<f4')
    y = np.frombuffer(data[:, 4:8].flatten(), dtype='<f4')
    z = np.frombuffer(data[:, 8:12].flatten(), dtype='<f4')
    intensity = np.frombuffer(data[:, 16:20].flatten(), dtype='<f4')
    
    # ring
    if 'ring' in [field["name"] for field in fields]:
        ring = np.frombuffer(data[:, 12:16].flatten(), dtype='<f4')
        points = np.stack((x, y, z, intensity, ring), axis=-1)
    else:
        # If no ring field, add empty ring
        ring = np.zeros_like(x)

    points = np.stack((x, y, z, intensity, ring), axis=-1)
    
    # visualization for debugging
    
    # o3d_pc = o3d.geometry.PointCloud()
    # o3d_pc.points = o3d.utility.Vector3dVector(points[:, :3])
    # o3d.visualization.draw_geometries([o3d_pc], window_name="Received Point Cloud")
    
    return points

def extract_image(msg):
    encoding = msg.get('encoding', '')
    height = msg['height']
    width = msg['width']
    data = np.frombuffer(base64.b64decode(msg['data']), dtype=np.uint8)
    if encoding == "bgr8":
        image_data = data.reshape((height, width, 3))
    elif encoding == "mono8":
        image_data = data.reshape((height, width))
    elif encoding == "bayer_rggb8":
        image_data = data.reshape((height, width))
    elif encoding == "rgb8":
        image_data = data.reshape((height, width, 3))
        image_data = cv2.cvtColor(image_data, cv2.COLOR_RGB2BGR)
    else:
        print(msg)
        raise ValueError(f"Unsupported image encoding: {encoding}. Only 'bgr8' and 'mono8' are supported.")
    
    if image_shape:
        image_data = cv2.resize(image_data, (image_shape[1], image_shape[0]))
    
    
    return Image.fromarray(image_data)

def receive_msg(msg):
    # measure time
    start = time.time()
    annos = extract_annos(msg)
    pcd = extract_pointcloud(msg['merged_cloud'])
    imgs = [extract_image(cam_msg) for cam_msg in msg['cam_images']]
    
    print("Received data:")
    print(f"  Point cloud shape: {pcd.shape}")
    print(f"  Number of images: {len(imgs)}")
    if len(imgs) == 1:
        imgs.append(imgs[0])  # Duplicate if only one image for testing

    
    if model is None:
        log.warning("Model not loaded yet.")
        return
    result = inference_multi_modality_detector(model, pcd, imgs, annos)
    if result is None or len(result) == 0:
        log.warning("Inference failed.")
        return
    result = result[0]  # since batch size is 1
    # count cells that are occupied
    free_value = model.cfg.num_classes - 1  # assuming free space is labeled as num_classes
    occupied_count = np.sum(result < free_value)
    print("Inference completed. Occupied cells:", occupied_count)
    print("Result shape:", result.shape)
    # Publish result
    result_flat = result.flatten()
    output_msg = roslibpy.Message({
        "header": msg["header"],
        "free_value": int(free_value),
        "grid_config": {
            "x_min": float(model.cfg.grid_config['x'][0]),
            "x_max": float(model.cfg.grid_config['x'][1]),
            "x_size": float(model.cfg.grid_config['x'][2]),
            "y_min": float(model.cfg.grid_config['y'][0]),
            "y_max": float(model.cfg.grid_config['y'][1]),
            "y_size": float(model.cfg.grid_config['y'][2]),
            "z_min": float(model.cfg.grid_config['z'][0]),
            "z_max": float(model.cfg.grid_config['z'][1]),
            "z_size": float(model.cfg.grid_config['z'][2]),
        },
        'data': {
            "layout": {
                "dim": [
                    {
                        "label": "x",
                        "size": result.shape[0],
                        "stride": result.shape[0] * result.shape[1] * result.shape[2]
                    },
                    {
                        "label": "y",
                        "size": result.shape[1],
                        "stride": result.shape[1] * result.shape[2]
                    },
                    {
                        "label": "z",
                        "size": result.shape[2],
                        "stride": result.shape[2]
                    }
                ]
                
            },
            # base64 encode the array
            "data": result_flat.tolist()
        }
        })
    
    end = time.time()
    print(f"Inference time: {end - start:.3f} seconds")
    publisher.publish(output_msg)
    


subscriber = roslibpy.Topic(client, '/roadrunner/input', 'roadrunner_msgs/msg/RoadrunnerInput')
subscriber.subscribe(receive_msg)



def inference_multi_modality_detector(model, pcd, images, ann_data) -> np.ndarray:
    """Inference point cloud with the multi-modality detector.

    Args:
        model (nn.Module): The loaded detector.
        pcd (str): Point cloud files.
        image (str): Image files.
        ann_file (str): Annotation files.

    Returns:
        tuple: Predicted results and data from pipeline.
    """
    cfg = model.cfg
    device = next(model.parameters()).device  # model device
    # build the data pipeline
    test_pipeline = deepcopy(cfg.data.test.pipeline)
    augmented_test_pipeline = []
    # replace 'LoadPointsFromFile' with 'LoadPointsFromDict'
    for i, pipeline_step in enumerate(test_pipeline):
        # Adjust ImageLoading
        step = deepcopy(pipeline_step)
        if step['type'] == 'PrepareImageSeg':
            data_config = deepcopy(step["data_config"])
            data_config["input_size"] = image_shape
            step["images"] = images
            step["adjacent_images"] = images  # using current images as adjacent for testing
            if image_shape:
                step["data_config"] = data_config
            step["cam_names"] = list(ann_data["cams"].keys())
            step["img_seg_dir"] = "/data/dataset/converted_2_cam/imgseg/samples" 
            
        # Adjust PointLoading
        if step['type'] == 'LoadPointsFromFile':
            step['points'] = pcd
            step["use_dim"] = pcd.shape[1]
            step["load_dim"] = pcd.shape[1]
            
        if step['type'] == 'FuseAdjacentSweeps':
            step["use_dim"] = pcd.shape[1]
            step["load_dim"] = pcd.shape[1]
            continue
            
        # no ground truth loading needed during inference
        if step['type'] in ["LoadOccGTFromFile"]:
            continue

        augmented_test_pipeline.append(step)
        
    test_pipeline = augmented_test_pipeline
    test_pipeline = Compose(test_pipeline)
    
    box_type_3d, box_mode_3d = get_box_type(cfg.data.test.box_type_3d)
    # get data info containing calib
    data_infos = ann_data
    data = dict(
        img_prefix="",
        img_info={},
        box_type_3d=box_type_3d,
        box_mode_3d=box_mode_3d,
        img_fields=[],
        bbox3d_fields=[],
        pts_mask_fields=[],
        pts_seg_fields=[],
        bbox_fields=[],
        mask_fields=[],
        seg_fields=[],
        curr=data_infos,
        adjacent=[data_infos],
        ann_infos=([], []),
        lidar_adjacent=[]
    )
    
    data = test_pipeline(data)
    data = collate([data], samples_per_gpu=1)
    if next(model.parameters()).is_cuda:
        # scatter to specified GPU
        data = scatter(data, [device.index])[0]
    else:
        # this is a workaround to avoid the bug of MMDataParallel
        data['img_metas'] = data['img_metas'][0].data
        data['points'] = data['points'][0].data
        data['img'] = data['img'][0].data

    # forward the model
    try:
        with torch.no_grad():
            result = model(return_loss=False, rescale=True, **data)
    except Exception as e:
        print(f"Error occurred during inference: {e}")
        return None
    
    # publish result
    
    return result




if __name__ == '__main__':
    # Initialize the model
    load_model()
    publisher.advertise()
    client.run_forever()
