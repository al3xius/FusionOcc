#!/usr/bin/env python3
import base64
import logging
import time
import roslibpy
from mmcv import Config, DictAction
from mmdet3d.models import build_model
from mmcv.runner import (get_dist_info, init_dist, load_checkpoint,
                         wrap_fp16_model)

import mmcv
import numpy as np
import torch
from mmcv.parallel import collate, scatter
from mmcv.runner import load_checkpoint

from mmdet3d.core import (Box3DMode, CameraInstance3DBoxes, Coord3DMode,
                          DepthInstance3DBoxes, LiDARInstance3DBoxes,
                          show_multi_modality_result, show_result,
                          show_seg_result)
from mmdet3d.core.bbox import get_box_type
from mmdet3d.datasets.pipelines import Compose
from mmdet3d.utils import get_root_logger


from mmdet3d.apis import init_model


try:
    # If mmdet version > 2.23.0, compat_cfg would be imported and
    # used from mmdet instead of mmdet3d.
    from mmdet.utils import compat_cfg
except ImportError:
    from mmdet3d.utils import compat_cfg

# Configure logging
fmt = '%(asctime)s %(levelname)8s: %(message)s'
logging.basicConfig(format=fmt, level=logging.INFO)
log = logging.getLogger(__name__)

# Bridge Configuration
client = roslibpy.Ros(host='127.0.0.1', port=9090)
model = None

def load_model():
    global model
    config_file = "work_dirs/fusion_occ_custom/fusion_occ_custom.py"
    checkpoint_file = "work_dirs/fusion_occ_custom/epoch_24.pth"
    model = init_model(config_file, checkpoint_file)
    log.info("Model loaded.")

def receive_msg(msg):
    log.info('Received image seq=%d', msg['header']['seq'])
    base64_bytes = msg['data'].encode('ascii')
    image_bytes = base64.b64decode(base64_bytes)
    # with open('received-image-{}.{}'.format(msg['header']['seq'], msg['format']) , 'wb') as image_file:
    #     image_file.write(image_bytes)

subscriber = roslibpy.Topic(client, '/camera/image/compressed', 'sensor_msgs/CompressedImage')
subscriber.subscribe(receive_msg)



if __name__ == '__main__':
    # Initialize the model
    load_model()

    client.run_forever()
