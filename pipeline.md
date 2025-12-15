# Training

## Link dataset folder to workspace
```
unlink /workspaces/FusionOcc/data/custom
ln -s /data/dataset/converted /workspaces/FusionOcc/data/custom

unlink /workspaces/FusionOcc/data/custom
ln -s /data/models/training /workspaces/FusionOcc/work_dirs
```

## Update available cameras for custom dataset
Edit `camera_types` in `tools/data_converter/nuscenes_converter_custom.py` and `cam_channels` in `configs/fusion_occ/fusion_occ_custom.py` to include the desired camera names.

## Prepare data
```
conda activate py38
python /workspaces/FusionOcc/tools/create_data_fusionocc_custom.py 
```

## Start training
```
conda activate py38
python /workspaces/FusionOcc/tools/train.py configs/fusion_occ/fusion_occ_custom.py 
```

## Resume training
```
python /workspaces/FusionOcc/tools/train.py configs/fusion_occ/fusion_occ_custom.py --resume-from /workspaces/FusionOcc/work_dirs/fusion_occ_custom/epoch_1.pth 
```
