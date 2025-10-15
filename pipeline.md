# Training

## Link dataset folder to workspace
```
ln -s /data/dataset/converted /workspaces/FusionOcc/data/custom
```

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
