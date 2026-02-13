#! /bin/bash
set -ex

source /mnt/shared-storage-user/gaoxianqiang/codes/Pi3/.venv/bin/activate
export PYTHONPATH=/mnt/shared-storage-user/gaoxianqiang/codes/vlm-3r/worktrees/memory+dsr_suite:$PYTHONPATH
export PYTHONWARNINGS="ignore::FutureWarning"


cd /mnt/shared-storage-user/gaoxianqiang/codes/Pi3

for dataset in arkitscenes; do
    python extract_feature/extract_pi3_features.py \
        --input_dir /nvme/gaoxianqiang/DATA/vlm-3r-data_processed/$dataset/videos \
        --output_dir /nvme/gaoxianqiang/DATA/vlm-3r-data_processed/$dataset/pi3_spatial_features
done
