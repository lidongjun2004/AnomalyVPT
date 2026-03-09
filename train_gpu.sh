#!/bin/bash
# 定义固定的数据集和标志
dataset="mvtec"

# 定义配置名称
config_name="ViT-L-14-336"  

output_dir="./output/train/train_vpt_${dataset}_${config_name}_CATSeg_30_bs32/"

# 执行训练命令
python main.py \
  --config-file "./configs/${config_name}.yaml" \
  --output-dir "$output_dir" \
  --name "$dataset" \
  --seed 1003 \
  --device 0 \
  --pixel \