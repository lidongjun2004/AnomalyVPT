#!/bin/bash

# 训练集
trainset="mvtec"
# 测试集
testset="visa"

# 定义配置名称
config_name="ViT-L-14-336"  

decoder="CATSeg" 

pretrained="openai" # 可选值：openai 或 clipself

epochs=80 # 训练轮数

batch_size=32 # 批量大小

hidden_dim=128  # 隐藏层维度

input_size=336  # 输入图像尺寸

number=4

# 训练输出目录
train_dir="./output/train-mvtec/train_vpt_${trainset}_${config_name}_${decoder}_${pretrained}_ep${epochs}_bs${batch_size}_dim${hidden_dim}_input${input_size}_${number}/"

# 测试输出目录
test_dir="./output/test-visa/test_${testset}_${config_name}_${decoder}_${pretrained}_ep${epochs}_bs${batch_size}_dim${hidden_dim}_input${input_size}_${number}/"

# 模型文件路径模板
model_template="./output/train-mvtec/train_vpt_${trainset}_${config_name}_${decoder}_${pretrained}_ep${epochs}_bs${batch_size}_dim${hidden_dim}_input${input_size}_${number}/model-%s.pth.tar"

model_names=()

# 初始值
start=3
end=$epochs
step=3

# 循环生成数组元素
for ((i=start; i<=end; i+=step)); do
    model_names+=("ep$i")
done
model_names+=("latest")

# 执行训练命令
python main.py \
  --config-file "./configs/${config_name}.yaml" \
  --output-dir "$train_dir" \
  --name "$trainset" \
  --seed 1003 \
  --device 0 \
  --pixel \




# 循环遍历模型文件名数组
for model_name in "${model_names[@]}"; do
  # 生成完整的模型文件路径
  model=$(printf "$model_template" "$model_name")
  # echo "$model"
  # 执行测试命令
  python main.py \
    --config-file ./configs/${config_name}.yaml \
    --resume "$model" \
    --output-dir "${test_dir}/${model_name}/" \
    --name "$testset" \
    --eval \
    --device 0 \
    --vis \
    --pixel
done