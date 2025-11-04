echo "🚀 开始一键运行所有数据集..."

# 设置基础路径
BASE_PATH="/root/autodl-tmp/SoftShape"
RESULTS_PATH="$BASE_PATH/results"
PLOTS_PATH="$BASE_PATH/plots"

# 创建保存目录
mkdir -p $RESULTS_PATH
mkdir -p $PLOTS_PATH

echo "📁 结果保存路径: $RESULTS_PATH"
echo "📊 损失曲线保存路径: $PLOTS_PATH"
echo "============================================================"

# # scc 数据集 - 使用 Sickle_Cell_Clinical
# echo "🎯 运行 scc 数据集..."
# python main_DE3S.py \
#     --use_my_dataset \
#     --custom_dataset_name scc \
#     --step_start 10 \
#     --step_end 21 \
#     --data_name Sickle_Cell_Clinical \
#     --custom_save_dir $RESULTS_PATH \
#     --custom_filename_prefix scc_results \
#     --augment_scale 0 \
#     --augment_crop 0 \
#     --augment_noise 1 \
#     --visualize 0 \
#     --epoch 500 \
#     --batch_size 8 \
#     --warm_up_epoch 150
# echo "✅ scc 数据集运行完成"
# echo "---"

# # sepsis1 数据集 - 使用 sepsis_cla
# echo "🎯 运行 sepsis1 数据集..."
# python main_DE3S.py \
#     --use_my_dataset \
#     --custom_dataset_name sepsis1 \
#     --step_start 2 \
#     --step_end 25 \
#     --data_name sepsis_cla \
#     --custom_save_dir $RESULTS_PATH \
#     --custom_filename_prefix sepsis1_results \
#     --augment_scale 0 \
#     --augment_crop 0 \
#     --augment_noise 1 \
#     --visualize 0 \
#     --epoch 500 \
#     --batch_size 4 \
#     --warm_up_epoch 150
# echo "✅ sepsis1 数据集运行完成"
# echo "---"

# sepsis2 数据集 - 使用 sepsis_cla
# echo "🎯 运行 sepsis2 数据集..."
python main_DE3S.py \
    --use_my_dataset \
    --custom_dataset_name sepsis2 \
    --step_start 4 \
    --step_end 5 \
    --data_name sepsis_cla \
    --custom_save_dir $RESULTS_PATH \
    --custom_filename_prefix sepsis2_results \
    --augment_scale 1 \
    --augment_crop 1 \
    --augment_noise 0 \
    --visualize 0 \
    --epoch 500 \
    --batch_size 16 \
    --warm_up_epoch 150
echo "✅ sepsis2 数据集运行完成"
echo "---"

# # ADFD 数据集 - 医学数据集，使用fold结构
# echo "🎯 运行 ADFD 数据集..."
# python main_DE3S.py \
#     --use_my_dataset \
#     --custom_dataset_name ADFD \
#     --step_start 1 \
#     --step_end 6 \
#     --data_name ADFD \
#     --custom_save_dir $RESULTS_PATH \
#     --custom_filename_prefix ADFD_results \
#     --augment_scale 0 \
#     --augment_crop 0 \
#     --augment_noise 1 \
#     --visualize 0 \
#     --epoch 500 \
#     --batch_size 256 \
#     --warm_up_epoch 1
# echo "✅ ADFD 数据集运行完成"
# echo "---"

# APAVA 数据集 - 医学数据集，使用fold结构
# echo "🎯 运行 APAVA 数据集..."
# python main_DE3S.py \
#     --use_my_dataset \
#     --custom_dataset_name APAVA \
#     --step_start 1 \
#     --step_end 6 \
#     --data_name APAVA \
#     --custom_save_dir $RESULTS_PATH \
#     --custom_filename_prefix APAVA_results \
#     --augment_scale 0 \
#     --augment_crop 0 \
#     --augment_noise 1 \
#     --visualize 1 \
#     --epoch 500 \
#     --batch_size 128 \
#     --warm_up_epoch 1
# echo "✅ APAVA 数据集运行完成"
# echo "---"

# # PTB 数据集 - 医学数据集，使用fold结构
# echo "🎯 运行 PTB 数据集..."
# python main_DE3S.py \
#     --use_my_dataset \
#     --custom_dataset_name PTB \
#     --step_start 1 \
#     --step_end 6 \
#     --data_name PTB \
#     --custom_save_dir $RESULTS_PATH \
#     --custom_filename_prefix PTB_results \
#     --augment_scale 0 \
#     --augment_crop 0 \
#     --augment_noise 1 \
#     --visualize 0 \
#     --epoch 500 \
#     --batch_size 128 \
#     --warm_up_epoch 1
# echo "✅ PTB 数据集运行完成"
# echo "---"

echo "🎉 所有数据集运行完成!"
echo "============================================================"
echo "📁 结果文件保存在: $RESULTS_PATH"
echo "📊 损失曲线保存在: $PLOTS_PATH"
echo "📋 生成的文件列表:"
ls -la $RESULTS_PATH/*.txt 2>/dev/null || echo "结果文件将保存在各数据集目录中" 










