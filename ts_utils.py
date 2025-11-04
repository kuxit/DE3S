import random
import numpy as np
import torch
import os
import pandas as pd
import matplotlib.pyplot as plt
import time
from data.preprocessing import transfer_labels, k_fold, normalize_per_series, fill_nan_value, normalize_train_val_test
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score


# 基础颜色方案用于可视化
BASE_COLORS = [
    '#FED0D4', 
    '#FF0000', 
    '#CFFFE0', 
    '#FFC20A', 
    '#00FFFF', 
    '#008080', 
    '#8A2BE2', 
    '#0000FF',
    '#FEF0DB',
    '#FF7F50',
    '#7FFFD4',
    '#800080',
    '#F0FFE6',
    '#3CB371',
    '#1E90FF', 
    '#4B0082', 
    '#FFE6FA',
    '#FF1493', 
    '#FFA8EA', 
    '#FFA500', 
    '#00FF7F', 
    '#20B2AA', 
    '#FFD0DD', 
    '#C71585', 
    '#98FB98', 
    '#2E8B57', 
    '#7B68EE', 
    '#00BFFF', 
    '#DA70D6', 
    '#32CD32', 
]

def set_seed(args):
    """设置随机种子确保实验可复现"""
    seed = args.random_seed
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

def build_dataset(args):
    from data.preprocessing import load_data
    dataset, target, num_classes = load_data(args.dataroot, args.dataset)
    return dataset, transfer_labels(target), num_classes

def load_dataset(step_length, dataset_name, data_name):
    if dataset_name in ['ADFD', 'APAVA', 'PTB']:
        # 医学数据集使用fold结构
        base_path = f'datasets/{dataset_name}/fold_{step_length}'
        prefix = dataset_name
    else:
        # 自定义数据集使用step结构
        base_path = f'datasets/{dataset_name}/{step_length}'
        prefix = data_name

    paths = {
        'train_x': os.path.join(base_path, 'data', f'{prefix}_features_train.npy'),
        'train_y': os.path.join(base_path, 'labels', f'{prefix}_labels_train.npy'),
        'test_x': os.path.join(base_path, 'data', f'{prefix}_features_test.npy'),
        'test_y': os.path.join(base_path, 'labels', f'{prefix}_labels_test.npy')
    }

    # 验证文件是否存在
    missing_files = [name for name,
                     path in paths.items() if not os.path.exists(path)]
    if missing_files:
        raise FileNotFoundError(f"缺失文件: {', '.join(missing_files)}")

    # 加载并合并数据
    train_x = np.load(paths['train_x'])
    train_y = np.load(paths['train_y'])
    test_x = np.load(paths['test_x'])
    test_y = np.load(paths['test_y'])

    dataset = np.concatenate((train_x, test_x), axis=0)
    target = transfer_labels(np.concatenate((train_y, test_y), axis=0))

    return dataset, target, len(np.unique(target))

def build_loss(args, class_weights=None):
    """构建损失函数"""
    from models.loss import cross_entropy
    return cross_entropy(class_weights=class_weights)


def evaluate_model(val_loader, model, loss_fn):
    """评估模型性能"""
    model.eval()
    pred_labels, true_labels = [], []
    total_loss = 0.0

    with torch.no_grad():
        for data, target in val_loader:
            # 检查模型类型，Medformer需要额外的参数
            if hasattr(model, 'task_name') and model.task_name == 'classification':
                # Medformer模型
                batch_size, seq_len, num_channels = data.shape
                x_mark = torch.zeros(batch_size, seq_len, 0).to(data.device)
                x_dec = torch.zeros_like(data)
                x_mark_dec = torch.zeros_like(x_mark)
                pred = model(data, x_mark, x_dec, x_mark_dec)
            else:
                # SoftShape模型
                pred, _, _ = model(data)

            total_loss += loss_fn(pred, target).item()
            pred_labels.append(torch.argmax(pred, dim=1).cpu().numpy())
            true_labels.append(target.cpu().numpy())

    pred_labels = np.concatenate(pred_labels)
    true_labels = np.concatenate(true_labels)

    metrics = {
        'loss': total_loss / len(val_loader.dataset),
        'accuracy': accuracy_score(true_labels, pred_labels),
        'precision': precision_score(true_labels, pred_labels, average='weighted', zero_division=0),
        'recall': recall_score(true_labels, pred_labels, average='weighted', zero_division=0),
        'f1': f1_score(true_labels, pred_labels, average='weighted', zero_division=0)
    }

    return metrics


def save_results(args, metrics_dict):
    """保存实验结果到TXT"""
    import time

    save_dir = getattr(args, 'custom_save_dir', args.save_dir)
    filename_prefix = getattr(
        args, 'custom_filename_prefix', args.save_csv_name)

    os.makedirs(save_dir, exist_ok=True)
    save_path = os.path.join(save_dir, f'{filename_prefix}_results.txt')

    with open(save_path, "w", encoding='utf-8') as f:
        f.write(f"Dataset: {args.dataset}\n")
        f.write(f"Experiment Time: {time.strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write("="*60 + "\n\n")

        f.write("Results:\n")
        f.write("-"*40 + "\n")
        f.write(
            f"Accuracy: {metrics_dict['accuracy_mean']:.4f} ± {metrics_dict['accuracy_std']:.4f}\n")
        f.write(
            f"Precision: {metrics_dict['precision_mean']:.4f} ± {metrics_dict['precision_std']:.4f}\n")
        f.write(
            f"Recall: {metrics_dict['recall_mean']:.4f} ± {metrics_dict['recall_std']:.4f}\n")
        f.write(
            f"F1-Score: {metrics_dict['f1_mean']:.4f} ± {metrics_dict['f1_std']:.4f}\n")
        f.write(f"Training Time: {metrics_dict['train_time']:.2f}s\n")

    return save_path


def plot_loss_convergence(all_loss_curves, dataset_name, save_dir='.'):
    """
    绘制损失收敛曲线
    Args:
        all_loss_curves: 字典 {fold_id: [loss_values]} 或 {step: [fold1_loss, fold2_loss, ...]}
        dataset_name: 数据集名称
        save_dir: 图片保存目录
    """
    plt.figure(figsize=(14, 8))

    # 创建24种不同的颜色
    colors_24 = [
        '#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd', '#8c564b',
        '#e377c2', '#7f7f7f', '#bcbd22', '#17becf', '#a6cee3', '#fb9a99',
        '#fdbf6f', '#cab2d6', '#ffff99', '#b15928', '#fdb462', '#b3de69',
        '#fccde5', '#d9d9d9', '#bc80bd', '#ccebc5', '#ffed6f', '#80b1d3'
    ]

    # 确定标签格式
    if dataset_name in ['ADFD', 'APAVA', 'PTB']:
        # 医学数据集：每个fold一条曲线
        label_format = 'fold_{}'
        is_medical_dataset = True
    else:
        # 其他数据集：每个step一条曲线
        label_format = 'step_{}'
        is_medical_dataset = False

        # 绘制每条曲线
    for i, (key, curves) in enumerate(all_loss_curves.items()):
        # 选择颜色（循环使用24种颜色）
        color = colors_24[i % len(colors_24)]

        # 判断数据格式：如果curves是列表且第一个元素是数字，则为医学数据集格式
        if isinstance(curves, list) and len(curves) > 0 and isinstance(curves[0], (int, float, np.number)):
            # 医学数据集格式：curves是单个fold的损失列表
            loss_curve = curves
            epochs = np.arange(1, len(loss_curve) + 1)
            plt.plot(epochs, loss_curve, label=label_format.format(key),
                     color=color, linewidth=2.5, marker='o', markersize=3)
        else:
            # 其他数据集格式：curves是多个fold的损失列表
            # 确保curves是列表的列表
            if not isinstance(curves, list) or len(curves) == 0:
                print(f"警告: step {key} 的curves数据格式不正确，跳过")
                continue

            # 对齐曲线长度
            max_len = max(len(c) for c in curves)
            padded = [np.pad(c, (0, max_len - len(c)), 'edge') for c in curves]
            curves_arr = np.array(padded)

            # 计算统计量
            mean = np.mean(curves_arr, axis=0)
            std = np.std(curves_arr, axis=0)

            # 绘制曲线
            epochs = np.arange(1, len(mean) + 1)
            plt.plot(epochs, mean, label=label_format.format(key),
                     color=color, linewidth=2.5)
            plt.fill_between(epochs, mean - std, mean + std,
                             color=color, alpha=0.2)

    plt.xlabel('Training Epochs', fontsize=14)
    plt.ylabel('Loss Value', fontsize=14)
    plt.title(f'{dataset_name} Loss Convergence Curve', fontsize=16)
    plt.legend(fontsize=12, loc='best', bbox_to_anchor=(1.05, 1))
    plt.grid(True, alpha=0.3)
    plt.yscale('log')

    # 保存图像
    os.makedirs(save_dir, exist_ok=True)
    save_path = os.path.join(save_dir, f'{dataset_name}_loss_convergence.png')
    plt.savefig(save_path, dpi=300, bbox_inches='tight')

    # 同时保存PDF格式
    pdf_path = os.path.join(save_dir, f'{dataset_name}_loss_convergence.pdf')
    plt.savefig(pdf_path, dpi=300, bbox_inches='tight', format='pdf')

    plt.close()

    print(f"Loss curve saved to: {save_path}")
    print(f"Loss curve PDF saved to: {pdf_path}")


def load_predefined_fold_data(fold_id, dataset_name, data_name):
    if dataset_name in ['ADFD', 'APAVA', 'PTB']:
        base_path = f'datasets/{dataset_name}/fold_{fold_id}'
        prefix = dataset_name
    else:
        base_path = f'datasets/{dataset_name}/{fold_id}'
        prefix = data_name

    paths = {
        'train_x': os.path.join(base_path, 'data', f'{prefix}_features_train.npy'),
        'train_y': os.path.join(base_path, 'labels', f'{prefix}_labels_train.npy'),
        'test_x': os.path.join(base_path, 'data', f'{prefix}_features_test.npy'),
        'test_y': os.path.join(base_path, 'labels', f'{prefix}_labels_test.npy')
    }

    # 验证文件是否存在
    missing_files = [name for name,
                     path in paths.items() if not os.path.exists(path)]
    if missing_files:
        raise FileNotFoundError(f"缺失文件: {', '.join(missing_files)}")

    # 加载数据，保持训练/测试分割
    train_x = np.load(paths['train_x'])
    train_y = np.load(paths['train_y'])
    test_x = np.load(paths['test_x'])
    test_y = np.load(paths['test_y'])

    # 标签转换
    train_y = transfer_labels(train_y)
    test_y = transfer_labels(test_y)

    num_classes = len(np.unique(np.concatenate((train_y, test_y))))

    return train_x, train_y, test_x, test_y, num_classes


def load_my_dataset(step_length, dataset_name, data_name):
    try:
        return load_dataset(step_length, dataset_name, data_name)
    except Exception as e:
        print(f"❌ 加载自定义数据集失败: {e}")
        return None, None, None


def loadDataset(x, y, device=None):
    """
    将 numpy 数组或 torch.Tensor 转换为 PyTorch 的 Dataset（TensorDataset），
    并确保输入数据的形状为 [batch, channels, seq_len]，这是模型期望的格式。

    参数:
        x: np.ndarray 或 torch.Tensor，常见形状为 (N, seq_len) 或 (N, seq_len, C) 或 (N, C, seq_len)
        y: np.ndarray 或 torch.Tensor，形状为 (N,) 或 (N,1)
        device: 可选，torch.device 或字符串；如果提供则把返回的数据张量移动到该设备。

    返回:
        torch.utils.data.TensorDataset

    说明:
        - 如果输入为 numpy，会先转换为 torch.Tensor。
        - 如果输入形状为 (N, seq_len) 会被视作单通道并转为 (N, 1, seq_len)。
        - 如果输入形状为 (N, seq_len, C) 会被转置为 (N, C, seq_len)。
    """
    # 转换 y
    if isinstance(y, np.ndarray):
        y_tensor = torch.from_numpy(y).long()
    elif isinstance(y, torch.Tensor):
        y_tensor = y.long()
    else:
        y_tensor = torch.tensor(y).long()

    # 转换 x
    if isinstance(x, np.ndarray):
        x_tensor = torch.from_numpy(x).float()
    elif isinstance(x, torch.Tensor):
        x_tensor = x.float()
    else:
        x_tensor = torch.tensor(x).float()

    # 规范化形状到 [N, C, L]
    if x_tensor.dim() == 2:
        # (N, L) -> (N, 1, L)
        x_tensor = x_tensor.unsqueeze(1)
    elif x_tensor.dim() == 3:
        # 可能是 (N, L, C) 或 (N, C, L)
        # 如果最后一维等于通道数且最后维小于等于第一维，则判断为 (N, L, C)
        # 更稳妥的判断：如果第二维比第三维大，且第三维小于等于16（常见通道数），则视为 (N, L, C)
        N, d1, d2 = x_tensor.shape
        # 如果第二维通常等于序列长度且第三维为通道数（常见情形），我们需要把 (N, L, C) -> (N, C, L)
        # 简单规则：如果 d1 > d2 -> 视为 (N, L, C)
        if d1 > d2:
            x_tensor = x_tensor.permute(0, 2, 1).contiguous()

    # 将 y 形状修正为一维
    if y_tensor.dim() > 1:
        y_tensor = y_tensor.view(-1)

    # 可选地移动到 device
    if device is not None:
        try:
            dev = torch.device(device)
        except Exception:
            dev = device
        x_tensor = x_tensor.to(dev)
        y_tensor = y_tensor.to(dev)

    from torch.utils.data import TensorDataset
    dataset = TensorDataset(x_tensor, y_tensor)
    return dataset


def get_all_datasets(sum_dataset, sum_target):
    from data.preprocessing import k_fold

    # 使用5折交叉验证
    train_datasets, train_targets, val_datasets, val_targets, test_datasets, test_targets = k_fold(
        sum_dataset, sum_target
    )

    return train_datasets, train_targets, val_datasets, val_targets, test_datasets, test_targets


def train_and_evaluate_predefined_fold(fold_id, dataset_name, data_name, args, needs_preprocessing=True):
    """
    使用预定义fold进行训练和评估
    Args:
        fold_id: fold编号 (1-5)
        dataset_name: 数据集名称 (ADFD, APAVA, PTB等)
        data_name: 数据文件名
        args: 参数配置
        needs_preprocessing: 是否需要预处理
    Returns:
        metrics_dict: 包含准确率、精确率、召回率、F1分数和训练时间的字典
    """
    print(f"\n{'='*60}")
    print(f"🎯 训练预定义 fold_{fold_id} - 数据集: {dataset_name}")
    print(f"{'='*60}")

    # 加载预定义fold数据
    try:
        train_dataset, train_target, test_dataset, test_target, num_class = load_predefined_fold_data(
            fold_id, dataset_name, data_name
        )
        print(f"✅ 成功加载 {dataset_name}/fold_{fold_id} 数据")
        print(f"   训练样本: {len(train_dataset):,}")
        print(f"   测试样本: {len(test_dataset):,}")
        print(f"   特征维度: {train_dataset.shape[1:]}")
        print(f"   类别数量: {num_class}")
        print(f"   训练集类别分布: {np.bincount(train_target)}")
        print(f"   测试集类别分布: {np.bincount(test_target)}")

    except Exception as e:
        print(f"❌ 加载fold数据失败: {e}")
        return None

    # 设置模型参数
    args.num_class = num_class
    args.moe_num_experts = num_class
    args.seq_len = train_dataset.shape[1]
    args.num_channels = train_dataset.shape[2] if train_dataset.ndim == 3 else 1

    # 调整批次大小
    args.batch_size = min(args.batch_size, len(train_dataset) // 4)
    args.batch_size = max(args.batch_size, 1)  # 确保至少为1

    print(f"\n🔧 模型配置:")
    print(f"   序列长度: {args.seq_len}")
    print(f"   通道数: {args.num_channels}")
    print(f"   类别数: {args.num_class}")
    print(f"   批次大小: {args.batch_size}")

    # 设备配置
    device = torch.device(args.cuda if torch.cuda.is_available() else "cpu")

    # 数据预处理
    if train_dataset.ndim == 2:
        train_dataset = train_dataset[:, :, np.newaxis]
        test_dataset = test_dataset[:, :, np.newaxis]

    if needs_preprocessing:
        train_dataset, test_dataset, _ = fill_nan_value(
            train_dataset, test_dataset, test_dataset)

        if args.normalize_way == 'single':
            train_dataset = normalize_per_series(train_dataset)
            test_dataset = normalize_per_series(test_dataset)
        else:
            train_dataset, _, test_dataset = normalize_train_val_test(
                train_dataset, train_dataset, test_dataset)

    from torch.utils.data import DataLoader

    train_loader = DataLoader(
        train_set, batch_size=args.batch_size, shuffle=True, drop_last=False)
    test_loader = DataLoader(
        test_set, batch_size=args.batch_size, shuffle=False)

    # 创建模型
    from models.SoftShapeModel import SoftShapeNet

    model = SoftShapeNet(
        seq_len=args.seq_len,
        shape_size=getattr(args, 'shape_size', 8),
        num_channels=args.num_channels,
        emb_dim=getattr(args, 'emb_dim', 128),
        sparse_rate=getattr(args, 'sparse_rate', 0.5),
        depth=getattr(args, 'depth', 2),
        num_experts=args.moe_num_experts,
        num_classes=args.num_class,
        stride=getattr(args, 'shape_stride', 2),
        augment_scale=getattr(args, 'augment_scale', 0),
        augment_crop=getattr(args, 'augment_crop', 0),
        augment_noise=getattr(args, 'augment_noise', 0),
        use_attention=getattr(args, 'use_attention', 0),
        ablation_dynamic_selection=getattr(
            args, 'ablation_dynamic_selection', 1),
        ablation_moe_inception=getattr(args, 'ablation_moe_inception', 1)
    ).to(device)

    # 优化器和损失函数
    optimizer = torch.optim.Adam(
        model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    # 计算类别权重
    unique, counts = np.unique(train_target, return_counts=True)
    class_weights_np = np.zeros(args.num_class, dtype=np.float32)
    class_weights_np[unique] = 1.0 / counts
    class_weights_np = class_weights_np * \
        (len(unique) / class_weights_np.sum())
    class_weights = torch.tensor(
        class_weights_np, dtype=torch.float).to(device)

    loss_fn = build_loss(args, class_weights=class_weights).to(device)

    # 训练循环
    print(f"\n🚀 开始训练...")
    start_time = time.time()

    best_test_accuracy = 0
    best_test_precision = 0
    best_test_recall = 0
    best_test_f1 = 0

    # 收集损失曲线数据
    loss_curve = []

    for epoch in range(args.epoch):
        # 训练阶段
        model.train()
        epoch_loss = 0
        num_batches = 0

        for batch_x, batch_y in train_loader:
            optimizer.zero_grad()

            pred, moe_loss, _, _, _ = model(batch_x, num_epoch_i=epoch,
                                            warm_up_epoch=getattr(args, 'warm_up_epoch', 50))
            step_loss = loss_fn(pred, batch_y)
            step_loss = step_loss + \
                getattr(args, 'moeloss_rate', 0.001) * moe_loss
            step_loss.backward()
            optimizer.step()

            epoch_loss += step_loss.item()
            num_batches += 1

        avg_loss = epoch_loss / num_batches

        # 收集损失曲线数据
        loss_curve.append(avg_loss)

        # 测试阶段
        model.eval()
        test_metrics = evaluate_model(test_loader, model, loss_fn)

        # 更新最佳结果
        if test_metrics['accuracy'] > best_test_accuracy:
            best_test_accuracy = test_metrics['accuracy']
            best_test_precision = test_metrics['precision']
            best_test_recall = test_metrics['recall']
            best_test_f1 = test_metrics['f1']

        if epoch % 50 == 0 or epoch == args.epoch - 1:
            print(f"   Epoch {epoch+1}/{args.epoch}: "
                  f"损失={avg_loss:.4f}, "
                  f"测试准确率={test_metrics['accuracy']:.4f}, "
                  f"测试F1={test_metrics['f1']:.4f}")

    train_time = time.time() - start_time

    print(f"\n✅ fold_{fold_id} 训练完成!")
    print(f"📊 最终结果:")
    print(f"   最佳测试准确率: {best_test_accuracy:.4f}")
    print(f"   最佳测试精确率: {best_test_precision:.4f}")
    print(f"   最佳测试召回率: {best_test_recall:.4f}")
    print(f"   最佳测试F1分数: {best_test_f1:.4f}")
    print(f"   训练时间: {train_time:.2f}秒")

    return {
        'fold_id': fold_id,
        'accuracy': best_test_accuracy,
        'precision': best_test_precision,
        'recall': best_test_recall,
        'f1': best_test_f1,
        'train_time': train_time,
        'loss_curve': loss_curve
    }
