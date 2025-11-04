from models.DE3S import SoftShapeNet
from data.preprocessing import normalize_per_series, fill_nan_value, normalize_train_val_test
from ts_utils import set_seed, build_loss, save_results, build_dataset, get_all_datasets, evaluate_model, load_my_dataset, train_and_evaluate_predefined_fold
from torch.utils.data import DataLoader
import torch
import numpy as np
import time
import argparse
import os
import sys
from ts_utils import loadDataset

curPath = os.path.abspath(os.path.dirname(__file__))
rootPath = os.path.split(curPath)[0]
sys.path.append(rootPath)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()

    # Base setup
    parser.add_argument('--random_seed', type=int,
                        default=42, help='shuffle seed')
    parser.add_argument('--use_my_dataset', action='store_true',
                        help='Use custom dataset from datasets/std1')

    # Dataset setup
    parser.add_argument('--dataset', type=str, default='CBF',
                        help='dataset(in ucr)')  # ACSF1 GunPoint
    parser.add_argument('--dataroot', type=str,
                        default='/home/lz/UCRArchive_2018', help='path of UCR folder')
    parser.add_argument('--custom_dataset_name', type=str,
                        default='std1', help='custom dataset name: std1 or std2')
    parser.add_argument('--num_class', type=int,
                        default=2, help='number of class')
    parser.add_argument('--normalize_way', type=str,
                        default='single', help='single or train_set')
    parser.add_argument('--input_size', type=int, default=1, help='input_size')

    # 添加缺少的参数
    parser.add_argument('--step_start', type=int, default=2)
    parser.add_argument('--step_end', type=int, default=6)
    parser.add_argument('--data_name', type=str, default='sepsis_cla',
                        help='sepsis_cla、Sickle_Cell_Clinical')
    parser.add_argument('--custom_save_dir', type=str, default='./results')
    parser.add_argument('--custom_filename_prefix', type=str, default='results')

    # Model setup
    parser.add_argument('--emb_dim', type=int, default=128)
    parser.add_argument('--depth', type=int, default=2)
    parser.add_argument('--sparse_rate', type=float,
                        default=0.50, help='0.1, 0.3, or 0.7')
    parser.add_argument('--shape_size', type=int,
                        default=8, help='16, 32, or 48')
    parser.add_argument('--shape_use_ratio', type=int,
                        default=0, help='0 is False, 1 is True')
    parser.add_argument('--shape_ratio', type=float, default=0.1)
    parser.add_argument('--shape_stride', type=int,
                        default=2, help='the patch stride')
    parser.add_argument('--moe_num_experts', type=int, default=8)
    parser.add_argument('--warm_up_epoch', type=int,
                        default=150, help='50, 100 or 200')
    parser.add_argument('--moeloss_rate', type=float,
                        default=0.001, help='0.01 or 0.001')

    # Training setup
    parser.add_argument('--loss', type=str,
                        default='cross_entropy', help='loss function')
    parser.add_argument('--optimizer', type=str,
                        default='adam', help='optimizer')
    parser.add_argument('--lr', type=float, default=0.0005,
                        help='learning rate')
    parser.add_argument('--weight_decay', type=float,
                        default=0.0, help='weight decay')
    parser.add_argument('--batch_size', type=int, default=16, help='')
    parser.add_argument('--use_large_batch', type=int, default=1,
                        help='1 is True, 0 is False')  # Larger batch size can run faster
    parser.add_argument('--epoch', type=int, default=500,
                        help='training epoch')
    parser.add_argument('--cuda', type=str, default='cuda:0')

    # Result setup
    parser.add_argument('--save_dir', type=str,
                        default='/home/lz/SoftShape/result')
    parser.add_argument('--save_csv_name', type=str,
                        default='softshape_five_fold_split')
    parser.add_argument('--augment_scale', type=int,
                        default=0, help='是否启用随机缩放数据增强（1启用，0关闭）')
    parser.add_argument('--augment_crop', type=int,
                        default=0, help='是否启用随机裁剪数据增强（1启用，0关闭）')
    parser.add_argument('--augment_noise', type=int,
                        default=0, help='是否启用高斯噪声增强（1启用，0关闭）')
    parser.add_argument('--ablation_dynamic_selection', type=int,
                        default=0, help='是否启用基于注意力得分的动态选择与合并子序列模块（1启用，0关闭消融实验）')
    parser.add_argument('--ablation_moe_inception', type=int,
                        default=0, help='是否启用MoE和Inception双路径融合机制（1启用，0关闭消融实验）')
    parser.add_argument('--visualize', type=int, default=0,
                        help='是否进行可视化（1可视化，0不画图）')

    args = parser.parse_args()

    device = torch.device(args.cuda if torch.cuda.is_available() else "cpu")
    set_seed(args)

    def train_and_evaluate(sum_dataset, sum_target, num_class, args, needs_preprocessing=True):
        args.num_class = num_class
        args.moe_num_experts = num_class
        args.seq_len = sum_dataset.shape[1]
        # 计算正确的通道数（特征维度）
        args.num_channels = sum_dataset.shape[2] if sum_dataset.ndim == 3 else 1
        args.batch_size = int(min(sum_dataset.shape[0] * 0.6 / 10, 16))

        args.shape_size = min(args.shape_size, args.seq_len)

        print("Training dataset = ", args.dataset,
              ", shape_size = ", args.shape_size, ", num_channels = ", args.num_channels, ", seq_len = ", args.seq_len)

        if args.shape_use_ratio == 1:
            args.shape_size = int(args.seq_len * args.shape_ratio)
            if args.shape_size <= args.shape_stride:
                args.shape_stride = min(2, args.shape_size)

        # 确保shape_stride不会大于shape_size，且不会大于序列长度
        if args.shape_stride > args.shape_size:
            args.shape_stride = args.shape_size
        args.shape_stride = min(args.shape_stride, args.seq_len)

        train_datasets, train_targets, val_datasets, val_targets, test_datasets, test_targets = get_all_datasets(
            sum_dataset, sum_target)

        if args.use_large_batch == 1:
            args.batch_size = 512
            if train_datasets[0].shape[0] < args.batch_size:
                args.batch_size = train_datasets[0].shape[0]

        unique, counts = np.unique(train_targets[0], return_counts=True)
        class_weights_np = np.zeros(args.num_class, dtype=np.float32)
        class_weights_np[unique] = 1.0 / counts
        class_weights_np = class_weights_np * \
            (len(unique) / class_weights_np.sum())
        class_weights = torch.tensor(
            class_weights_np, dtype=torch.float).to(device)

        loss = build_loss(args, class_weights=class_weights).to(device)
        model = SoftShapeNet(seq_len=args.seq_len, shape_size=args.shape_size, num_channels=args.num_channels,
                             emb_dim=args.emb_dim, sparse_rate=args.sparse_rate,
                             depth=args.depth, num_experts=args.moe_num_experts, num_classes=args.num_class,
                             stride=args.shape_stride, augment_scale=args.augment_scale, augment_crop=args.augment_crop, augment_noise=args.augment_noise,
                             ablation_dynamic_selection=args.ablation_dynamic_selection, ablation_moe_inception=args.ablation_moe_inception)

        model = model.to(device)
        model_init_state = model.state_dict()

        if args.optimizer == 'adam':
            optimizer = torch.optim.Adam([{'params': model.parameters()}],
                                         lr=args.lr, weight_decay=args.weight_decay)
        elif args.optimizer == 'sgd':
            optimizer = torch.optim.SGD(
                model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
        else:
            optimizer = torch.optim.Adam([{'params': model.parameters()}],
                                         lr=args.lr, weight_decay=args.weight_decay)

        test_accuracies = []
        test_precisions = []
        test_recalls = []
        test_f1s = []
        train_time = 0.0

        all_loss_curves = {}
        current_step = getattr(args, 'current_step', 0)

        for i, train_dataset in enumerate(train_datasets):
            t = time.time()
            model.load_state_dict(model_init_state)

            print('{} fold start training and evaluate'.format(i))

            train_target = train_targets[i]
            val_dataset = val_datasets[i]
            val_target = val_targets[i]

            test_dataset = test_datasets[i]
            test_target = test_targets[i]

            if train_dataset.ndim == 2:
                train_dataset = train_dataset[:, :, np.newaxis]
                val_dataset = val_dataset[:, :, np.newaxis]
                test_dataset = test_dataset[:, :, np.newaxis]

            if needs_preprocessing:
                train_dataset, val_dataset, test_dataset = fill_nan_value(
                    train_dataset, val_dataset, test_dataset)

                if args.normalize_way == 'single':
                    train_dataset = normalize_per_series(train_dataset)
                    val_dataset = normalize_per_series(val_dataset)
                    test_dataset = normalize_per_series(test_dataset)
                else:
                    train_dataset, val_dataset, test_dataset = normalize_train_val_test(
                        train_dataset, val_dataset, test_dataset)

            # 修复过时的类型转换方法
            train_set = loadDataset(torch.from_numpy(train_dataset).float().to(device),
                                   torch.from_numpy(train_target).long().to(device))
            val_set = loadDataset(torch.from_numpy(val_dataset).float().to(device),
                                 torch.from_numpy(val_target).long().to(device))
            test_set = loadDataset(torch.from_numpy(test_dataset).float().to(device),
                                  torch.from_numpy(test_target).long().to(device))

            train_loader = DataLoader(
                train_set, batch_size=args.batch_size, num_workers=0, drop_last=False)
            val_loader = DataLoader(
                val_set, batch_size=args.batch_size, num_workers=0)
            test_loader = DataLoader(
                test_set, batch_size=args.batch_size, num_workers=0)

            last_loss = float('inf')
            stop_count = 0
            increase_count = 0

            min_val_loss = float('inf')
            test_accuracy = 0
            test_precision = 0
            test_recall = 0
            test_f1 = 0

            current_step_loss_curve = []

            for epoch in range(args.epoch):

                if stop_count == 80 or increase_count == 80:
                    print('model convergent at epoch {}, early stopping'.format(epoch))
                    break

                epoch_train_loss = 0
                num_iterations = 0

                model.train()
                for x, y in train_loader:
                    optimizer.zero_grad()

                    pred, moe_loss, _ = model(
                        x, num_epoch_i=epoch, warm_up_epoch=args.warm_up_epoch)
                    step_loss = loss(pred, y)
                    step_loss = step_loss + args.moeloss_rate * moe_loss
                    step_loss.backward()
                    optimizer.step()

                    epoch_train_loss = epoch_train_loss + step_loss.item()
                    num_iterations = num_iterations + 1

                epoch_train_loss = epoch_train_loss / num_iterations

                model.eval()
                val_metrics = evaluate_model(val_loader, model, loss)
                val_loss = val_metrics['loss']
                val_accuracy = val_metrics['accuracy']
                val_precision = val_metrics['precision']
                val_recall = val_metrics['recall']
                val_f1 = val_metrics['f1']

                if min_val_loss > val_loss:
                    min_val_loss = val_loss
                    test_metrics = evaluate_model(test_loader, model, loss)
                    test_loss = test_metrics['loss']
                    test_accuracy = test_metrics['accuracy']
                    test_precision = test_metrics['precision']
                    test_recall = test_metrics['recall']
                    test_f1 = test_metrics['f1']

                if (epoch > args.warm_up_epoch) and (abs(last_loss - val_loss) <= 1e-4):
                    stop_count = stop_count + 1
                else:
                    stop_count = 0

                if (epoch > args.warm_up_epoch) and (val_loss > last_loss):
                    increase_count = increase_count + 1
                else:
                    increase_count = 0

                last_loss = val_loss

                if epoch % 100 == 0:
                    print("epoch : {}, train loss: {:.4f}, test_accuracy: {:.4f}, test_f1: {:.4f}".format(
                        epoch, epoch_train_loss, test_accuracy, test_f1))

                # 收集每个epoch的损失值
                current_step_loss_curve.append(epoch_train_loss)

            test_accuracies.append(test_accuracy)
            test_precisions.append(test_precision)
            test_recalls.append(test_recall)
            test_f1s.append(test_f1)
            t = time.time() - t
            train_time += t

            if i == 0:
                all_loss_curves[current_step] = current_step_loss_curve

            print('{} fold finish training.'.format(i))

            if args.visualize:
                model.eval()
                with torch.no_grad():
                    x_vis = test_dataset[0]  # (seq_len, num_channels)
                    if x_vis.ndim == 2:
                        # (1, seq_len, num_channels)
                        x_vis = x_vis[np.newaxis, ...]
                    x_vis_tensor = torch.from_numpy(x_vis).float().to(device)
                    # 兼容单通道
                    if x_vis_tensor.ndim == 2:
                        x_vis_tensor = x_vis_tensor.unsqueeze(-1)
                    # 修正：转为[batch, num_channels, seq_len]
                    x_vis_tensor = x_vis_tensor.permute(0, 2, 1)
                    logits, moe_loss, end_attn_x_score, attn_score_list, moe_gates_list = model(
                        x_vis_tensor)
                    # 注意力可视化
                    if end_attn_x_score is not None:
                        plot_attention(
                            x_vis_tensor[0, 0, :].cpu().numpy(),
                            end_attn_x_score[0].detach().cpu().numpy(),
                            args.shape_stride,
                            args.shape_size
                        )
                    else:
                        print("[警告] end_attn_x_score 为 None，跳过注意力可视化。")
                    if moe_gates_list[-1] is not None:
                        plot_moe_gates(
                            moe_gates_list[-1][0].detach().cpu().numpy())

        accuracy_mean = np.mean(test_accuracies)
        accuracy_std = np.std(test_accuracies)
        precision_mean = np.mean(test_precisions)
        precision_std = np.std(test_precisions)
        recall_mean = np.mean(test_recalls)
        recall_std = np.std(test_recalls)
        f1_mean = np.mean(test_f1s)
        f1_std = np.std(test_f1s)

        print("Training end:")
        print(f"  Accuracy: {accuracy_mean:.4f} ± {accuracy_std:.4f}")
        print(f"  Precision: {precision_mean:.4f} ± {precision_std:.4f}")
        print(f"  Recall: {recall_mean:.4f} ± {recall_std:.4f}")
        print(f"  F1-Score: {f1_mean:.4f} ± {f1_std:.4f}")
        print(f"  Training time: {train_time:.4f}")
        print("Individual fold results:")
        print(f"  Accuracies: {[f'{acc:.4f}' for acc in test_accuracies]}")
        print(f"  F1-Scores: {[f'{f1:.4f}' for f1 in test_f1s]}")

        metrics_dict = {
            'accuracy_mean': accuracy_mean, 'accuracy_std': accuracy_std,
            'precision_mean': precision_mean, 'precision_std': precision_std,
            'recall_mean': recall_mean, 'recall_std': recall_std,
            'f1_mean': f1_mean, 'f1_std': f1_std,
            'train_time': train_time,
            'all_loss_curves': all_loss_curves
        }

        return metrics_dict

    if args.use_my_dataset:
        print(f"🎯 使用自定义数据集: {args.custom_dataset_name}")

        if args.custom_dataset_name in ['ADFD', 'APAVA', 'PTB']:
            print(f"📋 检测到医学数据集，使用预定义fold分割")

            fold_results = []
            total_train_time = 0.0
            all_fold_loss_curves = {}

            for fold_id in range(args.step_start, args.step_end):
                print(f"\n--- 开始训练预定义 fold_{fold_id} ---")

                fold_metrics = train_and_evaluate_predefined_fold(
                    fold_id, args.custom_dataset_name, args.data_name, args,
                    needs_preprocessing=False
                )

                if fold_metrics:
                    fold_results.append(fold_metrics)
                    total_train_time += fold_metrics['train_time']
                    # 收集损失曲线数据
                    if 'loss_curve' in fold_metrics:
                        all_fold_loss_curves[fold_id] = fold_metrics['loss_curve']
                    print(f"✅ fold_{fold_id} 完成")
                else:
                    print(f"❌ fold_{fold_id} 失败")

            # 计算所有fold的统计结果
            if fold_results:
                accuracies = [result['accuracy'] for result in fold_results]
                precisions = [result['precision'] for result in fold_results]
                recalls = [result['recall'] for result in fold_results]
                f1s = [result['f1'] for result in fold_results]

                summary_results = {
                    'accuracy_mean': np.mean(accuracies),
                    'accuracy_std': np.std(accuracies),
                    'precision_mean': np.mean(precisions),
                    'precision_std': np.std(precisions),
                    'recall_mean': np.mean(recalls),
                    'recall_std': np.std(recalls),
                    'f1_mean': np.mean(f1s),
                    'f1_std': np.std(f1s),
                    'total_train_time': total_train_time,
                    'fold_results': fold_results
                }

                # 保存详细结果
                ablation_dynamic_suffix = "_ablation_dynamic" if not getattr(
                    args, 'ablation_dynamic_selection', 1) else ""
                ablation_moe_suffix = "_ablation_moe" if not getattr(
                    args, 'ablation_moe_inception', 1) else ""
                ablation_suffix = ablation_dynamic_suffix + ablation_moe_suffix

                result_filename = f"{args.custom_filename_prefix}_{args.custom_dataset_name}_predefined_folds{ablation_suffix}.txt"
                with open(result_filename, "w", encoding='utf-8') as f:
                    f.write(f"数据集: {args.custom_dataset_name} (预定义fold)\n")
                    f.write(f"实验时间: {time.strftime('%Y-%m-%d %H:%M:%S')}\n")
                    f.write(
                        f"动态选择模块消融: {'是' if not getattr(args, 'ablation_dynamic_selection', 1) else '否'} (动态选择模块{'禁用' if not getattr(args, 'ablation_dynamic_selection', 1) else '启用'})\n")
                    f.write(
                        f"MoE-Inception消融: {'是' if not getattr(args, 'ablation_moe_inception', 1) else '否'} (双路径融合{'禁用' if not getattr(args, 'ablation_moe_inception', 1) else '启用'})\n")
                    f.write("="*60 + "\n\n")

                    # 写入每个fold的详细结果
                    f.write("每个fold的详细结果:\n")
                    f.write("-"*40 + "\n")
                    for result in fold_results:
                        f.write(f"fold_{result['fold_id']}:\n")
                        f.write(f"  准确率: {result['accuracy']:.4f}\n")
                        f.write(f"  精确率: {result['precision']:.4f}\n")
                        f.write(f"  召回率: {result['recall']:.4f}\n")
                        f.write(f"  F1分数: {result['f1']:.4f}\n")
                        f.write(f"  训练时间: {result['train_time']:.2f}秒\n\n")

                    # 写入统计摘要
                    f.write("统计摘要:\n")
                    f.write("-"*40 + "\n")
                    f.write(
                        f"准确率: {summary_results['accuracy_mean']:.4f} ± {summary_results['accuracy_std']:.4f}\n")
                    f.write(
                        f"精确率: {summary_results['precision_mean']:.4f} ± {summary_results['precision_std']:.4f}\n")
                    f.write(
                        f"召回率: {summary_results['recall_mean']:.4f} ± {summary_results['recall_std']:.4f}\n")
                    f.write(
                        f"F1分数: {summary_results['f1_mean']:.4f} ± {summary_results['f1_std']:.4f}\n")
                    f.write(
                        f"总训练时间: {summary_results['total_train_time']:.2f}秒\n")

                # 打印摘要
                print(f"\n{'='*60}")
                dynamic_ablation = not getattr(
                    args, 'ablation_dynamic_selection', 1)
                moe_ablation = not getattr(args, 'ablation_moe_inception', 1)

                if dynamic_ablation and moe_ablation:
                    ablation_status = "双重消融实验"
                elif dynamic_ablation:
                    ablation_status = "动态选择消融实验"
                elif moe_ablation:
                    ablation_status = "MoE-Inception消融实验"
                else:
                    ablation_status = "完整模型"

                print(
                    f"🎯 {args.custom_dataset_name} 预定义fold训练完成 ({ablation_status})")
                print(f"{'='*60}")
                print(f"训练fold数: {len(fold_results)}")
                print(
                    f"动态选择模块: {'禁用' if dynamic_ablation else '启用'}")
                print(
                    f"MoE-Inception双路径: {'禁用' if moe_ablation else '启用'}")
                print(
                    f"准确率: {summary_results['accuracy_mean']:.4f} ± {summary_results['accuracy_std']:.4f}")
                print(
                    f"精确率: {summary_results['precision_mean']:.4f} ± {summary_results['precision_std']:.4f}")
                print(
                    f"召回率: {summary_results['recall_mean']:.4f} ± {summary_results['recall_std']:.4f}")
                print(
                    f"F1分数: {summary_results['f1_mean']:.4f} ± {summary_results['f1_std']:.4f}")
                print(f"总训练时间: {summary_results['total_train_time']:.2f}秒")
                print(f"结果已保存到: {result_filename}")

                # 绘制损失收敛曲线
                if all_fold_loss_curves:
                    from ts_utils import plot_loss_convergence
                    save_dir = getattr(args, 'custom_save_dir', './results')
                    plot_loss_convergence(all_fold_loss_curves,
                                          args.custom_dataset_name, save_dir)
                    print(f"📊 损失曲线已保存到: {save_dir}")

            else:
                print("❌ 没有成功训练任何fold")

        else:
            results = {}
            all_step_loss_curves = {}  # 存储所有步长的损失曲线

            for step in range(args.step_start, args.step_end):
                print(f"--- Starting training for step length: {step} ---")
                args.dataset = f"MyDataset_{args.custom_dataset_name}_step{step}"
                args.current_step = step  # 设置当前步长
                sum_dataset, sum_target, num_class = load_my_dataset(
                    step, args.custom_dataset_name, args.data_name)
                metrics_dict = train_and_evaluate(
                    sum_dataset, sum_target, num_class, args, needs_preprocessing=False)
                results[step] = metrics_dict

                # 收集损失曲线数据
                if 'all_loss_curves' in metrics_dict and metrics_dict['all_loss_curves']:
                    # 获取第一个fold的损失曲线作为当前step的代表
                    first_fold_key = list(
                        metrics_dict['all_loss_curves'].keys())[0]
                    all_step_loss_curves[step] = [
                        metrics_dict['all_loss_curves'][first_fold_key]]

            # 绘制损失收敛曲线
            if all_step_loss_curves:
                from ts_utils import plot_loss_convergence
                save_dir = getattr(args, 'custom_save_dir', './results')
                plot_loss_convergence(all_step_loss_curves,
                                      args.custom_dataset_name, save_dir)

            # 保存详细结果到TXT文件
            result_filename = f"{args.custom_filename_prefix}_{args.custom_dataset_name}.txt"
            with open(result_filename, "w", encoding='utf-8') as f:
                f.write(f"Dataset: {args.custom_dataset_name}\n")
                f.write(
                    f"Experiment Time: {time.strftime('%Y-%m-%d %H:%M:%S')}\n")
                f.write("="*60 + "\n\n")

                # 写入表头
                f.write(
                    f"{'Step':<8} {'Accuracy':<20} {'Precision':<20} {'Recall':<20} {'F1-Score':<20} {'Time(s)':<10}\n")
                f.write("-"*100 + "\n")

                for step, metrics in results.items():
                    f.write(f"{step:<8} {metrics['accuracy_mean']:.4f}±{metrics['accuracy_std']:.4f} "
                            f"{metrics['precision_mean']:.4f}±{metrics['precision_std']:.4f} "
                            f"{metrics['recall_mean']:.4f}±{metrics['recall_std']:.4f} "
                            f"{metrics['f1_mean']:.4f}±{metrics['f1_std']:.4f} "
                            f"{metrics['train_time']:.2f}\n")

            # 输出汇总信息
            print("\n" + "="*60)
            print(
                f"SUMMARY OF ALL EXPERIMENTS - Dataset: {args.custom_dataset_name}")
            print("="*60)
            for step, metrics in results.items():
                print(f"Step Length {step}:")
                print(
                    f"  Accuracy: {metrics['accuracy_mean']:.4f} ± {metrics['accuracy_std']:.4f}")
                print(
                    f"  F1-Score: {metrics['f1_mean']:.4f} ± {metrics['f1_std']:.4f}")
                print()

            print(
                f"All custom dataset training finished. Results saved to {result_filename}")

    else:
        sum_dataset, sum_target, num_class = build_dataset(args)
        metrics_dict = train_and_evaluate(
            sum_dataset, sum_target, num_class, args, needs_preprocessing=True)
        save_results(args, metrics_dict)

    print('Done!')
