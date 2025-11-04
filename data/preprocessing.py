import os
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold


def load_data(dataroot, dataset):
    # 检查是否为sepsis1数据集
    if dataset.startswith('sepsis1'):
        # 解析sepsis1数据集路径，例如sepsis1/2表示fold 2
        if '/' in dataset:
            dataset_name, fold = dataset.split('/')
            fold = int(fold)
        else:
            # 默认使用fold 2
            fold = 2
            
        # 构建数据路径
        data_dir = os.path.join(dataroot, 'sepsis1', str(fold))
        
        # 加载训练数据
        train_data_path = os.path.join(data_dir, 'data', 'sepsis_cla_features_train.npy')
        train_labels_path = os.path.join(data_dir, 'labels', 'sepsis_cla_labels_train.npy')
        
        # 加载测试数据
        test_data_path = os.path.join(data_dir, 'data', 'sepsis_cla_features_test.npy')
        test_labels_path = os.path.join(data_dir, 'labels', 'sepsis_cla_labels_test.npy')
        
        # 检查文件是否存在
        if not all(os.path.exists(path) for path in [train_data_path, train_labels_path, test_data_path, test_labels_path]):
            raise FileNotFoundError(f"找不到sepsis1数据集文件，请检查路径: {data_dir}")
        
        # 加载数据
        train_data = np.load(train_data_path)
        train_labels = np.load(train_labels_path)
        test_data = np.load(test_data_path)
        test_labels = np.load(test_labels_path)
        
        # 重塑数据：从(376, 2, 35)转换为(376, 70)
        # 将两个时间步的特征拼接
        train_data = train_data.reshape(train_data.shape[0], -1)
        test_data = test_data.reshape(test_data.shape[0], -1)
        
        # 合并数据
        sum_dataset = np.concatenate([train_data, test_data], axis=0).astype(np.float32)
        sum_target = np.concatenate([train_labels, test_labels], axis=0).astype(np.float32)
        num_classes = len(np.unique(sum_target))
        
        return sum_dataset, sum_target, num_classes
    
    else:
        # 原有的UCR数据集加载逻辑
        train = pd.read_csv(os.path.join(dataroot, dataset, dataset + '_TRAIN.tsv'), sep='\t', header=None)
        train_x = train.iloc[:, 1:]
        train_target = train.iloc[:, 0]

        test = pd.read_csv(os.path.join(dataroot, dataset, dataset + '_TEST.tsv'), sep='\t', header=None)
        test_x = test.iloc[:, 1:]
        test_target = test.iloc[:, 0]

        sum_dataset = pd.concat([train_x, test_x]).to_numpy(dtype=np.float32)
        sum_target = pd.concat([train_target, test_target]).to_numpy(dtype=np.float32)
        num_classes = len(np.unique(sum_target))

        return sum_dataset, sum_target, num_classes


def transfer_labels(labels):
    indicies = np.unique(labels)
    num_samples = labels.shape[0]

    for i in range(num_samples):
        new_label = np.argwhere(labels[i] == indicies)[0][0]
        labels[i] = new_label

    return labels


def k_fold(data, target):
    skf = StratifiedKFold(5, shuffle=True)
    train_sets = []
    train_targets = []

    val_sets = []
    val_targets = []

    test_sets = []
    test_targets = []

    for raw_index, test_index in skf.split(data, target):
        raw_set = data[raw_index]
        raw_target = target[raw_index]

        train_index, val_index = next(StratifiedKFold(4, shuffle=True).split(raw_set, raw_target))
        train_sets.append(raw_set[train_index])
        train_targets.append(raw_target[train_index])

        val_sets.append(raw_set[val_index])
        val_targets.append(raw_target[val_index])

        test_sets.append(data[test_index])
        test_targets.append(target[test_index])

    return train_sets, train_targets, val_sets, val_targets, test_sets, test_targets


def normalize_per_series(data):
    std_ = data.std(axis=1, keepdims=True)
    std_[std_ == 0] = 1.0
    
    return (data - data.mean(axis=1, keepdims=True)) / std_


def normalize_train_val_test(train_set, val_set, test_set):
    mean = train_set.mean()
    std = train_set.std()
    
    return (train_set - mean) / std, (val_set - mean) / std, (test_set - mean) / std


def fill_nan_value(train_set, val_set, test_set):
    ind = np.where(np.isnan(train_set))
    col_mean = np.nanmean(train_set, axis=0)
    col_mean[np.isnan(col_mean)] = 1e-6

    train_set[ind] = np.take(col_mean, ind[1])

    ind_val = np.where(np.isnan(val_set))
    val_set[ind_val] = np.take(col_mean, ind_val[1])

    ind_test = np.where(np.isnan(test_set))
    test_set[ind_test] = np.take(col_mean, ind_test[1])
    
    return train_set, val_set, test_set


if __name__ == '__main__':
    pass
