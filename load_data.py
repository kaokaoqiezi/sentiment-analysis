# -*- coding: utf-8 -*-
"""数据加载与划分：从 mdsd.zip 流式读取 4 万条影评，分层划分训练/验证/测试集。"""
import zipfile
import numpy as np
from sklearn.model_selection import train_test_split

ZIP_PATH = 'mdsd.zip'


def load_all_texts(zip_path=ZIP_PATH):
    """从 zip 读取所有评论文本和标签。返回 texts(list), labels(np.array)。"""
    z = zipfile.ZipFile(zip_path)
    names = z.namelist()
    pos = [n for n in names if '/pos/' in n and n.endswith('.txt')]
    neg = [n for n in names if '/neg/' in n and n.endswith('.txt')]

    texts, labels = [], []
    for n in pos:
        texts.append(z.read(n).decode('utf-8', errors='replace'))
        labels.append(1)  # 正面 = 1
    for n in neg:
        texts.append(z.read(n).decode('utf-8', errors='replace'))
        labels.append(0)  # 负面 = 0

    labels = np.array(labels)
    return texts, labels


def split_data(texts, labels, seed=42):
    """分层划分：训练 70% + 验证 15% + 测试 15%。"""
    # 先分出测试 15%
    X_tr_va, X_te, y_tr_va, y_te = train_test_split(
        texts, labels, test_size=0.15, random_state=seed, stratify=labels)
    # 再分出验证（占剩余 15/85 ≈ 17.6%）
    X_tr, X_va, y_tr, y_va = train_test_split(
        X_tr_va, y_tr_va, test_size=0.15 / 0.85, random_state=seed,
        stratify=y_tr_va)
    return (X_tr, y_tr), (X_va, y_va), (X_te, y_te)


if __name__ == '__main__':
    texts, labels = load_all_texts()
    print('总样本数:', len(texts), '正面:', int(labels.sum()), '负面:', int(len(labels) - labels.sum()))
    (X_tr, y_tr), (X_va, y_va), (X_te, y_te) = split_data(texts, labels)
    print('训练:', len(X_tr), '验证:', len(X_va), '测试:', len(X_te))
    print('训练正例占比:', y_tr.mean().round(3), '测试正例占比:', y_te.mean().round(3))
    # 平均长度
    lens = [len(t.split()) for t in texts]
    print('平均词数: %.1f, 中位数: %d, 最长: %d' % (np.mean(lens), np.median(lens), max(lens)))
