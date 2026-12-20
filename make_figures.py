# -*- coding: utf-8 -*-
"""生成作业五报告所需的图表。"""
import json
import os
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

FIG_DIR = 'figures'
os.makedirs(FIG_DIR, exist_ok=True)

# 读取结果
base = json.load(open('baseline_results.json', encoding='utf-8'))
bert = json.load(open('bert_results.json', encoding='utf-8'))
dim_res = json.load(open('word2vec_dim_results.json', encoding='utf-8'))

# ============ 图1：各方法准确率对比柱状图 ============
methods = ['TF-IDF\n+逻辑回归', 'word2vec\n+SVM', 'BERT冻结\n+逻辑回归', 'BERT\n微调']
accs = [base['tfidf']['test_acc'], base['word2vec']['test_acc'],
        bert['bert_frozen']['test_acc'], bert['bert_finetune']['test_acc']]
colors = ['#8ca3c7', '#8ca3c7', '#dd8452', '#c44e52']

plt.figure(figsize=(8, 5))
bars = plt.bar(methods, accs, color=colors, width=0.6)
for b, a in zip(bars, accs):
    plt.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.005,
             '%.2f%%' % (a * 100), ha='center', fontsize=12, fontweight='bold')
plt.ylim(0.7, 0.95)
plt.ylabel('测试准确率', fontsize=12)
plt.title('不同方法的测试准确率对比', fontsize=14)
plt.grid(axis='y', alpha=0.3)
plt.tight_layout()
plt.savefig(os.path.join(FIG_DIR, 'method_comparison.png'), dpi=150)
plt.close()

# ============ 图2：word2vec 维度对比 ============
dims = [r['dim'] for r in dim_res]
dim_accs = [r['test_acc'] for r in dim_res]

plt.figure(figsize=(7, 4.5))
plt.plot(dims, dim_accs, 'o-', color='#4c72b0', linewidth=2, markersize=8)
for d, a in zip(dims, dim_accs):
    plt.text(d, a + 0.003, '%.2f%%' % (a * 100), ha='center', fontsize=10)
plt.xlabel('词嵌入维度', fontsize=12)
plt.ylabel('测试准确率', fontsize=12)
plt.title('word2vec 词嵌入维度对准确率的影响', fontsize=13)
plt.ylim(0.77, 0.84)
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig(os.path.join(FIG_DIR, 'word2vec_dim.png'), dpi=150)
plt.close()

# ============ 图3：BERT 微调混淆矩阵 ============
cm = np.array(bert['bert_finetune']['confusion_matrix'])
plt.figure(figsize=(5.5, 4.5))
plt.imshow(cm, interpolation='nearest', cmap='Blues')
plt.title('BERT 微调模型混淆矩阵', fontsize=13)
plt.colorbar()
classes = ['负面', '正面']
tick_marks = np.arange(len(classes))
plt.xticks(tick_marks, classes, fontsize=12)
plt.yticks(tick_marks, classes, fontsize=12)
thresh = cm.max() / 2
for i in range(cm.shape[0]):
    for j in range(cm.shape[1]):
        plt.text(j, i, str(cm[i, j]), ha='center', va='center',
                 color='white' if cm[i, j] > thresh else 'black', fontsize=14)
plt.ylabel('真实标签', fontsize=12)
plt.xlabel('预测标签', fontsize=12)
plt.tight_layout()
plt.savefig(os.path.join(FIG_DIR, 'bert_confusion.png'), dpi=150)
plt.close()

# ============ 图4：TF-IDF 混淆矩阵 ============
cm2 = np.array(base['tfidf']['confusion_matrix'])
plt.figure(figsize=(5.5, 4.5))
plt.imshow(cm2, interpolation='nearest', cmap='Blues')
plt.title('TF-IDF + 逻辑回归混淆矩阵', fontsize=13)
plt.colorbar()
plt.xticks(tick_marks, classes, fontsize=12)
plt.yticks(tick_marks, classes, fontsize=12)
thresh = cm2.max() / 2
for i in range(cm2.shape[0]):
    for j in range(cm2.shape[1]):
        plt.text(j, i, str(cm2[i, j]), ha='center', va='center',
                 color='white' if cm2[i, j] > thresh else 'black', fontsize=14)
plt.ylabel('真实标签', fontsize=12)
plt.xlabel('预测标签', fontsize=12)
plt.tight_layout()
plt.savefig(os.path.join(FIG_DIR, 'tfidf_confusion.png'), dpi=150)
plt.close()

# ============ 图5：BERT 微调训练曲线 ============
hist = bert['bert_finetune']['history']
plt.figure(figsize=(7, 4.5))
fig, ax1 = plt.subplots(figsize=(7, 4.5))
ax1.plot(range(1, len(hist['train_loss']) + 1), hist['train_loss'], 'o-',
         color='#c44e52', label='训练损失')
ax1.set_xlabel('Epoch', fontsize=12)
ax1.set_ylabel('训练损失', fontsize=12, color='#c44e52')
ax1.tick_params(axis='y', labelcolor='#c44e52')
ax2 = ax1.twinx()
ax2.plot(range(1, len(hist['val_acc']) + 1), hist['val_acc'], 's-',
         color='#4c72b0', label='验证准确率')
ax2.set_ylabel('验证准确率', fontsize=12, color='#4c72b0')
ax2.tick_params(axis='y', labelcolor='#4c72b0')
plt.title('BERT 微调训练过程', fontsize=13)
fig.tight_layout()
plt.savefig(os.path.join(FIG_DIR, 'bert_training.png'), dpi=150)
plt.close()

print('所有图表已生成到 figures/')
for f in sorted(os.listdir(FIG_DIR)):
    print('  -', f)
