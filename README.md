# 文本情感分析（Sentiment Analysis）

基于词嵌入的影评/商品评论情感分类模型。这是「数据挖掘」课程的作业五，任务是在 Amazon 评论数据集上构建并评估一个判断评论**正面/负面**的预测模型。

## 数据集

数据来源于 Blitzer 等 (2007) 的跨域情感分类论文 *"Biographies, Bollywood, Boomboxes and Blenders: Domain Adaptation for Sentiment Classification"*（ACL 2007）：

- **20,000** 条正面评论 + **20,000** 条负面评论，共 **40,000** 条
- 每条评论对应一个 `.txt` 文件，分别存放在 `pos/` 和 `neg/` 目录
- 原始数据未划分训练/测试集，本项目采用**分层抽样**按 7 : 1.5 : 1.5 划分为训练集 / 验证集 / 测试集（保证三个集合中正负样本比例各 50%）

> 数据集已打包为 `mdsd.zip`（约 26MB）。运行时会直接从 zip 流式读取，无需预先解压。

## 方法

本项目系统对比了四种方法，从传统基线到预训练语言模型：

| 方法 | 词表示 | 分类器 | 测试准确率 | F1 |
|------|--------|--------|-----------|-----|
| ① TF-IDF 词袋 | TF-IDF 加权 n-gram | 逻辑回归 | 87.77% | 87.72% |
| ② word2vec | 自训练词向量平均池化 | 线性 SVM | 80.07% | 79.93% |
| ③ BERT 冻结 | 预训练 DistilBERT 特征 | 逻辑回归 | 83.90% | 83.81% |
| ④ **BERT 微调** | 预训练 DistilBERT（端到端）| 分类头 | **90.63%** | **90.71%** |

**最终模型**：BERT（DistilBERT）微调，测试准确率 **90.63%**。

### 词嵌入维度消融实验

| word2vec 维度 | 测试准确率 |
|--------------|-----------|
| 50 | 78.63% |
| 100 | 80.42% |
| 200 | 80.85% |
| 300 | 81.52% |

维度越高越好，但边际收益递减，200~300 维是较好的精度/成本平衡点。

## 关键结论

1. **预训练模型必须微调**：BERT 冻结特征（83.90%）反而**低于** TF-IDF 基线（87.77%），只有端到端微调（90.63%）才显著超越传统方法——这正是「预训练 + 微调」两阶段缺一不可的体现。

2. **词嵌入维度是精度与成本的权衡**：维度越高越好但边际递减。

3. **强基线的方法论价值**：TF-IDF + 逻辑回归就达到 88%，只有设计良好的词嵌入 + 微调方法才能显著超越它。

## 环境配置

- **Python 3.12**，PyTorch 2.5.1（CUDA 12.1），RTX 4060 GPU
- 依赖安装：

```bash
pip install -r requirements.txt
```

## 运行

### 1. 数据准备与模型下载

- 数据集 `mdsd.zip` 已在仓库中，代码会直接从 zip 读取。
- 预训练模型 `distilbert-base-uncased`（约 265MB）需要下载。由于国内无法直接访问 HuggingFace，使用镜像：

```python
import os
os.environ['HF_ENDPOINT'] = 'https://hf-mirror.com'  # HuggingFace 镜像
```

首次运行会自动下载到缓存并保存到本地 `bert_model/` 目录（该目录已被 `.gitignore` 排除）。

### 2. 运行实验脚本

各实验脚本相互独立，可直接运行：

```bash
python baseline_experiment.py       # TF-IDF + word2vec 基线
python word2vec_dim_experiment.py   # word2vec 维度消融
python bert_experiment.py           # BERT 冻结 + BERT 微调
```

结果分别保存到 `baseline_results.json`、`word2vec_dim_results.json`、`bert_results.json`。

### 3. 完整 Notebook

`sentiment_analysis.ipynb` 是已执行（含真实输出）的完整 notebook，包含全部代码、方法说明、实验过程和结果分析，可直接运行复现。

导出 PDF（可选，需要系统 Edge 浏览器）：

```bash
jupyter nbconvert --to html sentiment_analysis.ipynb
# 再用 headless 浏览器打印为 PDF
```

## 项目结构

```
.
├── sentiment_analysis.ipynb        # 完整 notebook（已执行，核心交付）
├── sentiment_analysis.pdf          # 从 notebook 导出的 PDF
├── load_data.py                    # 数据加载与划分
├── baseline_experiment.py          # 实验① TF-IDF + ② word2vec
├── word2vec_dim_experiment.py      # word2vec 维度消融
├── bert_experiment.py              # 实验③ BERT 冻结 + ④ BERT 微调
├── make_figures.py                 # 图表生成
├── make_notebook.py                # notebook 生成脚本
├── baseline_results.json           # 基线实验结果
├── bert_results.json               # BERT 实验结果
├── word2vec_dim_results.json       # 维度消融结果
├── figures/                        # 生成的图表（5 张）
├── mdsd.zip                        # 数据集（26MB）
├── requirements.txt                # 依赖清单
└── .gitignore                      # 排除大文件/临时文件
```

## 致谢

- 数据集：Blitzer, Dredze & Pereira (2007), ACL.
- 预训练模型：[DistilBERT](https://huggingface.co/distilbert-base-uncased)（HuggingFace）
