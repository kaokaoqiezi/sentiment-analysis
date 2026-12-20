# -*- coding: utf-8 -*-
"""BERT 实验：冻结特征提取 + 分类器，以及 BERT 微调（fine-tune）。"""
import os
import json
import time
import numpy as np
import torch

os.environ['HF_ENDPOINT'] = 'https://hf-mirror.com'
os.environ['HF_HUB_DISABLE_SYMLINKS_WARNING'] = '1'
os.environ['TRANSFORMERS_NO_ADVISORY_WARNINGS'] = '1'

from load_data import load_all_texts, split_data
from transformers import AutoTokenizer, AutoModel, AutoModelForSequenceClassification
from transformers import AdamW, get_linear_schedule_with_warmup
from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix, classification_report
from sklearn.linear_model import LogisticRegression

MODEL_NAME = 'distilbert-base-uncased'
LOCAL_MODEL = 'bert_model'
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
MAX_LEN = 128


# ============ BERT 冻结特征提取 + 逻辑回归 ============
def extract_bert_features(texts, tokenizer, model, batch_size=64, pool='cls'):
    """用 BERT 提取文本特征向量（[CLS] 或 mean-pooling）。"""
    model.eval()
    features = []
    with torch.no_grad():
        for i in range(0, len(texts), batch_size):
            batch = texts[i:i + batch_size]
            enc = tokenizer(batch, padding=True, truncation=True,
                            max_length=MAX_LEN, return_tensors='pt')
            enc = {k: v.to(DEVICE) for k, v in enc.items()}
            out = model(**enc).last_hidden_state  # (B, L, H)
            if pool == 'cls':
                vec = out[:, 0, :]  # [CLS]
            else:
                mask = enc['attention_mask'].unsqueeze(-1).float()
                vec = (out * mask).sum(1) / mask.sum(1)  # mean pool
            features.append(vec.cpu().numpy())
    return np.vstack(features)


def run_bert_frozen(X_tr, y_tr, X_va, y_va, X_te, y_te):
    """BERT 冻结（作为特征提取器）+ 逻辑回归。"""
    print('加载 BERT ...', flush=True)
    tok = AutoTokenizer.from_pretrained(LOCAL_MODEL if os.path.exists(LOCAL_MODEL) else MODEL_NAME)
    model = AutoModel.from_pretrained(LOCAL_MODEL if os.path.exists(LOCAL_MODEL) else MODEL_NAME).to(DEVICE)

    print('提取训练集特征 ...', flush=True)
    X_tr_vec = extract_bert_features(X_tr, tok, model, pool='mean')
    print('提取验证集特征 ...', flush=True)
    X_va_vec = extract_bert_features(X_va, tok, model, pool='mean')
    print('提取测试集特征 ...', flush=True)
    X_te_vec = extract_bert_features(X_te, tok, model, pool='mean')

    clf = LogisticRegression(max_iter=1000, C=1.0)
    t = time.time()
    clf.fit(X_tr_vec, y_tr)
    train_time = time.time() - t

    y_te_pred = clf.predict(X_te_vec)
    y_va_pred = clf.predict(X_va_vec)
    result = {
        'method': 'BERT(dim=%d) 冻结 + mean-pool + LogisticRegression' % X_tr_vec.shape[1],
        'train_acc': accuracy_score(y_tr, clf.predict(X_tr_vec)),
        'val_acc': accuracy_score(y_va, y_va_pred),
        'test_acc': accuracy_score(y_te, y_te_pred),
        'test_f1': f1_score(y_te, y_te_pred),
        'embedding_dim': X_tr_vec.shape[1],
        'confusion_matrix': confusion_matrix(y_te, y_te_pred).tolist(),
    }
    print('[BERT frozen] 测试准确率: %.4f, F1: %.4f' % (result['test_acc'], result['test_f1']))
    return result


# ============ BERT 微调 ============
class ReviewDataset(Dataset):
    def __init__(self, texts, labels, tokenizer, max_len=MAX_LEN):
        self.texts = texts
        self.labels = labels
        self.tokenizer = tokenizer
        self.max_len = max_len

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):
        enc = self.tokenizer(self.texts[idx], padding='max_length', truncation=True,
                             max_length=self.max_len, return_tensors='pt')
        return {
            'input_ids': enc['input_ids'].squeeze(0),
            'attention_mask': enc['attention_mask'].squeeze(0),
            'label': torch.tensor(self.labels[idx], dtype=torch.long),
        }


def run_bert_finetune(X_tr, y_tr, X_va, y_va, X_te, y_te, epochs=2, batch_size=32, lr=2e-5):
    """BERT 微调分类头。"""
    tok = AutoTokenizer.from_pretrained(LOCAL_MODEL if os.path.exists(LOCAL_MODEL) else MODEL_NAME)
    model = AutoModelForSequenceClassification.from_pretrained(
        LOCAL_MODEL if os.path.exists(LOCAL_MODEL) else MODEL_NAME, num_labels=2).to(DEVICE)

    train_ds = ReviewDataset(X_tr, y_tr, tok)
    val_ds = ReviewDataset(X_va, y_va, tok)
    test_ds = ReviewDataset(X_te, y_te, tok)
    train_dl = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_dl = DataLoader(val_ds, batch_size=batch_size)
    test_dl = DataLoader(test_ds, batch_size=batch_size)

    optimizer = AdamW(model.parameters(), lr=lr)
    total_steps = len(train_dl) * epochs
    scheduler = get_linear_schedule_with_warmup(optimizer, num_warmup_steps=0,
                                                num_training_steps=total_steps)

    history = {'train_loss': [], 'val_acc': []}
    t0 = time.time()
    for epoch in range(epochs):
        model.train()
        total_loss = 0
        for batch in train_dl:
            optimizer.zero_grad()
            input_ids = batch['input_ids'].to(DEVICE)
            attention_mask = batch['attention_mask'].to(DEVICE)
            labels = batch['label'].to(DEVICE)
            out = model(input_ids, attention_mask=attention_mask, labels=labels)
            loss = out.loss
            loss.backward()
            optimizer.step()
            scheduler.step()
            total_loss += loss.item()
        avg_loss = total_loss / len(train_dl)

        # 验证
        model.eval()
        val_preds, val_true = [], []
        with torch.no_grad():
            for batch in val_dl:
                input_ids = batch['input_ids'].to(DEVICE)
                attention_mask = batch['attention_mask'].to(DEVICE)
                logits = model(input_ids, attention_mask=attention_mask).logits
                val_preds.extend(logits.argmax(1).cpu().numpy())
                val_true.extend(batch['label'].numpy())
        val_acc = accuracy_score(val_true, val_preds)
        history['train_loss'].append(avg_loss)
        history['val_acc'].append(val_acc)
        print('  Epoch %d/%d loss=%.4f val_acc=%.4f' % (epoch + 1, epochs, avg_loss, val_acc), flush=True)

    train_time = time.time() - t0

    # 测试
    model.eval()
    te_preds, te_true = [], []
    with torch.no_grad():
        for batch in test_dl:
            input_ids = batch['input_ids'].to(DEVICE)
            attention_mask = batch['attention_mask'].to(DEVICE)
            logits = model(input_ids, attention_mask=attention_mask).logits
            te_preds.extend(logits.argmax(1).cpu().numpy())
            te_true.extend(batch['label'].numpy())
    te_acc = accuracy_score(te_true, te_preds)

    result = {
        'method': 'BERT fine-tune (epochs=%d, lr=%g)' % (epochs, lr),
        'test_acc': te_acc,
        'test_f1': f1_score(te_true, te_preds),
        'train_time': train_time,
        'history': history,
        'confusion_matrix': confusion_matrix(te_true, te_preds).tolist(),
        'classification_report': classification_report(te_true, te_preds,
                                                       target_names=['negative', 'positive'],
                                                       output_dict=True),
    }
    print('[BERT fine-tune] 测试准确率: %.4f, F1: %.4f' % (te_acc, result['test_f1']))
    return result


if __name__ == '__main__':
    print('设备:', DEVICE, flush=True)
    texts, labels = load_all_texts()
    (X_tr, y_tr), (X_va, y_va), (X_te, y_te) = split_data(texts, labels)

    results = {}
    print('=== BERT 冻结特征 + 逻辑回归 ===', flush=True)
    results['bert_frozen'] = run_bert_frozen(X_tr, y_tr, X_va, y_va, X_te, y_te)

    print('=== BERT 微调 ===', flush=True)
    results['bert_finetune'] = run_bert_finetune(X_tr, y_tr, X_va, y_va, X_te, y_te,
                                                 epochs=2, batch_size=32, lr=2e-5)

    json.dump(results, open('bert_results.json', 'w', encoding='utf-8'),
              ensure_ascii=False, indent=2)
    print('\n结果已保存到 bert_results.json')
