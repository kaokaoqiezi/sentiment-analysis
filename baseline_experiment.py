# -*- coding: utf-8 -*-
"""基线实验：TF-IDF + 逻辑回归，以及 word2vec 自训练 + SVM。

这两个方法都不依赖外部预训练模型，作为 BERT 的对比基线。
"""
import json
import time
import numpy as np
from load_data import load_all_texts, split_data


def run_tfidf_baseline(X_tr, y_tr, X_va, y_va, X_te, y_te):
    """TF-IDF + 逻辑回归 基线。"""
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import accuracy_score, f1_score, classification_report, confusion_matrix

    vec = TfidfVectorizer(max_features=50000, ngram_range=(1, 2),
                          sublinear_tf=True, min_df=2)
    X_tr_vec = vec.fit_transform(X_tr)
    X_va_vec = vec.transform(X_va)
    X_te_vec = vec.transform(X_te)

    clf = LogisticRegression(max_iter=1000, C=1.0)
    t = time.time()
    clf.fit(X_tr_vec, y_tr)
    train_time = time.time() - t

    y_va_pred = clf.predict(X_va_vec)
    y_te_pred = clf.predict(X_te_vec)

    result = {
        'method': 'TF-IDF + LogisticRegression',
        'train_acc': accuracy_score(y_tr, clf.predict(X_tr_vec)),
        'val_acc': accuracy_score(y_va, y_va_pred),
        'test_acc': accuracy_score(y_te, y_te_pred),
        'test_f1': f1_score(y_te, y_te_pred),
        'train_time': train_time,
        'confusion_matrix': confusion_matrix(y_te, y_te_pred).tolist(),
        'classification_report': classification_report(y_te, y_te_pred,
                                                       target_names=['negative', 'positive'],
                                                       output_dict=True),
        'vocab_size': len(vec.vocabulary_),
    }
    print('[TF-IDF] 测试准确率: %.4f, F1: %.4f' % (result['test_acc'], result['test_f1']))
    return result


def run_word2vec_baseline(X_tr, y_tr, X_va, y_va, X_te, y_te, dim=100, seed=42):
    """word2vec 自训练 + 平均池化 + SVM 基线。"""
    from gensim.models import Word2Vec
    from sklearn.svm import LinearSVC
    from sklearn.metrics import accuracy_score, f1_score, confusion_matrix

    # 分词（英文简单按空格切分 + 小写）
    tokenized = [t.lower().split() for t in X_tr]

    t = time.time()
    w2v = Word2Vec(sentences=tokenized, vector_size=dim, window=5,
                   min_count=5, workers=4, sg=1, epochs=10, seed=seed)
    w2v_time = time.time() - t

    def text_to_vec(text):
        words = [w for w in text.lower().split() if w in w2v.wv]
        if not words:
            return np.zeros(dim)
        return np.mean(w2v.wv[words], axis=0)

    X_tr_vec = np.vstack([text_to_vec(t) for t in X_tr])
    X_va_vec = np.vstack([text_to_vec(t) for t in X_va])
    X_te_vec = np.vstack([text_to_vec(t) for t in X_te])

    clf = LinearSVC(max_iter=2000, C=1.0, random_state=seed)
    t = time.time()
    clf.fit(X_tr_vec, y_tr)
    train_time = time.time() - t

    y_te_pred = clf.predict(X_te_vec)
    y_va_pred = clf.predict(X_va_vec)

    result = {
        'method': 'word2vec(dim=%d) + mean-pool + LinearSVC' % dim,
        'train_acc': accuracy_score(y_tr, clf.predict(X_tr_vec)),
        'val_acc': accuracy_score(y_va, y_va_pred),
        'test_acc': accuracy_score(y_te, y_te_pred),
        'test_f1': f1_score(y_te, y_te_pred),
        'train_time': train_time + w2v_time,
        'w2v_time': w2v_time,
        'vocab_size': len(w2v.wv),
        'embedding_dim': dim,
        'confusion_matrix': confusion_matrix(y_te, y_te_pred).tolist(),
    }
    print('[word2vec] 测试准确率: %.4f, F1: %.4f' % (result['test_acc'], result['test_f1']))
    return result


if __name__ == '__main__':
    texts, labels = load_all_texts()
    (X_tr, y_tr), (X_va, y_va), (X_te, y_te) = split_data(texts, labels)

    results = {}
    print('=== 实验 1: TF-IDF 基线 ===')
    results['tfidf'] = run_tfidf_baseline(X_tr, y_tr, X_va, y_va, X_te, y_te)

    print('=== 实验 2: word2vec 自训练 ===')
    results['word2vec'] = run_word2vec_baseline(X_tr, y_tr, X_va, y_va, X_te, y_te, dim=100)

    json.dump(results, open('baseline_results.json', 'w', encoding='utf-8'),
              ensure_ascii=False, indent=2)
    print('\n结果已保存到 baseline_results.json')
