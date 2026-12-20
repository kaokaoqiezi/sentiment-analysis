# -*- coding: utf-8 -*-
"""word2vec 维度对比实验：探究词嵌入维度对分类效果的影响。"""
import json
import time
import numpy as np
from load_data import load_all_texts, split_data


def word2vec_dim_experiment(X_tr, y_tr, X_te, y_te, dim, seed=42):
    from gensim.models import Word2Vec
    from sklearn.svm import LinearSVC
    from sklearn.metrics import accuracy_score, f1_score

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
    X_te_vec = np.vstack([text_to_vec(t) for t in X_te])

    clf = LinearSVC(max_iter=2000, C=1.0, random_state=seed)
    clf.fit(X_tr_vec, y_tr)
    y_te_pred = clf.predict(X_te_vec)

    return {
        'dim': dim,
        'test_acc': accuracy_score(y_te, y_te_pred),
        'test_f1': f1_score(y_te, y_te_pred),
        'vocab_size': len(w2v.wv),
        'w2v_time': w2v_time,
    }


if __name__ == '__main__':
    texts, labels = load_all_texts()
    (X_tr, y_tr), (X_va, y_va), (X_te, y_te) = split_data(texts, labels)

    results = []
    for dim in [50, 100, 200, 300]:
        print('=== word2vec dim=%d ===' % dim, flush=True)
        r = word2vec_dim_experiment(X_tr, y_tr, X_te, y_te, dim)
        results.append(r)
        print('  测试准确率: %.4f, F1: %.4f, 词表: %d, 耗时: %.1fs' %
              (r['test_acc'], r['test_f1'], r['vocab_size'], r['w2v_time']), flush=True)

    json.dump(results, open('word2vec_dim_results.json', 'w', encoding='utf-8'),
              ensure_ascii=False, indent=2)
    print('\n结果已保存到 word2vec_dim_results.json')
