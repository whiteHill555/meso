# metrics.py - 仅保留分类和摘要需要的函数

from rouge import Rouge
import sacrebleu
import numpy as np
from evaluate import load


def cal_cls_score(preds, refs, metric="acc"):
    """计算分类准确率"""
    if metric == "acc":
        correct = sum([1 for p, r in zip(preds, refs) if p == r])
        return correct / len(preds) if preds else 0
    return 0


def cal_rouge(preds, refs):
    rouge = Rouge()
    scores = rouge.get_scores(preds, refs, avg=True)
    return scores['rouge-1']['f'], scores['rouge-2']['f'], scores['rouge-l']['f']

    
_sari_metric = None    
def cal_sari(orig_sents, sys_sents, refs_sents):
    global _sari_metric
    if _sari_metric is None:
        _sari_metric = load("./metrics/sari/")

    print("Computing global SARI...")
    # 新增调试打印
    print("====DEBUG 原始句子====")
    print(orig_sents[0])
    print("====DEBUG 模型输出====")
    print(sys_sents[0])
    print("====DEBUG 第一条样本10条参考====")
    N = len(orig_sents)
    formatted_references = []
    for s_idx in range(N):
        single_ref = [refs_sents[v_idx][s_idx] for v_idx in range(10)]
        formatted_references.append(single_ref)
    print(formatted_references[0])

    res = _sari_metric.compute(
        sources=orig_sents,
        predictions=sys_sents,
        references=formatted_references
    )
    print("DEBUG SARI原始输出字典：", res)
    return res["sari"]


def cal_bleu(preds, refs):
    """计算BLEU分数"""
    try:
        bleu = sacrebleu.corpus_bleu(preds, [refs])
        return bleu.score
    except:
        return 0.0
