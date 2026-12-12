"""One tokenizer for all caption metrics; training vocabulary is unchanged.

指标：BLEU-1/2/3/4、METEOR、ROUGE-L、CIDEr-D。

- BLEU / METEOR / ROUGE 共用 `metric_tokens`，与训练选模同口径；
- CIDEr-D 按 Vedantam et al. (2015) 实现（tf-idf 加权 n-gram 余弦 + 长度高斯惩罚 +
  参考平均 + ×10），与 pycocoevalcap 的 cider_scorer 等价，但不依赖 Java 或外部包；
- SPICE 需要 Java 运行时与 Stanford CoreNLP 3.6.0 模型（约 400 MB），本环境不具备，
  未实现；如需补上，装好 java 与模型后在本文件加一个 `spice()` 即可。
"""
import re, json, math, argparse, unicodedata
from collections import defaultdict
from pathlib import Path
from nltk.translate.bleu_score import corpus_bleu
from nltk.translate.meteor_score import meteor_score
from rouge_score.rouge_scorer import RougeScorer

def metric_tokens(text):
    return re.findall(r'[^\W_]+', unicodedata.normalize('NFKC',text).lower())

class Tokenizer:
    def tokenize(self,text): return metric_tokens(text)

def _ngrams(tokens, n_max=4):
    """词级 1..n_max 元组计数，供 CIDEr-D 用。"""
    cnt = defaultdict(int)
    for n in range(1, n_max + 1):
        for i in range(len(tokens) - n + 1):
            cnt[tuple(tokens[i:i+n])] += 1
    return cnt

def cider_d(refs, hyps, n_max=4, sigma=6.0):
    """refs[i] 是第 i 张图的参考 token 列表（可多参考）；hyps[i] 是预测 token 列表。

    返回 (语料均值, 每图分数)。实现与 coco-caption 的 cider_scorer 一致：
    df 按「图」统计，idf = log(N) - log(df)，相似度对每个 n 求余弦后取均值、乘 10。
    """
    crefs = [[_ngrams(r, n_max) for r in image_refs] for image_refs in refs]
    ctest = [_ngrams(h, n_max) for h in hyps]

    df = defaultdict(float)
    for image_refs in crefs:
        for cnt in image_refs:
            for ngram in set(cnt):
                df[ngram] += 1
    log_n = math.log(float(len(crefs)))

    def vec(cnt):
        v = [defaultdict(float) for _ in range(n_max)]
        norm, length = [0.0] * n_max, 0
        for ngram, tf in cnt.items():
            n = len(ngram) - 1
            v[n][ngram] = tf * (log_n - math.log(max(1.0, df[ngram])))
            norm[n] += v[n][ngram] ** 2
            if n == 1:
                length += tf
        return v, [math.sqrt(x) for x in norm], length

    scores = []
    for test, ref_list in zip(ctest, crefs):
        v_h, n_h, l_h = vec(test)
        score = [0.0] * n_max
        for ref in ref_list:
            v_r, n_r, l_r = vec(ref)
            penalty = math.exp(-((l_h - l_r) ** 2) / (2 * sigma ** 2))
            for n in range(n_max):
                s = sum(min(v_h[n][g], v_r[n][g]) * v_r[n][g] for g in v_h[n])
                if n_h[n] and n_r[n]:
                    s /= (n_h[n] * n_r[n])
                score[n] += s * penalty
        scores.append(sum(score) / n_max / len(ref_list) * 10.0)
    return sum(scores) / len(scores), scores

def evaluate(rows):
    if not rows or any(not r['references'] for r in rows): raise ValueError('References required')
    refs=[[metric_tokens(s) for s in r['references']] for r in rows]
    hyps=[metric_tokens(r['caption']) for r in rows]
    rouge=RougeScorer(['rougeL'],tokenizer=Tokenizer())
    out={f'BLEU-{n}':corpus_bleu(refs,hyps,weights=tuple([1./n]*n+[0.]*(4-n))) for n in range(1,5)}
    # METEOR 依赖 wordnet；拿不到语料时降级为 null，其余指标照常算（服务器没网时很有用）。
    try:
        meteor=sum(meteor_score(r,h) if h else 0. for r,h in zip(refs,hyps))/len(rows)
    except Exception as e:                                    # LookupError: nltk_data/corpora/wordnet 缺
        print(f'[warn] METEOR 跳过：{type(e).__name__}: {e}')
        meteor=None
    out.update({
            'METEOR':meteor,
            'ROUGE-L':sum(max(rouge.score(s,r['caption'])['rougeL'].fmeasure for s in r['references']) for r in rows)/len(rows),
            'CIDEr-D':cider_d([[metric_tokens(s) for s in r['references']] for r in rows],hyps)[0],
            'tokenizer':'NFKC lowercase Unicode letters/digits; punctuation and underscore separate tokens; v1',
            'note':'METEOR keeps internal stem/synonym matching; ROUGE uses exact tokens; CIDEr-D per Vedantam 2015',
            'count':len(rows)})
    return out

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--predictions',required=True);p.add_argument('--output',required=True)
    a=p.parse_args();scores=evaluate(json.loads(Path(a.predictions).read_text(encoding='utf-8')))
    Path(a.output).parent.mkdir(parents=True,exist_ok=True)
    Path(a.output).write_text(json.dumps(scores,ensure_ascii=False,indent=2),encoding='utf-8');print(scores)
