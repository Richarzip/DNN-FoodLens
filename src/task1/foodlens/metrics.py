"""One tokenizer for all caption metrics; training vocabulary is unchanged."""
import re, json, argparse, unicodedata
from pathlib import Path
from nltk.translate.bleu_score import corpus_bleu
from nltk.translate.meteor_score import meteor_score
from rouge_score.rouge_scorer import RougeScorer

def metric_tokens(text):
    return re.findall(r'[^\W_]+', unicodedata.normalize('NFKC',text).lower())

class Tokenizer:
    def tokenize(self,text): return metric_tokens(text)

def evaluate(rows):
    if not rows or any(not r['references'] for r in rows): raise ValueError('References required')
    refs=[[metric_tokens(s) for s in r['references']] for r in rows]
    hyps=[metric_tokens(r['caption']) for r in rows]
    rouge=RougeScorer(['rougeL'],tokenizer=Tokenizer())
    return {'BLEU-4':corpus_bleu(refs,hyps),
            'METEOR':sum(meteor_score(r,h) if h else 0. for r,h in zip(refs,hyps))/len(rows),
            'ROUGE-L':sum(max(rouge.score(s,r['caption'])['rougeL'].fmeasure for s in r['references']) for r in rows)/len(rows),
            'tokenizer':'NFKC lowercase Unicode letters/digits; punctuation and underscore separate tokens; v1',
            'note':'METEOR retains internal stem/synonym matching; ROUGE uses exact tokens', 'count':len(rows)}

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--predictions',required=True);p.add_argument('--output',required=True)
    a=p.parse_args();scores=evaluate(json.loads(Path(a.predictions).read_text(encoding='utf-8')))
    Path(a.output).parent.mkdir(parents=True,exist_ok=True)
    Path(a.output).write_text(json.dumps(scores,ensure_ascii=False,indent=2),encoding='utf-8');print(scores)
