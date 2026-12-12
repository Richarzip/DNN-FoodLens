"""Train two food captioners. See README.md for JSON schema and commands."""
import argparse, json, random, re
from pathlib import Path
from collections import Counter
import torch
from torch import nn
from torch.utils.data import Dataset, DataLoader
from torchvision import models, transforms
from PIL import Image
from .encoders import ENCODERS
from .decoders import DECODERS, TransformerRefiner

def tokens(s):
    return re.findall(r"\w+|[^\w\s]", s.lower())

def detok(ts):
    """把词表切出来的 token 拼回自然句子：标点前不留空格。

    只用于最终文本呈现（demo / 输出 JSON）。指标分词 metric_tokens 已丢弃标点，
    所以这里做不做 detok 对 BLEU/METEOR/ROUGE 没有任何影响。
    """
    s = ' '.join(ts)
    s = re.sub(r"\s+([,.;:!?%)\]])", r"\1", s)
    s = re.sub(r"([(\[])\s+", r"\1", s)
    s = re.sub(r"\s+(')", r"\1", s)
    s = re.sub(r"\s+'", "'", s)
    return s.strip()

def read(path):
    rows = json.loads(Path(path).read_text(encoding='utf-8'))
    assert isinstance(rows, list) and rows, 'Expected nonempty JSON list'
    for r in rows:
        assert isinstance(r['captions'], list) and r['captions']
        assert all(isinstance(s,str) and s.strip() for s in r['captions'])
    assert len({r['image'] for r in rows}) == len(rows), 'Duplicate image'
    return rows

def val_bleu(model, rows, root, vocab, device, limit=500):
    """在验证集上用贪心解码算 corpus BLEU-4，作为选模依据。"""
    from nltk.translate.bleu_score import corpus_bleu
    from .metrics import metric_tokens
    inv = {i: s for s, i in vocab.items()}
    rows = rows[:limit] if limit else rows
    refs, hyps = [], []
    model.eval()
    for r in rows:
        with Image.open(Path(root) / r['image']) as im:
            x = TRANSFORM(im.convert('RGB')).unsqueeze(0).to(device)
        ids = model.generate(x, 1)[0].tolist()[1:]
        ids = ids[:ids.index(2)] if 2 in ids else ids
        hyps.append(metric_tokens(' '.join(inv[i] for i in ids)))  # 指标在 token 上算，不 detok
        refs.append([metric_tokens(c) for c in r['captions']])
    return float(corpus_bleu(refs, hyps))

TRANSFORM = transforms.Compose([transforms.Resize((224,224)), transforms.ToTensor(),
    transforms.Normalize([.485,.456,.406],[.229,.224,.225])])

class Data(Dataset):
    def __init__(self, rows, root, vocab):
        self.items=[(r['image'],c) for r in rows for c in r['captions']]
        self.root=Path(root); self.vocab=vocab
    def __len__(self): return len(self.items)
    def __getitem__(self,i):
        p,c=self.items[i]
        with Image.open(self.root/p) as im: x=TRANSFORM(im.convert('RGB'))
        ids=[1]+[self.vocab.get(t,3) for t in tokens(c)[:62]]+[2]
        return x,torch.tensor(ids)

def collate(batch):
    x,y=zip(*batch)
    return torch.stack(x), nn.utils.rnn.pad_sequence(y,batch_first=True,padding_value=0)

def resolve_pair(encoder=None, decoder=None, kind=None):
    """把 (encoder, decoder) 或旧的 kind 名称解析成两个字符串。"""
    if encoder and decoder:
        return encoder, decoder
    if encoder or decoder:
        raise ValueError('encoder 与 decoder 必须同时给出')
    if kind not in KINDS:
        raise ValueError(f'unknown model kind: {kind}')
    return KINDS[kind]


def legacy_state_dict(state):
    """把旧检查点的键名迁到「encoder.* / decoder.*」两级结构（只改名，不动数值）。

    旧结构：cnn / proj / visual_pos / emb / pos / encoder(文本) / decoder(文本) / gru / out
    新结构：encoder.{cnn,proj,pos} / decoder.{emb,pos,layers,gru,out}
    """
    out = {}
    for k, v in state.items():
        if k.startswith(('cnn.', 'proj.')):        nk = 'encoder.' + k
        elif k == 'visual_pos':                    nk = 'encoder.pos'
        elif k.startswith('encoder.'):             nk = 'refiner.' + k[len('encoder.'):]  # 旧「编码器」= 现在解码前的 refiner
        elif k.startswith(('emb.', 'pos.', 'gru.', 'out.')): nk = 'decoder.' + k
        else:                                      nk = k               # 旧 decoder.layers.* 不变
        out[nk] = v
    return out


def load_captioner(ck, device='cpu', weights_only=True):
    """从检查点重建 Captioner，兼容旧键名。返回 (model, vocab)。"""
    vocab = ck['vocab']
    encoder, decoder = ck.get('encoder'), ck.get('decoder')
    if not encoder or not decoder:
        encoder, decoder = resolve_pair(kind=ck.get('kind'))
    model = Captioner(len(vocab), encoder=encoder, decoder=decoder).to(device)
    state = ck['state']
    if any(k.startswith(('cnn.', 'proj.')) or k == 'visual_pos' for k in state):
        state = legacy_state_dict(state)
    model.load_state_dict(state)
    if ck.get('tied'): model.tie_weights()
    model.eval()
    return model, vocab


KINDS = {"gru": ("resnet18", "gru"),
         "transformer": ("resnet18", "transformer"),
         "vit_b16": ("vit_b16", "transformer"),
         "vit_l16": ("vit_l16", "transformer"),
         "vit_l14_dino": ("vit_l14_dino", "transformer")}


class Captioner(nn.Module):
    """视觉编码器 × 文本解码器的组合，数据流只有一条：decoder(encoder(x), y)。

    组合由两个字符串决定（如 ("vit_b16", "transformer")），在构造时查表分派；
    forward 里没有任何 if/else。新组合只需往 ENCODERS / DECODERS 注册。
    """

    def __init__(self, size, kind=None, pretrained=False, dim=256, tie=False,
                 encoder=None, decoder=None):
        super().__init__()
        if encoder is None and decoder is None:
            encoder, decoder = resolve_pair(kind=kind)
        elif encoder is None or decoder is None:
            raise ValueError('encoder 与 decoder 必须同时给出')
        if encoder not in ENCODERS: raise ValueError(f'unknown encoder: {encoder}')
        if decoder not in DECODERS: raise ValueError(f'unknown decoder: {decoder}')
        self.encoder_kind, self.decoder_kind, self.dim = encoder, decoder, dim
        self.kind = kind or ("gru" if decoder == "gru" else
                             "vit_b16" if encoder == "vit_b16" else "transformer")
        # 平均池化类解码器不消费位置信息，编码器就不加位置编码（与旧 GRU 权重一致）
        clean = {"dim": dim, "pretrained": pretrained}
        if encoder == "resnet18":
            clean["use_pos"] = decoder != "gru"
        self.encoder = ENCODERS[encoder](**clean)
        # Transformer 解码器前多一层对 memory 的自注意力（GRU 组合用 Identity 占位）
        self.refiner = TransformerRefiner(dim=dim) if decoder == "transformer" else nn.Identity()
        self.decoder = DECODERS[decoder](vocab=size, dim=dim)
        if tie: self.tie_weights()

    def tie_weights(self):
        """输出层与词嵌入共享权重（两者都是 [V, dim]）。"""
        self.decoder.out.weight = self.decoder.emb.weight
        return self
    # 解冻交给编码器自己决定（ResNet 是 children[-k:]，ViT 是 encoder.layers[-k:]）
    def configure_finetuning(self, blocks=0):
        self.encoder.configure_finetuning(blocks)

    @property
    def n_tokens(self):
        return self.encoder.n_tokens

    def encode(self, x):
        """图像 -> memory [B, N, dim]（Transformer 组合会先过一遍 refiner）。"""
        return self.refiner(self.encoder(x))

    def decode(self, memory, y):
        """memory + 前缀 token -> logits [B, T, V]。"""
        return self.decoder(memory, y)

    def forward(self, x, y): return self.decode(self.encode(x), y)
    def sample(self,x,max_length=63):
        """RL extension: token IDs and differentiable selected log-probs.

        Caller chooses train/eval mode. EOS contributes to reward loss;
        subsequent positions have zero log-prob. Rewards must be detached.
        """
        if not 1 <= max_length <= 63: raise ValueError('max_length must be 1..63')
        memory=self.encode(x)
        y=torch.ones((x.size(0),1),dtype=torch.long,device=x.device)
        done=torch.zeros(x.size(0),dtype=torch.bool,device=x.device); logs=[]
        for _ in range(max_length):
            logits=self.decode(memory,y)[:,-1].clone(); logits[:,[0,1,3]]=-float('inf')
            dist=torch.distributions.Categorical(logits=logits)
            token=dist.sample(); logs.append(dist.log_prob(token)*~done)
            token=torch.where(done,torch.full_like(token,2),token)
            done=done|token.eq(2); y=torch.cat([y,token[:,None]],1)
            if done.all(): break
        return y,torch.stack(logs,1)
    @torch.no_grad()
    def generate(self,x,beam_size=1,length_penalty=0.6):
        if beam_size<1 or length_penalty<0: raise ValueError('Invalid beam settings')
        self.eval()
        if beam_size>1:
            return self._beam(x,beam_size,length_penalty)

        m=self.encode(x); y=torch.ones((x.size(0),1),dtype=torch.long,device=x.device)
        done=torch.zeros(x.size(0),dtype=torch.bool,device=x.device)
        for _ in range(63):
            logits=self.decode(m,y)[:,-1]; logits[:,[0,1,3]]=-float('inf')
            nxt=logits.argmax(-1); nxt[done]=2; done|=nxt.eq(2)
            y=torch.cat([y,nxt[:,None]],1)
            if done.all(): break
        return y

    @torch.no_grad()
    def _beam(self,x,beam_size,length_penalty):
        """批量 beam search：B 张图 × K 条 beam 一次前向，比逐图循环快很多。"""
        b=x.size(0); k=min(beam_size,self.decoder.out.out_features-3)
        m=self.encode(x).repeat_interleave(k,0)
        y=torch.full((b*k,1),1,dtype=torch.long,device=x.device)
        scores=torch.full((b*k,),-1e9,device=x.device); scores[::k]=0.
        done=torch.zeros(b*k,dtype=torch.bool,device=x.device)
        lens=torch.zeros(b*k,dtype=torch.long,device=x.device)   # 每条 beam 首次吐出 EOS 时的长度
        rows=torch.arange(b,device=x.device)[:,None]*k
        t=0
        for t in range(63):
            logits=self.decode(m,y)[:,-1].clone(); logits[:,[0,1,3]]=-float('inf')
            logp=logits.log_softmax(-1)
            if done.any():                      # 已结束的 beam 只能继续输出 EOS
                logp[done]=-float('inf'); logp[done,2]=0.
            values,indices=(scores[:,None]+logp).view(b,k*self.decoder.out.out_features).topk(k,-1)
            pick=(rows+indices//self.decoder.out.out_features).reshape(-1)
            y=torch.cat([y[pick],(indices%self.decoder.out.out_features).reshape(-1,1)],1)
            scores=values.reshape(-1); done=y[:,-1].eq(2)
            lens[(lens==0)&done]=t+1
            if done.all(): break
        lens=torch.where(lens==0,torch.full_like(lens,t+1),lens)
        rank=scores/(((5+lens.float()-1)/6)**length_penalty)      # GNMT 长度惩罚，按各自长度
        best=rank.view(b,k).argmax(-1)
        seqs=[y[i*k+best[i],1:].tolist() for i in range(b)]
        return nn.utils.rnn.pad_sequence([torch.tensor(s,device=x.device) for s in seqs],
                                         batch_first=True,padding_value=2)

 # parse_args
 #  │
 #  ├─ 校验 epochs/batch_size > 0
 #  ├─ 校验 mode 对应参数齐全
 #  ├─ 建目录、设种子、选 device
 #  │
 #  ├─ mode == 'train'
 #  │    ├─ read(train/val) + 防泄漏断言
 #  │    ├─ 建词表（特殊符 + 频次≥2）
 #  │    ├─ 可选热启动（校验路径不同、kind 一致、沿用 vocab）
 #  │    ├─ 建 Captioner + load + configure_finetuning
 #  │    ├─ AdamW 双参数组（decoder/visual 不同 lr）
 #  │    ├─ 存 config.json
 #  │    ├─ 建两个 DataLoader（train shuffle）
 #  │    ├─ 热启动时先算 val loss 设为 best
 #  │    └─ epoch 循环:
 #  │         ├─ phase 0 train: forward → CE(sum) → /n → backward → clip → step
 #  │         ├─ phase 1 val:   forward → CE(sum)
 #  │         ├─ 记录 history，打印
 #  │         ├─ val loss 创新低 → save checkpoint
 #  │         └─ history 每轮落盘
 #  │
 #  └─ mode in {'predict','evaluate'}
 #       ├─ load checkpoint (weights_only=True) + 重建 model.eval()
 #       ├─ 逐图: open → transform → generate → 去 BOS → 截到 EOS → 拼句
 #       ├─ 写 predictions.json (ensure_ascii=False)
 #       └─ evaluate 模式: metrics → 写 .metrics.json + 打印

def main():
    p=argparse.ArgumentParser(); p.add_argument('mode',choices=['train','predict','evaluate'])
    p.add_argument('--train'); p.add_argument('--val'); p.add_argument('--data'); p.add_argument('--root',default='images')
    p.add_argument('--model',choices=list(KINDS),default='gru',
                   help='预设组合：gru=ResNet+GRU, transformer=ResNet+Transformer, vit_b16=ViT+Transformer')
    p.add_argument('--encoder',choices=list(ENCODERS),help='显式指定视觉编码器（与 --decoder 同用）')
    p.add_argument('--decoder',choices=list(DECODERS),help='显式指定文本解码器（与 --encoder 同用）')
    p.add_argument('--checkpoint',default='model.pt')
    p.add_argument('--output',default='predictions.json'); p.add_argument('--epochs',type=int,default=20)
    p.add_argument('--batch-size',type=int,default=32); p.add_argument('--seed',type=int,default=42)
    p.add_argument('--beam-size',type=int,default=3); p.add_argument('--length-penalty',type=float,default=1.0)
    p.add_argument('--init-checkpoint'); p.add_argument('--unfreeze-blocks',type=int,choices=[0,1,2],default=0)
    p.add_argument('--encoder-lr',type=float,default=1e-5); p.add_argument('--decoder-lr',type=float,default=1e-4)
    p.add_argument('--select-metric',choices=['bleu','loss'],default='bleu')
    p.add_argument('--val-bleu-limit',type=int,default=500,help='算 val BLEU 最多用多少张图，0 表示全部')
    p.add_argument('--label-smoothing',type=float,default=0.1)
    p.add_argument('--no-tie-weights',action='store_true',help='默认共享输出层与词嵌入权重')
    p.add_argument('--no-pretrained',action='store_true'); a=p.parse_args()
    
    if a.epochs<1 or a.batch_size<1: p.error('epochs and batch-size must be positive')
    if a.mode=='train' and (not a.train or not a.val): p.error('train requires --train and --val')
    if a.mode!='train' and not a.data: p.error('prediction/evaluation requires --data')
    Path(a.checkpoint).parent.mkdir(parents=True,exist_ok=True)
    Path(a.output).parent.mkdir(parents=True,exist_ok=True)
    random.seed(a.seed); torch.manual_seed(a.seed); device='cuda' if torch.cuda.is_available() else 'cpu'
    if a.mode=='train':
        tr,va=read(a.train),read(a.val)
        assert not ({r['image'] for r in tr}&{r['image'] for r in va}), 'Data leakage'
        counts=Counter(t for r in tr for c in r['captions'] for t in tokens(c))
        vocab={s:i for i,s in enumerate(['<pad>','<bos>','<eos>','<unk>']+sorted(t for t,n in counts.items() if n>=2))}
        encoder,decoder=resolve_pair(a.encoder,a.decoder,a.model)
        initial=None
        if a.init_checkpoint:
            if Path(a.init_checkpoint).resolve()==Path(a.checkpoint).resolve(): raise ValueError('Use a new output checkpoint')
            initial=torch.load(a.init_checkpoint,map_location=device,weights_only=True)
            ipair=(initial.get('encoder'),initial.get('decoder'))
            if not all(ipair): ipair=resolve_pair(kind=initial['kind'])
            if a.encoder is None and a.decoder is None:
                encoder,decoder=ipair                      # 未显式指定时跟随初值检查点
            elif ipair!=(encoder,decoder):
                raise ValueError(f'Model mismatch: 初值={ipair}, 当前={(encoder,decoder)}')
            vocab=initial['vocab']
        model=Captioner(len(vocab),encoder=encoder,decoder=decoder,
                        pretrained=not a.no_pretrained and initial is None).to(device)
        if initial:
            state=initial['state']
            if any(k.startswith(('cnn.','proj.')) or k=='visual_pos' for k in state):
                state=legacy_state_dict(state)
            model.load_state_dict(state)
        if not a.no_tie_weights: model.tie_weights()
        model.configure_finetuning(a.unfreeze_blocks)
        visual=[p for p in model.encoder.parameters() if p.requires_grad]
        decoder=[p for name,p in model.named_parameters() if not name.startswith('encoder.') and p.requires_grad]
        opt=torch.optim.AdamW([{'params':decoder,'lr':a.decoder_lr},{'params':visual,'lr':a.encoder_lr}])
        Path(a.checkpoint+'.config.json').write_text(json.dumps(vars(a),indent=2))
        loaders=[DataLoader(Data(r,a.root,vocab),batch_size=a.batch_size,shuffle=i==0,collate_fn=collate) for i,r in enumerate([tr,va])]
        best=float('inf'); best_bleu=-1.; history=[]
        def snapshot():
            return {'state':model.state_dict(),'vocab':vocab,'kind':model.kind,
                    'encoder':model.encoder_kind,'decoder':model.decoder_kind,'dim':model.dim,
                    'seed':a.seed,'tied':not a.no_tie_weights}
        if initial:
            model.eval(); total=count=0
            with torch.no_grad():
                for x,y in loaders[1]:
                    x,y=x.to(device),y.to(device); target=y[:,1:]
                    total+=nn.functional.cross_entropy(model(x,y[:,:-1]).reshape(-1,len(vocab)),target.reshape(-1),ignore_index=0,reduction='sum').item()
                    count+=target.ne(0).sum().item()
            best=total/count
            if a.select_metric=='bleu':
                best_bleu=val_bleu(model,va,a.root,vocab,device,a.val_bleu_limit)
            torch.save(snapshot(),a.checkpoint)
            print({'initial_val_loss':best,'initial_val_bleu4':best_bleu},flush=True)
        for epoch in range(a.epochs):
            losses=[]
            for phase,loader in enumerate(loaders):
                model.train(phase==0); total=count=0
                for x,y in loader:
                    x,y=x.to(device),y.to(device)
                    with torch.set_grad_enabled(phase==0):
                        logits=model(x,y[:,:-1]); target=y[:,1:]
                        loss=nn.functional.cross_entropy(logits.reshape(-1,len(vocab)),target.reshape(-1),
                                                         ignore_index=0,reduction='sum',
                                                         label_smoothing=a.label_smoothing if phase==0 else 0.)
                        n=target.ne(0).sum().item()
                        if phase==0:
                            opt.zero_grad(); (loss/n).backward(); nn.utils.clip_grad_norm_(model.parameters(),1); opt.step()
                    total+=loss.item(); count+=n
                losses.append(total/count)
            record={'epoch':epoch+1,'train_loss':losses[0],'val_loss':losses[1]}
            if a.select_metric=='bleu':
                score=val_bleu(model,va,a.root,vocab,device,a.val_bleu_limit)
                record['val_bleu4']=score; better=score>best_bleu; best_bleu=max(best_bleu,score)
            else:
                better=losses[1]<best; best=min(best,losses[1])
            history.append(record); print(record)
            if better: torch.save(snapshot(),a.checkpoint)
            Path(a.checkpoint+'.history.json').write_text(json.dumps(history,indent=2))
    else:
        # Load only checkpoints produced by this project or other trusted sources.
        ck=torch.load(a.checkpoint,map_location=device,weights_only=True)
        model,vocab=load_captioner(ck,device); inv={i:s for s,i in vocab.items()}
        rows=read(a.data); predictions=[]
        for r in rows:
            with Image.open(Path(a.root)/r['image']) as im: x=TRANSFORM(im.convert('RGB')).unsqueeze(0).to(device)
            ids=model.generate(x,a.beam_size,a.length_penalty)[0].tolist()[1:]; ids=ids[:ids.index(2)] if 2 in ids else ids
            predictions.append({'image':r['image'],'caption':detok([inv[i] for i in ids]),'references':r['captions']})
        Path(a.output).write_text(json.dumps(predictions,ensure_ascii=False,indent=2),encoding='utf-8')
        if a.mode=='evaluate':
            from .metrics import evaluate
            scores=evaluate(predictions)
            scores.update(beam_size=a.beam_size,length_penalty=a.length_penalty)
            Path(a.output+'.metrics.json').write_text(json.dumps(scores,indent=2)); print(scores)

if __name__=='__main__': main()

