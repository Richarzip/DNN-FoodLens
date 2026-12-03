"""Train two food captioners. See README.md for JSON schema and commands."""
import argparse, json, random, re
from pathlib import Path
from collections import Counter
import torch
from torch import nn
from torch.utils.data import Dataset, DataLoader
from torchvision import models, transforms
from PIL import Image

def tokens(s):
    return re.findall(r"\w+|[^\w\s]", s.lower())

def read(path):
    rows = json.loads(Path(path).read_text(encoding='utf-8'))
    assert isinstance(rows, list) and rows, 'Expected nonempty JSON list'
    for r in rows:
        assert isinstance(r['captions'], list) and r['captions']
        assert all(isinstance(s,str) and s.strip() for s in r['captions'])
    assert len({r['image'] for r in rows}) == len(rows), 'Duplicate image'
    return rows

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

class Captioner(nn.Module):
    def __init__(self, size, kind, pretrained=False, dim=256):
        super().__init__(); self.kind=kind
        net=models.resnet18(weights=models.ResNet18_Weights.DEFAULT if pretrained else None)
        self.cnn=nn.Sequential(*list(net.children())[:-2])
        for p in self.cnn.parameters(): p.requires_grad=False
        self.proj=nn.Linear(512,dim); self.emb=nn.Embedding(size,dim,padding_idx=0)
        if kind=='gru': self.gru=nn.GRU(dim,dim,batch_first=True)
        else:
            self.visual_pos=nn.Parameter(torch.randn(1,49,dim)*.02)
            self.pos=nn.Embedding(65,dim)
            self.encoder=nn.TransformerEncoder(nn.TransformerEncoderLayer(dim,8,1024,.1,batch_first=True),2)
            self.decoder=nn.TransformerDecoder(nn.TransformerDecoderLayer(dim,8,1024,.1,batch_first=True),2)
        self.out=nn.Linear(dim,size)
    def configure_finetuning(self, blocks=0):
        if blocks not in (0,1,2): raise ValueError('blocks must be 0, 1, or 2')
        for parameter in self.cnn.parameters(): parameter.requires_grad=False
        if blocks:
            for block in list(self.cnn.children())[-blocks:]:
                for parameter in block.parameters(): parameter.requires_grad=True

    def encode(self,x):
        self.cnn.eval()
        with torch.set_grad_enabled(torch.is_grad_enabled() and any(p.requires_grad for p in self.cnn.parameters())):
            f=self.cnn(x).flatten(2).transpose(1,2)
        f=self.proj(f)
        return f.mean(1).unsqueeze(0) if self.kind=='gru' else self.encoder(f+self.visual_pos)
    def decode(self,m,y):
        z=self.emb(y)
        if self.kind=='gru': z,_=self.gru(z,m)
        else:
            n=y.size(1); z=z+self.pos(torch.arange(n,device=y.device))[None]
            mask=torch.ones(n,n,device=y.device,dtype=torch.bool).triu(1)
            z=self.decoder(z,m,tgt_mask=mask,tgt_key_padding_mask=y.eq(0))
        return self.out(z)
    def forward(self,x,y): return self.decode(self.encode(x),y)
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
        if beam_size>1:
            self.eval(); results=[]
            for image in x:
                memory=self.encode(image[None]); beams=[([1],0.)]
                def rank(item):
                    ids,score=item
                    return score/(((5+len(ids)-1)/6)**length_penalty)
                for _ in range(63):
                    candidates=[]
                    for ids,score in beams:
                        if ids[-1]==2:
                            candidates.append((ids,score)); continue
                        logits=self.decode(memory,torch.tensor([ids],device=x.device))[:,-1].clone()
                        logits[:,[0,1,3]]=-float('inf')
                        values,indices=logits.log_softmax(-1).topk(min(beam_size,logits.size(-1)-3))
                        candidates.extend((ids+[int(i)],score+float(v)) for v,i in zip(values[0],indices[0]))
                    beams=sorted(candidates,key=rank,reverse=True)[:beam_size]
                    if all(ids[-1]==2 for ids,_ in beams): break
                results.append(torch.tensor(max(beams,key=rank)[0],device=x.device))
            return nn.utils.rnn.pad_sequence(results,batch_first=True,padding_value=2)

        self.eval(); m=self.encode(x); y=torch.ones((x.size(0),1),dtype=torch.long,device=x.device)
        done=torch.zeros(x.size(0),dtype=torch.bool,device=x.device)
        for _ in range(63):
            logits=self.decode(m,y)[:,-1]; logits[:,[0,1,3]]=-float('inf')
            nxt=logits.argmax(-1); nxt[done]=2; done|=nxt.eq(2)
            y=torch.cat([y,nxt[:,None]],1)
            if done.all(): break
        return y

def main():
    p=argparse.ArgumentParser(); p.add_argument('mode',choices=['train','predict','evaluate'])
    p.add_argument('--train'); p.add_argument('--val'); p.add_argument('--data'); p.add_argument('--root',default='images')
    p.add_argument('--model',choices=['gru','transformer'],default='gru'); p.add_argument('--checkpoint',default='model.pt')
    p.add_argument('--output',default='predictions.json'); p.add_argument('--epochs',type=int,default=20)
    p.add_argument('--batch-size',type=int,default=32); p.add_argument('--seed',type=int,default=42)
    p.add_argument('--beam-size',type=int,default=1); p.add_argument('--length-penalty',type=float,default=.6)
    p.add_argument('--init-checkpoint'); p.add_argument('--unfreeze-blocks',type=int,choices=[0,1,2],default=0)
    p.add_argument('--encoder-lr',type=float,default=1e-5); p.add_argument('--decoder-lr',type=float,default=1e-4)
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
        initial=None
        if a.init_checkpoint:
            if Path(a.init_checkpoint).resolve()==Path(a.checkpoint).resolve(): raise ValueError('Use a new output checkpoint')
            initial=torch.load(a.init_checkpoint,map_location=device,weights_only=True)
            if initial['kind']!=a.model: raise ValueError('Model kind mismatch')
            vocab=initial['vocab']
        model=Captioner(len(vocab),a.model,not a.no_pretrained and initial is None).to(device)
        if initial: model.load_state_dict(initial['state'])
        model.configure_finetuning(a.unfreeze_blocks)
        visual=[p for p in model.cnn.parameters() if p.requires_grad]
        decoder=[p for name,p in model.named_parameters() if not name.startswith('cnn.') and p.requires_grad]
        opt=torch.optim.AdamW([{'params':decoder,'lr':a.decoder_lr},{'params':visual,'lr':a.encoder_lr}])
        Path(a.checkpoint+'.config.json').write_text(json.dumps(vars(a),indent=2))
        loaders=[DataLoader(Data(r,a.root,vocab),batch_size=a.batch_size,shuffle=i==0,collate_fn=collate) for i,r in enumerate([tr,va])]
        best=float('inf'); history=[]
        if initial:
            model.eval(); total=count=0
            with torch.no_grad():
                for x,y in loaders[1]:
                    x,y=x.to(device),y.to(device); target=y[:,1:]
                    total+=nn.functional.cross_entropy(model(x,y[:,:-1]).reshape(-1,len(vocab)),target.reshape(-1),ignore_index=0,reduction='sum').item()
                    count+=target.ne(0).sum().item()
            best=total/count
            torch.save({'state':model.state_dict(),'vocab':vocab,'kind':a.model,'seed':a.seed},a.checkpoint)
            print({'initial_val_loss':best},flush=True)
        for epoch in range(a.epochs):
            losses=[]
            for phase,loader in enumerate(loaders):
                model.train(phase==0); total=count=0
                for x,y in loader:
                    x,y=x.to(device),y.to(device)
                    with torch.set_grad_enabled(phase==0):
                        logits=model(x,y[:,:-1]); target=y[:,1:]
                        loss=nn.functional.cross_entropy(logits.reshape(-1,len(vocab)),target.reshape(-1),ignore_index=0,reduction='sum')
                        n=target.ne(0).sum().item()
                        if phase==0:
                            opt.zero_grad(); (loss/n).backward(); nn.utils.clip_grad_norm_(model.parameters(),1); opt.step()
                    total+=loss.item(); count+=n
                losses.append(total/count)
            history.append({'epoch':epoch+1,'train_loss':losses[0],'val_loss':losses[1]}); print(history[-1])
            if losses[1]<best:
                best=losses[1]; torch.save({'state':model.state_dict(),'vocab':vocab,'kind':a.model,'seed':a.seed},a.checkpoint)
            Path(a.checkpoint+'.history.json').write_text(json.dumps(history,indent=2))
    else:
        # Load only checkpoints produced by this project or other trusted sources.
        ck=torch.load(a.checkpoint,map_location=device,weights_only=True); vocab=ck['vocab']; inv={i:s for s,i in vocab.items()}
        model=Captioner(len(vocab),ck['kind']).to(device); model.load_state_dict(ck['state']); model.eval()
        rows=read(a.data); predictions=[]
        for r in rows:
            with Image.open(Path(a.root)/r['image']) as im: x=TRANSFORM(im.convert('RGB')).unsqueeze(0).to(device)
            ids=model.generate(x,a.beam_size,a.length_penalty)[0].tolist()[1:]; ids=ids[:ids.index(2)] if 2 in ids else ids
            predictions.append({'image':r['image'],'caption':' '.join(inv[i] for i in ids),'references':r['captions']})
        Path(a.output).write_text(json.dumps(predictions,ensure_ascii=False,indent=2),encoding='utf-8')
        if a.mode=='evaluate':
            from .metrics import evaluate
            scores=evaluate(predictions)
            scores.update(beam_size=a.beam_size,length_penalty=a.length_penalty)
            Path(a.output+'.metrics.json').write_text(json.dumps(scores,indent=2)); print(scores)

if __name__=='__main__': main()
