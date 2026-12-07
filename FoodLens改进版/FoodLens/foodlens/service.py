"""Single-image API for future UI, diet and evaluation modules."""
import argparse, json
import torch
from PIL import Image
from .core import Captioner, TRANSFORM, detok
from .interfaces import CaptionResult

class CaptionService:
    def __init__(self, checkpoint, device=None, beam_size=3, length_penalty=1.):
        self.beam_size=beam_size; self.length_penalty=length_penalty
        self.device=device or ('cuda' if torch.cuda.is_available() else 'cpu')
        ck=torch.load(checkpoint,map_location=self.device,weights_only=True)
        self.vocab=ck['vocab']; self.inv={i:s for s,i in self.vocab.items()}
        self.model=Captioner(len(self.vocab),ck['kind']).to(self.device)
        self.model.load_state_dict(ck['state'])
        if ck.get('tied'): self.model.tie_weights()
        self.model.eval()
    def predict(self, image):
        with Image.open(image) as im: x=TRANSFORM(im.convert('RGB'))[None].to(self.device)
        ids=self.model.generate(x,self.beam_size,self.length_penalty)[0].tolist()[1:]
        if 2 in ids: ids=ids[:ids.index(2)]
        return CaptionResult(str(image),detok([self.inv[i] for i in ids]),self.model.kind,ids)
    def run(self,image,diet=None,judge=None,references=None):
        result=self.predict(image); output={'caption':result.to_dict()}
        if diet is not None: output['diet']=diet.predict(str(image),result).to_dict()
        if judge is not None: output['evaluation']=judge.evaluate(str(image),result,references or [])
        return output

if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--checkpoint',required=True); p.add_argument('--image',required=True)
    a=p.parse_args(); print(json.dumps(CaptionService(a.checkpoint).run(a.image),ensure_ascii=False,indent=2))
