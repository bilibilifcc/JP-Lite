"""Train a role against frozen JP-Extra G_0 and the shared compact projection."""
import argparse
import json
import os
import random
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.io import wavfile
from safetensors.torch import load_file, save_file
from shared import sha, initial

home = Path(__file__).resolve().parents[1]
runtime = home/'runtime'

def read_labels(path):
    rows = []
    for no, line in enumerate((path/'esd.list').read_text(encoding='utf-8-sig').splitlines(), 1):
        fields = line.split('|')
        if len(fields)!=4 or any(not x.strip() for x in fields) or fields[2]!='JP':
            raise ValueError(f"Invalid JP label at line {no}")
        rel, speaker, _, text = fields
        rel = Path(rel.replace('\\','/'))
        if rel.is_absolute() or rel.drive or '..' in rel.parts or rel.suffix.lower()!='.wav':
            raise ValueError(f"Invalid clip path at line {no}")
        p = (path/'raw'/rel).resolve()
        if not p.is_relative_to((path/'raw').resolve()) or not p.is_file():
            raise ValueError(f"Missing or external audio at line {no}")
        rows.append((p, speaker, rel.parts[0] if len(rel.parts)>1 else 'Normal', text.strip()))
    if len(rows)<3 or len({x[1] for x in rows})!=1 or len({x[0] for x in rows})!=len(rows):
        raise ValueError('Use at least 3 unique WAV files from one speaker')
    return rows

def validate_base():
    abi=json.loads((runtime/'base.json').read_text())
    if (abi['format']!='JP-BASE-1' or sha(initial())!=abi['G0'] or
        any(sha(runtime/file)!=abi[key] for file,key in [('model.bin','model'),('index.txt','index'),('vocab.txt','vocab')])):
        raise ValueError('Incompatible G_0 or runtime')
    return abi

def compute(row,style_idx):
    from mel_processing import spectrogram_torch
    p,_,style,text=row
    rate,x=wavfile.read(p)
    if rate!=44100 or x.ndim!=1 or x.dtype!=np.int16 or not 22050<=len(x)<=44100*20:
        raise ValueError(f"Need mono PCM16 44.1kHz, 0.5 to 20s: {p.name}")
    if np.max(np.abs(x.astype(np.float32)))<50:
        raise ValueError(f"Silent clip: {p.name}")
    def run(exe, args, data):
        env=os.environ.copy()
        env.pop("EX_PET_LORA",None)
        r=subprocess.run([str(runtime/exe),*args],input=data,cwd=runtime,capture_output=True,env=env,timeout=60)
        if r.returncode:raise ValueError(f"{p.name}: {r.stderr.decode(errors='replace')[-350:]}")
        return r.stdout
    u=run('frontend.exe',[],text.encode())
    _,_,counts,phones,tones=[[int(n) for n in line.split()] for line in u.splitlines()]
    projected=np.frombuffer(run('voice.exe',['8','1','42','features'],u),'<f4').reshape(len(counts),192)
    repeats=2*np.array(counts)
    repeats[0]+=1
    z=torch.from_numpy(np.repeat(projected,repeats,axis=0).copy()).T.contiguous()
    def blank(a):
        v=torch.zeros(2*len(a)+1,dtype=torch.long)
        v[1::2]=torch.tensor(a)
        return v
    wav=torch.from_numpy(x.astype(np.float32)/32768).unsqueeze(0)
    spec=spectrogram_torch(wav,2048,44100,512,2048,center=False)
    if spec.shape[-1]<z.shape[-1]:raise ValueError(f"Too many phones for duration: {p.name}")
    style_vec=torch.zeros(256)
    style_vec[style_idx[style]]=1
    return [v.unsqueeze(0) for v in (blank(phones),blank(tones),blank([1]*len(phones)),z,style_vec)]+[spec]

class LowRank(nn.Module):
    def __init__(self,weight,rank):
        super().__init__()
        self.A=nn.Parameter(torch.empty(rank,weight[0].numel()))
        nn.init.kaiming_uniform_(self.A,a=5**.5)
        self.B=nn.Parameter(torch.zeros(weight.size(0),rank))
    def forward(self,w):
        return w+(self.B@self.A).reshape_as(w)

def init_model(rank):
    from style_bert_vits2.models.models_jp_extra import SynthesizerTrn, SYMBOLS
    cfg=json.loads((initial().parents[1]/'configs/config_jp_extra.json').read_text(encoding='utf8'))
    model=SynthesizerTrn(len(SYMBOLS),1025,32,n_speakers=1,**cfg['model'])
    missing,extra=model.load_state_dict(load_file(str(initial())),strict=False)
    if extra or set(missing)!={'emb_g.weight','enc_p.style_proj.weight','enc_p.style_proj.bias'}:
        raise ValueError(f'Unexpected initial checkpoint: {missing} {extra}')
    model.requires_grad_(False)
    model.enc_p.bert_proj=nn.Identity() # Precomputed 192-channel output of the compact bridge.
    model.emb_g.requires_grad_(True)
    model.enc_p.style_proj.requires_grad_(True)
    model.use_noise_scaled_mas=False
    layers={}
    for name,m in list(model.named_modules()):
        if not isinstance(m,nn.Conv1d) or m.groups!=1 or m.stride!=(1,):continue
        if not name.startswith(('enc_p.','flow.','dp.','dec.conv_pre','dec.cond','sdp.cond','sdp.pre')):continue
        if m.out_channels%32 or m.in_channels%16:continue
        if hasattr(m,'weight_g'):
            nn.utils.remove_weight_norm(m)
            m.requires_grad_(False)
        lora=LowRank(m.weight,rank)
        nn.utils.parametrize.register_parametrization(m,'weight',lora)
        layers[name]=lora
    return model,layers

def loss_on(net,sample,device):
    from mel_processing import spec_to_mel_torch,mel_spectrogram_torch
    from style_bert_vits2.models import commons
    x,tone,lang,bert,style,spec=[v.to(device) for v in sample]
    length=lambda z:torch.tensor([z.size(-1)],device=device)
    audio,dur,_,part,_,mask,latent,_,_=net(x,length(x),spec,length(spec),torch.zeros(1,dtype=torch.long,device=device),tone,lang,bert,style)
    _,zp,mp,lp,_,lq=latent
    kl=((lp-lq-0.5+0.5*(zp-mp).square()*torch.exp(-2*lp))*mask).sum()/mask.sum()
    ref=commons.slice_segments(spec_to_mel_torch(spec,2048,128,44100,0,None),part,32)
    mel=mel_spectrogram_torch(audio[:,0],2048,128,44100,512,2048,0,None)
    return dur.sum()+kl+45*F.l1_loss(mel,ref)

def save_role(folder,net,layers,abi,styles,step,speaker,style):
    tensors={}
    for name,layer in layers.items():
        tensors[name+'.A']=layer.A.detach().cpu().contiguous()
        tensors[name+'.B']=layer.B.detach().cpu().contiguous()
    tensors['speaker']=net.emb_g.weight.detach().cpu().flatten()
    proj=net.enc_p.style_proj
    tensors['style_bias']=(proj.bias+proj.weight[:,styles[style]]).detach().cpu().contiguous()
    meta={'format':'JP-LORA-1','model':abi['model'],'index':abi['index'],'vocab':abi['vocab'],
          'speaker':speaker,'style':style,'steps':str(step),'rank':str(next(iter(layers.values())).A.size(0))}
    dest=folder/'voice.safetensors'
    tmp=folder/'voice.tmp'
    save_file(tensors,str(tmp),metadata=meta)
    tmp.replace(dest)

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('dataset',type=Path)
    parser.add_argument('output',type=Path)
    parser.add_argument('--steps',type=int,default=500)
    parser.add_argument('--rank',type=int,choices=[2,4,8,16],default=4)
    parser.add_argument('--style',help='Select one style for inference, default most frequent')
    parser.add_argument('--device',default='cuda')
    args=parser.parse_args()
    if args.steps<1:parser.error('steps must be positive')
    data=args.dataset.resolve()
    folder=args.output.resolve()
    rows=read_labels(data)
    if folder.exists():raise FileExistsError(f'Choose a new output directory: {folder}')
    abi=validate_base()
    sys.path.insert(0,str(initial().parents[1]))
    torch.manual_seed(1425)
    torch.set_num_threads(3)
    rng=random.Random(1425)
    rng.shuffle(rows)
    hold=max(1,min(5,len(rows)//10))
    valid,train=rows[:hold],rows[hold:]
    counts=Counter(row[2] for row in train)
    styles={key:i for i,key in enumerate(sorted(counts))}
    style=args.style or counts.most_common(1)[0][0]
    if len(styles)>256 or style not in styles:raise ValueError('Invalid style selection')
    for i,row in enumerate(valid):
        if row[2] not in styles:
            train.append(row)
            styles[row[2]]=len(styles)
            valid[i]=None
    valid=[row for row in valid if row]
    if not valid or len(styles)>256:raise ValueError('Insufficient samples for validation. Add examples of repeated styles.')
    net,layers=init_model(args.rank)
    net.to(args.device)
    params=[p for p in net.parameters() if p.requires_grad]
    optim=torch.optim.AdamW(params,lr=0.00035,betas=(.8,.99))
    folder.mkdir(parents=True)
    report=dict(rank=args.rank,train=[p[0].name for p in train],validation=[p[0].name for p in valid],
                trainable=sum(p.numel() for p in params),layers=len(layers),style=style)
    (folder/'run.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf8')
    print('training',len(train),'validation',len(valid),'layers',len(layers),'trainable',report['trainable'],flush=True)
    examples=[compute(row,styles) for row in train]
    held=[compute(row,styles) for row in valid]
    start=time.time()
    best=float('inf')
    for step in range(1,args.steps+1):
        if (step-1)%len(examples)==0:rng.shuffle(examples)
        net.train()
        optim.zero_grad(set_to_none=True)
        loss=loss_on(net,examples[(step-1)%len(examples)],args.device)
        loss.backward()
        grad=nn.utils.clip_grad_norm_(params,10,error_if_nonfinite=True)
        optim.step()
        if step==1 or step%25==0 or step==args.steps:
            net.eval()
            with torch.no_grad(),torch.random.fork_rng():
                torch.manual_seed(181)
                score=float(torch.stack([loss_on(net,x,args.device) for x in held]).mean())
            if not np.isfinite(score):raise ValueError("Non-finite validation loss")
            if score<best:
                save_role(folder,net,layers,abi,styles,step,rows[0][1],style)
                best=score
            print(step,'loss %.3f val %.3f best %.3f grad %.3f time %.2fs'%(loss.item(),score,best,grad.item(),time.time()-start),flush=True)
if __name__=='__main__':main()
