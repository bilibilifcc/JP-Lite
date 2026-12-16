"""Repack the fixed JP-Extra speech weights and the G_0-trained text bridge."""
from shared import initial, sha
from export import export
from base import lab
from pathlib import Path
from safetensors.torch import load_file
import torch, numpy as np, json, shutil, os

runtime = Path(__file__).resolve().parents[1] / 'runtime'
def packed(weight, a, i, k):
    if k:
        width = min(a,32)
        return weight.reshape(-1,width,i,k).permute(0,3,2,1).contiguous().half().numpy().ravel()
    return weight.float().numpy().ravel()

def main():
    torch.set_num_threads(4)
    ck = torch.load(lab/'data/adapter7.pt',map_location='cpu',weights_only=True)
    source_id = sha(initial())
    if ck.get('base_id') != source_id:
        raise ValueError("Text bridge and G_0 mismatch. Run shared.py first.")
    g = load_file(str(initial()))
    def acoustic(name,a,i,k):
        if name in {'style','emb_g.weight','enc_p.style_proj.weight','enc_p.style_proj.bias'}:
            v = torch.zeros(a,i*max(1,k))
        elif name+'_v' in g:
            v = torch._weight_norm(g[name+'_v'],g[name+'_g'],0)
        else:
            v = g[name]
        if name.startswith('dec.ups.') and name.endswith('.weight'):
            stride = [8,8,2,2,2][int(name.split('.')[2])]
            v = v.reshape(v.shape[0],v.shape[1],k,stride).flip(2).permute(3,1,0,2)
        if v.numel()!=a*i*max(k,1):
            raise ValueError(name)
        return packed(v,a,i,k)
    export(7,runtime,acoustic)
    abi = dict(format='JP-BASE-1', G0=source_id, bridge=sha(lab/'data/adapter7.pt'),
               model=sha(runtime/'model.bin'), index=sha(runtime/'index.txt'), vocab=sha(runtime/'vocab.txt'))
    (runtime/'base.json').write_text(json.dumps(abi,indent=2)+'\n',encoding='utf8')
    print(abi)

if __name__=='__main__':main()
