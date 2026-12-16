from teacher import *
from quant import quant
import sys,shutil,json
from collections import Counter
def export(depth=7,dirname='out',acoustic=None):
 ck=t.load(lab/f'data/adapter{depth}.pt',map_location='cpu',weights_only=True)
 folder=lab/dirname
 folder.mkdir(exist_ok=True,parents=True)
 sizes=Counter();params=Counter()
 with open(folder/'model.bin','wb') as out, open(folder/'index.txt','w',encoding='ascii') as idx:
  print('EXPET_Q4V1',depth,ck['blocks'],file=idx)
  def save(s,v,a,i,k,q,kind):
   pos=out.tell()
   print(s,pos,a,i,k,q,file=idx)
   out.write(v)
   sizes[kind]+=len(v)
   params[kind]+=a*i*max(k,1)
  for s,(off,a,i,k) in index.items():
   if s.startswith('encoder.layer.') and int(s.split('.')[2])>=depth:continue
   if s.startswith('enc_p.bert_proj.'):continue
   p=s.startswith(('encoder.','embeddings.'))
   x=arr(s) if p or acoustic is None else acoustic(s,a,i,k)
   fmt=4 if p and x.size>=512*1024 else 0
   if fmt:
    _,scale,codes=quant(s,t.tensor(x,device='cuda',dtype=t.float32))
    v=t.cat([scale.view(t.uint8),codes],dim=1).cpu().numpy().tobytes()
   else:v=x.tobytes()
   save(s,v,a,i,k,fmt,'positions' if s.endswith('.position') else 'prefix' if p else 'acoustic')
  for key,x in ck['state'].items():
   s='adapter.'+key
   a=x.size(0)
   if x.ndim==2:
    i=x.size(1)
    v=x.reshape(a//32,32,i).transpose(1,2).contiguous().numpy().astype('<f2').tobytes()
    save(s,v,a,i,1,0,'adapter')
   else:save(s,x.numpy().astype('<f4').tobytes(),a,1,0,0,'adapter')
 for f in ['vocab.txt','LICENSE']:shutil.copyfile(orig/f,folder/f)
 meta=dict(bytes=dict(sizes),values=dict(params),total_bytes=sum(sizes.values()),values_including_position_tables=sum(params.values()),values_excluding_position_tables=sum(params.values())-params['positions'])
 print(meta)
 (folder/'size.json').write_text(json.dumps(meta,indent=2))
if __name__=='__main__':export(int(sys.argv[1]),sys.argv[2])
