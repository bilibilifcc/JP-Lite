from base import *
import torch as t, torch.nn.functional as F
t.backends.cuda.matmul.allow_tf32=True
t.set_num_threads(3)
class Model:
 def __init__(self,mode='fp16',upto=22):
  self.w={}
  for s,(o,a,i,k) in index.items():
   if s.startswith('encoder.layer.') and int(s.split('.')[2])>=upto:continue
   if not s.startswith(('encoder.','embeddings.','enc_p.bert_proj.')):continue
   x=t.tensor(arr(s),device='cuda',dtype=t.float32)
   if mode=='q' and x.numel()>=512*1024:
    from quant import quant
    x=quant(s,x)[0]
   if k:
    x=x.view(a//32,k*i,32).transpose(1,2).reshape(a,k*i)
   elif i>1:x=x.reshape(a,i)
   self.w[s]=x.half()
 def norm(self,x,k):
  return F.layer_norm(x,(1024,),self.w[k+'.weight'],self.w[k+'.bias'],1e-7)
 def linear(self,x,k):
  return F.linear(x,self.w[k+'.weight'],self.w[k+'.bias'])
 def run(self,ids,stages,mask=None):
  B,N=ids.shape
  x=self.norm(self.w['embeddings.word_embeddings.weight'][ids],'embeddings.LayerNorm')
  c=F.gelu(self.linear(t.cat([F.pad(x,(0,0,1,1))[:,i:i+N] for i in range(3)],-1),'encoder.conv.conv'))
  idx=t.arange(N,device='cuda')
  dist=idx[:,None]-idx[None,:]
  rows=256+t.arange(1-N,N,device='cuda')
  assert N<=129
  def heads(x):
   return x.view(-1,x.shape[-2],16,64).transpose(1,2)
  pos=(dist+N-1)[None,None].expand(B,16,-1,-1)
  neg=(N-1-dist)[None,None].expand_as(pos)
  if 0 in stages:yield x
  for n in range(max(stages)):
   root='encoder.layer.'+str(n)
   p=root+'.attention.self.'
   q,k,v=[heads(self.linear(x,p+key+'_proj')) for key in ('query','key','value')]
   def relative(z,key,indices):
    return (z@heads(self.w[p+key+'_proj.position'][rows]).transpose(-1,-2)).gather(-1,indices)
   logits=(q@k.transpose(-1,-2)+relative(q,'key',pos)+relative(k,'query',neg).transpose(-1,-2))*(192**-.5)
   if mask is not None:logits.masked_fill_(~mask[:,None,None,:],-1e4)
   y=(logits.softmax(-1)@v).transpose(1,2).reshape(B,N,1024)
   x=self.norm(x+self.linear(y,root+'.attention.output.dense'),root+'.attention.output.LayerNorm')
   x=self.norm(x+self.linear(F.gelu(self.linear(x,root+'.intermediate.dense')),root+'.output.dense'),root+'.output.LayerNorm')
   if not n:x=self.norm(x+c,'encoder.conv.LayerNorm')
   if n+1 in stages:yield x
 def target(self,h):
  return self.linear(h,'enc_p.bert_proj')
if __name__=='__main__':
 m=Model()
 batches=[]
 for i in range(len(cases)):
  token=t.tensor([list(map(int,(lab/f'data/u{i:02}.txt').read_bytes().splitlines()[1].split()))],device='cuda')
  batches.append(t.stack([m.target(x).float().squeeze(0) for x in m.run(token,range(23))],0))
 z=t.cat(batches,dim=1)
 print('stats',z[-1].mean().item(),z[-1].std().item(),z[-1].std(0).mean().item(),z[-1].abs().max().item())
 for i,h in enumerate(z):
  print(i,*(round(x.item(),4) for x in [h.std(),F.cosine_similarity(h,z[-1]).mean(),F.mse_loss(h,z[-1]).sqrt()]))
 print('other weights',[(s,arr(s).std()) for s in ['enc_p.emb.weight','enc_p.tone_emb.weight','enc_p.language_emb.weight','enc_p.bert_proj.weight']])
