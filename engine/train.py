from teacher import *
import sys,random,math
from torch import nn
class Block(nn.Module):
 def __init__(self,w):
  super().__init__()
  self.q=nn.Linear(w,w);self.k=nn.Linear(w,w);self.v=nn.Linear(w,w)
  self.o=nn.Linear(w,w);self.n1=nn.LayerNorm(w,eps=1e-5)
  self.f1=nn.Linear(w,2*w);self.f2=nn.Linear(2*w,w);self.n2=nn.LayerNorm(w,eps=1e-5)
 def forward(self,x):
  def heads(x):return x.reshape(x.size(0),x.size(1),-1,64).transpose(1,2)
  y=F.scaled_dot_product_attention(*[heads(f(x)) for f in [self.q,self.k,self.v]])
  x=self.n1(x+self.o(y.transpose(1,2).reshape(x.shape)))
  return self.n2(x+self.f2(F.gelu(self.f1(x))))
def student(w,blocks):
 return nn.Sequential(nn.Linear(1024,w),nn.LayerNorm(w,eps=1e-5),*[Block(w) for _ in range(blocks)],nn.Linear(w,192))
def fit(depth=7,epochs=16,w=384,blocks=3,base_id=None):
 t.manual_seed(121);random.seed(121)
 train,test=t.load(lab/f'data/prefix{depth}.pt',weights_only=True,map_location='cuda')
 best=float("inf")
 model=student(w,blocks).cuda()
 print('params',sum(p.numel() for p in model.parameters()))
 opt=t.optim.AdamW(model.parameters(),lr=.0006,betas=(.9,.98),weight_decay=.03,fused=True)
 sched=t.optim.lr_scheduler.OneCycleLR(opt,max_lr=.00065,epochs=epochs,steps_per_epoch=len(train),pct_start=.06,cycle_momentum=False)
 @t.no_grad()
 def evaluate(batch):
  model.eval()
  with t.autocast('cuda',dtype=t.bfloat16):
   ref=t.cat([y.float()[0] for x,y in batch])
   pred=t.cat([model(x.float())[0].float() for x,y in batch])
  sim=F.cosine_similarity(pred,ref)
  return [round(a.item(),5) for a in (sim.mean(),sim.quantile(.05),F.mse_loss(pred,ref).sqrt(),pred.std(),ref.std())]
 start=time.time()
 for ep in range(epochs):
  random.shuffle(train)
  model.train()
  total=t.zeros((),device='cuda')
  for x,y in train:
   opt.zero_grad(set_to_none=True)
   with t.autocast('cuda',dtype=t.bfloat16):
    z=model(F.dropout(x.float(),p=.075)).float()
    loss=F.mse_loss(z,y.float())+.8*(1-F.cosine_similarity(z,y.float(),dim=-1)).mean()
   loss.backward()
   t.nn.utils.clip_grad_norm_(model.parameters(),1.0)
   opt.step()
   sched.step()
   total+=loss.detach()
  monitor=evaluate(test)
  score=monitor[2]
  print(ep+1,'seconds',round(time.time()-start,1),'loss',round(total.item()/len(train),5), 'monitor',monitor,flush=True)
  if score<best:
   best=score
   t.save(dict(depth=depth,width=w,blocks=blocks,base_id=base_id,state=model.state_dict()),lab/f'data/adapter{depth}.pt')
if __name__=='__main__':fit(*map(int,sys.argv[1:]))
