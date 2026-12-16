from teacher import *
from corpus import generate
import sys
@t.no_grad()
def main(n,depth,projection=None):
 teacher=Model()
 if projection is not None:
  for key in ['enc_p.bert_proj.weight','enc_p.bert_proj.bias']:
   teacher.w[key]=projection[key].reshape_as(teacher.w[key]).to(device='cuda',dtype=t.float16)
 student=Model('q',depth)
 testset=[list(map(int,(lab/f'data/u{i:02}.txt').read_bytes().splitlines()[1].split())) for i in range(len(cases))]
 samples=generate(n)
 (lab/'data/train.txt').write_text('\n'.join(samples)+'\n',encoding='utf8')
 groups={}
 for ids in samples.values():groups.setdefault(len(ids),[]).append(ids)
 print('train examples',n,'tokens',sum(map(len,samples.values())),'vocab',len({k for x in samples.values() for k in x}),flush=True)
 def run(ids):
  ids=t.tensor(ids,device='cuda')
  y=teacher.target(next(teacher.run(ids,[22])))
  x=next(student.run(ids,[depth]))
  assert t.isfinite(y).all() and t.isfinite(x).all()
  return x.cpu(),y.cpu()
 test=[run([ids]) for ids in testset]
 train=[]
 start=time.time()
 for l in sorted(groups,key=lambda z:-len(groups[z])):
  g=groups[l]
  for i in range(0,len(g),96):
   train.append(run(g[i:i+96]))
  if l%5==0:print(l,len(train),round(time.time()-start,2),flush=True)
 t.save((train,test),lab/f'data/prefix{depth}.pt')
 print('done',time.time()-start)
if __name__=='__main__':main(int(sys.argv[1]),int(sys.argv[2]))
