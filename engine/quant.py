import torch as t
# Signed nibbles, one least squares FP16 scale per group of 64 consecutive packed values.
def quant(name,x):
 a=x.reshape(-1,64)
 s=a.abs().amax(1,keepdim=True).clamp_min(1e-6)/7.45
 for _ in range(3):
  q=(a/s).round().clamp(-8,7)
  s=((a*q).sum(1,keepdim=True)/q.square().sum(1,keepdim=True).clamp_min(1)).clamp_min(1e-7)
 s=s.half()
 q=(a/s).round().clamp(-8,7)
 y=(q*s).half().reshape(x.shape)
 q=(q+8).byte()
 return y,s,(q[:,0::2]|(q[:,1::2]<<4))
