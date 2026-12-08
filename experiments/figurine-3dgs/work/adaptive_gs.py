from pathlib import Path
import time
import numpy as np
import torch as t
from train_gs_hd import get_view,render as dc_render,TRAIN_BG,D
from train_gs_hd import render
out=Path('work/gs_hd')
def basis(d):
    x,y,z=d.unbind(-1)
    return t.stack((-.4886025119*y,.4886025119*z,-.4886025119*x,
      1.09254843*x*y,-1.09254843*y*z,.315391565*(2*z*z-x*x-y*y),
      -1.09254843*x*z,.546274215*(x*x-y*y)),dim=-1)
def view_render(v,r,c,k,h,w,bg,rad,degree=2):
    xyz,s,q,a,rgb,sh=v
    d=t.nn.functional.normalize(xyz-c,dim=-1)
    b=basis(d)
    n=3 if degree==1 else 8
    color=(rgb.sigmoid()+(sh[:,:,:n]*b[:,None,:n]).sum(2)).clamp(.002,.998)
    return render((xyz,s,q,a,t.logit(color)),r,c,k,h,w,bg,rad=rad)
def measure(v,r,c,k,ref=False):
    results=[]
    with t.no_grad():
        for i in (11,35,64,85,108):
            target,mask=get_view(i,1.)
            h,w=mask.shape
            if ref: pred,_=dc_render(v,r[i],c[i],k[i],h,w,TRAIN_BG,rad=9)
            else: pred,_=view_render(v,r[i],c[i],k[i],h,w,TRAIN_BG,rad=9)
            err=((pred-target).square().sum(2)*mask).sum()/(3*mask.sum())
            results.append(float(-10*t.log10(err)))
    return results
def setup(data):
    v=tuple(t.nn.Parameter(x) for x in data)
    lr=[.00019,.0017,.002,.004,.009,.008]
    opt=t.optim.Adam([{'params':[v0],'lr':r} for v0,r in zip(v,lr)])
    return v,opt
def density(v,acc,seen,limit):
    from train_gs_hd import rot
    p,s,q,o,rgb,sh=(x.detach() for x in v)
    viable=o.sigmoid()>.021
    ids=t.where(viable&(seen>=4))[0]
    add=min(limit-int(viable.sum()),len(ids),8000)
    if add<=0:return setup((p[viable],s[viable],q[viable],o[viable],rgb[viable],sh[viable]))
    score=acc[ids]/seen[ids].clamp_min(1)
    chosen=ids[t.topk(score,add).indices]
    viable[chosen]=False
    row=t.arange(add,device=D)
    axis=s[chosen].argmax(1)
    delta=rot(q[chosen])[row,:,axis]*s[chosen][row,axis].exp()[:,None]*.42
    child=s[chosen]-.10
    child[row,axis]-=.24
    alpha=(1-(1-o[chosen].sigmoid()).sqrt()).clamp(.005,.97).logit()
    params=[t.cat((p[viable],p[chosen]+delta,p[chosen]-delta))]
    for old,new in ((s,child),(q,q[chosen]),(o,alpha),(rgb,rgb[chosen]),(sh,sh[chosen])):
        params.append(t.cat((old[viable],new,new)))
    return setup(params)
def run(steps=1450):
    t.manual_seed(19)
    rng=np.random.default_rng(19)
    d=np.load(out/'cameras.npz')
    r,c,k=[t.tensor(d[x],device=D,dtype=t.float32) for x in ('r','c','k')]
    ref=tuple(x.to(D) for x in t.load(out/'trained.pt',weights_only=True))
    print('baseline',measure(ref,r,c,k,True),flush=True)
    sh=t.zeros((len(ref[0]),3,8),device=D)
    v,opt=setup((*ref,sh))
    scores=t.zeros(len(v[0]),device=D)
    counts=t.zeros_like(scores)
    ids=[i for i in range(len(r)) if i not in (11,35,64,85,108)]
    slots={}
    start=time.time()
    best=-1
    for j in range(steps):
        i=int(rng.choice(ids))
        if i not in slots:slots[i]=get_view(i,1.)
        target,mask=slots[i]
        h,w=mask.shape
        bg=TRAIN_BG if j%4 else t.rand(3,device=D)*.37
        tgt=target*mask[...,None]+bg*(1-mask[...,None])
        p,mat=view_render(v,r[i],c[i],k[i],h,w,bg,6,degree=1 if j<220 else 2)
        loss=(((p-tgt).abs().mean(2))*(.35+.65*mask)).mean()+.035*(mat-mask).abs().mean()+.0005*v[-1].square().mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        with t.no_grad():
            g=v[0].grad.norm(dim=1)
            scores+=g
            counts+=(g>0)
        t.nn.utils.clip_grad_norm_(v,5.)
        opt.step()
        with t.no_grad():
            v[1].clamp_(-7,-2.35)
            v[3].clamp_(-8,5)
            v[-1].clamp_(-.8,.8)
        if j in (249,499,749):
            v,opt=density(v,scores,counts,85000)
            scores=t.zeros(len(v[0]),device=D)
            counts=t.zeros_like(scores)
            print('density',j+1,len(v[0]),flush=True)
        if j%100==0:
            print(j+1,float(loss),round(time.time()-start),flush=True)
        if j in (239,489,739,989,1199,1449) or j == steps - 1:
            scores_eval=measure(v,r,c,k)
            print('heldout',j+1,scores_eval,flush=True)
            if np.mean(scores_eval)>best:
                best=float(np.mean(scores_eval))
                t.save(tuple(x.detach().cpu() for x in v),out/'adaptive.pt')
                print('best',j+1,best,flush=True)
if __name__ == '__main__':
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument('--steps', type=int, default=1450)
    args = parser.parse_args()
    if args.steps < 1:
        parser.error('--steps must be positive')
    run(args.steps)
