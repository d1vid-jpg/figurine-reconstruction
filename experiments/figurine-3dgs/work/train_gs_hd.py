from pathlib import Path
import sys,time
import numpy as np
import torch
from scipy.spatial import cKDTree
from PIL import Image
D='cuda'
root=Path('work/gs_hd')
TRAIN_BG=torch.tensor([.11,.13,.17],device=D)
def get_cloud():
    dt=np.dtype([('p','<f4',(3,)),('c','u1',(3,))])
    with open('outputs/figurine-joint-dense.ply','rb') as f:
        for _ in range(100):
            if f.readline().strip()==b'end_header':break
        else: raise ValueError('PLY header')
        data=np.fromfile(f,dtype=dt)
    points=data['p']
    extent=np.linalg.norm(np.quantile(points,.95,axis=0)-np.quantile(points,.05,axis=0))
    cells=np.floor((points-points.min(axis=0))/(extent/150)).astype(np.int32)
    _,idx=np.unique(cells,axis=0,return_index=True)
    rng=np.random.default_rng(207)
    if len(idx)>54000:idx=rng.choice(idx,54000,replace=False)
    xyz=points[idx].copy()
    colors=data['c'][idx].copy()
    near=cKDTree(xyz).query(xyz,k=4,workers=6)[0][:,-1]
    return xyz,colors,np.clip(near*.63,.003,.05)
def rot(q):
    w,x,y,z=torch.nn.functional.normalize(q,dim=-1).unbind(-1)
    return torch.stack((1-2*(y*y+z*z),2*(x*y-z*w),2*(x*z+y*w),2*(x*y+z*w),1-2*(x*x+z*z),2*(y*z-x*w),2*(x*z-y*w),2*(y*z+x*w),1-2*(x*x+y*y)),dim=-1).reshape(-1,3,3)
def render(v,r,c,k,h,w,bg,rad=5):
    pos,logscale,quat,opacity,color=v
    xyz=(pos-c)@r.T
    xx,yy,zz=xyz.unbind(-1)
    fx,fy,cx,cy=k
    z=zz.clamp_min(.1)
    px=fx*xx/z+cx
    py=fy*yy/z+cy
    keep=(zz>.12)&(px>-rad)&(px<w+rad)&(py>-rad)&(py<h+rad)
    idx=keep.nonzero().flatten()
    if not len(idx):return bg.expand(h,w,3),torch.zeros(h,w,device=D)
    px,py,z,xx,yy=[x[idx] for x in (px,py,z,xx,yy)]
    a=r@rot(quat[idx])*logscale[idx].exp()[:,None,:]
    jx=fx/z
    jy=fy/z
    vx=jx[:,None]*(a[:,0]-xx[:,None]/z[:,None]*a[:,2])
    vy=jy[:,None]*(a[:,1]-yy[:,None]/z[:,None]*a[:,2])
    floor=.32
    xx=(vx*vx).sum(1)+floor
    yy=(vy*vy).sum(1)+floor
    xy=(vx*vy).sum(1)
    det=(xx*yy-xy.square()).clamp_min(1e-5)
    off=torch.arange(-rad,rad+1,device=D)
    dy,dx=torch.meshgrid(off,off,indexing='ij')
    sx=px.round().long()[:,None]+dx.flatten()
    sy=py.round().long()[:,None]+dy.flatten()
    xp=sx-px[:,None]
    yp=sy-py[:,None]
    dd=(yy[:,None]*xp.square()+xx[:,None]*yp.square()-2*xy[:,None]*xp*yp)/det[:,None]
    vis=(dd.detach()<8.0)&(sx>=0)&(sx<w)&(sy>=0)&(sy<h)
    ii,jj=vis.nonzero(as_tuple=True)
    pixels=(sy[ii,jj]*w+sx[ii,jj])
    rank=torch.argsort(torch.argsort(z.detach()))
    order=torch.argsort(pixels*len(idx)+rank[ii])
    ii,jj,pixels=ii[order],jj[order],pixels[order]
    alpha=(opacity[idx[ii]].sigmoid()*torch.exp(-.5*dd[ii,jj])).clamp(max=.98)
    a64=torch.log1p(-alpha.double())
    cum=torch.cumsum(a64,dim=0)-a64
    boundary=torch.ones(len(pixels),dtype=torch.bool,device=D)
    boundary[1:]=pixels[1:]!=pixels[:-1]
    ids=torch.arange(len(pixels),device=D)
    first=torch.cummax(torch.where(boundary,ids,0),dim=0).values
    weight=alpha*torch.exp(cum-cum[first]).float()
    image=torch.zeros((h*w,3),device=D)
    image.index_add_(0,pixels,weight[:,None]*color[idx[ii]].sigmoid())
    matte=torch.zeros(h*w,device=D)
    matte.index_add_(0,pixels,weight)
    return (image+(1-matte[:,None])*bg).reshape(h,w,3),matte.reshape(h,w)
def get_view(i,scale):
    raw=np.load(root/f'view{i:03d}.npz')
    rgb=torch.as_tensor(raw['rgb'],device=D).float()/255
    mask=torch.as_tensor(raw['mask'],device=D).float()/255
    if scale!=1:
        rgb=torch.nn.functional.interpolate(rgb.permute(2,0,1)[None],scale_factor=scale,mode='area')[0].permute(1,2,0)
        mask=torch.nn.functional.interpolate(mask[None,None],size=rgb.shape[:2],mode='area')[0,0]
    return rgb,mask
def train(steps):
    torch.manual_seed(207)
    rng=np.random.default_rng(207)
    data=np.load(root/'cameras.npz')
    r,c,k=[torch.as_tensor(data[key],device=D,dtype=torch.float32) for key in ('r','c','k')]
    xyz,colors,near=get_cloud()
    pos=torch.tensor(xyz,device=D)
    size=torch.tensor(np.log(near),device=D,dtype=torch.float32)[:,None].repeat(1,3)
    q=torch.zeros((len(xyz),4),device=D)
    q[:,0]=1
    o=torch.full((len(xyz),),-.25,device=D)
    rgb=torch.logit(torch.tensor(colors,device=D).float().clamp(3,252)/255)
    pos,size,q,o,rgb=(x.to(D) for x in torch.load(Path('work/gs/trained.pt'),weights_only=True))
    active=o.sigmoid()>.035
    pos,size,q,o,rgb=[x[active] for x in (pos,size,q,o,rgb)]
    score=size.exp().amax(1)*o.sigmoid().sqrt()
    split=torch.topk(score,min(27000,len(score))).indices
    keep=torch.ones(len(pos),device=D,dtype=torch.bool)
    keep[split]=False
    largest=size[split].argmax(1)
    row=torch.arange(len(split),device=D)
    direction=rot(q[split])[row,:,largest]
    offset=direction*size[split][row,largest].exp()[:,None]*.53
    child_size=size[split]-.20
    child_size[row,largest]-=.24
    child_alpha=(1-(1-o[split].sigmoid()).sqrt()).clamp(.005,.97)
    child_o=torch.logit(child_alpha)
    merged=[torch.cat((pos[keep],pos[split]+offset,pos[split]-offset))]
    for old,child in ((size,child_size),(q,q[split]),(o,child_o),(rgb,rgb[split])):
        merged.append(torch.cat((old[keep],child,child)))
    v=tuple(torch.nn.Parameter(x) for x in merged)
    opt=torch.optim.Adam([{'params':[x],'lr':lr} for x,lr in zip(v,[.00038,.0035,.004,.006,.014])])
    hold=[11,35,64,85,108]
    train_index=[i for i in range(len(r)) if i not in hold]
    low={}
    print('Gaussians:',len(v[0]),flush=True)
    start=time.time()
    for step in range(steps):
        i=int(rng.choice(train_index))
        scale=1.
        target,mask=low[i] if scale!=1 else get_view(i,1.)
        h,w=mask.shape
        kk=k[i].clone()*scale
        kk[2:]+=(scale-1)*.5
        bg=TRAIN_BG if step%3 else torch.rand(3,device=D)*.42
        tgt=target*mask[...,None]+bg*(1-mask[...,None])
        pred,mat=render(v,r[i],c[i],kk,h,w,bg,rad=7)
        weight=.37+.63*mask
        loss=((pred-tgt).abs().mean(2)*weight).mean()+.045*(mat-mask).abs().mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(v,5.)
        opt.step()
        with torch.no_grad():
            v[1].clamp_(-6.4,-2.35)
            v[3].clamp_(-8,5)
        if step%100==0 or step+1==steps:
            print(step+1,round(loss.item(),5),'seconds',round(time.time()-start),flush=True)
        if (step+1)%300==0 or step+1==steps:
            torch.save(tuple(x.detach().cpu() for x in v),root/'trained.pt')
    with torch.no_grad():
        scores=[]
        for i in hold:
            target,mask=get_view(i,1.)
            h,w=mask.shape
            pred,_=render(v,r[i],c[i],k[i],h,w,TRAIN_BG,rad=7)
            err=((pred-target).square().sum(2)*mask).sum()/(3*mask.sum())
            scores.append(float(-10*torch.log10(err)))
        print('Held-out foreground PSNR:',scores,flush=True)

if __name__=='__main__':train(int(sys.argv[1]))


