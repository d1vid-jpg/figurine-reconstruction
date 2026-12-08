import base64, io, json, sys, math
from pathlib import Path
import torch
import numpy as np
from PIL import Image
from train_gs_hd import root,D,get_view,TRAIN_BG
from adaptive_gs import view_render as render
dest=Path('outputs')
mode=sys.argv[1]
v=tuple(x.to(D) for x in torch.load(root/'adaptive.pt',weights_only=True))
coords=v[0].cpu().numpy()
active=(v[3].sigmoid()>.025).cpu().numpy()
coords=coords[active]
cdata=np.load(root/'cameras.npz')
def tensor(a):return torch.as_tensor(a,device=D,dtype=torch.float32)
v=tuple(x[active] for x in v)
def grab(r,c,k,size,bg):
    with torch.no_grad():
        color,alpha=render(v,tensor(r),tensor(c),tensor(k),size,size,tensor(bg),rad=10)
        return np.uint8(color.clamp(0,1).cpu().numpy()*255+.5)
bg=[.078,.098,.137]
front=-cdata['r'][0,2]
up=-cdata['r'][0,1]
right=np.cross(up,front)
lo,hi=np.percentile(coords,[1,99],axis=0)
center=(hi+lo)/2
radius=np.linalg.norm(hi-lo)*1.5
def norm(x):return x/np.linalg.norm(x)
def render_angle(angle,elev,size):
    a,e=map(math.radians,(angle,elev))
    d=norm((front*math.cos(a)-right*math.sin(a))*math.cos(e)+up*math.sin(e))
    cam=center+d*radius
    z=-d
    x=norm(np.cross(z,up))
    y=np.cross(z,x)
    r=np.stack((x,y,z))
    f=size*1.44
    return Image.fromarray(grab(r,cam,[f,f,size/2,size/2],size,bg))
if mode=='test':
    render_angle(0,0,640).save(root/'test-adaptive.jpg',quality=93)
    sys.exit()
payload=np.column_stack((coords,np.zeros_like(coords),(v[4].sigmoid().cpu().numpy()-.5)/.28209479177387814,v[5].cpu().numpy().reshape(len(coords),24),v[3].cpu().numpy(),v[1].cpu().numpy(),torch.nn.functional.normalize(v[2],dim=-1).cpu().numpy())).astype('<f4')
names=['x','y','z','nx','ny','nz','f_dc_0','f_dc_1','f_dc_2',*[f'f_rest_{i}' for i in range(24)],'opacity','scale_0','scale_1','scale_2','rot_0','rot_1','rot_2','rot_3']
with (dest/'figurine-3dgs-adaptive.ply').open('wb') as f:
    f.write(('ply\nformat binary_little_endian 1.0\nelement vertex '+str(len(payload))+'\n'+''.join('property float '+n+'\n' for n in names)+'end_header\n').encode())
    payload.tofile(f)
nframes=96
frames=[]
for e in (0,19):
    seq=[]
    for i in range(nframes):
        img=render_angle(i*360/nframes,e,800)
        if i==0 and e==0:img.save(dest/'figurine-3dgs-adaptive-preview.jpg',quality=95)
        with io.BytesIO() as b:
            img.save(b,format='WEBP',quality=87,method=4)
            seq.append(base64.b64encode(b.getvalue()).decode())
    frames.append(seq)
    print('rendered elevation',e,flush=True)
html=Path('work/gs_view_template.html').read_text(encoding='utf-8-sig')
(dest/'figurine-3dgs-adaptive-viewer.html').write_text(html.replace('__MAX__',str(nframes-1)).replace('__FRAMES__',json.dumps(frames,separators=(',',':'))),encoding='utf-8')
print(len(payload),'Gaussians',flush=True)



