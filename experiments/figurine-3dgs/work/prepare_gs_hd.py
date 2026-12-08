from pathlib import Path
import sys, csv, zipfile
import cv2 as cv
import numpy as np
from scipy.spatial.transform import Rotation
from PIL import Image
work=Path('work/gs_hd')
work.mkdir(exist_ok=True)
raw=Path(sys.argv[1])
archive=zipfile.ZipFile('outputs/figurine-masks.zip')
old=set(archive.namelist())
params={1:(2892.1082704,1536,2040,.0081793925),2:(2897.7648589,2040,1536,-.0014620926),3:(2601.7995613,1536,2048,.0158748606),4:(2609.0604377,2048,1536,.0138234332)}
net=cv.dnn.readNetFromONNX('work/u2netp.onnx')
means=np.float32([.485,.456,.406])
std=np.float32([.229,.224,.225])
views=[]
for item in sorted(csv.DictReader(open('outputs/figurine-joint-poses.csv',encoding='utf-8-sig')),key=lambda a:a['image']):
    if item['registered']!='True':continue
    name=item['image']
    f,cx,cy,k1=params[int(item['camera_group'].split(':')[-1])]
    q=np.array([float(item['world_to_camera_q'+axis]) for axis in ('x','y','z','w')])
    r=Rotation.from_quat(q).as_matrix()
    c=[float(item['center_'+axis]) for axis in 'xyz']
    image=cv.cvtColor(cv.imdecode(np.fromfile(raw/name,dtype=np.uint8),cv.IMREAD_COLOR),cv.COLOR_BGR2RGB)
    mask_name=Path(name).stem+'_mask.png'
    if mask_name in old:
        mask=cv.imdecode(np.frombuffer(archive.read(mask_name),np.uint8),cv.IMREAD_GRAYSCALE)
    else:
        rgb=cv.resize(image,(320,320)).astype(np.float32)
        blob=np.ascontiguousarray(((rgb/max(rgb.max(),1)-means)/std).transpose(2,0,1)[None])
        net.setInput(blob)
        pred=net.forward(net.getUnconnectedOutLayersNames())[0].squeeze()
        pred=(pred-pred.min())/max(float(np.ptp(pred)),1e-6)
        mask=(cv.resize(pred,(image.shape[1],image.shape[0]))>=.48).astype(np.uint8)*255
    h,w=image.shape[:2]
    scale=960/max(w,h)
    dims=(round(w*scale),round(h*scale))
    fx,fy=f*dims[0]/w,f*dims[1]/h
    cx,cy=cx*dims[0]/w-.5,cy*dims[1]/h-.5
    K=np.array([[fx,0,cx],[0,fy,cy],[0,0,1]])
    maps=cv.initUndistortRectifyMap(K,np.array([k1,0,0,0]),None,K,dims,cv.CV_32FC1)
    rgb=cv.remap(cv.resize(image,dims,interpolation=cv.INTER_AREA),*maps,cv.INTER_LINEAR)
    matte=cv.remap(cv.resize(mask,dims,interpolation=cv.INTER_LINEAR),*maps,cv.INTER_LINEAR)
    views.append((rgb,matte,r,np.array(c),np.array([fx,fy,cx,cy])))
    print(len(views),name,flush=True)
np.savez(work/'cameras.npz',r=np.array([v[2] for v in views]),c=np.array([v[3] for v in views]),k=np.array([v[4] for v in views]))
for i,(rgb,mask,*_) in enumerate(views):
    np.savez(work/f'view{i:03d}.npz',rgb=rgb,mask=mask)
assert len(views)==119

