from pathlib import Path
import sys
import numpy as np
import pandas as pd
from PIL import Image,ImageOps
from sklearn.metrics import average_precision_score as ap
from ultralytics import YOLO
sys.path.insert(0,'tools')
import person_vote as v
r=v.R;r.WORK=r.ROOT/'outputs/redetect_strong';out=Path('outputs/pose_three_views')
model=YOLO('weights/yolo11x-pose.pt')
members=['base','s1','s2','base_flip','s1_flip','s2_flip']
for split in ['train','test']:
 t=r.load(split+'.csv').query("class_name!='table'").copy();t['day']=t.frame_id.map(r.frame_day(split))
 def feat(member,conf=.05):
  jobs=[('all',t)] if split=='test' else [('day_'+day,t[t.day!=day]) for day in r.DAYS]
  return pd.concat([r.agreement_features(rows,pd.read_csv(r.pred_path(name,member)),conf) for name,rows in jobs])
 g=v.add_signals(t,split,[feat(m) for m in members])
 gate=(g.class_name=='person')&((g.x1+g.x2)/2>=330)
 for view,size in [('mirror',1280),('large',1600)]:
  rows=[]
  for fid in g.loc[gate,'frame_id'].unique():
   with Image.open(r.DATA/(fid+'.jpg')) as img:
    img=img.convert('RGB');width=img.width
    if view=='mirror':img=ImageOps.mirror(img)
    res=model.predict(img,imgsz=size,conf=.05,iou=.6,device=0,verbose=False)[0]
   for box in res.boxes:
    x,y,X,Y=box.xyxy[0].tolist()
    if view=='mirror':x,X=width-X,width-x
    rows.append([fid,'full',box.conf.item(),x,y,X,Y])
  pred=pd.DataFrame(rows,columns=['frame_id','src','conf',*v.BOX]);pred.to_csv(out/f'{split}_{view}.csv',index=False)
  g[view]=v.pose_vote(g,pred)
 rf=sum((~feat(m,.3).set_index('id').matched.reindex(g.id)).to_numpy(dtype=float) for m in ['rfdetr45','rfdetr1120'])/2
 for key,pose in [('one',g.P),('three',(g.P+g.mirror+g.large)/3)]:
  d=np.where(gate,(g.D+rf+pose)/3,(g.D+rf)/2)
  g[key]=(1-g.confidence+d+2*np.maximum(g.veto,g.L))/4
 changed=abs(g.one-g.three)>1e-12;print(split,'changed:',sum(changed),'frames:',g.loc[changed,'frame_id'].nunique(),flush=True)
 if split=='train':
  def gain(a):return ap(a.error,a.three)-ap(a.error,a.one)
  for day,a in g.groupby('day'):print(day,ap(a.error,a.one),ap(a.error,a.three),flush=True)
  print('worst LOO delta:',min(np.mean([gain(a) for _,a in g[g.frame_id!=fid].groupby('day')]) for fid in g.frame_id.unique()),flush=True)
 g.to_csv(out/f'{split}_comparison.csv',index=False)
