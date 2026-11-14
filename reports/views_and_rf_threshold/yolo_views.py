from pathlib import Path
import sys,pandas as pd
from ultralytics import YOLO
sys.path.insert(0,'tools')
import redetect as r
r.WORK=r.ROOT/'outputs/redetect_strong'
f=r.load('train.csv').query("class_name!='table'")
for train_day,day in zip(r.DAYS,reversed(r.DAYS)):
 ids=f.loc[f.frame_id.map(r.frame_day('train'))==day,'frame_id'].unique()
 for member in ['base','s1','s2']:
  name=r.run_name('day_'+train_day,member)
  model=YOLO(r.WORK/'runs'/name/'weights/last.pt')
  rows=[]
  for fid in ids:
   res=model.predict(str(r.DATA/(fid+'.jpg')),device=0,imgsz=1600,conf=.01,iou=.6,max_det=200,verbose=False)[0]
   for box in res.boxes:rows.append([fid,model.names[int(box.cls.item())],box.conf.item(),*box.xyxy[0].tolist()])
  path=r.pred_path('day_'+train_day,member+'_1600')
  pd.DataFrame(rows,columns=['frame_id','class_name','confidence','x1','y1','x2','y2']).to_csv(path,index=False)
  print(path,flush=True)
