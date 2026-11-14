import sys,numpy as np,pandas as pd
from sklearn.metrics import average_precision_score as ap
sys.path.insert(0,'tools')
import person_vote as v
r=v.R;r.WORK=r.ROOT/'outputs/redetect_strong'
ms=['base','s1','s2','base_flip','s1_flip','s2_flip']
for split in ['train','test']:
 t=r.load(split+'.csv').query("class_name!='table'").copy();t['day']=t.frame_id.map(r.frame_day(split))
 def feat(m,conf=.05):
  parts=[]
  for name,group in ([('all',t)] if split=='test' else [('day_'+d,t[t.day!=d]) for d in r.DAYS]):
   parts.append(r.agreement_features(group,pd.read_csv(r.pred_path(name,m)),conf))
  return pd.concat(parts)
 g=v.add_signals(t,split,[feat(m) for m in ms]);g['base']=v.scores(g,True,True)[1];person=g.class_name=='person';gate=person&((g.x1+g.x2)/2>=330);fixed=1-g.confidence+2*np.maximum(g.veto,g.L)
 for c in [.05,.3]:
  def vote(m):return (~feat(m,c).set_index('id').matched.reindex(g.id)).to_numpy(dtype=float)
  for tag,a in [('two',(vote('rfdetr45')+vote('rfdetr1120'))/2),('special',vote('rfdetr_person1120'))]:
   d=(a+g.D)/2
   for mode in (['people','all'] if tag=='two' else ['people','oldpose']):
    raw=np.where(gate,(g.D+a+g.P)/3 if mode!='oldpose' else (6*d+g.P)/7,d)
    g['s']=np.where((mode=='all')|person,(fixed+raw)/4,g.base)
    if split=='test':print('test',tag,c,mode,sum(abs(g.s-g.base)>1e-12));continue
    def gain(z):return ap(z.error,z.s)-ap(z.error,z.base)
    print(tag,c,mode,[round(ap(z.error,z.s),5) for _,z in g.groupby('day')],round(min(np.mean([gain(z) for _,z in g[g.frame_id!=f].groupby('day')]) for f in g.frame_id.unique()),5))
 if split=='train' and all(r.pred_path('day_'+d,m+'_1600').exists() for d in r.DAYS for m in ms[:3]):
  z=v.add_signals(t,split,[feat(m) for m in ms+[x+'_1600' for x in ms[:3]]]);z['s']=v.scores(z,True,True)[1];print('1600',[round(ap(a.error,a.s),5) for _,a in z.groupby('day')])
