import glob, pickle, pandas as pd, numpy as np
P=lambda h:glob.glob(f'/mnt/user-data/project-docs/*/*{h}*')[0]
D={}
for lat,h in [('2x4','af30e0d9'),('2x6','0b89d9e9'),('3x4','74bed196')]:
    x=pd.read_excel(P(h),sheet_name=None)
    D[lat]={k:v for k,v in x.items() if k.startswith(('Astar_by_cat','Plaq_G_','Plaq_list','Summary','Sweep_'))}
x=pd.read_excel(P('a52ae380'),sheet_name=None)
D['hub2x2']={k:v for k,v in x.items() if k in('Sector_weights','Summary','W1')}
x=pd.read_excel(P('39ff87c1'),sheet_name=None,engine='pyxlsb')
D['hub2x3']={k:v for k,v in x.items() if k in('Sector_weights','Summary','W1')}
pickle.dump(D,open('data.pkl','wb'))
for k,v in D.items(): print(k,{s:df.shape for s,df in v.items()})
d=D['2x4']['Astar_by_cat_J2zero']; print(list(d.columns)[:20])
d=D['hub2x2']['Sector_weights']; print(list(d.columns)[:30]); print(D['hub2x3']['Sector_weights'].columns.tolist()[:12])
print(D['2x4']['Plaq_G_J2zero'].columns.tolist()[:8])
print(D['2x4']['Summary'].iloc[:,:2].to_string()[:1500])
