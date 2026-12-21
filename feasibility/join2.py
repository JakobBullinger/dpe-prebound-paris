import pandas as pd, numpy as np, re, unicodedata
D='/tmp/feas/data/'
def norm(s):
    s=unicodedata.normalize('NFKD',str(s)).encode('ascii','ignore').decode().upper()
    s=re.sub(r"[^A-Z0-9 ]"," ",s); s=re.sub(r"\bBD\b","BOULEVARD",s); return re.sub(r"\s+"," ",s).strip()
o=pd.read_csv(D+'dpe75_other.csv',low_memory=False)
num=o.numero_voie_ban.astype(str).str.replace(r'\.0$','',regex=True).str.upper().str.replace(' ','')
o['key']=o.code_insee_ban.astype(str)+'|'+num+'|'+o.nom_rue_ban.map(norm)
print('other-energy apt DPEs:',o.type_energie_principale_chauffage.value_counts().head(4).to_dict())
oc=o.groupby('key').size().rename('n_other')
g=pd.read_csv(D+'buildings_all.csv',index_col=0).join(oc).fillna({'n_other':0})
g['elec_share']=g.n_dpe/(g.n_dpe+g.n_other); g['cov_all']=(g.n_dpe+g.n_other)/g.nlog
print('matched addresses',len(g))
print('coverage of flats by any DPE: median',g.cov_all.median().round(2),' share >=0.3:',(g.cov_all>=.3).mean().round(2))
for sh in [0.8,0.9,1.0]:
    s=g[(g.elec_share>=sh)&(g.n_dpe>=3)&(g.indiv>=.8)&(g.ecs_elec>=.8)]
    print(f'elec_share>={sh}, >=3 DPEs, indiv elec heat+ECS:',len(s),' with cov>=0.3:',(s.cov_all>=.3).sum())
s=g[(g.elec_share>=0.9)&(g.n_dpe>=3)&(g.indiv>=.8)&(g.ecs_elec>=.8)].copy()
s['meas']=s.moy*1000; s['ratio']=s.meas/s.ef
print('Spearman meas vs pred:',s[['meas','ef']].corr('spearman').iat[0,1].round(3),' median ratio',s.ratio.median().round(2))
print(s.groupby('label').agg(n=('ratio','size'),pred_kwh=('ef','median'),meas_kwh=('meas','median'),ratio=('ratio','median')).round(2).to_string())
s.to_csv(D+'buildings_clean.csv')
d=pd.read_csv(D+'dpe75_elec.csv',low_memory=False); d=d[(d.type_batiment=='appartement')&(d.type_energie_n2.isna())]
d['coef']=d.conso_5_usages_par_m2_ep/d['conso_5 usages_par_m2_ef']
d['per']=np.where(d.date_etablissement_dpe>='2026-01-01','2026+','pre-2026')
print(d.groupby('per').agg(n=('coef','size'),coef=('coef','median'),ef_m2=('conso_5 usages_par_m2_ef','median'),ep_m2=('conso_5_usages_par_m2_ep','median'),G=('etiquette_dpe',lambda x:(x=='G').mean()),FG=('etiquette_dpe',lambda x:x.isin(['F','G']).mean())).round(3))
print('ef field null share',d['conso_5 usages_ef'].isna().mean().round(4))
print('indiv heating among elec apts',(d.type_installation_chauffage=='individuel').mean().round(3))
