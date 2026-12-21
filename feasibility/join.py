import pandas as pd, numpy as np, unicodedata, re, sys
D='/tmp/feas/data/'
def norm(s):
    s=unicodedata.normalize('NFKD',str(s)).encode('ascii','ignore').decode().upper()
    s=re.sub(r"[^A-Z0-9 ]"," ",s); s=re.sub(r"\bBD\b","BOULEVARD",s)
    return re.sub(r"\s+"," ",s).strip()
e=pd.read_csv(D+'enedis75_2024.csv'); e.columns=['annee','iris','num','rep','type','lib','adresse','commune','seg','nlog','tot','moy']
e['insee']=e.iris.astype(str).str[:5]
e['rep']=e.rep.fillna('').str.upper()
e['key']=e.insee+'|'+e.num.astype(str)+e.rep.map({'':'','B':'BIS','T':'TER','A':'A','Q':'QUATER','C':'C'})+'|'+(e.type.fillna('')+' '+e.lib.fillna('')).map(norm)
print('enedis dup keys',e.key.duplicated().sum())
d=pd.read_csv(D+'dpe75_elec.csv',low_memory=False)
d.columns=[c.replace(' ','_') for c in d.columns]
print('DPE elec rows',len(d)); print(d.type_batiment.value_counts().to_dict())
print('geocode status',d.statut_geocodage.value_counts().to_dict())
print('score_ban quantiles',d.score_ban.quantile([.1,.25,.5]).to_dict())
num=d.numero_voie_ban.astype(str).str.replace(r'\.0$','',regex=True).str.upper().str.replace(' ','')
d['key']=d.code_insee_ban.astype(str)+'|'+num+'|'+d.nom_rue_ban.map(norm)
print('sample numbers with suffix', num[num.str.contains('[A-Z]')].value_counts().head(5).to_dict())
d=d[d.type_batiment=='appartement']
# keep latest DPE per dwelling? we don't have dwelling id; drop exact duplicates replaced
print('apartment DPEs',len(d),' distinct addresses',d.key.nunique())
m=d.merge(e[['key','nlog','tot','moy','type']],on='key',how='inner')
print('apartment DPEs matched',len(m),f'({len(m)/len(d):.1%})',' matched addresses',m.key.nunique(),f'of {e.key.nunique()} Enedis addresses ({m.key.nunique()/e.key.nunique():.1%})')
# building aggregation
d['ef_m2']=d.conso_5_usages_par_m2_ef; d['ep_m2']=d.conso_5_usages_par_m2_ep
g=m.groupby('key').agg(n_dpe=('numero_dpe','size'),nlog=('nlog','first'),moy=('moy','first'),
   ef=('conso_5_usages_ef','median'),ef_m2=('conso_5_usages_par_m2_ef','median'),ep_m2=('conso_5_usages_par_m2_ep','median'),
   surf=('surface_habitable_logement','median'),label=('etiquette_dpe',lambda s:s.mode().iat[0]),
   ecs_elec=('type_energie_principale_ecs',lambda s:(s=='Électricité').mean()),
   indiv=('type_installation_chauffage',lambda s:(s=='individuel').mean()),
   per=('periode_construction',lambda s:s.mode().iat[0] if s.notna().any() else None))
# share of electric among ALL DPEs at that address would be better (need all-energy pull); approximate with coverage
g['cov']=g.n_dpe/g.nlog
for th in [1,3,5]:
    print(f'buildings with >={th} elec DPEs:',(g.n_dpe>=th).sum())
s=g[(g.n_dpe>=3)&(g.indiv>=.8)&(g.ecs_elec>=.8)]
print('buildings >=3 elec DPEs, individual heating, elec hot water:',len(s))
s=s.assign(meas=s.moy*1000, pred=s.ef)
s['ratio']=s.meas/s.pred
print(s[['n_dpe','nlog','cov','surf','pred','meas','ratio']].describe().round(2))
print('Spearman measured vs predicted (dwelling kWh):',s[['meas','pred']].corr('spearman').iat[0,1].round(3))
print('Spearman measured/surf vs ef_m2:',pd.concat([s.meas/s.surf,s.ef_m2],axis=1).corr('spearman').iat[0,1].round(3))
print(s.groupby('label').agg(n=('ratio','size'),pred_kwh=('pred','median'),meas_kwh=('meas','median'),ratio=('ratio','median')).round(2))
print('DPE label dist (all elec apts):',d.etiquette_dpe.value_counts(normalize=True).sort_index().round(3).to_dict())
print('dates',d.date_etablissement_dpe.min(),d.date_etablissement_dpe.max())
s.to_csv('/tmp/feas/data/buildings.csv')
g.to_csv('/tmp/feas/data/buildings_all.csv')
