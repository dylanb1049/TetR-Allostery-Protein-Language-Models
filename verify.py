"""Verify the saved screen, fold assignments and predictions without retraining."""
from pathlib import Path
from zipfile import ZipFile
from xml.etree import ElementTree as ET
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score,roc_auc_score
from src import tetr_utils as tu

root=Path(__file__).resolve().parent
r=root/'results'
# Independently parse the supplied single-sheet workbook XML.
with ZipFile(next((root/'data/raw').glob('*.xlsx'))) as wb:
    strings=[''.join(i.itertext()) for i in ET.fromstring(wb.read('xl/sharedStrings.xml'))]
    rows=ET.fromstring(wb.read('xl/worksheets/sheet1.xml')).findall('.//{*}row')
calls=[]
for row in rows[2:]:
    cells={}
    for c in row.findall('{*}c'):
        v=c.findtext('{*}v')
        if v is not None:
            cells[c.get('r')[0]]=strings[int(v)] if c.get('t')=='s' else v
    if 'A' not in cells: continue
    statuses=[cells.get(chr(66+i)) for i in range(20)]
    for aa,label in zip(tu.AA,statuses):
        if label in ['B','D']:
            calls.append((int(cells['A']),tu.AA[statuses.index('WT')],aa,label))
keys=['position','wt_aa','mut_aa','label']
m=pd.read_csv(r/'mutation_labels.csv')
assert sorted(calls)==sorted(m[keys].itertuples(index=False,name=None))
v=pd.read_csv(r/'variant_scores.csv').sort_values(keys).reset_index(drop=True)
assert len(v)==984 and v.position.nunique()==155 and not v.duplicated(keys[:3]).any()
assert sorted(m.loc[m.in_structure,keys].itertuples(index=False,name=None))==list(v[keys].itertuples(index=False,name=None))
pdb=root/'data/raw/4AC0.pdb'
assert np.array_equal(v.ligand_contact,v.pdb_resnum.isin(tu.ligand_contacts(pdb)))
fold=pd.read_csv(root/'data/folds.csv').set_index('position').fold
assert fold.index.is_unique and set(fold.index)==set(v.position) and set(fold)==set(range(5))
y=(v.label=='B').to_numpy()
mixed=[ids for ids in v.groupby('position').indices.values() if len(set(y[ids]))==2]
assert len(mixed)==19 and sum(len(ids) for ids in mixed)==98
def metrics(p):
    assert np.isfinite(p).all()
    return [roc_auc_score(y,p),average_precision_score(y,p),np.mean([roc_auc_score(y[g],p[g]) for g in mixed])]
for name,table in [('ae_held_out','ae_metrics'),('embedding_held_out_predictions','embedding_context_metrics')]:
    data=pd.read_csv(r/(name+'.csv'))
    assert v[keys].equals(data[keys]) and np.array_equal(v.position.map(fold),data.fold)
    for label,ref in pd.read_csv(r/(table+'.csv'),index_col=0).iterrows():
        np.testing.assert_allclose(metrics(data[label].to_numpy()),ref,atol=1e-7)
sweep=np.load(r/'sweep_predictions.npz')
assert np.array_equal(sweep['fold'],v.position.map(fold))
for key,col in [('position','position'),('wt','wt_aa'),('mut','mut_aa')]:
    assert np.array_equal(sweep[key],v[col])
assert sweep['scores'].shape==(8,5,984)
for label,probs in zip(sweep['caps'],sweep['scores']):
    ref=pd.read_csv(r/'sweep_metrics.csv',index_col=0).loc[label]
    np.testing.assert_allclose(metrics(probs.mean(0)),ref.iloc[:3],atol=1e-7)
assert len(pd.read_csv(r/'sweep_diagnostics.csv'))==200
assert len(pd.read_csv(r/'learning_runs.csv'))==363
print('Passed workbook, alignment, fold, prediction and run-count checks.')

# Independent rank-sum check of the expected AUROC after shuffling within position.
from scipy.stats import rankdata
audit=pd.read_csv(r/'ranking_audit.csv',index_col=0)
context=pd.read_csv(r/'embedding_held_out_predictions.csv')
ae=pd.read_csv(r/'ae_held_out.csv')
scores=[v.esm2_damage,v.mpnn_damage,context.Baseline,context['+ Local'],
        context['+ Local and distant'],ae.Dense,ae.SAE]
expected_b=v.groupby('position').label.transform(lambda g:g.eq('B').mean()).to_numpy()
n_b=int(y.sum())
for col,(_,row) in zip(scores,audit.iterrows()):
    expected=(sum(rankdata(col)*expected_b)-n_b*(n_b+1)/2)/(n_b*int(sum(~y)))
    np.testing.assert_allclose(expected,row['Expected shuffled'],atol=1e-8)
    np.testing.assert_allclose(metrics(col.to_numpy())[2],row['Same equal weight'],atol=1e-8)
print('Passed independent rank-sum checks for the within-position shuffle.')
