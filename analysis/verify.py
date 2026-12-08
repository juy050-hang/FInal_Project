"""Check regenerated outputs against the paper's displayed values."""
from pathlib import Path
import numpy as np
import pandas as pd
p=Path(__file__).resolve().parent
r=pd.read_csv(p/'results.csv')
v=pd.read_csv(p/'split0_votes.csv')
t=pd.read_csv(p/'split0_transitions.csv')
assert len(r)==200 and len(v)==895
assert not r.duplicated(["seed", "noise", "epsilon"]).any()
assert set(r.seed)==set(range(10))
assert set(r.noise)=={0,.05,.1,.2,.3}
assert set(r.epsilon)=={.01,.02,.03,.05}
assert r.kept.between(1,80).all()
assert (r.discrepancy <= r.ambiguity + 1e-12).all()
assert r[["ambiguity","discrepancy","accuracy"]].apply(lambda x: x.between(0,1).all()).all()
for _, group in r.sort_values("epsilon").groupby(["seed","noise"]):
    assert (np.diff(group.kept) >= 0).all()
    assert (np.diff(group.ambiguity) >= -1e-12).all()
    assert group.val_errors.nunique() == 1
    assert group.accuracy.nunique() == 1
for _, group in v.groupby("noise"):
    assert len(group)==179 and group.row.nunique()==179
    assert set(group.row)==set(v.query("noise==0").row)
    assert ((group.yes_votes>=0)&(group.yes_votes<=group.kept)).all()
assert v.groupby("row").survived.nunique().eq(1).all()
m=r.query('epsilon==.02').groupby('noise').mean(numeric_only=True)
actual=m[['ambiguity','discrepancy','accuracy','kept']].to_numpy()
actual[:,:3]*=100
np.testing.assert_allclose(actual,[[14.97,8.16,79.22,29.5],[17.26,10.06,78.99,31.6],[18.83,11.28,79.11,32.6],[18.55,10.61,79.55,21.4],[17.54,11.06,78.10,14.4]],atol=.0051,rtol=0)
paired=r.query('epsilon==.02').pivot(index='seed',columns='noise',values='ambiguity')
np.testing.assert_array_equal(np.rint(paired[[0,.3]].to_numpy()*179).astype(int),[[15,12],[23,30],[24,45],[22,40],[32,58],[43,38],[28,22],[30,23],[24,28],[27,18]])
e=r.groupby(['epsilon','noise']).ambiguity.mean().unstack()*100
np.testing.assert_allclose(e.to_numpy(),[[9.27,9.61,8.66,9.33,7.37],[14.97,17.26,18.83,18.55,17.54],[21.28,20.89,24.02,24.75,23.63],[24.36,25.08,27.15,29.78,31.73]],atol=.0051,rtol=0)
np.testing.assert_array_equal(v.query('row==514').sort_values('noise')[['reference','yes_votes','kept']].to_numpy(),[[1,20,20],[1,23,23],[1,22,22],[1,40,41],[0,2,3]])
np.testing.assert_array_equal(t.query('rate==.3')[['still_disputed','newly_disputed','no_longer_disputed']].to_numpy(),[[7,5,8]])
print('PASS: Tables 2–4, passenger 514, and split 0 transitions match the paper.')
