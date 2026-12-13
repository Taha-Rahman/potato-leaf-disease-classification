# Optional cell for the ORIGINAL Kaggle notebook, after its data-audit/splitting cells.
# Does not train models. Only use on the exact dataset and notebook used for the run.
# A fresh session needs the original setup, dataset load, duplicate audit and split cells first.
import numpy as np
import pandas as pd
from pathlib import Path
assert len(meta) == 4072 and len(np.unique(groups)) == 4037
assert len(splits_by_rep[0]) == 5
fold = np.full(len(meta), -1, dtype=int)
for k, (tr, va, te) in enumerate(splits_by_rep[0]):
    assert not (set(groups[tr]) & set(groups[te]))
    assert not (set(groups[va]) & set(groups[te]))
    assert not (set(groups[tr]) & set(groups[va]))
    assert (fold[te] == -1).all()
    fold[te] = k
assert (fold >= 0).all()
out = pd.DataFrame({'image_index': np.arange(len(meta)), 'label': np.asarray(y),
                    'group': np.asarray(groups), 'outer_fold': fold})
assert out.groupby('group').outer_fold.nunique().max() == 1
path = Path('/kaggle/working/potato_group_manifest.csv')
out.to_csv(path, index=False)
print(path)
# Compare indices, labels and folds against the archived prediction arrays before any group analysis.
