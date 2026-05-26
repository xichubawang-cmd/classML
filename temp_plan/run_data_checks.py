import pandas as pd
from pathlib import Path
import numpy as np

data_dir = Path('G:/claude-code-workspace/MLall/data')
files = sorted(data_dir.glob('*.h5'))[:6]
print('CHECK FILES:', [f.name for f in files])

col_sets = []
stats = {}
diff_checks = []
key_cols = ['midpx','bid0','ask0','bsize0','asize0','tradeBuyQty','tradeSellQty','fret12']

for fp in files:
    print('\n--- FILE', fp.name)
    df = pd.read_hdf(fp)
    print('ROWS', len(df), 'UNIQUE_SYMBOLS', df['symbol'].nunique())
    col_sets.append(set(df.columns.tolist()))
    # summary for selected cols
    for c in key_cols:
        if c in df.columns:
            arr = df[c].dropna()
            if len(arr)==0:
                s = {'count':0}
            else:
                s = {
                    'count': int(arr.size),
                    'mean': float(arr.mean()),
                    'median': float(arr.median()),
                    'p10': float(np.nanpercentile(arr,10)),
                    'p90': float(np.nanpercentile(arr,90)),
                    'max': float(arr.max()),
                    'min': float(arr.min())
                }
            stats.setdefault(fp.name, {})[c] = s
    # check fret12 vs group shift(-12)
    if 'midpx' in df.columns and 'fret12' in df.columns:
        # compute bret12 = (midpx.shift(-12)-midpx)/midpx  for each symbol
        df_sorted = df.sort_values(['symbol','interval'])
        df_sorted['mid_shift_m12'] = df_sorted.groupby('symbol')['midpx'].shift(-12)
        # compute expected fret12
        df_sorted['fret12_expected'] = (df_sorted['mid_shift_m12'] - df_sorted['midpx']) / df_sorted['midpx']
        # compare where both notna
        cmp = (~df_sorted['fret12_expected'].isna()) & (~df_sorted['fret12'].isna())
        if cmp.sum()>0:
            diff = (df_sorted.loc[cmp,'fret12'] - df_sorted.loc[cmp,'fret12_expected']).abs()
            maxdiff = float(diff.max())
            n_mismatch = int((diff>1e-12).sum())
            total = int(cmp.sum())
            diff_checks.append({'file':fp.name,'total_compared':total,'n_mismatch':n_mismatch,'maxdiff':maxdiff})
        else:
            diff_checks.append({'file':fp.name,'total_compared':0,'n_mismatch':None,'maxdiff':None})

# column consistency
union_cols = set.union(*col_sets)
inter_cols = set.intersection(*col_sets)
print('\nUNION col count:', len(union_cols))
print('INTERSECTION col count:', len(inter_cols))
print('COLUMNS MISSING IN SOME FILES:', sorted(list(union_cols - inter_cols)))

print('\nSAMPLE STATS:')
for fpname, d in stats.items():
    print('\nFile:', fpname)
    for c, s in d.items():
        print(' ', c, s)

print('\nFRET12 DIFF CHECKS:')
for item in diff_checks:
    print(item)

# exit
print('\nDONE')
