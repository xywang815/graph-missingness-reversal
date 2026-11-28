"""Rebuild manuscript table II and validate prespecified row counts."""
from pathlib import Path
import os
import pandas as pd
record=Path(__file__).resolve().parents[1]
out=Path(os.environ.get('MASK_REPLAY_RESULTS',record))

def collect(pattern,expected):
    paths=sorted(out.glob(pattern))
    if len(paths)!=expected:raise ValueError((pattern,len(paths),expected))
    return pd.concat([pd.read_csv(path) for path in paths],ignore_index=True)

def level(row):
    if row.task=='LA':return [.6,.3,0,-.3,-.6][int(row.view[-1])]
    if row.task=='Beijing':return float(row.view.split('_a')[1])
    return {'stable':.6,'mild':-.3,'reverse':-.6}[row.view.split('_')[1]]

def main():
    b=collect('baselines/*.csv',20).query("task!='Natural-LA'").copy()
    b['a']=[level(row) for row in b.itertuples()]
    table=b.pivot_table(index=['task','a'],columns='model',values='f1');assert table.shape==(13,7)
    table.to_csv(out/'absolute_scores.csv')
    assert len(collect('independent/*.csv',10))==180
    assert len(collect('operator_fits/*.csv',5))==240
    assert len(collect('replays/masks*.csv',5))==350
    assert len(collect('replays/graphs*.csv',5))==60
    assert len(collect('rate_refits/*.csv',5))==100
    assert len(pd.read_csv(out/'margin_cross.csv'))==40
    assert len(pd.read_csv(out/'crossed_intervals.csv'))==26
    assert len(pd.read_csv(out/'reconstruction.csv'))==120
    print('Checked all review series and regenerated the 13 x 7 absolute-score table.')
if __name__=='__main__':main()
