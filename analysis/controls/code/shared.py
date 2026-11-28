from pathlib import Path
import os,sys
HERE=Path(__file__).resolve().parents[1]
ROOT=HERE.parents[1]
sys.path.insert(0,str(ROOT/'analysis/replay/code'))
import common as c
import numpy as np
import pandas as pd
import scipy.sparse as sp
import torch
OUT=Path(os.environ.get('ROUND2_RESULTS',HERE))
OUT.mkdir(exist_ok=True,parents=True)

def save(rows,name):
    path=OUT/name;path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_suffix('.tmp')
    pd.DataFrame(rows).to_csv(temp,index=False);temp.replace(path)
