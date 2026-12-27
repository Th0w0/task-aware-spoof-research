import csv
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from settings import settings
CFG=settings()
ROOT=Path(CFG['output'])/'audio'
rows=[r for r in csv.DictReader((ROOT/'direction_units.csv').open()) if r['family']=='ffn']
scores={int(r['unit']):r for r in csv.DictReader((ROOT/'scores.csv').open()) if r['family']=='ffn'}
raw=np.array([float(r['raw']) for r in rows])
ratio=np.array([float(r['norm_ratio']) for r in rows])
energy=np.array([float(scores[int(r['unit'])]['energy']) for r in rows])
shrink=np.array([float(r['net_shrink_fraction']) for r in rows])
fig,axes=plt.subplots(1,3,figsize=(15,4.3))
axes[0].scatter(raw,ratio,s=4,alpha=.35)
axes[0].set(xlabel='Raw movement sum |delta W|',ylabel='Current L1 / initial L1',title='High movement accompanies stronger shrinkage')
axes[1].scatter(raw,energy,s=4,alpha=.35,color='#2f9665')
axes[1].set(xlabel='Raw movement sum |delta W|',ylabel='Calibration contribution energy',yscale='log',title='High movement does not imply high contribution')
axes[2].hist(shrink*100,bins=35,color='#b66340')
axes[2].set(xlabel='100 * (initial L1 - current L1) / raw movement',ylabel='Number of neurons',title='Movement is mostly net norm reduction')
fig.suptitle(f"{CFG['label']} | all 4096 FFN neurons in block 24")
fig.tight_layout();fig.savefig(ROOT/'shrinkage.png',dpi=160);fig.savefig(ROOT/'shrinkage.svg')
print('Saved shrinkage.png/svg')
