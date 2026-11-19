import csv
from pathlib import Path
import sys

import numpy as np

RUN=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(RUN.parents[2]/"scripts"))
from render_formal_b1_report import plt, save_figure

with (RUN/"tables/development_pairs.csv").open(encoding="utf-8") as stream:
    rows=list(csv.DictReader(stream))
fig,axes=plt.subplots(1,2,figsize=(8.2,3.5),sharey=True)
for ax,models,title in zip(axes,((("tcy_u","Все гласные","all"),("tcy_u","u","u")),
                                (("lc_projected_pre_atlas","До атласа","all"),("lc_projected_atlas","С атласом","all"))),
                           ("TCY","LP + TCY")):
    for model,label,cat in models:
        errors=np.sort([float(r["absolute_error_db"]) for r in rows if r["model"]==model and (cat=="all" or r["category"]==cat)])
        ax.step(errors,np.arange(1,len(errors)+1)/len(errors),where="post",label=label)
    ax.axvline(.5,color=".3",lw=1,ls="--")
    ax.axhline(.9,color=".5",lw=.7,ls=":")
    ax.set(title=title,xlabel="Абсолютная ошибка, дБ",xlim=(0,None),ylim=(0,1.03))
    ax.legend(frameon=False,fontsize=8)
axes[0].set_ylabel("Доля пар старой панели")
fig.tight_layout()
save_figure(fig,RUN/"figures/band_fit")
