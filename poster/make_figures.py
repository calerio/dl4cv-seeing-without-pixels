# Poster figures. Usage: python make_figures.py <folder with egoexo4d_pretrain val .npz files> figures
# Results numbers are copied from results/hard_negatives.md, results/ego_exo.md and results/gaze.md.
import numpy as np, matplotlib, sys, os
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
from matplotlib.collections import LineCollection
T, OUT = sys.argv[1], sys.argv[2]
for p in ["/System/Library/Fonts","/System/Library/Fonts/Supplemental",os.path.expanduser("~/Library/Fonts"),"/Library/Fonts"]:
    for f in fm.findSystemFonts(p):
        try: fm.fontManager.addfont(f)
        except Exception: pass
INK="#1F2937"; MUTE="#4A5260"; BLUE="#003DA5"; LIGHT="#A9BCE0"; GREY="#8C96A8"
plt.rcParams.update({"font.family":"Seravek","text.color":INK})
def save(fig,name): fig.savefig(f"{OUT}/{name}.pdf",transparent=True,bbox_inches="tight",pad_inches=0.04); plt.close(fig)

# ---- trajectories (printed ~70 cm wide => scale ~2x) ----
clips=[("iiith_cooking_90_4","iiith_cooking_90_4_0.00_30.10","grabbing a bowl"),
       ("upenn_0727_Partner_Dance_2_2_5","upenn_0727_Partner_Dance_2_2_5_0.00_37.63","dancing"),
       ("upenn_0728_Violin_2_2","upenn_0728_Violin_2_2_0.00_31.12","playing the violin")]
cmap=matplotlib.colors.LinearSegmentedColormap.from_list("b",[LIGHT,BLUE])
fig,axs=plt.subplots(1,3,figsize=(14,4.3),gridspec_kw=dict(wspace=0.08))
for ax,(take,key,label) in zip(axs,clips):
    xy=np.load(f"{T}/{take}.npz")[key][:,:2]; xy=xy-xy.mean(0)
    seg=np.stack([xy[:-1],xy[1:]],1)
    lc=LineCollection(seg,cmap=cmap,linewidth=3.6,capstyle="round"); lc.set_array(np.linspace(0,1,len(seg))); ax.add_collection(lc)
    ax.plot(*xy[0],"o",ms=12,mfc="white",mec=BLUE,mew=2.8); ax.plot(*xy[-1],"o",ms=12,color=BLUE)
    r=np.abs(xy).max()*1.08; ax.set_xlim(-r,r); ax.set_ylim(-r,r); ax.set_aspect("equal"); ax.axis("off")
    ax.set_title(label,fontsize=21,color=BLUE,fontweight="bold",pad=8)
    ax.text(0,-r*1.04,f"{r*2*100:.0f} cm across",ha="center",va="top",fontsize=15,color=MUTE)
save(fig,"trajectories")

# ---- bars: same size, same scale (20 = chance), no y axis, direct labels ----
LO,HI=20,50
def bars(name,labels,vals,colors,groups=None):
    fig,ax=plt.subplots(figsize=(5.8,3.1))
    x=np.arange(len(vals)) if groups is None else groups
    ax.bar(x,[v-LO for v in vals],bottom=LO,color=colors,width=0.7 if groups is None else 0.4,edgecolor="none")
    for xi,v,c in zip(x,vals,colors):
        ax.text(xi,v+0.6,f"{v:.1f}",ha="center",va="bottom",fontsize=22,color=BLUE if c==BLUE else MUTE,fontweight="bold")
    ax.set_ylim(LO,HI); ax.set_yticks([])
    for s in ["top","right","left"]: ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color(MUTE); ax.tick_params(length=0)
    return fig,ax
hn=dict(A=[33.27,33.61,33.19],C=[33.50,33.57,33.16],B=[37.09,36.44,37.20])
fig,ax=bars("hn",None,[np.mean(hn[k]) for k in "ACB"],[GREY,GREY,BLUE])
ax.set_xticks(range(3),["authors'\nsetup","same-video\nbatches","+ extra\nloss term"],fontsize=17); save(fig,"hard_negatives")
ego=np.mean([44.65,45.26,44.95]); uego=np.mean([45.35,45.02,44.91]); exo=np.mean([47.30,46.70,46.20]); uexo=np.mean([42.90,43.80,45.70])
fig,ax=bars("ee",None,[ego,uego,exo,uexo],[GREY,BLUE,GREY,BLUE],groups=np.array([-0.22,0.22,0.78,1.22]))
ax.set_xticks([0,1],["first-person","third-person"],fontsize=17); save(fig,"ego_exo")
fig,ax=bars("gz",None,[44.74,45.47,44.51],[GREY,BLUE,GREY])
ax.set_xticks(range(3),["no\ngaze","real\ngaze","shuffled\ngaze"],fontsize=17); save(fig,"gaze")
print("ok")
