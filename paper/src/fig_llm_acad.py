import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt, numpy as np, os
from matplotlib import font_manager as fm
for f in os.listdir(os.path.expanduser("~/.fonts")):
    if f.endswith(".ttf"): fm.fontManager.addfont(os.path.expanduser("~/.fonts/")+f)
plt.rcParams["font.family"]="NanumGothic"
INK="#0b0b0b"; SUB="#52514e"; GRID="#e4e3df"; B="#2a78d6"; O="#eb6834"; GRAY="#8a8984"; G="#1baf7a"
models=["Qwen2.5-0.5B","Polyglot-Ko-1.3B","Qwen2.5-1.5B"]
ex=[28.78,41.22,43.67]; exs=[3.34,1.07,1.20]; pre=[63.44,72.44,90.44]; pres=[6.38,0.84,0.96]
A=[34.57,27.96,29.31]; As=[0.49,0.05,0.20]; Bm=[44.17,36.25,37.07]; Bs=[0.76,0.20,0.47]; C=[41.57,33.65,35.19]; Cs=[0.33,0.05,0.40]
fig,(ax1,ax2)=plt.subplots(1,2,figsize=(7.2,3.0),dpi=300)
x=np.arange(3)
def style(ax):
    for s in ["top","right","left"]: ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color("#bdbcb6"); ax.yaxis.grid(True,color=GRID,lw=0.6); ax.set_axisbelow(True)
    ax.tick_params(axis="y",labelsize=7.5,colors=SUB,length=0); ax.tick_params(axis="x",length=0,labelsize=7.2)
w=0.36
b1=ax1.bar(x-w/2-0.01,ex,w,yerr=exs,color=GRAY,label="정확 일치",error_kw=dict(lw=0.7,capsize=2))
b2=ax1.bar(x+w/2+0.01,pre,w,yerr=pres,color="#bdbcb6",label="접두 일치",error_kw=dict(lw=0.7,capsize=2))
for bars,errs in ((b1,exs),(b2,pres)):
    for r,e in zip(bars,errs): ax1.text(r.get_x()+r.get_width()/2,r.get_height()+e+1.5,f"{r.get_height():.1f}",ha="center",fontsize=6.8,color=INK)
ax1.set_xticks(x); ax1.set_xticklabels(models); ax1.set_ylim(0,108)
ax1.set_title("(a) 원본(A) 학습 모델의 개인정보 추출률 (%)\nB·C는 모든 모델·시드·판정 기준에서 0%",fontsize=8.3,color=INK)
ax1.legend(frameon=False,fontsize=7,loc="upper left"); style(ax1)
# (b) A 대비 PPL 증가율 (%)
nA=[37.87,29.87,31.89]; nB=[39.82,31.24,33.50]; nC=[38.64,30.43,32.50]
sB=[38.99,30.54,32.84]; sC=[38.12,29.92,32.11]
inc=lambda v:[(a/b-1)*100 for a,b in zip(v,nA)]
w=0.2
series=((inc(nB),"#9fc3ee","B 원본 문서·제외"),(inc(nC),"#f5b294","C 원본 문서·제외"),(inc(sB),B,"B 동일 형식·제외"),(inc(sC),O,"C 동일 형식·제외"))
for k,(v,c,l) in enumerate(series):
    bars=ax2.bar(x+(k-1.5)*(w+0.01),v,w,color=c,label=l)
    for r in bars: ax2.text(r.get_x()+r.get_width()/2,r.get_height()+0.12,f"{r.get_height():.1f}",ha="center",fontsize=6.0,color=INK)
ax2.set_xticks(x); ax2.set_xticklabels(models); ax2.set_ylim(0,7.6)
ax2.set_title("(b) 원본(A) 학습 모델 대비 PPL 증가율 (%)\n개인정보 토큰 제외, 낮을수록 원본 학습 모델에 근접",fontsize=8.3,color=INK)
ax2.legend(frameon=False,fontsize=6.4,loc="upper right",ncol=2,handlelength=1.0,columnspacing=0.6); style(ax2)
fig.tight_layout(); fig.savefig("fig_llm_acad.png",facecolor="white"); print("ok")
