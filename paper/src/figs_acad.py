import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
from matplotlib.patches import FancyBboxPatch
import os
for f in os.listdir(os.path.expanduser("~/.fonts")):
    if f.endswith(".ttf"): fm.fontManager.addfont(os.path.expanduser("~/.fonts/")+f)
plt.rcParams["font.family"]="NanumGothic"
INK="#0b0b0b"; SUB="#52514e"; B="#2a78d6"; O="#eb6834"; G="#9a998f"

fig,ax=plt.subplots(figsize=(7.2,3.5),dpi=300); ax.set_xlim(0,112); ax.set_ylim(0,52); ax.axis("off")
def box(x,y,w,h,t,fc="#f3f6fb",ec=B,fs=7.0,bold=False):
    ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle="round,pad=0.4,rounding_size=1.2",fc=fc,ec=ec,lw=0.9))
    ax.text(x+w/2,y+h/2,t,ha="center",va="center",fontsize=fs,color=INK,fontweight="bold" if bold else "normal",linespacing=1.35)
def arr(x1,y1,x2,y2,c=SUB,ls="-"):
    ax.annotate("",xy=(x2,y2),xytext=(x1,y1),arrowprops=dict(arrowstyle="-|>",color=c,lw=0.9,shrinkA=0,shrinkB=0,linestyle=ls))
# 위: 모델을 만드는 단계 (한 번)
ax.text(1,50.2,"모델 구축 (1회, 공개 자료만 사용)",fontsize=7.2,color=SUB)
box(1,37,24,11,"공개 자료\nKLUE-NER · 개체명 말뭉치\n공개 채팅 문체 문장",fc="#f6f5f2",ec=G)
box(31,37,25,11,"후보 모델 M5 · M6 · M7\n(학습 자료를 달리함)",fs=7.0)
box(62,37,23,11,"세 모델의 확률 평균\n→ 약 30만 문장에\n인명 레이블 부여 (식 1)",fs=7.0)
box(91,37,20,11,"단일 모델 M8\n(동일 구조, 1개)",fc="#fdf3ee",ec=O,bold=True)
arr(25,42.5,31,42.5); arr(56,42.5,62,42.5); arr(85,42.5,91,42.5)
# 아래: 쓰는 단계 (모든 글에 같은 설정)
ax.text(1,31,"비식별화 (모든 텍스트에 동일 설정, 인터넷 연결 없음)",fontsize=7.2,color=SUB)
box(1,6,13,20,"대화 원문\n(로컬 PC 내부)",fc="#f6f5f2",ec=G,bold=True)
box(19,18,19,8,"(1) 정규표현식\n전화·이메일·주민번호",fs=6.8)
box(19,4,19,12,"(2) M8 인명 탐지\n인명 확률 0.8 이상",fc="#fdf3ee",ec=O,fs=6.8)
box(43,4,21,22,"(3) 후처리\n접미사 분리\n('하은이' → '하은')\n분리 표기 병합\n비인명 표현 제외\n('ㅋㅋ', 'ㅇㅇ' 등)",fs=6.8)
box(68,4,21,22,"(4) 대화 단위 판단\n전파: 3회 이상, 50% 이상\n인명으로 탐지된 문자열을\n미탐지 위치에 추가\n배제: 5회 이상 출현,\n인명 탐지 비율 30% 미만\n문자열을 제외",fs=6.3)
box(93,16,18,10,"B: 마스킹\n인명 → [NAME]",fc="#f6f5f2",ec=G,fs=6.8)
box(93,3,18,11,"C: 가명 치환\nHMAC 결정적 가명\n받침 유무 일치",fc="#f6f5f2",ec=G,fs=6.8)
arr(14,20,19,22); arr(14,12,19,10)
arr(38,22,43,20); arr(38,10,43,10); arr(64,15,68,15); arr(89,18,93,21); arr(89,12,93,9)
ax.text(101,34.6,"↓ (2)에서 사용",ha="center",va="center",fontsize=6.6,color=O)
fig.savefig("fig1_acad.png",facecolor="white",bbox_inches="tight",pad_inches=0.05); plt.close(fig)
print("ok")
