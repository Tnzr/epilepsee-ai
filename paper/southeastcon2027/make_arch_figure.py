import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
import matplotlib as mpl

fig, ax = plt.subplots(figsize=(13.5, 4.1), dpi=160)
ax.set_xlim(0, 13.5); ax.set_ylim(0, 4.1); ax.axis('off')
fig.patch.set_facecolor('white')

C = {
    'edge':'#E8F2FF', 'edgebd':'#2471A3', 'cloud':'#F1EBFF', 'cloudbd':'#6C3483',
    'token':'#FFF4D6', 'tokenbd':'#B9770E', 'out':'#E8F8F0', 'outbd':'#1E8449',
    'muted':'#5D6D7E', 'arrow':'#34495E'
}

def box(x,y,w,h,fc,ec,title,body='',fs=11.5,titlefs=12.8,lw=1.5):
    p=FancyBboxPatch((x,y),w,h,boxstyle='round,pad=0.06,rounding_size=0.12',fc=fc,ec=ec,lw=lw)
    ax.add_patch(p)
    ax.text(x+w/2,y+h-0.28,title,ha='center',va='top',fontsize=titlefs,fontweight='bold',color='#17202A')
    if body:
        ax.text(x+w/2,y+h-0.68,body,ha='center',va='top',fontsize=fs,color='#17202A',linespacing=1.25)
    return p

def arrow(x1,y1,x2,y2,label='',rad=0.0):
    a=FancyArrowPatch((x1,y1),(x2,y2),arrowstyle='-|>',mutation_scale=15,lw=1.8,color=C['arrow'],connectionstyle=f'arc3,rad={rad}')
    ax.add_patch(a)
    if label:
        ax.text((x1+x2)/2,(y1+y2)/2+0.14,label,ha='center',va='bottom',fontsize=10.5,color=C['muted'])

ax.text(0.25,3.75,'SMARTWATCH / EDGE',fontsize=14,fontweight='bold',color=C['edgebd'])
ax.text(5.0,3.75,'COMPACT TOKEN STREAM',fontsize=14,fontweight='bold',color=C['tokenbd'])
ax.text(8.45,3.75,'CLOUD / LONGITUDINAL INTELLIGENCE',fontsize=14,fontweight='bold',color=C['cloudbd'])

box(0.25,1.65,2.15,1.55,C['edge'],C['edgebd'],'Multimodal sensing','PPG / ECG proxy\nEDA · motion · quality\ncausal 60 s windows',fs=11.3)
box(2.85,1.65,2.15,1.55,C['edge'],C['edgebd'],'On-device encoder','MobileNet / Tiny-TCN\nINT8 path\nlocal embedding',fs=11.0)
box(5.45,1.65,2.0,1.55,C['token'],C['tokenbd'],'Event tokens','seconds → minutes\ncompact state tokens\nlow-bandwidth stream',fs=11.3)
box(8.15,1.8,2.25,1.4,C['cloud'],C['cloudbd'],'Hierarchical memory','minute / hour / day\nrecurrence + seasonality\npatient context',fs=11.1)
box(10.75,1.8,2.25,1.4,C['cloud'],C['cloudbd'],'Hybrid reasoning','token histograms\ntransition memory\nuncertainty',fs=11.3)
box(10.75,0.35,2.25,1.02,C['out'],C['outbd'],'Anticipation output','preictal alert\ncountdown + confidence',fs=11.0,titlefs=10.5)

arrow(2.4,2.42,2.85,2.42)
arrow(5.0,2.42,5.45,2.42)
arrow(7.45,2.42,8.15,2.42)
arrow(10.4,2.5,10.75,2.5)
arrow(11.88,1.8,11.88,1.37)
# feedback/personalization arrow
arr=FancyArrowPatch((8.15,1.72),(5.45,1.72),arrowstyle='-|>',mutation_scale=13,lw=1.3,color='#7D3C98',connectionstyle='arc3,rad=0.22',linestyle='--')
ax.add_patch(arr)
ax.text(6.8,1.18,'adaptive operating point',ha='center',fontsize=10.5,color='#7D3C98')

ax.text(6.75,0.13,'Design principle: raw physiology remains local; compact temporal tokens carry long-horizon context upward.',
        ha='center',fontsize=11,color=C['muted'])
plt.tight_layout(pad=0.25)
from pathlib import Path
plt.savefig(Path(__file__).with_name('figures')/'edge_cloud_event_token_architecture.png',bbox_inches='tight',pad_inches=0.04)
