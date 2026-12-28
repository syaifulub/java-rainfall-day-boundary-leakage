# Figure 2: hours covered by each daily value, skill against window end, SHAP shares
import json,matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
H=json.load(open('hourly_results/hourly_summary.json')); R=json.load(open('paper_outputs/results.json'))['sets']
plt.rcParams.update({"font.size":9,"axes.labelsize":8.5,"xtick.labelsize":8,"ytick.labelsize":8,"legend.fontsize":8,"font.family":"sans-serif","font.sans-serif":["Arial","Liberation Sans","Helvetica","DejaVu Sans"],"mathtext.fontset":"custom","mathtext.rm":"Liberation Sans","mathtext.it":"Liberation Sans:italic","mathtext.cal":"Liberation Sans","pdf.fonttype":42,"axes.spines.top":False,"axes.spines.right":False,"legend.frameon":False,"savefig.dpi":300,"savefig.bbox":"tight"})
fig=plt.figure(figsize=(6.35,4.9)); gs=fig.add_gridspec(2,3,height_ratios=[1,1.3],hspace=.6,wspace=.62); a=fig.add_subplot(gs[0,:]); ax=[fig.add_subplot(gs[1,i]) for i in range(3)]
B,O,G="#0072B2","#D55E00","0.8"
def bar(y,x0,w,col,txt,tc='k'): a.barh(y,w,left=x0,height=.62,color=col,edgecolor='k',linewidth=.5); a.text(x0+w/2,y,txt,ha='center',va='center',fontsize=8,color=tc)
bar(3,0,24,"#56B4E9","rain day $t$"); bar(2,-24,24,B,"local day $t-1$",'w'); bar(1,-41,24,G,"dated $t-2$"); bar(0,-17,17,G,"dated $t-1$"); bar(0,0,7,O,"7 h",'w')
a.axvline(0,color='k',lw=1); a.set_yticks([3,2,1,0]); a.set_yticklabels(["Rainfall","All predictors, primary analysis","$T$, RH from daily file (LAG_17H)","$T$, RH from daily file (LAG_OV)"]); a.set_xlim(-48,26); a.set_xticks(range(-48,25,12)); a.set_xticklabels(["00:00\n$t-2$","12:00","00:00\n$t-1$","12:00","00:00\n$t$","12:00","00:00\n$t+1$"]); a.set_ylim(-.5,3.5); a.set_xlabel("Local time")
E=[-21,-17,-14,-7,0,7]
for x,i,l in((ax[0],0,"Mean pinball loss (mm)"),(ax[1],1,"F1 of wet-day occurrence")):
    y=[H['pool'][str(e)][i] for e in E]; x.plot(E,y,'-',color='.55',lw=1); x.plot(E[:-1],y[:-1],'o',color=B,ms=5.5,label="Before the rain day"); x.plot(E[-1:],y[-1:],'D',color=O,ms=5.5,label="7 h of the rain day"); x.set_ylabel(l)
S=['LAG_17H','LAG','LAG_OV']; e=[-17,0,7]
def sh(s,q,ks): return 100*sum(v for k,v in R[s]['shap']['share'][q].items() if k.split('__')[0] in ks)
for ks,l,ls,(dx,dy) in((['rhum'],'RH','-',(-16,-3.6)),(['tavg','tmin','tmax'],'$T$ (3)','--',(-16,1.8))):
    y=[sh(s,'0.5',ks) for s in S]; ax[2].plot(e,y,ls,color='.55',lw=1); ax[2].plot(e[:2],y[:2],'o',color=B,ms=5.5); ax[2].plot(e[2:],y[2:],'D',color=O,ms=5.5); ax[2].text(dx,y[0]+dy,l,fontsize=8)
ax[2].set_ylim(0,31); ax[2].set_ylabel("SHAP share at Q0.50 (%)")
for x,t in zip(ax,'bcd'): x.axvspan(0,9,color="#F3D9C6",lw=0,zorder=0); x.axvline(0,color='k',lw=.8,ls='--'); x.set_xlim(-23,9); x.set_xticks([-21,-14,-7,0,7]); x.text(-.3,1.05,t,transform=x.transAxes,fontweight='bold',fontsize=10)
for x in ax[:2]: x.margins(y=.09)
ax[1].set_xlabel("End of the 24-h window of $T$ and RH (hours from local midnight)"); h,l=ax[0].get_legend_handles_labels(); fig.legend(h,l,loc='lower center',ncol=2,bbox_to_anchor=(.5,-.045)); a.text(-.33,1.04,'a',transform=a.transAxes,fontweight='bold',fontsize=10)
fig.savefig('paper_outputs/figs/Fig3.pdf')
