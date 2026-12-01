"""Render the multi-agent handoff figures from sealed aggregate tables."""
import csv
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'handoff/marl_section/figures'
COLORS = ['#C44E34', '#2E6B9E', '#6E747B', '#2F855A']
plt.rcParams.update({'font.family': 'sans-serif', 'font.size': 8, 'axes.spines.top': False,
                     'axes.spines.right': False, 'pdf.fonttype': 42})
def read(path):
    with (ROOT / path).open(newline='') as f:
        return list(csv.DictReader(f))
def one(rows, **kw):
    matches = [r for r in rows if all(r[k] == v for k, v in kw.items())]
    if len(matches) != 1:
        raise ValueError((kw, len(matches)))
    return matches[0]
def val(row, col): return float(row[col])
def axes():
    fig, ax = plt.subplots(1, 3, figsize=(10.5, 2.65), layout='constrained')
    for a in ax:
        a.grid(axis='y', alpha=.2); a.set_axisbelow(True)
    return fig, ax

def main():
    OUT.mkdir(parents=True, exist_ok=True)
    fig, ax = axes()
    rows = read('results/ccs_followup/tables/r3_n10_methods.csv')
    methods = ['r3_drqn_vanilla', 'r3_drqn_aux_yr']
    x = np.arange(len(methods)); w=.34
    for offset, col, label, color in [(-w/2, 'native_mean', 'Native total', COLORS[0]), (w/2, 'oracle_post_k_mean', 'Fixed-prefix continuation', COLORS[1])]:
        ax[0].bar(x+offset, [val(one(rows, method=m), col) for m in methods], w, label=label, color=color)
    matrix=read('results/review_reinforcements/tables/layer2_r3_matrix.csv')
    oracle=one(matrix, collector='oracle_dp', exploiter='oracle_dp')
    ax[0].axhline(val(oracle,'total_return'),color=COLORS[0],ls='--',lw=1,label='Bayes total')
    ax[0].axhline(val(oracle,'post_k_return'),color=COLORS[1],ls=':',lw=1,label='Bayes continuation')
    ax[0].set_xticks(x,['Reward only','Aux(y,r)']); ax[0].set_ylim(0, 23.5); ax[0].set_ylabel('Return'); ax[0].set_title('(a) Probe and continuation'); ax[0].legend(loc='upper center',ncol=2,fontsize=5.8,frameon=False)
    eta=read('results/review_reinforcements/tables/unified_voi_eta_table.csv')
    benchmarks=['R0','R1','R3_N10','Exp4_MultiBarrier']
    v=[val(one(eta,benchmark=b,method='drqn_aux_yr'),'voi_realization_eta') for b in benchmarks]
    planner=one(read('results/ccs_utilization/tables/ccs_exp4_methods.csv'),method='exp4_structural_planner')
    ax[1].bar(np.arange(4),v,color=COLORS[1],label='Aux(y,r)'); ax[1].scatter([3],[val(planner,'voi_eta')],color=COLORS[0],marker='D',s=27,label='Same-buffer planner',zorder=3)
    ax[1].set_xticks(range(4),['R0','R1','R3','Barrier']); ax[1].set_ylim(0, 1.22); ax[1].set_ylabel('VoI realization'); ax[1].set_title('(b) Information value'); ax[1].legend(loc='upper center',ncol=2,fontsize=6,frameon=False)
    f1=read('results/ccs_followup/tables/f1_audit_summary.csv')
    metrics=['total_mean','total_median','counterpart_total_mean','post_k_x3_rate']; labels=['Mean','Median','Partner','Probe %']; x=np.arange(4); w=.19
    for i,(dep,meth,label,color) in enumerate([('continuous','exp6_vanilla','Vanilla, continuous',COLORS[0]),('continuous','exp6_ccs_difftd','DiffTD, continuous',COLORS[1]),('opponent_restored','exp6_vanilla','Vanilla, restored',COLORS[2]),('opponent_restored','exp6_ccs_difftd','DiffTD, restored',COLORS[3])]):
        row=one(f1,deployment=dep,method=meth); vs=[val(row,k)*(100 if k=='post_k_x3_rate' else 1) for k in metrics]
        ax[2].bar(x+(i-1.5)*w,vs,w,label=label,color=color)
    ax[2].set_xticks(x,labels); ax[2].set_ylabel('Return / probe (%)'); ax[2].set_title('(c) Trust ladder'); ax[2].legend(fontsize=6,frameon=False)
    fig.savefig(OUT/'fig_exploration_utilization.pdf'); plt.close(fig)
    fig,ax=axes(); sweep=read('results/forced_bridge/tables/similarity_lambda_sweep.csv')
    for m,label,color in [('equiv_aux_yr_n4_b1','Four-family',COLORS[1]),('equiv_n2_pairA_b1','Two-family',COLORS[0])]:
        rs=sorted([r for r in sweep if r['trajectory']=='stag_to_chicken' and r['partner']=='self_xseed' and r['method']==m],key=lambda r:float(r['lambda_value']))
        ax[0].plot([val(r,'lambda_value') for r in rs],[val(r,'welfare_mean') for r in rs],marker='o',label=label,color=color)
    states = sorted([r for r in sweep if r['trajectory']=='stag_to_chicken' and r['partner']=='self_xseed' and r['method']=='equiv_aux_yr_n4_b1'], key=lambda r: float(r['lambda_value']))
    for previous, current in zip(states, states[1:]):
        if previous['pure_nash_cells'] != current['pure_nash_cells']:
            ax[0].axvspan(val(previous, 'lambda_value'), val(current, 'lambda_value'), color=COLORS[2], alpha=.12, label='Nash change interval')
    ax[0].set_xlabel('Interpolation $\\lambda$'); ax[0].set_ylabel('Self-play welfare'); ax[0].set_title('(a) Game interpolation'); ax[0].legend(fontsize=6,frameon=False)
    private=read('results/equiv_untie_maml/tables/ablation_private_label_methods.csv'); methods=['onehot_s128_aug','slot_unshared_pool_aug','equiv_shared_pool','equiv_shared_nopool']; x=np.arange(4)
    for j,(cond,label,color) in enumerate([('baseline_shared_labels','Shared',COLORS[1]),('independent_partner_labels','Private',COLORS[0])]):
        ax[1].bar(x+(j-.5)*.34,[val(one(private,condition=cond,method=m),'welfare_mean') for m in methods],.34,label=label,color=color)
    ax[1].set_xticks(x,['One-hot','Slot','Equiv.\npool','Equiv.\nno pool']); ax[1].set_ylabel('Self-play welfare'); ax[1].set_title('(b) Partner labels'); ax[1].legend(fontsize=6,frameon=False)
    adapt=read('results/equiv_untie_maml/tables/untie_maml_selfplay_methods.csv')
    for cond,m,label,color,style in [('baseline_shared_labels','equiv_maml2','Strict, shared',COLORS[2],'-'),('baseline_shared_labels','equiv_untie_head_maml2','Untie head, shared',COLORS[1],'-'),('independent_partner_labels','equiv_untie_head_maml2','Untie head, private',COLORS[0],'--')]:
        rs=sorted([r for r in adapt if r['condition']==cond and r['method']==m],key=lambda r:int(r['K']))
        ax[2].plot([int(r['K']) for r in rs],[val(r,'welfare_mean') for r in rs],marker='o',label=label,color=color,ls=style)
    ax[2].set_xticks([0,1,4,8]); ax[2].set_xlabel('Adaptation shots $K$'); ax[2].set_ylabel('Self-play welfare'); ax[2].set_title('(c) Inner-loop adaptation'); ax[2].legend(fontsize=6,frameon=False)
    fig.savefig(OUT/'fig_symmetry_untie.pdf'); plt.close(fig)
if __name__ == '__main__': main()
