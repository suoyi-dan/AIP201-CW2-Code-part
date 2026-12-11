# Academic Figure Skill Asset Confirmation (verified against assets/figures/)
# (a,b) Learning curves -> LineTrend/plot_posttraining.py -> param inherit
# (c) Paired breed accuracy -> cross-type inherit -> param inherit
# Asset data are fixed five-step curves; training has unequal 60/30 epoch budgets.
# Native rendering is structurally incompatible; all actual epochs/classes are retained.
import matplotlib as mpl
mpl.use('Agg')
# Academic Figure Skill Typography Baseline — COPY VERBATIM, place at TOP of script
mpl.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "Liberation Sans"],
    "font.size": 8,
    "axes.titlesize": 8,
    "axes.labelsize": 8,
    "xtick.labelsize": 7,
    "ytick.labelsize": 7,
    "legend.fontsize": 8,
    "figure.titlesize": 9,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.linewidth": 0.6,
    "xtick.direction": "out",
    "ytick.direction": "out",
    "xtick.major.width": 0.6,
    "ytick.major.width": 0.6,
    "legend.frameon": False,
})
# Academic Figure Skill Nature/Cell/Science Color Palette -- COPY VERBATIM
CATEGORICAL = ["#2166AC", "#B2182B", "#1B7837", "#F1A340", "#762A83", "#666666"]
CATEGORICAL_EXTENDED = [
    "#2166AC", "#B2182B", "#1B7837", "#F1A340", "#762A83", "#666666",
    "#4393C3", "#D6604D", "#5AAE61", "#B35806", "#9970AB", "#999999",
]
DIVERGING   = ["#2166AC", "#F7F7F7", "#B2182B"]
SEQUENTIAL  = ["#F7FBFF", "#6BAED6", "#08306B"]
ACCENT_RED  = "#B2182B"
GREY        = "#999999"
BLACK       = "#222222"
# Academic Figure Skill Export Baseline — COPY VERBATIM
mpl.rcParams.update({
    "pdf.fonttype": 42,
    "svg.fonttype": "none",
    "savefig.bbox": "tight",
    "savefig.dpi": 300,
})


def save_cns_figure(fig, filename):
    """Standard Academic Figure Skill export: vector PDF + 300dpi PNG preview."""
    fig.savefig(f"{filename}.pdf", bbox_inches="tight", dpi=300)
    fig.savefig(f"{filename}.png", bbox_inches="tight", dpi=300)


import json
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
from cw2.data import read_manifest
from cw2.analysis import save_csv

ROOT = Path(__file__).resolve().parent


def main():
    output = ROOT / 'report' / 'figures'
    output.mkdir(parents=True, exist_ok=True)
    source_rows = []
    histories = {}
    for method in ('scratch', 'frozen'):
        histories[method] = []
        for seed in (42,43,44):
            h = json.loads((ROOT / 'runs' / f'{method}_seed{seed}' / 'history.json').read_text())
            expected = 60 if method == 'scratch' else 30
            assert len(h['val_loss']) == expected
            assert all(np.isfinite(h[key]).all() for key in h)
            histories[method].append(h)
            for i in range(expected):
                source_rows.append({'method': method, 'seed': seed, 'epoch': i+1,
                                    **{key: values[i] for key, values in h.items()}})
    save_csv(ROOT / 'results' / 'figure_learning_source.csv', source_rows)
    fig, axes = plt.subplots(1,2,figsize=(89/25.4, 57/25.4), layout='constrained')
    for method, color, style, label in [('scratch', CATEGORICAL[0], '-', 'Scratch'),
                                       ('frozen', CATEGORICAL[1], '--', 'Frozen')]:
        for ax, key in zip(axes, ('val_loss','val_acc')):
            values = np.array([h[key] for h in histories[method]])
            if key == 'val_acc':
                values = values * 100
            x = np.arange(1, values.shape[1]+1)
            center, sd = values.mean(0), values.std(0,ddof=1)
            ax.plot(x, center, color=color, linestyle=style, linewidth=1, label=label)
            ax.fill_between(x,center-sd,center+sd,color=color,alpha=0.15,linewidth=0)
            ax.set_xlabel('Epoch')
    axes[0].set_ylabel('Validation loss')
    axes[1].set_ylabel('Validation accuracy (%)')
    axes[0].set_title('(a)', loc='left', fontweight='bold')
    axes[1].set_title('(b)', loc='left', fontweight='bold')
    axes[0].legend(loc='upper center',bbox_to_anchor=(1.1,1.42),ncol=2,fontsize=7)
    save_cns_figure(fig, output/'learning_curves')
    plt.close(fig)
    rows = read_manifest(ROOT / 'results' / 'per_class_seed42.csv')
    scratch = {int(r['label']):r for r in rows if r['method']=='scratch'}
    frozen = {int(r['label']):r for r in rows if r['method']=='frozen'}
    assert set(scratch) == set(frozen) == set(range(37))
    fig, ax = plt.subplots(figsize=(89/25.4,65/25.4), layout='constrained')
    ax.plot([0,100],[0,100],color=GREY,linestyle='--',linewidth=0.6)
    for species, label, marker, color in [('1','Cat','o',CATEGORICAL[0]),
                                         ('2','Dog','^',CATEGORICAL[3])]:
        labels = [i for i in range(37) if scratch[i]['species']==species]
        ax.scatter([float(scratch[i]['accuracy'])*100 for i in labels],
                   [float(frozen[i]['accuracy'])*100 for i in labels],
                   label=label,marker=marker,color=color,s=18,alpha=0.8,edgecolors=BLACK,linewidths=0.3)
    ax.set(xlabel='Scratch breed accuracy (%)',ylabel='Frozen breed accuracy (%)',xlim=(-2,102),ylim=(-2,102))
    ax.legend(loc='lower center',bbox_to_anchor=(0.5,1.01),ncol=2)
    save_cns_figure(fig,output/'breed_comparison')
    plt.close(fig)
    for method, color in [('scratch',CATEGORICAL[0]),('frozen',CATEGORICAL[1])]:
        h = histories[method][0]
        fig, axes = plt.subplots(1,2,figsize=(183/25.4,60/25.4), layout='constrained')
        for ax,key in zip(axes,('loss','acc')):
            for split,style in [('train','--'),('val','-')]:
                ax.plot(np.arange(1,len(h[f'{split}_{key}'])+1),h[f'{split}_{key}'],
                        color=color,linestyle=style,label=split,linewidth=1)
            ax.set(xlabel='Epoch',ylabel=key)
            ax.legend(loc='upper center',bbox_to_anchor=(0.5,1.2),ncol=2)
        save_cns_figure(fig,output/f'{method}_seed42_train_validation')
        plt.close(fig)
    qa = {
        'intent': 'Compare validation learning dynamics and breed-level transfer behavior.',
        'learning_curves': {'n': 'three training seeds, same frozen split', 'center':'mean',
                            'band':'sample SD, not confidence interval','all_epochs_included':True},
        'breed_scatter': {'n':'all 37 breeds','seed':42,'reference_line':'equal accuracy',
                          'all_classes_included':True},
        'statistical_test': 'Tables: exact paired McNemar on 3661 unique test images; one prespecified comparison, no multiplicity correction.',
        'source_traceability': ['results/figure_learning_source.csv','results/per_class_seed42.csv'],
        'exports':'vector PDF with embedded TrueType fonts and 300 dpi PNG',
        'style_source':'LineTrend inspected; param inheritance because fixed unequal-duration histories do not match five-step asset.',
        'rendered_visual_review':'pending',
    }
    (ROOT/'results'/'figure_qa.json').write_text(json.dumps(qa,indent=2),encoding='utf-8')
    print('Publication figures generated with complete source data.')


if __name__ == '__main__':
    main()
