"""Reproduce the S23B/C rank statistics from the packaged per-molecule scores."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata, spearmanr
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm

from common import BINS, GROUPS, STORE, save_json

PACKAGE_DIR = Path(__file__).resolve().parent

LABELS={1:'KIBA active',0:'KIBA LUDe decoy'}
REFERENCES={'active':'Band training active','decoy':'Band training decoy'}


def group_stats(frame):
    return dict(molecules=len(frame),median_score=frame.score.median(),median_global_rank=frame.full_rank.median(),
                median_top_percent=frame.top_percent.median(),pct_in_top1=100*frame.top_percent.le(1).mean(),
                pct_in_top5=100*frame.top_percent.le(5).mean())


def correlations(group):
    # Standardized midranks, recalculated within each KIBA label.
    vectors=np.asfortranarray(np.column_stack([rankdata(group[c],method='average') for c in ['score','sim_active','sim_decoy']]))
    vectors-=vectors.mean(axis=0)
    vectors/=np.linalg.norm(vectors,axis=0)
    R=vectors.T@vectors
    result={}
    for target,x,z in [('active',1,2),('decoy',2,1)]:
        # Remove the linear association with the other similarity's rank from both ranks.
        rx=vectors[:,x]-R[x,z]*vectors[:,z]
        ry=vectors[:,0]-R[0,z]*vectors[:,z]
        partial=np.dot(rx,ry)/(np.linalg.norm(rx)*np.linalg.norm(ry))
        check=(R[0,x]-R[0,z]*R[x,z])/np.sqrt((1-R[0,z]**2)*(1-R[x,z]**2))
        np.testing.assert_allclose(partial,check,rtol=0,atol=1e-10)
        np.testing.assert_allclose(-R[0,x],spearmanr(group['sim_'+target],group.full_rank).statistic,
                                   atol=1e-10,rtol=0)
        result[target]=dict(spearman_score=R[0,x],spearman_global_rank=-R[0,x],
                            partial_spearman_score=partial,correlation_between_similarities=R[1,2])
    return result


def plot_full(frame, output_dir):
    fig,axes=plt.subplots(2,2,figsize=(9.6,7.1),sharex=True,sharey=True,layout='constrained')
    for i,truth in enumerate([1,0]):
        part=frame.loc[frame.label.eq(truth)]
        for j,ref in enumerate(REFERENCES):
            ax=axes[i,j]
            x='sim_'+ref
            img=ax.hexbin(part[x],part.top_percent,gridsize=(48,35),extent=(.05,.83,0,100),mincnt=1,
                          cmap='Blues',norm=LogNorm(vmin=1,vmax=10000),linewidths=0)
            b=part.groupby(pd.cut(part[x],np.arange(.05,.851,.025),right=False),observed=True)
            trend=b.agg(x=(x,'median'),y=('top_percent','median'),n=('score','size'))
            trend=trend.loc[trend.n>=30]
            ax.plot(trend.x,trend.y,'o-',label='Bin median (n ≥ 30)',color='#ac481b',markersize=3,linewidth=1.7)
            ax.set_title(LABELS[truth]+' vs. '+REFERENCES[ref],fontsize=11)
            if j==0:
                ax.set_ylabel('Full-library rank (top %)')
            if i==1:
                ax.set_xlabel('Maximum training-set Tanimoto')
    axes[0,0].set_ylim(100.5,-.5)
    axes[0,0].legend(loc='lower right',fontsize=8)
    fig.colorbar(img,ax=axes.ravel().tolist(),label='Molecules per cell')
    fig.savefig(output_dir/'similarity_vs_rank.png',dpi=200)
    plt.close(fig)


def main(input_path, output_dir, reference_ranks=None):
    cols=['molecule_id','label','score','in_primary_test','sim_active','sim_decoy']
    all_data=pd.read_csv(input_path,usecols=cols,dtype={'score':'float32'},float_precision='round_trip')
    output_dir.mkdir(parents=True, exist_ok=True)
    correlations_out,bins_out,quartiles_out,joint_out=[],[],[],[]
    for cohort,frame in [('exclude_conflicts',all_data.loc[all_data.in_primary_test].copy()),('active_priority',all_data.copy())]:
        n=len(frame)
        frame['full_rank']=frame.score.rank(ascending=False,method='average')
        frame['top_percent']=100*frame.full_rank/n
        assert frame.full_rank.min()>=1 and frame.full_rank.max()<=n
        for label in LABELS:
            group=frame.loc[frame.label.eq(label)].copy()
            corr=correlations(group)
            for ref,name in REFERENCES.items():
                group['bin_'+ref]=pd.cut(group['sim_'+ref],BINS,labels=GROUPS,right=False)
                meta=dict(cohort=cohort,query=LABELS[label],reference=name)
                correlations_out.append(dict(**meta,n_class=len(group),n_library=n,**corr[ref]))
                for b,g in group.groupby('bin_'+ref,observed=True):
                    bins_out.append(dict(**meta,similarity_bin=str(b),**group_stats(g)))
                q1,q3=group['sim_'+ref].quantile([.25,.75])
                for b,subset,edge in [('low',group.loc[group['sim_'+ref]<=q1],q1),
                                      ('high',group.loc[group['sim_'+ref]>=q3],q3)]:
                    quartiles_out.append(dict(**meta,quartile=b,inclusive_cutoff=edge,**group_stats(subset)))
            for (a,b),g in group.groupby(['bin_active','bin_decoy'],observed=True):
                joint_out.append(dict(cohort=cohort,query=LABELS[label],active_similarity_bin=str(a),
                                     decoy_similarity_bin=str(b),**group_stats(g)))
        if cohort=='exclude_conflicts':
            assert frame.label.value_counts().to_dict()=={0:501864,1:16789}
            if reference_ranks is not None:
                previous=pd.read_csv(reference_ranks,usecols=['molecule_id','full_rank']).set_index('molecule_id')
                subset=frame.loc[frame.label.eq(1)].set_index('molecule_id')
                np.testing.assert_array_equal(subset.full_rank,previous.loc[subset.index,'full_rank'])
            frame[['molecule_id','full_rank','top_percent','sim_active','sim_decoy','label','score']].to_csv(
                output_dir/'primary_per_molecule_ranks.csv.gz',index=False,compression=STORE)
            plot_full(frame, output_dir)
    summary=pd.DataFrame(correlations_out)
    for data,name in [(summary,'rank_correlations'),(bins_out,'rank_by_similarity_bin'),
                      (quartiles_out,'rank_by_similarity_quartile'),(joint_out,'rank_by_two_similarities')]:
        pd.DataFrame(data).to_csv(output_dir/(name+'.csv'),index=False)
    save_json(output_dir/'rank_methods.json',dict(score='original molecular KinSPEC classifier score for active',
        rank='descending score across the specified entire KIBA library; ties averaged; top percent = 100 * rank / N',
        correlation='within each KIBA class, Spearman correlation between nearest Tanimoto and predicted score',
        partial='within-class midrank correlation after residualizing both score and similarity ranks on the other similarity rank',
        quartiles='each class and reference gets its own lower and upper quartiles, including ties at the boundary; fixed Tanimoto bins are saved separately'))
    print(summary.to_string(index=False),flush=True)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, default=PACKAGE_DIR/'per_molecule_nearest.csv.gz',
                        help='Per-molecule scores and nearest-neighbour similarities.')
    parser.add_argument('--output-dir', type=Path, default=PACKAGE_DIR/'reproduced'/'results',
                        help='Directory for regenerated tables, ranks and plot.')
    parser.add_argument('--reference-ranks', type=Path,
                        help='Optional archived active ranks to cross-check by molecule ID.')
    args = parser.parse_args()
    main(args.input, args.output_dir, args.reference_ranks)
