"""DeepSets comparison with and without the global Npart-shape penalty."""
import pathlib as path, sys, json
import csv
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import awkward as ak
import uproot
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
project_dir=path.Path(__file__).resolve().parents[1];sys.path.insert(0,str(project_dir))
from analysis import data
from analysis.centrality import select_centrality
from analysis.cumulants import (cbwc, compare_estimators_common_classes,
                                prepare_groups, grouped_cbwc, quantities,
                                plot_cumulants)
from analysis.plotting import save_figure
from models import deepset, constrained_mlp

out=data.data_dir/'results/deepset'; edges=np.array([0,5,10,20,30,40,50,60,70,80]); labels=[f'{a}-{b}%' for a,b in zip(edges[:-1],edges[1:])]
N_EVENTS=500000
EPOCHS=20
SEED=12345
N_BOOTSTRAP=200

def lookup_refmult(npart,refmult,train,test):
    values=np.unique(refmult[train]); means=np.array([npart[train][refmult[train]==v].mean() for v in values])
    return np.interp(refmult[test],values,means)

def load_sets(n_events, sqrt_sNN=data.DEFAULT_SQRT_SNN):
    cache=data.data_dir/f'processed/deepset_events_{n_events}_vectorized_v4_snn{sqrt_sNN:g}.npz'
    source_file=data.data_dir/'raw/urqmd/combined.root'
    source_mtime=source_file.stat().st_mtime_ns
    if cache.exists():
        with np.load(cache,allow_pickle=False) as saved:
            if int(saved['source_mtime'])==source_mtime and float(saved['sqrt_sNN'])==sqrt_sNN:
                offsets=saved['offsets'];flat=saved['particle_features']
                event_id=np.flatnonzero(saved['npart'] > 0)
                sets=[flat[offsets[i]:offsets[i+1]].copy() for i in event_id]
                return sets,saved['npart'][event_id],saved['refmult'][event_id],saved['protons'][event_id],event_id
    particle_chunks=[]; event_lengths=[]; npart=[]; protons=[]; ref=[]
    mass=0.938272; ycm=np.arccosh(sqrt_sNN/(2*mass))
    with ThreadPoolExecutor(max_workers=16) as workers, uproot.open(source_file) as source:
      for a in source['urqmd'].iterate(['Npart','pid','px','py','pz'],entry_stop=n_events,
              step_size='256 MB',library='ak',decompression_executor=workers,
              interpretation_executor=workers):
        pid,px,py,pz=(a[k] for k in ('pid','px','py','pz'))
        pt=np.sqrt(px**2+py**2); m=ak.where(abs(pid)==211,.139570,ak.where(abs(pid)==321,.493677,0.))
        energy=np.sqrt(pt**2+pz**2+m**2); pzlab=np.cosh(ycm)*(pz+np.tanh(ycm)*energy)
        eta=np.arcsinh(pzlab/ak.where(pt>0,pt,np.nan))
        cut=((abs(pid)==211)|(abs(pid)==321))&(pt>.06)&(eta>0)&(eta<2.4)
        selected=[value[cut] for value in (px,py,pz,energy,pt,eta)]
        species=(abs(pid)==321)[cut]
        event_lengths.append(ak.to_numpy(ak.sum(cut,axis=1)))
        particle_chunks.append(np.column_stack([
            *[ak.to_numpy(ak.flatten(value,axis=None)) for value in selected],
            ak.to_numpy(ak.flatten(species,axis=None)).astype(np.float32)]))
        npart.append(ak.to_numpy(a['Npart']))
        ref.append(ak.to_numpy(ak.sum(cut,axis=1)))
        rap=np.arcsinh(pz/np.sqrt(pt**2+mass**2))
        proton_cut=(pid==2212)&(pt>.4)&(pt<2)&(rap>-.5)&(rap<0)
        protons.append(ak.to_numpy(ak.sum(proton_cut,axis=1)))
    npart=np.concatenate(npart); ref=np.concatenate(ref); protons=np.concatenate(protons)
    lengths=np.concatenate(event_lengths); offsets=np.r_[0,np.cumsum(lengths)]
    flat=np.concatenate(particle_chunks).astype(np.float32)
    data.save_events(cache,particle_features=flat,offsets=offsets,npart=npart,
                     refmult=ref,protons=protons,source_mtime=source_mtime,sqrt_sNN=sqrt_sNN)
    event_id=np.flatnonzero(npart > 0)
    sets=[flat[offsets[i]:offsets[i+1]] for i in event_id]
    return sets,npart[event_id],ref[event_id],protons[event_id],event_id

def savefig(fig, name):
    save_figure(fig, out, name)

def main():
  for s in ['png','pdf']:(out/s).mkdir(parents=True,exist_ok=True)
  sets,npart,ref,protons,event_id=load_sets(N_EVENTS);train,test=data.split_events(len(npart),.5,SEED)
  print(f'Retained {len(npart):,} inelastic events: {len(train):,} train / {len(test):,} test',flush=True)
  print('Training DeepSets without constraint',flush=True)
  models={'DeepSets':deepset.train([sets[i] for i in train],npart[train],event_counts=ref[train],epochs=EPOCHS,seed=SEED,verbose=True)}
  print('Training DeepSets with global constraint',flush=True)
  models['DeepSets + global constraint']=deepset.train([sets[i] for i in train],npart[train],event_counts=ref[train],histogram_weight=1.,epochs=EPOCHS,seed=SEED,verbose=True)
  x=np.column_stack([ref,np.array([event.sum(axis=0) if len(event) else np.zeros(7) for event in sets])])
  from models import mlp
  print('Training MLP without constraint',flush=True)
  models['MLP']=constrained_mlp.train(x[train],npart[train],histogram_weight=0.,epochs=60,seed=SEED,verbose=True)
  print('Training MLP with global constraint',flush=True)
  models['MLP + global constraint']=constrained_mlp.train(x[train],npart[train],histogram_weight=.1,epochs=60,seed=SEED,verbose=True)
  import torch
  model_dir=data.data_dir/'models/deepset'
  model_dir.mkdir(parents=True,exist_ok=True)
  for name,model in models.items():
    filename=name.lower().replace(' + global constraint','_constrained')
    torch.save(model.state_dict(),model_dir/f'{filename}.pt')
  (model_dir/'training_history.json').write_text(json.dumps(
      {name:model.training_history for name,model in models.items()},indent=2)+'\n')
  scores={'True Npart':npart[test],'RefMult':ref[test], 'RefMult lookup':lookup_refmult(npart,ref,train,test)}
  for name,model in models.items():
    scores[name]=deepset.predict(model,[sets[i] for i in test],event_counts=ref[test]) if name.startswith('DeepSets') else constrained_mlp.predict(model,x[test])
  data.save_events(data.data_dir/'predictions/deepset.npz', event_id=event_id[test],
      train_indices=train, test_indices=test, protons=protons[test],
      source=str(data.data_dir/'raw/urqmd/combined.root'), sqrt_sNN_assumed=data.DEFAULT_SQRT_SNN,
      **{name:scores[name] for name in scores})
  model_names=['RefMult lookup','DeepSets','DeepSets + global constraint','MLP','MLP + global constraint']
  colors=['#0072B2','#009E73','#56B4E9','#D55E00','#E69F00']
  metrics={name:dict(mae=float(np.mean(abs(scores[name]-npart[test]))),rmse=float(np.sqrt(np.mean((scores[name]-npart[test])**2)))) for name in model_names}
  prediction_bounds={name:dict(minimum=float(scores[name].min()),maximum=float(scores[name].max()),
      below_zero=int((scores[name]<0).sum()),above_394=int((scores[name]>394).sum()))
      for name in model_names}
  histogram_low=min(0,4*np.floor(min(scores[name].min() for name in model_names[1:])/4))
  histogram_high=max(400,4*np.ceil(max(scores[name].max() for name in model_names[1:])/4))
  fig,ax=plt.subplots(figsize=(8,5));bins=np.arange(histogram_low,histogram_high+4,4)
  ax.hist(scores['True Npart'],bins=bins,density=True,histtype='step',label='True Npart (held-out)',linewidth=1.8,color='#222222')
  for name,color in zip(model_names[1:],colors[1:]):
    ax.hist(scores[name],bins=bins,density=True,histtype='step',label=name,linewidth=1.6,color=color)
  ax.set_yscale('log');ax.set(xlabel='Npart',ylabel='Probability density');ax.legend(frameon=False);ax.grid(alpha=.2,which='both');fig.tight_layout()
  for s in ['png','pdf']:fig.savefig(out/s/f'npart_histograms.{s}',dpi=180)
  plt.close(fig)
  grid=np.arange(401);target=np.sort(npart[test]);target_cdf=np.searchsorted(target,grid,side='right')/len(target)
  fig,ax=plt.subplots(figsize=(8,5));ax.plot(grid,target_cdf,label='True Npart (held-out)',color='#222222')
  cdf_distance={}
  for name in model_names[1:]:
    ordered=np.sort(scores[name]);cdf=np.searchsorted(ordered,grid,side='right')/len(ordered)
    cdf_distance[name]=float(np.mean((cdf-target_cdf)**2));ax.plot(grid,cdf,label=name)
  ax.set(xlabel='Npart',ylabel='Cumulative probability');ax.grid(alpha=.2);ax.legend(frameon=False);savefig(fig,'npart_cdf')
  results={}
  estimator_scores={}
  for name in ['True Npart','RefMult','DeepSets','DeepSets + global constraint','MLP','MLP + global constraint']:
    score=npart[test] if name=='True Npart' else ref[test] if name=='RefMult' else scores[name]
    estimator_scores[name]=score
    sel=select_centrality(score,edges);results[name]=cbwc(protons[test],score,sel.masks)
  names=list(results)
  own_measured=np.stack([results[name] for name in names])
  quantity_labels=['C1','C2','C3','C4','C3/C2','C4/C2']
  measured=np.stack([quantities(value) for value in own_measured])
  q={name:measured[i] for i,name in enumerate(results)}
  # Paired event bootstrap: keep each estimator's observed centrality membership fixed,
  # then resample the same held-out events for all estimators and the truth reference.
  rng=np.random.default_rng(SEED+1);boot=[];bootstrap_weights=[]; names=list(results)
  selections={name:select_centrality(estimator_scores[name],edges).masks for name in names}
  bootstrap_groups={name:prepare_groups(protons[test],estimator_scores[name],selections[name]) for name in names}
  ref_masks=selections['RefMult']
  shared_groups={name:prepare_groups(protons[test],estimator_scores[name],ref_masks) for name in names}
  shared_ref_fine_groups={name:prepare_groups(protons[test],estimator_scores['RefMult'],ref_masks) for name in names}
  shared_class_raw=compare_estimators_common_classes(
      protons[test],estimator_scores,estimator_scores['RefMult'],edges)
  shared_class_measured=np.stack([quantities(shared_class_raw[name]) for name in names])
  shared_ref_fine_measured=np.stack([
      quantities(cbwc(protons[test],estimator_scores['RefMult'],ref_masks))
      for name in names])
  for b in range(N_BOOTSTRAP):
    index=rng.integers(0,len(test),len(test));weights=np.bincount(index,minlength=len(test));replica=[]
    if weights.max() > np.iinfo(np.uint16).max:
      raise OverflowError('Bootstrap event multiplicity exceeds the stored uint16 range.')
    bootstrap_weights.append(weights.astype(np.uint16))
    for name in names:
      raw=grouped_cbwc(bootstrap_groups[name],weights)
      replica.append(quantities(raw))
    boot.append(replica)
    if (b+1)%20 == 0: print(f'Paired bootstrap {b+1}/{N_BOOTSTRAP}',flush=True)
  boot=np.asarray(boot)
  shared_boot=[];shared_ref_fine_boot=[]
  # Reuse exactly the paired event resamples in the primary bootstrap.
  for weights in bootstrap_weights:
    shared_boot.append(np.stack([quantities(grouped_cbwc(shared_groups[name],weights)) for name in names]))
    shared_ref_fine_boot.append(np.stack([quantities(grouped_cbwc(shared_ref_fine_groups[name],weights)) for name in names]))
  shared_boot=np.asarray(shared_boot);shared_ref_fine_boot=np.asarray(shared_ref_fine_boot)
  if not all(np.isfinite(value).all() for value in
             (measured, boot, shared_class_measured, shared_boot)):
    raise ValueError('Undefined cumulant ratio: inspect C2 and fine-bin statistics before scoring.')
  errors=boot.std(axis=0,ddof=1)
  diff=measured-measured[0]
  diff_errors=(boot-boot[:,0:1]).std(axis=0,ddof=1)
  cols=['#222222','#0072B2','#009E73','#56B4E9','#D55E00','#E69F00']
  # Overall C4/C2 score: equal-weight MAE over the nine centrality classes.
  ratio_index=quantity_labels.index('C4/C2')
  ratio_errors=np.abs(diff[:,:,ratio_index])
  ratio_boot_errors=np.abs((boot-boot[:,0:1])[:,:,:,ratio_index])
  cumulant_score={}
  own_score_boot={}
  for i,name in enumerate(names[1:],start=1):
    replicas=np.mean(ratio_boot_errors[:,i,:],axis=1)
    own_score_boot[name]=replicas
    cumulant_score[name]={
      'mae_c4_c2':float(np.mean(ratio_errors[i])),
      'bootstrap_std':float(np.nanstd(replicas,ddof=1)),
      'per_centrality':{label:float(value) for label,value in zip(labels,ratio_errors[i])},
    }
  own_ref_score=own_score_boot['RefMult']
  for name in own_score_boot:
    delta=own_score_boot[name]-own_ref_score
    cumulant_score[name]['paired_difference_vs_refmult']={
      'mean':cumulant_score[name]['mae_c4_c2']-cumulant_score['RefMult']['mae_c4_c2'],
      'bootstrap_mean':float(np.mean(delta)),
      'ci95_low':float(np.quantile(delta,.025)),
      'ci95_high':float(np.quantile(delta,.975)),
      'bootstrap_fraction_lower':float(np.mean(delta<0)),
    }
  shared_ratio_error=np.abs((shared_boot-shared_boot[:,0:1])[:,:,:,ratio_index])
  shared_diff=shared_class_measured-shared_class_measured[0]
  shared_score_boot={name:np.mean(shared_ratio_error[:,i,:],axis=1)
                     for i,name in enumerate(names[1:],start=1)}
  shared_score={}
  for i,name in enumerate(names[1:],start=1):
    replicas=shared_score_boot[name]
    delta=replicas-shared_score_boot['RefMult']
    shared_score[name]={
      'mae_c4_c2':float(np.mean(np.abs(shared_diff[i,:,ratio_index]))),
      'bootstrap_std':float(np.nanstd(replicas,ddof=1)),
      'paired_difference_vs_refmult':{
        'mean':float(np.mean(np.abs(shared_diff[i,:,ratio_index]))-
                     np.mean(np.abs(shared_diff[1,:,ratio_index]))),
        'bootstrap_mean':float(np.mean(delta)),
        'ci95_low':float(np.quantile(delta,.025)),
        'ci95_high':float(np.quantile(delta,.975)),
        'bootstrap_fraction_lower':float(np.mean(delta<0)),
      },
    }
  fig,ax=plt.subplots(figsize=(9,5))
  score_names=list(cumulant_score)
  ax.bar(score_names,[cumulant_score[name]['mae_c4_c2'] for name in score_names],
         yerr=[cumulant_score[name]['bootstrap_std'] for name in score_names],
         capsize=3,color=cols[1:])
  ax.set(ylabel='Mean absolute C4/C2 difference from true Npart',
         title='Overall C4/C2 agreement across 0–80% centrality')
  ax.tick_params(axis='x',rotation=25);ax.grid(axis='y',alpha=.2)
  savefig(fig,'c4_c2_mae')
  fig,axes=plt.subplots(1,2,figsize=(13,5),sharey=True)
  for ax,replicas_by_name,point_scores,title in [
      (axes[0],own_score_boot,cumulant_score,'Estimator-defined classes'),
      (axes[1],shared_score_boot,shared_score,'Shared RefMult classes')]:
    model_labels=names[2:]
    point=[];low=[];high=[]
    reference=replicas_by_name['RefMult']
    for name in model_labels:
      delta=replicas_by_name[name]-reference
      point.append(point_scores[name]['mae_c4_c2']-point_scores['RefMult']['mae_c4_c2'])
      low.append(float(np.quantile(delta,.025)))
      high.append(float(np.quantile(delta,.975)))
    ax.hlines(np.arange(len(model_labels)),low,high,color='#0072B2')
    ax.plot(point,np.arange(len(model_labels)),'o',color='#0072B2')
    ax.axvline(0,color='.4',lw=1);ax.set_yticks(np.arange(len(model_labels)),model_labels)
    ax.set_title(title);ax.set_xlabel('C4/C2 MAE difference vs RefMult\n(negative favors model)');ax.grid(axis='x',alpha=.2)
  fig.suptitle('Paired bootstrap model comparison (95% percentile intervals)')
  savefig(fig,'c4_c2_paired_vs_refmult')
  per_class=ratio_errors[1:]
  per_class_error=ratio_boot_errors.std(axis=0,ddof=1)[1:]
  x=np.arange(len(labels));width=.15
  fig,ax=plt.subplots(figsize=(13,6))
  for i,name in enumerate(score_names):
    ax.bar(x+(i-(len(score_names)-1)/2)*width,per_class[i],width,
           yerr=per_class_error[i],capsize=2,label=name,color=cols[i+1])
  ax.set_xticks(x,labels);ax.set_xlabel('Centrality class')
  ax.set_ylabel('Absolute C4/C2 difference from true Npart')
  ax.set_title('C4/C2 error by centrality (paired bootstrap uncertainty)')
  ax.grid(axis='y',alpha=.2);ax.legend(frameon=False,ncols=2)
  savefig(fig,'c4_c2_mae_by_centrality')
  shared_diff=shared_class_measured-shared_class_measured[0]
  shared_ref_diff=shared_ref_fine_measured-shared_ref_fine_measured[0]
  shared_delta_boot=shared_boot-shared_boot[:,0:1]
  shared_ref_delta_boot=shared_ref_fine_boot-shared_ref_fine_boot[:,0:1]
  for stem,values,replicas,title in [
      ('cumulants_common_refmult_classes',shared_class_measured,shared_boot,
       'Shared RefMult broad classes; each estimator uses its own fine score'),
      ('cumulants_common_refmult_classes_and_fine_bins',shared_ref_fine_measured,shared_ref_fine_boot,
       'Shared RefMult broad classes and RefMult fine bins')]:
    fig,_=plot_cumulants(values,edges,errors=replicas.std(axis=0,ddof=1),
                         names=names,title=title)
    savefig(fig,stem)
    delta=values-values[0]
    delta_error=(replicas-replicas[:,0:1]).std(axis=0,ddof=1)
    fig,_=plot_cumulants(delta,edges,errors=delta_error,names=names,
                         differences=True,title=title+'; paired bootstrap differences')
    savefig(fig,f'{stem}_differences')
  fig,_=plot_cumulants(measured,edges,errors=errors,names=names,title='Proton cumulants with CBWC')
  savefig(fig,'cumulants');np.savez_compressed(out/'results.npz',**results)
  fig,_=plot_cumulants(diff,edges,errors=diff_errors,names=names,colors=cols,
                       differences=True,title='Differences from true Npart (paired bootstrap errors)')
  savefig(fig,'cumulant_differences')
  fig,axes=plt.subplots(1,2,figsize=(14,5))
  for ax,own,title in zip(axes,[False,True],['Common RefMult classes','Each predictor’s own classes']):
    for name,color in zip(model_names,colors):
      selection=select_centrality(scores[name],edges) if own else select_centrality(ref[test],edges)
      values=[float(abs(scores[name][mask]-npart[test][mask]).mean()) for mask in selection.masks]
      display_name='RefMult → Npart lookup' if name=='RefMult lookup' else name
      ax.plot(labels,values,marker='o',label=display_name,color=color)
    ax.set(title=title,xlabel='Centrality',ylabel='Npart MAE');ax.tick_params(axis='x',rotation=40);ax.grid(alpha=.2);ax.legend(fontsize=8,frameon=False)
  fig.suptitle('Npart MAE by centrality (raw RefMult excluded: different units)');savefig(fig,'mae_by_centrality')
  rows=[]
  for name in names:
    for j,label in enumerate(labels):rows.append(dict(estimator=name,centrality=label,events=int(select_centrality(npart[test] if name=='True Npart' else ref[test] if name=='RefMult' else scores[name],edges).masks[j].sum()),**{k:float(q[name][j,i]) for i,k in enumerate(quantity_labels)}))
  with (out/'cumulants.csv').open('w') as f:w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator="\n");w.writeheader();w.writerows(rows)
  (out/'metrics.json').write_text(json.dumps(dict(n_events=len(npart),n_source_events=N_EVENTS,inelastic_only=True,sqrt_sNN_assumed=data.DEFAULT_SQRT_SNN,seed=SEED,n_train=len(train),n_test=len(test),epochs={'DeepSets':EPOCHS,'MLP':60},n_bootstrap=N_BOOTSTRAP,centrality_tie_seed=12345,cdf_reference='held-out true Npart',prediction_bounds=prediction_bounds,regression=metrics,cdf_distance=cdf_distance,c4_c2_mae=cumulant_score,c4_c2_mae_shared_refmult_classes=shared_score),indent=2)+'\n')
  np.savez_compressed(out/'bootstrap.npz',cumulants=measured,bootstrap=boot,differences=diff,difference_bootstrap=boot-boot[:,0:1],
      shared_refmult_class_cumulants=shared_class_measured,shared_refmult_class_bootstrap=shared_boot,
      shared_refmult_class_differences=shared_diff,shared_refmult_class_difference_bootstrap=shared_delta_boot,
      shared_refmult_class_and_fine_cumulants=shared_ref_fine_measured,
      shared_refmult_class_and_fine_bootstrap=shared_ref_fine_boot,
      shared_refmult_class_and_fine_differences=shared_ref_diff,
      shared_refmult_class_and_fine_difference_bootstrap=shared_ref_delta_boot,
      bootstrap_weights=np.asarray(bootstrap_weights),
      centrality_edges=edges,fine_width=1.0,
      names=np.array(names),quantities=np.array(quantity_labels))
  ds_gain=metrics['DeepSets']['mae']-metrics['DeepSets + global constraint']['mae']
  mlp_gain=metrics['MLP']['mae']-metrics['MLP + global constraint']['mae']
  ds_cdf_gain=cdf_distance['DeepSets']-cdf_distance['DeepSets + global constraint']
  mlp_cdf_gain=cdf_distance['MLP']-cdf_distance['MLP + global constraint']
  def direction(value): return 'decreases' if value>0 else 'increases' if value<0 else 'is unchanged'
  (out/'report.md').write_text(
      '# DeepSets, MLP, and global-constraint comparison\n\n'
      f'The lab acceptance uses sqrt(sNN) = {data.DEFAULT_SQRT_SNN:g} GeV for the CM-to-lab boost.\n\n'
      f'This run reads {N_EVENTS:,} ROOT entries and retains {len(npart):,} inelastic events (Npart > 0), split into {len(train):,} training and {len(test):,} held-out events. DeepSets trains for {EPOCHS} epochs and the MLP for 60, with standardized Npart targets. DeepSets receives accepted-track sets plus RefMult at its prediction head; the MLP receives RefMult and event-level sums of the accepted-track features. The global soft-CDF penalty weights are 1.0 for DeepSets and 0.1 for the MLP.\n\n'
      'Each track input is an accepted pion or kaon with (px, py, pz, E, pT, eta, species). Protons and antiprotons are excluded from estimator inputs and used only for the proton cumulants. RefMult remains in the cumulant comparison. The Npart histogram compares true held-out Npart against the four neural-network predictions; raw RefMult and the calibrated RefMult lookup are excluded from that histogram. The lookup is included in the MAE plot as a RefMult-only calibrated baseline.\n\n'
      '![Npart histograms](png/npart_histograms.png)\n\n![Npart CDF](png/npart_cdf.png)\n\n![Cumulants](png/cumulants.png)\n\n![Cumulant differences](png/cumulant_differences.png)\n\n![Npart MAE by centrality](png/mae_by_centrality.png)\n\n'
      '![Overall C4/C2 MAE](png/c4_c2_mae.png)\n\n'
      '![C4/C2 absolute error by centrality](png/c4_c2_mae_by_centrality.png)\n\n'
      '![Paired score comparison with RefMult](png/c4_c2_paired_vs_refmult.png)\n\n'
      '![Shared RefMult classes](png/cumulants_common_refmult_classes.png)\n\n'
      '![Shared RefMult classes and fine bins](png/cumulants_common_refmult_classes_and_fine_bins.png)\n\n'
      '| Estimator | Mean absolute C4/C2 difference | Bootstrap std. |\n|---|---:|---:|\n'
      + ''.join(f"| {name} | {value['mae_c4_c2']:.4f} | {value['bootstrap_std']:.4f} |\n" for name,value in cumulant_score.items()) + '\n'
      + '| Estimator | Own-class score difference vs RefMult (95% paired CI) | Shared-RefMult-class difference (95% paired CI) |\n|---|---:|---:|\n'
      + ''.join(f"| {name} | {v['paired_difference_vs_refmult']['mean']:+.4f} [{v['paired_difference_vs_refmult']['ci95_low']:+.4f}, {v['paired_difference_vs_refmult']['ci95_high']:+.4f}] | {shared_score[name]['paired_difference_vs_refmult']['mean']:+.4f} [{shared_score[name]['paired_difference_vs_refmult']['ci95_low']:+.4f}, {shared_score[name]['paired_difference_vs_refmult']['ci95_high']:+.4f}] |\n" for name,v in cumulant_score.items() if name != 'RefMult') + '\n'
      + '| Predictor | MAE | RMSE |\n|---|---:|---:|\n'
      + ''.join(f"| {name} | {values['mae']:.3f} | {values['rmse']:.3f} |\n" for name,values in metrics.items()) + '\n'
      + '| Neural-network prediction | Held-out Npart CDF distance |\n|---|---:|\n'
      + ''.join(f'| {name} | {distance:.7f} |\n' for name,distance in cdf_distance.items()) + '\n'
      'Cumulants use descending rank with reproducibly randomized tied scores, shared 0–80% edges, population C1–C4, C3/C2 and C4/C2, and event-weighted unit-score CBWC. The primary cumulant plots use each estimator’s own broad classes. Two added controls use common RefMult broad classes: one retains each estimator’s own fine score, and one uses RefMult for every fine bin. The RefMult lookup is fit using training events only; raw RefMult is not assigned an Npart MAE.\n\n'
      'The overall cumulant score is the unweighted mean across the nine centrality classes of |(C4/C2)_estimator − (C4/C2)_true-Npart|. Lower is better; it is reported in C4/C2 units and includes RefMult. The paired score comparison reports model-minus-RefMult differences and 95% paired bootstrap percentile intervals; negative differences favor the model. Both estimator-defined classes and common RefMult classes are shown. These are conditional statistical intervals and do not include retraining or class-boundary variation.\n\n'
      f'Cumulant error bars use {N_BOOTSTRAP} paired event-bootstrap resamples of the held-out sample. Centrality memberships are held fixed to the original held-out rankings in each replica, so these conditional statistical errors do not include retraining or centrality-boundary variation.\n\n'
      f'With the global penalty, the DeepSets MAE {direction(ds_gain)} by {abs(ds_gain):.3f} and its CDF distance {direction(ds_cdf_gain)} by {abs(ds_cdf_gain):.7f}; the MLP MAE {direction(mlp_gain)} by {abs(mlp_gain):.3f} and its CDF distance {direction(mlp_cdf_gain)} by {abs(mlp_cdf_gain):.7f}. Distribution matching and event-by-event accuracy are distinct objectives, so interpret the CDF, MAE, centrality widths, and cumulant differences together. This is a single-seed exploratory comparison.\n')
  print(json.dumps(metrics,indent=2))
  write_interpretation(json.loads((out/'metrics.json').read_text()))


def write_interpretation(summary):
  """Add measured comparisons and diagnostic limits to the generated report."""
  own=summary['c4_c2_mae'];shared=summary['c4_c2_mae_shared_refmult_classes']
  best=min(own,key=lambda name:own[name]['mae_c4_c2'])
  no_gain=all(value['paired_difference_vs_refmult']['ci95_high']>=0
              for scheme in (own,shared) for name,value in scheme.items() if name!='RefMult')
  lines=['\n## Interpretation and checks\n',
      f"{best} has the smallest measured own-class C4/C2 error ({own[best]['mae_c4_c2']:.4f}). "
      'Own-class and shared-class comparisons answer different conditioning questions.\n',
      ('No model has a paired 95% interval wholly below zero in either grouping scheme; '
       'this run does not establish a clear cumulant improvement over RefMult.\n') if no_gain else
      ('Some paired intervals favor a model conditionally; independent-seed and bias closure '
       'are still needed before claiming a physical improvement.\n'),
      'The Npart-shape penalty is not a hard participant-count bound. The histogram shows '
      'all predictions, including tails outside [0,394]; predictions were not clipped in '
      'the metrics or cumulant calculations.\n',
      '| Network | Minimum prediction | Maximum prediction | Outside [0,394] |',
      '|---|---:|---:|---:|']
  for name,bounds in summary['prediction_bounds'].items():
    if name=='RefMult lookup':continue
    lines.append(f"| {name} | {bounds['minimum']:.3f} | {bounds['maximum']:.3f} | "
                 f"{bounds['below_zero']+bounds['above_394']} / {summary['n_test']:,} |")
  lines+=['\nPopulation cumulants remain sensitive to sparse fine-bin bias. Bootstrap '
      'intervals are conditional on the trained models and fixed class memberships; '
      'matching a global histogram does not establish preservation of proton fluctuations.\n',
      'Model checkpoints and batch-averaged normalized training MSE histories are in '
      '`data/models/deepset/`. Training histories are not validation curves.\n']
  report=out/'report.md'
  report.write_text(report.read_text().split('\n## Interpretation and checks',1)[0]+'\n'.join(lines))
if __name__=='__main__':main()
