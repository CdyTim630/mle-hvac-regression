"""One fixed prior-month genuinely forward OOF household residual correction.

Array-only calibration; no model fitting or inference. Frozen September offsets
would remain fixed throughout October-December if later checks ever pass.
"""
from pathlib import Path
from datetime import datetime,timezone
import argparse,hashlib,json,sys
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'experiments/results/optimization_v10/household_residual_calibration'
CONFIG={'minimum_days':7,'minimum_observed_rows':96,'minimum_prior_HH_observed':672,'shrink_pseudo_days':14,'weight':.5}
FOLDS={'april':{'month':4,'calibration':'march'},'september':{'month':9,'calibration':'august'}}


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(1048576),b''):h.update(b)
    return h.hexdigest()


def save(path,value):
    path.parent.mkdir(parents=True,exist_ok=True)
    if path.exists():assert json.loads(path.read_text())==value,f'Changed artifact {path}'
    else:path.write_text(json.dumps(value,indent=2,allow_nan=False)+'\n')


def calibrator(prior,calibration,prediction):
    """Only earlier labels and previous-month OOF labels enter the offsets."""
    assert len(calibration)==len(prediction)
    counts=prior.loc[prior.indoor_temperature.notna()].groupby('household_id').size()
    frame=calibration[['household_id','timestamp','indoor_temperature']].copy()
    frame['residual']=frame.indoor_temperature.to_numpy(float)-prediction
    frame=frame.loc[np.isfinite(frame.residual)].copy();frame['day']=frame.timestamp.dt.floor('D')
    daily=frame.groupby(['household_id','day']).residual.median()
    result=daily.groupby('household_id').agg(bias='median',days='count')
    result['observed_rows']=frame.groupby('household_id').size()
    result['prior_observed']=counts.reindex(result.index).fillna(0).astype(int)
    result['eligible']=result.days.ge(CONFIG['minimum_days'])&result.observed_rows.ge(CONFIG['minimum_observed_rows'])&result.prior_observed.ge(CONFIG['minimum_prior_HH_observed'])
    result['offset']=np.where(result.eligible,CONFIG['weight']*result.days/(result.days+CONFIG['shrink_pseudo_days'])*result.bias,0.)
    return result


def apply_offsets(table,query):
    return query.household_id.map(table.offset).fillna(0).to_numpy(float)


def selfcheck():
    prior=pd.DataFrame({'household_id':[1]*672+[2]*671,'indoor_temperature':[70.]*(672+671)})
    records=[]
    for hh in [1,2]:
        for day in range(1,8):
            for step in range(16):records.append((hh,pd.Timestamp(f'2017-03-{day:02d}',tz='UTC')+pd.Timedelta(minutes=30*step),71.))
    calibration=pd.DataFrame(records,columns=['household_id','timestamp','indoor_temperature']);p=np.full(len(calibration),70.)
    table=calibrator(prior,calibration,p)
    np.testing.assert_allclose(table.loc[1,'offset'],.5*7/(7+14),rtol=0,atol=1e-15)
    assert table.loc[2,'offset']==0 and table.loc[1,'days']==7
    query=pd.DataFrame({'household_id':[1,2,999],'indoor_temperature':[1e6,-1e6,np.nan]});before=apply_offsets(table,query)
    query.indoor_temperature=999;np.testing.assert_array_equal(before,apply_offsets(table,query));assert before[-1]==0
    order=np.arange(len(calibration))[::-1];pd.testing.assert_frame_equal(table,calibrator(prior,calibration.iloc[order],p[order]))
    short=calibration.loc[calibration.timestamp.dt.day.le(6)];assert calibrator(prior,short,np.full(len(short),70.)).offset.eq(0).all()
    sparse=calibration.groupby('household_id').head(95);assert calibrator(prior,sparse,np.full(len(sparse),70.)).offset.eq(0).all()
    return {'exact_fixed_shrink':True,'prior672_support_gate':True,'minimum7days96rows':True,'unseen_zero_offset':True,
            'query_target_invariance':True,'arbitrary_row_order':True,'daily_medians_before_HH_median':True}


def paths_for(fold):
    calibration=FOLDS[fold]['calibration']
    return {'calibration_ids':f'optimized/frozen_v4/{calibration}/ids.npy','calibration_prediction':f'optimized/frozen_v4/{calibration}/predictions.npy',
            'calibration_run':f'optimized/frozen_v4/{calibration}/run_validate.json','calibration_recipe':f'optimized/frozen_v4/{calibration}/recipe.json','calibration_metrics':f'optimized/frozen_v4/{calibration}/metrics.json',
            'baseline_ids':f'experiments/results/neural/residual_mlp_long/{fold}_ids.npy',
            'baseline_prediction':f'experiments/results/neural/{fold}_frozen_v3_development.npy'}


def prepare():
    paths={fold:paths_for(fold) for fold in FOLDS};files={Path(__file__),ROOT/'ntu-115-1-ml-learning-tech-reg-game/train.csv'}
    for x in paths.values():files.update(ROOT/p for p in x.values())
    plan={'declared_utc':json.loads((OUT/'plan.json').read_text())['declared_utc'] if (OUT/'plan.json').exists() else datetime.now(timezone.utc).isoformat(),'hypothesis':'Mature-household recent OOF indoor bias partly persists to the next month; daily robust medians and fixed shrink may help.',
        'config':CONFIG,'target':'indoor_temperature','candidate_count':1,'paths':paths,'folds':FOLDS,
        'source_sha256':{str(p.relative_to(ROOT)):sha(p) for p in sorted(files)},'selfcheck':selfcheck(),
        'offset':'0.5 * n_observed_days / (n_observed_days+14) * median(daily median(truth-forward_OOF_prediction)); support gates or0',
        'no_global_nonzero_prior_no_cap_no_weight_search':True,'no_model_fit_or_inference':True,
        'baseline_limitations':'Existing full-indoor development analogues: April strong_physical selected2477 versus fixed_v4 calibration2223; thermal1800/local220, neural development weights and histories differ from fresh fixed recipe checks. Both months reused; not independent holdout.',
        'cold_start_guard':'Require>=672 observed indoor labels for household before calibration model training cutoff; avoids transferring previously unseen-house bias after target model learns that house.',
        'acceptance':{'both_indoor_delta_le':0.,'mean_equal_month_weighted_delta_le':-.001,'indoor_weight':.4},
        'failure_policy':'Both development folds are cheap array-only checks; if either gate fails stop, no alternate cap/weight/shrink or confirmation.',
        'if_development_passes':'Separate frozen leakage-safe winter and >=3month same-model/same-calibration horizon required. No direct production approval.',
        'winter_requirement':'Residual calibration September predictions must be from April-August trained indoor model; existing standard September Jan-Aug predictions are forbidden for this stress check.',
        'production_label_availability':'Only September OOF labels available; September-derived offsets fixed throughout all October-December. Never update from test labels.',
        'prior_diagnostics':'March/August OOF residual stability/coverage read before plan; no new April/September candidate scores before freeze.'}
    save(OUT/'plan.json',plan);print(json.dumps({'prepared':True,'plan_sha256':sha(OUT/'plan.json'),'source_sha256':sha(__file__),'selfcheck':plan['selfcheck']},indent=2))


def run(replay=False):
    assert 'lightgbm' not in sys.modules and 'torch' not in sys.modules
    plan=json.loads((OUT/'plan.json').read_text());assert plan['config']==CONFIG
    for path,digest in plan['source_sha256'].items():assert sha(ROOT/path)==digest,path
    raw=pd.read_csv(ROOT/'ntu-115-1-ml-learning-tech-reg-game/train.csv',usecols=['id','timestamp','household_id','indoor_temperature'])
    raw.timestamp=pd.to_datetime(raw.timestamp,utc=True);reports={}
    for fold,definition in FOLDS.items():
        month=definition['month'];paths=plan['paths'][fold]
        prior=raw.loc[raw.timestamp.dt.month.lt(month-1)];calibration=raw.loc[raw.timestamp.dt.month.eq(month-1)].reset_index(drop=True)
        valid=raw.loc[raw.timestamp.dt.month.eq(month)].reset_index(drop=True)
        runinfo=json.loads((ROOT/paths['calibration_run']).read_text())
        assert runinfo['training_before']==f'2017-{month-1:02d}-01'
        assert json.loads((ROOT/paths['calibration_metrics']).read_text())['fixed_rounds_no_validation_selection']
        np.testing.assert_array_equal(np.load(ROOT/paths['calibration_ids']),calibration.id)
        np.testing.assert_array_equal(np.load(ROOT/paths['baseline_ids']),valid.id)
        table=calibrator(prior,calibration,np.load(ROOT/paths['calibration_prediction'])[:,0])
        offset=apply_offsets(table,valid[['household_id']]);baseline=np.load(ROOT/paths['baseline_prediction'])[:,0].astype(float);candidate=baseline+offset
        assert np.isfinite(candidate).all();truth=valid.indoor_temperature.to_numpy(float);observed=np.isfinite(truth)
        before=float(np.abs(truth[observed]-baseline[observed]).mean());after=float(np.abs(truth[observed]-candidate[observed]).mean())
        report={'baseline_mae':before,'candidate_mae':after,'indoor_delta':after-before,'weighted_delta':.4*(after-before),'observed_rows':int(observed.sum()),
                'eligible_calibration_households':int(table.eligible.sum()),'nonzero_query_rows':int((offset!=0).sum()),'query_rows':len(valid),
                'offset_min':float(offset.min()),'offset_max':float(offset.max()),'offset_mean_absolute':float(np.abs(offset).mean()),
                'plan_sha256':sha(OUT/'plan.json')}
        directory=OUT/fold;directory.mkdir(exist_ok=True)
        for name,value in [('ids',valid.id.to_numpy()),('offset',offset),('candidate',candidate),('baseline',baseline)]:
            path=directory/f'{name}.npy'
            if replay:np.testing.assert_array_equal(np.load(path),value)
            else:
                assert not path.exists();np.save(path,value)
        csv=table.to_csv()
        if replay:assert (directory/'offsets.csv').read_text()==csv
        else:(directory/'offsets.csv').write_text(csv)
        save(directory/'metrics.json',report);reports[fold]=report;print(fold,json.dumps(report),flush=True)
    delta=[r['indoor_delta'] for r in reports.values()];gates={'both_nonworse':all(d<=0 for d in delta),'mean_weighted_le_minus001':.4*float(np.mean(delta))<=-.001}
    result={'passed':all(gates.values()),'gates':gates,'mean_weighted_delta':.4*float(np.mean(delta)),'production_eligible':False,'confirmation_run':False,'plan_sha256':sha(OUT/'plan.json')}
    save(OUT/'selection.json',result)
    if replay:save(OUT/'replay_audit.json',{'passed':True,'no_model_library_imports_fitting_or_inference':True,'arrays_offsets_metrics_selection_exact':True})
    print(json.dumps(result,indent=2))

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('mode',choices=['selfcheck','prepare','run','replay']);args=parser.parse_args()
    if args.mode=='selfcheck':print(json.dumps(selfcheck(),indent=2))
    elif args.mode=='prepare':prepare()
    else:run(args.mode=='replay')
