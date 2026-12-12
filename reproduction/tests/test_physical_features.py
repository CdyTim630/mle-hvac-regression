"""Behavioral leakage and horizon checks for the experimental physical features."""
import unittest

import numpy as np
import pandas as pd

from experiments.feature_search import extra_features, thermal_features, mask_future_horizon
from train_hvac import TARGETS, NUMERIC


def example_data():
    rows=[]
    for step in range(48):
        for household in (1,2):
            if household==1 and step in (5,6):
                continue
            row={'id':2*step+household,
                 'timestamp':pd.Timestamp('2017-09-30',tz='UTC')+pd.Timedelta(minutes=30*step),
                 'household_id':household,
                 'Schedule':('Home','Away','Sleep')[step//8%3],
                 'Indoor_CoolSetpoint':72+step*.1+household,
                 'Indoor_HeatSetpoint':62+step*.08+household,
                 'Outdoor_Temperature':40+step*.7+household*3,
                 'Outdoor_Humidity':40+step%20}
            row.update(dict(zip(TARGETS,[70+step*.05,2,1,3])))
            rows.append(row)
    all_rows=pd.DataFrame(rows)
    cut=pd.Timestamp('2017-09-30 12:00',tz='UTC')
    return all_rows.loc[all_rows.timestamp<cut].copy(), all_rows.loc[all_rows.timestamp>=cut].drop(columns=TARGETS).copy()


def keyed_features(train,test,causal=True):
    e1,e2=extra_features(train,test)
    r1,r2=thermal_features(train,test)
    e=pd.concat([e1,e2],ignore_index=True)
    if causal:e=e.loc[:,~e.columns.str.startswith('future_')]
    r=pd.concat([r1,r2],ignore_index=True)
    ids=pd.concat([train.id,test.id],ignore_index=True)
    return pd.concat([e,r],axis=1).set_axis(ids).sort_index()


class PhysicalFeatureBehaviorTests(unittest.TestCase):
    def test_future_covariates_do_not_change_causal_prefix(self):
        train,test=example_data()
        expected=keyed_features(train,test)
        changed=test.copy()
        boundary=pd.Timestamp('2017-09-30 17:00',tz='UTC')
        future=changed.timestamp>boundary
        changed.loc[future,NUMERIC]=[95.,40.,-20.,99.]
        changed.loc[future,'Schedule']='custom_999'
        actual=keyed_features(train,changed)
        raw=pd.concat([train,test],ignore_index=True)
        prefix=raw.loc[raw.timestamp<=boundary,'id']
        pd.testing.assert_frame_equal(expected.loc[prefix],actual.loc[prefix])
        self.assertFalse(expected.equals(actual),'The perturbation must affect later features.')

    def test_targets_are_never_used_even_for_lead_features(self):
        train,test=example_data()
        expected=keyed_features(train,test,causal=False)
        changed=train.copy()
        changed[TARGETS]=np.arange(len(train)*4).reshape(-1,4)*1e8
        changed.loc[changed.index[::3],TARGETS]=np.nan
        pd.testing.assert_frame_equal(expected,keyed_features(changed,test,causal=False))

    def test_household_history_is_isolated(self):
        train,test=example_data()
        expected=keyed_features(train,test,causal=False)
        a,b=train.copy(),test.copy()
        for frame in (a,b):
            hh2=frame.household_id.eq(2)
            frame.loc[hh2,NUMERIC]=[90.,45.,-15.,95.]
            frame.loc[hh2,'Schedule']='custom_123'
        actual=keyed_features(a,b,causal=False)
        own_ids=pd.concat([train,test]).loc[lambda x:x.household_id.eq(1),'id']
        pd.testing.assert_frame_equal(expected.loc[own_ids],actual.loc[own_ids])

    def test_lags_and_leads_use_elapsed_time_across_gaps(self):
        train,test=example_data()
        x=keyed_features(train,test,causal=False)
        # Household 1 lacks steps 5 and 6. Step 7's 2-step lag is missing,
        # while its 3-step lag points to observed step 4, not three stored rows.
        self.assertTrue(np.isnan(x.loc[15,'Indoor_CoolSetpoint_lag_2']))
        self.assertAlmostEqual(x.loc[15,'Indoor_CoolSetpoint_lag_3'],73.4,places=4)
        self.assertTrue(np.isnan(x.loc[9,'future_Indoor_CoolSetpoint_1']))
        self.assertTrue(np.isnan(x.loc[9,'future_Indoor_CoolSetpoint_2']))
        self.assertAlmostEqual(x.loc[9,'future_Indoor_CoolSetpoint_6'],74.,places=4)

    def test_shuffled_rows_and_indices_preserve_identity(self):
        train,test=example_data()
        expected=keyed_features(train,test,causal=False)
        a=train.sample(frac=1,random_state=2);b=test.sample(frac=1,random_state=3)
        a.index=np.arange(len(a))*7+200;b.index=np.arange(len(b))*11+1000
        pd.testing.assert_frame_equal(expected,keyed_features(a,b,causal=False))

    def test_horizon_mask_matches_physically_truncated_input(self):
        train,test=example_data()
        boundary=pd.Timestamp('2017-09-30 20:00',tz='UTC')
        shortened=test.loc[test.timestamp<boundary].copy()
        expected=keyed_features(train,shortened,causal=False)
        full=keyed_features(train,test,causal=False)
        raw=pd.concat([train,shortened],ignore_index=True).set_index('id').sort_index()
        before=full.loc[raw.index].copy()
        actual=mask_future_horizon(before,raw.timestamp,boundary)
        pd.testing.assert_frame_equal(expected,actual)
        pd.testing.assert_frame_equal(before,full.loc[raw.index])
        last_id=shortened.loc[shortened.household_id.eq(1),'id'].iloc[-1]
        self.assertTrue(np.isnan(actual.loc[last_id,'future_Outdoor_Temperature_1']))
        self.assertTrue(np.isfinite(before.loc[last_id,'future_Outdoor_Temperature_1']))

    def test_state_history_continues_across_train_test_boundary(self):
        train,test=example_data()
        expected=keyed_features(train,test,causal=False)
        first=test.iloc[:12].copy()
        first[TARGETS]=0.
        shifted_train=pd.concat([train,first],ignore_index=True)
        shifted_test=test.iloc[12:].copy()
        pd.testing.assert_frame_equal(expected,keyed_features(shifted_train,shifted_test,causal=False))


if __name__=='__main__':
    unittest.main()
