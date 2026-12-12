#!/bin/zsh
# v21: rebuild the heating and fan columns from a heating stage 1, through every later step of the submitted pipeline.
#
#   usage: zsh experiments/v21_chain_hf.sh <stage-1 tag> <recal-oct file> <recal-nd file> <csv with T and cooling> \
#                                          <work dir> <final csv> ["extra options of v16_build_candidate.py"]
#
#   1. v16_build_candidate.py   heating (households with winter labels: stage 1 directly; the others: recalibrated
#                               probability + late-joiner shift) and the S11 fan re-derived from it
#                               (four-state classifier x3 and activity weight .75 for households with winter labels, Nov-Dec)
#   2. v16_fan_no_ac_z.py       fan 0 for the two households without a fan (61, 137)
#   3. v18_fan_timer_floor.py   timer-circulation floor for households with a very short history (15, 184, 7)
#   4. v20_october_cf.py        October fan on rows with cooling predicted: 0.6 S11 + 0.4 mean of 9 nets
#   5. v16_compose.py           heating + fan of step 4 written into the file that provides temperature and cooling
#
# Files of 2026-12-01 (optimized/v21/submission_v21e_HF_nn_hurdle.csv):
#   zsh experiments/v21_chain_hf.sh _r2n p_recal_lead_r2n_test.npy p_recal_v13design_lead_r2n_test.npy \
#       optimized/v21/submission_v21c_C_october_nn_hurdle.csv <work dir> <out csv> \
#       "--fan-clf-file test_clf_nn_oct.npz --fan-clf-scale-rest 1"
# Files of 2026-12-02 (optimized/v22/submission_v22c_HF_tree_bag6_30nets.csv): the stage-1 TEST file is averaged over more
# fits (v22_heat_stage1_treebag.py: 6 tree fits; v21_heat_stage1_blend.py --parts test --src-tag _r2b: 30 nets) and the
# recalibration models trained on the 10-net simulations are applied to it (v22_heat_recal_apply.py):
#   zsh experiments/v21_chain_hf.sh _r2bn30 p_recal_lead_r2n10_on_r2bn30_test.npy \
#       p_recal_v13design_lead_r2n10_on_r2bn30_test.npy optimized/v21/submission_v21f_T_noq1_nd_nn10_w50.csv <work dir> <out csv> \
#       "--fan-clf-file test_clf_nn_oct.npz --fan-clf-scale-rest 1"
# (re-run on 2026-12-02: output identical byte for byte to the submitted file)
# With tag _r2 and p_recal_lead_r2_test.npy / p_recal_v13design_lead_r2_test.npy it reproduces the heating and fan
# columns submitted before the neural hurdle (checked exactly against optimized/v21/submission_v21a_T_noq1_nd_nn4.csv).
set -e
cd "$(dirname "$0")/.."
TAG=$1; ROCT=$2; RND=$3; TSRC=$4; W=$5; FINAL=$6; EXTRA=$7
P=.venv/bin/python
mkdir -p $W
$P experiments/v16_build_candidate.py --noq1 lead --q1 lead --stage1-tag $TAG --recal-oct $ROCT --recal-nd $RND \
   --fan-clf-scale 3 --fan-clf-groups q1 --fan-active-q1 0.75 --fan-months 11 12 ${=EXTRA} --out $W/a_hf.csv > $W/a_hf.log 2>&1
$P experiments/v16_fan_no_ac_z.py --base $W/a_hf.csv --out $W/b_noac.csv --also-thin > $W/b_noac.log 2>&1
$P experiments/v18_fan_timer_floor.py --what build --base $W/b_noac.csv --out $W/c_floor.csv > $W/c_floor.log 2>&1
$P experiments/v20_october_cf.py --what build --columns CF --base $W/c_floor.csv --out $W/d_oct.csv > $W/d_oct.log 2>&1
$P experiments/v16_compose.py --base $TSRC --hf $W/d_oct.csv --out $FINAL > $W/e_compose.log 2>&1
echo done
