# Exp 004 - Stage 2C LightGBM Stability Screening

## Goal
Stage 2C-1 checks whether conservative LightGBM variants can improve local test stability without chasing the highest validation correlation.

## Run Summary
- mode: full-lite
- stage2b_cache: G:\claude-code-workspace\MLall\classML\cache\stage2b\full-lite
- stage2c_version: stage2c_v1
- elapsed_seconds: 653.8

## Feature Set Sizes
| feature_set | num_features |
| --- | --- |
| core_orderflow | 41 |
| final_enhanced_full | 93 |
| final_enhanced_no_cs_interactions | 63 |

## LightGBM Configs Used

### lgbm_small
```json
{
  "objective": "regression",
  "n_estimators": 500,
  "learning_rate": 0.03,
  "num_leaves": 15,
  "max_depth": -1,
  "min_child_samples": 500,
  "subsample": 0.9,
  "subsample_freq": 1,
  "colsample_bytree": 0.7,
  "reg_alpha": 2.0,
  "reg_lambda": 20.0,
  "random_state": 42,
  "n_jobs": -1,
  "verbosity": -1,
  "device_type": "cpu"
}
```

### very_small_tree
```json
{
  "objective": "regression",
  "n_estimators": 2000,
  "learning_rate": 0.03,
  "num_leaves": 7,
  "max_depth": 3,
  "min_child_samples": 800,
  "subsample": 0.8,
  "subsample_freq": 1,
  "colsample_bytree": 0.8,
  "reg_alpha": 0.0,
  "reg_lambda": 10.0,
  "random_state": 42,
  "n_jobs": -1,
  "verbosity": -1,
  "device_type": "cpu"
}
```

### strong_bagging_l2
```json
{
  "objective": "regression",
  "n_estimators": 3000,
  "learning_rate": 0.02,
  "num_leaves": 15,
  "max_depth": 4,
  "min_child_samples": 800,
  "subsample": 0.65,
  "subsample_freq": 1,
  "colsample_bytree": 0.65,
  "reg_alpha": 0.0,
  "reg_lambda": 30.0,
  "random_state": 42,
  "n_jobs": -1,
  "verbosity": -1,
  "device_type": "cpu"
}
```

### huber_small
```json
{
  "objective": "huber",
  "alpha": 0.9,
  "n_estimators": 3000,
  "learning_rate": 0.02,
  "num_leaves": 7,
  "max_depth": 3,
  "min_child_samples": 700,
  "subsample": 0.75,
  "subsample_freq": 1,
  "colsample_bytree": 0.75,
  "reg_alpha": 0.0,
  "reg_lambda": 20.0,
  "random_state": 42,
  "n_jobs": -1,
  "verbosity": -1,
  "device_type": "cpu"
}
```

## Ensemble Weights
Weights tested: [0.0, 0.2, 0.3, 0.4, 0.5, 1.0]
Formula: pred = w * pred_lgbm + (1 - w) * pred_ridge

## Stability Compare
- output: outputs/stage2c_lgbm_stability_compare.csv

| feature_set | model_name | num_features | seed | valid_corr | test_corr | valid_test_gap | ridge_lgbm_gap | status |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| core_orderflow | ridge | 41 | 42 | 0.0457002 | 0.0546122 | -0.00891201 |  | ok |
| core_orderflow | lgbm_small | 41 | 42 | 0.0568088 | 0.0488069 | 0.00800195 | 0.00580533 | ok |
| core_orderflow | very_small_tree | 41 | 42 | 0.0571513 | 0.0478558 | 0.00929552 | 0.00675645 | ok |
| core_orderflow | strong_bagging_l2 | 41 | 42 | 0.0549376 | 0.0466679 | 0.00826971 | 0.00794436 | ok |
| core_orderflow | huber_small | 41 | 42 | 0.0570116 | 0.0483094 | 0.00870221 | 0.00630281 | ok |
| final_enhanced_full | ridge | 93 | 42 | 0.0620683 | 0.0506732 | 0.0113952 |  | ok |
| final_enhanced_full | lgbm_small | 93 | 42 | 0.0617443 | 0.0418806 | 0.0198638 | 0.00879261 | ok |
| final_enhanced_full | very_small_tree | 93 | 42 | 0.0611254 | 0.0453258 | 0.0157996 | 0.00534737 | ok |
| final_enhanced_full | strong_bagging_l2 | 93 | 42 | 0.0590739 | 0.0439089 | 0.015165 | 0.00676427 | ok |
| final_enhanced_full | huber_small | 93 | 42 | 0.0607674 | 0.0458293 | 0.0149381 | 0.00484384 | ok |
| final_enhanced_no_cs_interactions | ridge | 63 | 42 | 0.0482969 | 0.0549883 | -0.00669135 |  | ok |
| final_enhanced_no_cs_interactions | lgbm_small | 63 | 42 | 0.0556644 | 0.0504277 | 0.00523676 | 0.00456062 | ok |
| final_enhanced_no_cs_interactions | very_small_tree | 63 | 42 | 0.0550762 | 0.0514487 | 0.00362744 | 0.00353955 | ok |
| final_enhanced_no_cs_interactions | strong_bagging_l2 | 63 | 42 | 0.0529149 | 0.0501274 | 0.00278746 | 0.0048609 | ok |
| final_enhanced_no_cs_interactions | huber_small | 63 | 42 | 0.0545452 | 0.0510269 | 0.0035183 | 0.00396136 | ok |

## Ensemble Weight Compare
- output: outputs/stage2c_ensemble_weight_compare.csv

| feature_set | lgbm_config | lgbm_weight | num_features | valid_corr | test_corr | ensemble_gain_over_ridge | lgbm_weight_selected_by_valid | status |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| core_orderflow | lgbm_small | 0 | 41 | 0.0457002 | 0.0546122 | 0 | 0.5 | ok |
| core_orderflow | lgbm_small | 0.2 | 41 | 0.0524751 | 0.0575949 | 0.00298268 | 0.5 | ok |
| core_orderflow | lgbm_small | 0.3 | 41 | 0.055011 | 0.0582194 | 0.0036072 | 0.5 | ok |
| core_orderflow | lgbm_small | 0.4 | 41 | 0.0568675 | 0.0582035 | 0.00359129 | 0.5 | ok |
| core_orderflow | lgbm_small | 0.5 | 41 | 0.0580465 | 0.0575753 | 0.00296312 | 0.5 | ok |
| core_orderflow | lgbm_small | 1 | 41 | 0.0568088 | 0.0488069 | -0.00580533 | 0.5 | ok |
| core_orderflow | very_small_tree | 0 | 41 | 0.0457002 | 0.0546122 | 0 | 0.5 | ok |
| core_orderflow | very_small_tree | 0.2 | 41 | 0.0544042 | 0.0582506 | 0.00363837 | 0.5 | ok |
| core_orderflow | very_small_tree | 0.3 | 41 | 0.0572266 | 0.0587855 | 0.00417331 | 0.5 | ok |
| core_orderflow | very_small_tree | 0.4 | 41 | 0.0589948 | 0.0584812 | 0.00386893 | 0.5 | ok |
| core_orderflow | very_small_tree | 0.5 | 41 | 0.0598533 | 0.0574721 | 0.00285984 | 0.5 | ok |
| core_orderflow | very_small_tree | 1 | 41 | 0.0571513 | 0.0478558 | -0.00675645 | 0.5 | ok |
| core_orderflow | strong_bagging_l2 | 0 | 41 | 0.0457002 | 0.0546122 | 0 | 0.5 | ok |
| core_orderflow | strong_bagging_l2 | 0.2 | 41 | 0.0549427 | 0.0587521 | 0.00413983 | 0.5 | ok |
| core_orderflow | strong_bagging_l2 | 0.3 | 41 | 0.0575406 | 0.0591674 | 0.00455517 | 0.5 | ok |
| core_orderflow | strong_bagging_l2 | 0.4 | 41 | 0.0588745 | 0.058577 | 0.00396479 | 0.5 | ok |
| core_orderflow | strong_bagging_l2 | 0.5 | 41 | 0.0592227 | 0.0572154 | 0.00260319 | 0.5 | ok |
| core_orderflow | strong_bagging_l2 | 1 | 41 | 0.0549376 | 0.0466679 | -0.00794436 | 0.5 | ok |
| core_orderflow | huber_small | 0 | 41 | 0.0457002 | 0.0546122 | 0 | 0.5 | ok |
| core_orderflow | huber_small | 0.2 | 41 | 0.0543517 | 0.0583413 | 0.00372903 | 0.5 | ok |
| core_orderflow | huber_small | 0.3 | 41 | 0.0571563 | 0.0589348 | 0.00432257 | 0.5 | ok |
| core_orderflow | huber_small | 0.4 | 41 | 0.0589108 | 0.0586922 | 0.00408002 | 0.5 | ok |
| core_orderflow | huber_small | 0.5 | 41 | 0.0597582 | 0.057743 | 0.00313073 | 0.5 | ok |
| core_orderflow | huber_small | 1 | 41 | 0.0570116 | 0.0483094 | -0.00630281 | 0.5 | ok |
| final_enhanced_full | lgbm_small | 0 | 93 | 0.0620683 | 0.0506732 | 0 | 0.5 | ok |
| final_enhanced_full | lgbm_small | 0.2 | 93 | 0.0659264 | 0.051662 | 0.000988812 | 0.5 | ok |
| final_enhanced_full | lgbm_small | 0.3 | 93 | 0.0672182 | 0.0517332 | 0.00105999 | 0.5 | ok |
| final_enhanced_full | lgbm_small | 0.4 | 93 | 0.0679762 | 0.051449 | 0.00077581 | 0.5 | ok |
| final_enhanced_full | lgbm_small | 0.5 | 93 | 0.068159 | 0.0507712 | 9.80387e-05 | 0.5 | ok |
| final_enhanced_full | lgbm_small | 1 | 93 | 0.0617443 | 0.0418806 | -0.00879261 | 0.5 | ok |
| final_enhanced_full | very_small_tree | 0 | 93 | 0.0620683 | 0.0506732 | 0 | 0.4 | ok |
| final_enhanced_full | very_small_tree | 0.2 | 93 | 0.067145 | 0.0528993 | 0.00222612 | 0.4 | ok |
| final_enhanced_full | very_small_tree | 0.3 | 93 | 0.068488 | 0.0533698 | 0.00269664 | 0.4 | ok |
| final_enhanced_full | very_small_tree | 0.4 | 93 | 0.068997 | 0.0533546 | 0.00268144 | 0.4 | ok |
| final_enhanced_full | very_small_tree | 0.5 | 93 | 0.0687492 | 0.0528571 | 0.00218396 | 0.4 | ok |
| final_enhanced_full | very_small_tree | 1 | 93 | 0.0611254 | 0.0453258 | -0.00534737 | 0.4 | ok |
| final_enhanced_full | strong_bagging_l2 | 0 | 93 | 0.0620683 | 0.0506732 | 0 | 0.4 | ok |
| final_enhanced_full | strong_bagging_l2 | 0.2 | 93 | 0.0674854 | 0.0530872 | 0.002414 | 0.4 | ok |
| final_enhanced_full | strong_bagging_l2 | 0.3 | 93 | 0.0686221 | 0.0534711 | 0.0027979 | 0.4 | ok |
| final_enhanced_full | strong_bagging_l2 | 0.4 | 93 | 0.0687549 | 0.0532644 | 0.00259128 | 0.4 | ok |
| final_enhanced_full | strong_bagging_l2 | 0.5 | 93 | 0.0680572 | 0.0525059 | 0.00183276 | 0.4 | ok |
| final_enhanced_full | strong_bagging_l2 | 1 | 93 | 0.0590739 | 0.0439089 | -0.00676427 | 0.4 | ok |
| final_enhanced_full | huber_small | 0 | 93 | 0.0620683 | 0.0506732 | 0 | 0.4 | ok |
| final_enhanced_full | huber_small | 0.2 | 93 | 0.0670946 | 0.0530249 | 0.0023517 | 0.4 | ok |
| final_enhanced_full | huber_small | 0.3 | 93 | 0.06841 | 0.0535691 | 0.00289595 | 0.4 | ok |
| final_enhanced_full | huber_small | 0.4 | 93 | 0.0688871 | 0.0536283 | 0.00295512 | 0.4 | ok |
| final_enhanced_full | huber_small | 0.5 | 93 | 0.0686023 | 0.0532001 | 0.00252688 | 0.4 | ok |
| final_enhanced_full | huber_small | 1 | 93 | 0.0607674 | 0.0458293 | -0.00484384 | 0.4 | ok |
| final_enhanced_no_cs_interactions | lgbm_small | 0 | 63 | 0.0482969 | 0.0549883 | 0 | 0.5 | ok |
| final_enhanced_no_cs_interactions | lgbm_small | 0.2 | 63 | 0.0539283 | 0.0581222 | 0.00313387 | 0.5 | ok |
| final_enhanced_no_cs_interactions | lgbm_small | 0.3 | 63 | 0.0560516 | 0.058979 | 0.00399076 | 0.5 | ok |
| final_enhanced_no_cs_interactions | lgbm_small | 0.4 | 63 | 0.0575815 | 0.0592527 | 0.00426441 | 0.5 | ok |
| final_enhanced_no_cs_interactions | lgbm_small | 0.5 | 63 | 0.0584834 | 0.0589173 | 0.00392906 | 0.5 | ok |
| final_enhanced_no_cs_interactions | lgbm_small | 1 | 63 | 0.0556644 | 0.0504277 | -0.00456062 | 0.5 | ok |
| final_enhanced_no_cs_interactions | very_small_tree | 0 | 63 | 0.0482969 | 0.0549883 | 0 | 0.5 | ok |
| final_enhanced_no_cs_interactions | very_small_tree | 0.2 | 63 | 0.055617 | 0.0594263 | 0.00443797 | 0.5 | ok |
| final_enhanced_no_cs_interactions | very_small_tree | 0.3 | 63 | 0.0578784 | 0.0604622 | 0.00547395 | 0.5 | ok |
| final_enhanced_no_cs_interactions | very_small_tree | 0.4 | 63 | 0.0591595 | 0.0606594 | 0.00567107 | 0.5 | ok |
| final_enhanced_no_cs_interactions | very_small_tree | 0.5 | 63 | 0.0595812 | 0.0601014 | 0.00511316 | 0.5 | ok |
| final_enhanced_no_cs_interactions | very_small_tree | 1 | 63 | 0.0550762 | 0.0514487 | -0.00353955 | 0.5 | ok |
| final_enhanced_no_cs_interactions | strong_bagging_l2 | 0 | 63 | 0.0482969 | 0.0549883 | 0 | 0.4 | ok |
| final_enhanced_no_cs_interactions | strong_bagging_l2 | 0.2 | 63 | 0.0561058 | 0.0599796 | 0.00499134 | 0.4 | ok |
| final_enhanced_no_cs_interactions | strong_bagging_l2 | 0.3 | 63 | 0.0581323 | 0.0609143 | 0.00592606 | 0.4 | ok |
| final_enhanced_no_cs_interactions | strong_bagging_l2 | 0.4 | 63 | 0.0589745 | 0.0608227 | 0.00583446 | 0.4 | ok |
| final_enhanced_no_cs_interactions | strong_bagging_l2 | 0.5 | 63 | 0.0588856 | 0.0598866 | 0.00489831 | 0.4 | ok |
| final_enhanced_no_cs_interactions | strong_bagging_l2 | 1 | 63 | 0.0529149 | 0.0501274 | -0.0048609 | 0.4 | ok |
| final_enhanced_no_cs_interactions | huber_small | 0 | 63 | 0.0482969 | 0.0549883 | 0 | 0.5 | ok |
| final_enhanced_no_cs_interactions | huber_small | 0.2 | 63 | 0.0554454 | 0.0593139 | 0.00432562 | 0.5 | ok |
| final_enhanced_no_cs_interactions | huber_small | 0.3 | 63 | 0.0576367 | 0.0603019 | 0.00531365 | 0.5 | ok |
| final_enhanced_no_cs_interactions | huber_small | 0.4 | 63 | 0.058858 | 0.0604555 | 0.00546718 | 0.5 | ok |
| final_enhanced_no_cs_interactions | huber_small | 0.5 | 63 | 0.0592284 | 0.0598568 | 0.00486854 | 0.5 | ok |
| final_enhanced_no_cs_interactions | huber_small | 1 | 63 | 0.0545452 | 0.0510269 | -0.00396136 | 0.5 | ok |

## Feature Set Ablation
- output: outputs/stage2c_feature_set_ablation.csv

| feature_set | model_or_ensemble | num_features | valid_corr | test_corr | valid_test_gap | status |
| --- | --- | --- | --- | --- | --- | --- |
| core_orderflow | ridge | 41 | 0.0457002 | 0.0546122 | -0.00891201 | ok |
| core_orderflow | lgbm_small | 41 | 0.0568088 | 0.0488069 | 0.00800195 | ok |
| core_orderflow | very_small_tree | 41 | 0.0571513 | 0.0478558 | 0.00929552 | ok |
| core_orderflow | strong_bagging_l2 | 41 | 0.0549376 | 0.0466679 | 0.00826971 | ok |
| core_orderflow | huber_small | 41 | 0.0570116 | 0.0483094 | 0.00870221 | ok |
| core_orderflow | ensemble_very_small_tree_w=0.5 | 41 | 0.0598533 | 0.0574721 | 0.00238126 | ok |
| final_enhanced_full | ridge | 93 | 0.0620683 | 0.0506732 | 0.0113952 | ok |
| final_enhanced_full | lgbm_small | 93 | 0.0617443 | 0.0418806 | 0.0198638 | ok |
| final_enhanced_full | very_small_tree | 93 | 0.0611254 | 0.0453258 | 0.0157996 | ok |
| final_enhanced_full | strong_bagging_l2 | 93 | 0.0590739 | 0.0439089 | 0.015165 | ok |
| final_enhanced_full | huber_small | 93 | 0.0607674 | 0.0458293 | 0.0149381 | ok |
| final_enhanced_full | ensemble_very_small_tree_w=0.4 | 93 | 0.068997 | 0.0533546 | 0.0156424 | ok |
| final_enhanced_no_cs_interactions | ridge | 63 | 0.0482969 | 0.0549883 | -0.00669135 | ok |
| final_enhanced_no_cs_interactions | lgbm_small | 63 | 0.0556644 | 0.0504277 | 0.00523676 | ok |
| final_enhanced_no_cs_interactions | very_small_tree | 63 | 0.0550762 | 0.0514487 | 0.00362744 | ok |
| final_enhanced_no_cs_interactions | strong_bagging_l2 | 63 | 0.0529149 | 0.0501274 | 0.00278746 | ok |
| final_enhanced_no_cs_interactions | huber_small | 63 | 0.0545452 | 0.0510269 | 0.0035183 | ok |
| final_enhanced_no_cs_interactions | ensemble_very_small_tree_w=0.5 | 63 | 0.0595812 | 0.0601014 | -0.000520225 | ok |

## Questions Answered

### 1) core_orderflow vs final_enhanced_full: which is more stable?
- core_orderflow: test_corr=0.054612, gap=-0.008912
- final_enhanced_full: test_corr=0.050673, gap=0.011395
- practical read: compare the test_corr and valid_test_gap above; smaller gap with stronger test_corr is more stable.

### 2) Does removing cs/interactions help test?
- final_enhanced_full: ridge (test_corr=0.050673, gap=0.011395)
- final_enhanced_no_cs_interactions: ridge (test_corr=0.054988, gap=-0.006691)

### 3) Which conservative LGBM config is most stable?
- core_orderflow: {'model_name': 'lgbm_small', 'test_corr': 0.0488068920206467, 'valid_test_gap': 0.008001946926825855}
- final_enhanced_full: {'model_name': 'huber_small', 'test_corr': 0.04582933202026074, 'valid_test_gap': 0.014938052257237072}
- final_enhanced_no_cs_interactions: {'model_name': 'very_small_tree', 'test_corr': 0.051448732240924264, 'valid_test_gap': 0.0036274371639566858}

### 4) Best ensemble weight selected by valid
- feature_set=final_enhanced_full, lgbm_config=very_small_tree, w=0.4, valid_corr=0.068997, test_corr=0.053355, gain=0.002681
- ridge baseline on test is the reference; positive gain means ensemble beats Ridge.

### 5) Stage 2C-2 next step (not implemented)
- Pick 1-2 combinations with low valid_test_gap and positive ensemble_gain_over_ridge.
- Run 3-seed averaging with seeds 11, 22, 33.
- If budget allows, try expanding-window folds on the single best candidate.

## Notes
- Stage 2C does not create a new split cache.
- If Stage 2B cache is missing or version-mismatched, Stage 2C stops early.
- Any failed LightGBM config is recorded and does not stop the other configs.