"""Train LightGBM model and save artifacts for downstream use."""
import pandas as pd
import numpy as np
import lightgbm as lgb
import joblib
import json
import os
import time
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score, average_precision_score
from sklearn.preprocessing import LabelEncoder

OUT_DIR = 'data/processed/'
MODEL_DIR = 'models/'
os.makedirs(MODEL_DIR, exist_ok=True)

# Load data
print('Loading feature matrix...')
train = pd.read_parquet(f'{OUT_DIR}train_features.parquet')
y = train['TARGET'].astype(int)
X = train.drop(columns=['TARGET', 'SK_ID_CURR'])

# Encode categoricals
cat_cols = X.select_dtypes(include=['object', 'str', 'category']).columns.tolist()
label_encoders = {}
for col in cat_cols:
    le = LabelEncoder()
    X[col] = le.fit_transform(X[col].astype(str))
    label_encoders[col] = le

X = X.replace([np.inf, -np.inf], np.nan)
feature_names = X.columns.tolist()

print(f'Features: {X.shape[1]}, Samples: {X.shape[0]:,}')

# Train LightGBM with 5-fold CV
lgb_params = {
    'objective': 'binary',
    'metric': 'auc',
    'boosting_type': 'gbdt',
    'n_estimators': 5000,
    'learning_rate': 0.05,
    'num_leaves': 31,
    'max_depth': -1,
    'min_child_samples': 50,
    'subsample': 0.8,
    'colsample_bytree': 0.8,
    'reg_alpha': 0.1,
    'reg_lambda': 0.1,
    'random_state': 42,
    'verbose': -1,
    'n_jobs': -1,
}

N_FOLDS = 5
skf = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=42)
oof_preds = np.zeros(len(y))
models = []
start = time.time()

print(f'\nTraining LightGBM ({N_FOLDS}-fold CV)...')
for fold, (train_idx, val_idx) in enumerate(skf.split(X, y)):
    fold_start = time.time()
    model = lgb.LGBMClassifier(**lgb_params)
    model.fit(
        X.iloc[train_idx], y.iloc[train_idx],
        eval_set=[(X.iloc[val_idx], y.iloc[val_idx])],
        callbacks=[lgb.early_stopping(100, verbose=False), lgb.log_evaluation(0)],
    )
    oof_preds[val_idx] = model.predict_proba(X.iloc[val_idx])[:, 1]
    models.append(model)
    fold_auc = roc_auc_score(y.iloc[val_idx], oof_preds[val_idx])
    fold_time = time.time() - fold_start
    print(f'  Fold {fold+1}/{N_FOLDS}: AUC = {fold_auc:.5f} (iter: {model.best_iteration_}) [{fold_time:.0f}s]')

total_time = time.time() - start
auc_roc = roc_auc_score(y, oof_preds)
auc_pr = average_precision_score(y, oof_preds)
print(f'\nOverall: AUC-ROC = {auc_roc:.5f}, AUC-PR = {auc_pr:.5f}')
print(f'Total time: {total_time:.0f}s')

# Save models
for i, m in enumerate(models):
    joblib.dump(m, f'{MODEL_DIR}lgb_fold{i}.joblib')

# Save label encoders
joblib.dump(label_encoders, f'{MODEL_DIR}label_encoders.joblib')

# Save feature importance
importance_df = pd.DataFrame({
    'feature': feature_names,
    'importance': np.mean([m.feature_importances_ for m in models], axis=0)
}).sort_values('importance', ascending=False)
importance_df.to_csv(f'{MODEL_DIR}feature_importance.csv', index=False)

# Save OOF predictions
oof_df = pd.DataFrame({
    'SK_ID_CURR': train['SK_ID_CURR'],
    'TARGET': y,
    'pred_lgb': oof_preds,
})
oof_df.to_parquet(f'{OUT_DIR}oof_predictions.parquet', index=False)

# Save metadata
metadata = {
    'model': 'LightGBM',
    'params': lgb_params,
    'cv_auc_roc': round(auc_roc, 5),
    'cv_auc_pr': round(auc_pr, 5),
    'n_features': len(feature_names),
    'feature_names': feature_names,
    'n_folds': N_FOLDS,
}

def convert(obj):
    if isinstance(obj, (np.integer,)): return int(obj)
    if isinstance(obj, (np.floating,)): return float(obj)
    if isinstance(obj, np.ndarray): return obj.tolist()
    return obj

with open(f'{MODEL_DIR}model_metadata.json', 'w') as f:
    json.dump(metadata, f, indent=2, default=convert)

print(f'\nSaved: {MODEL_DIR}lgb_fold0-4.joblib, metadata, importance, encoders')
print(f'Saved: {OUT_DIR}oof_predictions.parquet')
print('Done.')
