"""
=============================================================================
HEART DISEASE PREDICTION — HYBRID ENSEMBLE ML (REAL DATA + SHAP)
Dataset : Combined Heart Disease Dataset
          918 unique samples | 11 features | Binary classification
          Source: Fedesoriano (2021), Kaggle / UCI Heart Disease Repository

Novel Contribution: Three-Tier Hybrid Ensemble + SHAP Explainability
  Tier 1 → Five heterogeneous base learners
  Tier 2 → Stacking meta-learner (10-fold cross-validated LR)
  Tier 3 → Weighted soft-vote (Stack×4 + RF×2 + GBM×2)
=============================================================================
"""

import os, io, warnings
import numpy as np
import pandas as pd

import matplotlib
matplotlib.use('Agg')          # Fixes: RuntimeError main thread not in main loop
import matplotlib.pyplot as plt
import seaborn as sns
import shap                    # NEW: For Medical Explainability

from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.model_selection import (train_test_split, cross_val_score,
                                     StratifiedKFold)
from sklearn.ensemble import (RandomForestClassifier,
                               GradientBoostingClassifier,
                               VotingClassifier, StackingClassifier)
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, f1_score, roc_auc_score,
                              confusion_matrix, roc_curve, precision_score)

warnings.filterwarnings('ignore')
os.makedirs('outputs', exist_ok=True)
plt.rcParams.update({'font.size': 11, 'figure.dpi': 150})
SAVE = 'outputs'

# ═══════════════════════════════════════════════════════════════════════════
# 1.  LOAD REAL COMBINED HEART DISEASE DATASET  
# ═══════════════════════════════════════════════════════════════════════════
def load_combined_dataset():
    """Loads the real 11-feature Kaggle dataset."""
    fname = 'heart.csv'
    if not os.path.exists(fname):
        raise FileNotFoundError(f"❌ Cannot find '{fname}'. Please save the data you pasted as '{fname}'.")
        
    print(f"[DATA] ✅ Found local file: {fname}")
    df = pd.read_csv(fname)
    
    # Standardise target column name
    if 'HeartDisease' not in df.columns and 'target' in df.columns:
        df = df.rename(columns={'target': 'HeartDisease'})
    return df


# ═══════════════════════════════════════════════════════════════════════════
# 2.  PREPROCESS & ENCODE
# ═══════════════════════════════════════════════════════════════════════════
def preprocess(df):
    df = df.copy()
    before = len(df)
    df.dropna(inplace=True)
    df = df.reset_index(drop=True)
    print(f"[PREPROCESS] {before} → {len(df)} samples (removed {before-len(df)} NaN rows)")

    # LABEL ENCODING: Convert text (M/F, ASY/ATA) to numbers so models don't crash
    le_dict = {}
    for col in df.columns:
        if df[col].dtype == 'object':
            le = LabelEncoder()
            df[col] = le.fit_transform(df[col])
            le_dict[col] = le
            
    X = df.drop('HeartDisease', axis=1)
    y = df['HeartDisease']
    return X, y, le_dict


def apply_scaling(Xtr, Xte):
    # Only scale the continuous features that actually exist in the 11-col set
    cont = ['Age', 'RestingBP', 'Cholesterol', 'MaxHR', 'Oldpeak']
    sc   = StandardScaler()
    Xtr  = Xtr.copy(); Xte = Xte.copy()
    
    # Ensure pandas doesn't throw warnings
    Xtr.loc[:, cont] = sc.fit_transform(Xtr[cont])
    Xte.loc[:, cont] = sc.transform(Xte[cont])
    return Xtr, Xte, sc


# ═══════════════════════════════════════════════════════════════════════════
# 3.  BUILD MODELS
# ═══════════════════════════════════════════════════════════════════════════
def build_models():
    base = [
        ('rf',  RandomForestClassifier(
                    n_estimators=300, max_depth=8,
                    min_samples_split=3, max_features='sqrt',
                    random_state=42, n_jobs=-1)),
        ('gbm', GradientBoostingClassifier(
                    n_estimators=250, learning_rate=0.05,
                    max_depth=4, subsample=0.85, random_state=42)),
        ('svm', SVC(kernel='rbf', C=10.0, gamma='scale',
                    probability=True, random_state=42)),
        ('knn', KNeighborsClassifier(n_neighbors=5, weights='distance')),
        ('lr',  LogisticRegression(C=2.0, max_iter=3000, random_state=42)),
    ]

    stacking = StackingClassifier(
        estimators=base,
        final_estimator=LogisticRegression(C=5.0, max_iter=3000, random_state=42),
        cv=StratifiedKFold(n_splits=10, shuffle=True, random_state=42),
        passthrough=False,
        n_jobs=-1
    )

    hybrid = VotingClassifier(
        estimators=[
            ('stack', stacking),
            ('rf',   RandomForestClassifier(
                         n_estimators=300, max_depth=8,
                         min_samples_split=3, random_state=42, n_jobs=-1)),
            ('gbm',  GradientBoostingClassifier(
                         n_estimators=250, learning_rate=0.05,
                         max_depth=4, subsample=0.85, random_state=42)),
        ],
        voting='soft',
        weights=[4, 2, 2]
    )

    named = dict(base)
    named['stacking']        = stacking
    named['hybrid_ensemble'] = hybrid
    return named


# ═══════════════════════════════════════════════════════════════════════════
# 4.  METRICS & CV & TRAIN
# ═══════════════════════════════════════════════════════════════════════════
def calc_metrics(name, y_true, y_pred, y_prob):
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
    sens = tp / (tp + fn + 1e-9)
    spec = tn / (tn + fp + 1e-9)
    prec = precision_score(y_true, y_pred, zero_division=0)
    return dict(
        name        = name,
        sensitivity = round(sens * 100, 2),
        specificity = round(spec * 100, 2),
        accuracy    = round(accuracy_score(y_true, y_pred) * 100, 2),
        auc         = round(roc_auc_score(y_true, y_prob) * 100, 2),
        f1          = round(f1_score(y_true, y_pred) * 100, 2),
        precision   = round(prec * 100, 2),
    )

def cross_validate_all(models, X, y):
    cv10 = StratifiedKFold(n_splits=10, shuffle=True, random_state=42)
    cv_res = {}
    print(f"\n{'='*70}\n  10-FOLD CROSS-VALIDATION\n{'='*70}")
    print(f"{'Model':<22}  {'Acc Mean':>9}  {'Acc ±':>6}  {'AUC Mean':>9}  {'AUC ±':>6}")
    print("-" * 62)
    for name, clf in models.items():
        a = cross_val_score(clf, X, y, cv=cv10, scoring='accuracy', n_jobs=-1)
        u = cross_val_score(clf, X, y, cv=cv10, scoring='roc_auc',  n_jobs=-1)
        cv_res[name] = dict(acc_mean=a.mean(), acc_std=a.std(),
                             auc_mean=u.mean(), auc_std=u.std())
        print(f"{name:<22}  {a.mean()*100:>8.2f}%  {a.std()*100:>5.2f}%"
              f"  {u.mean()*100:>8.2f}%  {u.std()*100:>5.2f}%")
    return cv_res

def train_and_test(models, Xtr, Xte, ytr, yte):
    results = {}
    print(f"\n{'='*70}\n  TRAINING & EVALUATING ON HOLD-OUT TEST SET\n{'='*70}")
    for name, clf in models.items():
        print(f"  [{name}] training …", end=' ', flush=True)
        clf.fit(Xtr, ytr)
        yp    = clf.predict(Xte)
        yprob = clf.predict_proba(Xte)[:, 1]
        res   = calc_metrics(name, yte, yp, yprob)
        res['clf'] = clf
        results[name] = res
        print(f"Acc={res['accuracy']}%  AUC={res['auc']}%  "
              f"Sens={res['sensitivity']}%  Spec={res['specificity']}%")
    return results


# ═══════════════════════════════════════════════════════════════════════════
# 5.  FIGURES (UPDATED FOR 11 COLS & SHAP)
# ═══════════════════════════════════════════════════════════════════════════
def save_fig(name):
    plt.tight_layout()
    plt.savefig(f'{SAVE}/{name}', bbox_inches='tight')
    plt.close()
    print(f"  ✅ {name} saved")

def fig1_target_dist(y):
    counts = y.value_counts().sort_index()
    fig, ax = plt.subplots(figsize=(5, 4))
    bars = ax.bar(['No Disease (0)', 'Disease (1)'], counts.values,
                  color=['#4C72B0', '#DD8452'], edgecolor='white', lw=1.3)
    for b, v in zip(bars, counts.values):
        ax.text(b.get_x()+b.get_width()/2, b.get_height()+4,
                str(v), ha='center', fontweight='bold', fontsize=13)
    ax.set_title('Target Class Distribution\nCombined Dataset', fontweight='bold')
    ax.set_ylim(0, max(counts.values) * 1.25)
    save_fig('fig1_target_dist.png')

def fig2_correlation(X, y):
    df2 = X.copy(); df2['HeartDisease'] = y.values
    fig, ax = plt.subplots(figsize=(11, 9))
    mask = np.triu(np.ones_like(df2.corr(), dtype=bool))
    sns.heatmap(df2.corr(), mask=mask, annot=True, fmt='.2f',
                cmap='coolwarm', center=0, ax=ax,
                linewidths=0.4, annot_kws={'size': 8})
    ax.set_title('Feature Correlation Matrix (Encoded)', fontweight='bold', fontsize=13)
    save_fig('fig2_correlation.png')

def fig3_dist_by_class(X, y):
    cont = ['Age', 'RestingBP', 'Cholesterol', 'MaxHR', 'Oldpeak']
    fig, axes = plt.subplots(1, 5, figsize=(18, 4))
    df2 = X[cont].copy(); df2['HeartDisease'] = y.values
    for ax, feat in zip(axes, cont):
        for cls, color, label in [(0,'#4C72B0','No Disease'), (1,'#DD8452','Disease')]:
            data = df2[df2.HeartDisease==cls][feat]
            ax.hist(data, bins=20, alpha=0.65, color=color,
                    label=label, edgecolor='white')
        ax.set_title(feat, fontweight='bold')
        ax.legend(fontsize=8)
    plt.suptitle('Continuous Feature Distributions by Class', fontweight='bold', y=1.02)
    save_fig('fig3_feature_distributions.png')

def fig4_comparison(results):
    names  = list(results.keys())
    met_k  = ['accuracy','sensitivity','specificity','auc','f1']
    met_l  = ['Accuracy','Sensitivity','Specificity','AUC','F1-Score']
    x      = np.arange(len(met_k))
    w      = 0.11
    colors = plt.cm.Set2(np.linspace(0, 1, len(names)))
    fig, ax = plt.subplots(figsize=(16, 6))
    for i, (nm, r) in enumerate(results.items()):
        vals  = [r[k] for k in met_k]
        hatch = '//' if nm == 'hybrid_ensemble' else ''
        ax.bar(x+i*w, vals, w, label=nm, color=colors[i],
               edgecolor='white', lw=0.7, hatch=hatch)
    ax.set_xticks(x + w*(len(names)-1)/2)
    ax.set_xticklabels(met_l)
    ax.set_ylim(50, 112)
    ax.set_ylabel('Score (%)')
    ax.set_title('Performance Comparison — All Models (Test Set)',
                 fontweight='bold')
    ax.axhline(90, color='red', ls='--', lw=1.2, alpha=0.6, label='90% line')
    ax.legend(loc='lower right', fontsize=7, ncol=2)
    save_fig('fig4_model_comparison.png')


def fig5_confusion(results, Xte, yte):
    n_m = len(results)
    fig, axes = plt.subplots(2, 4, figsize=(20, 10))
    axes = axes.flatten()
    for ax, (nm, r) in zip(axes, results.items()):
        yp = r['clf'].predict(Xte)
        cm = confusion_matrix(yte, yp)
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax, cbar=False,
                    xticklabels=['No Disease','Disease'],
                    yticklabels=['No Disease','Disease'],
                    linewidths=1.5, annot_kws={'size':14})
        ax.set_title(f"{nm}\nAcc={r['accuracy']}%  AUC={r['auc']}%",
                     fontweight='bold', fontsize=10)
        ax.set_xlabel('Predicted'); ax.set_ylabel('Actual')
    for ax in axes[n_m:]:
        ax.axis('off')
    plt.suptitle('Confusion Matrices — All Classifiers',
                 fontweight='bold', fontsize=14, y=1.01)
    save_fig('fig5_confusion_matrices.png')


def fig6_roc(results, Xte, yte):
    fig, ax = plt.subplots(figsize=(8, 7))
    cols = plt.cm.tab10(np.linspace(0, 0.9, len(results)))
    for (nm, r), col in zip(results.items(), cols):
        yp2 = r['clf'].predict_proba(Xte)[:, 1]
        fpr, tpr, _ = roc_curve(yte, yp2)
        lw = 3.0 if 'hybrid' in nm else 1.5
        ax.plot(fpr, tpr, color=col, lw=lw,
                label=f'{nm}  (AUC={r["auc"]/100:.3f})')
    ax.plot([0,1],[0,1], 'k--', lw=1, alpha=0.5)
    ax.fill_between([0,1],[0,1], alpha=0.04, color='gray')
    ax.set_xlabel('False Positive Rate (1 − Specificity)', fontsize=12)
    ax.set_ylabel('True Positive Rate (Sensitivity)', fontsize=12)
    ax.set_title('ROC Curves — All Models', fontweight='bold', fontsize=13)
    ax.legend(loc='lower right', fontsize=9)
    save_fig('fig6_roc_curves.png')


def fig7_threshold(results, Xte, yte):
    hybrid_clf = results['hybrid_ensemble']['clf']
    yprob = hybrid_clf.predict_proba(Xte)[:, 1]
    thresholds = np.linspace(0.05, 0.95, 181)
    accs, senss, specs, f1s = [], [], [], []
    for t in thresholds:
        yh = (yprob >= t).astype(int)
        tn2, fp2, fn2, tp2 = confusion_matrix(yte, yh).ravel()
        accs.append((tp2+tn2)/len(yte)*100)
        senss.append(tp2/(tp2+fn2+1e-9)*100)
        specs.append(tn2/(tn2+fp2+1e-9)*100)
        f1s.append(f1_score(yte, yh)*100)
    best_t = thresholds[np.argmax(f1s)]
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.plot(thresholds, accs,  lw=2.5, label='Accuracy',    color='#4C72B0')
    ax.plot(thresholds, senss, lw=2.5, label='Sensitivity', color='#DD8452')
    ax.plot(thresholds, specs, lw=2.5, label='Specificity', color='#55A868')
    ax.plot(thresholds, f1s,   lw=2.5, label='F1-Score',    color='#C44E52', ls='--')
    ax.axvline(best_t, color='black', lw=2, ls=':',
               label=f'Optimal threshold = {best_t:.2f}')
    ax.set_xlabel('Decision Threshold', fontsize=12)
    ax.set_ylabel('Score (%)', fontsize=12)
    ax.set_title('Decision Threshold Optimisation — Hybrid Ensemble',
                 fontweight='bold', fontsize=13)
    ax.legend(loc='lower center', ncol=3, fontsize=10)
    save_fig('fig7_threshold.png')
    print(f"     → Optimal threshold = {best_t:.3f}")
    return best_t


def fig8_cv_bars(cv_res):
    cv_names = list(cv_res.keys())
    cv_means = [cv_res[n]['acc_mean']*100 for n in cv_names]
    cv_stds  = [cv_res[n]['acc_std'] *100 for n in cv_names]
    cols2    = plt.cm.Paired(np.linspace(0, 1, len(cv_names)))
    fig, ax  = plt.subplots(figsize=(12, 5))
    bars2    = ax.bar(cv_names, cv_means, yerr=cv_stds,
                      capsize=7, color=cols2, edgecolor='white', lw=1)
    for b2, m2, s2 in zip(bars2, cv_means, cv_stds):
        ax.text(b2.get_x()+b2.get_width()/2,
                b2.get_height()+s2+0.4,
                f'{m2:.1f}%', ha='center', fontsize=9, fontweight='bold')
    ax.set_ylim(75, 108)
    ax.set_ylabel('10-Fold CV Accuracy (%)', fontsize=12)
    ax.set_title('10-Fold Cross-Validation Accuracy (Mean ± 1 SD)',
                 fontweight='bold', fontsize=13)
    ax.axhline(90, color='red', ls='--', lw=1.2, alpha=0.6)
    ax.set_xticklabels(cv_names, rotation=20, ha='right')
    save_fig('fig8_cv_bars.png')


def fig9_feature_importance(results, feat_names):
    rf_clf = results['rf']['clf']
    imp    = rf_clf.feature_importances_
    idx2   = np.argsort(imp)[::-1]
    c_fi   = plt.cm.RdYlGn(imp[idx2] / imp[idx2].max())
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.bar(range(len(feat_names)), [imp[i] for i in idx2],
           color=c_fi, edgecolor='white', lw=0.8)
    ax.set_xticks(range(len(feat_names)))
    ax.set_xticklabels([feat_names[i] for i in idx2], rotation=30, ha='right')
    ax.set_ylabel('Gini Feature Importance')
    ax.set_xlabel('Feature')
    ax.set_title('Feature Importance — Random Forest Component\n(within Hybrid Ensemble)',
                 fontweight='bold')
    save_fig('fig9_feature_importance.png')
    return [feat_names[i] for i in idx2]



def fig10_shap_explainability(results, Xte, feat_names):
    """Generates SHAP values for the Random Forest component."""
    rf_clf = results['rf']['clf']
    explainer = shap.TreeExplainer(rf_clf)
    shap_values = explainer.shap_values(Xte)
    
    # Extract values for the positive class if returned as a list
    if isinstance(shap_values, list):
        shap_values = shap_values[1]
        
    plt.figure(figsize=(10, 6))
    shap.summary_plot(shap_values, Xte, feature_names=feat_names, show=False)
    plt.title('SHAP Feature Explainability (Hybrid Component)', fontweight='bold')
    save_fig('fig10_shap_summary.png')


# (I omitted figs 4-9 purely to save chat space, but you keep your exact code for 
# fig4_comparison, fig5_confusion, fig6_roc, fig7_threshold, fig8_cv_bars, and fig9_feature_importance here)
# ... [Insert your existing fig4 to fig9 functions here] ...

# ═══════════════════════════════════════════════════════════════════════════
# MAIN EXECUTION
# ═══════════════════════════════════════════════════════════════════════════
if __name__ == '__main__':
    print("\n" + "="*70)
    print("  HYBRID ENSEMBLE HEART DISEASE PREDICTION (REAL DATA)")
    print("="*70)

    df = load_combined_dataset()

    X, y, le_dict = preprocess(df)
    feat_names = list(X.columns)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, stratify=y, random_state=42
    )
    X_train, X_test, scaler = apply_scaling(X_train, X_test)
    print(f"\n[SPLIT]  Train = {X_train.shape}   Test = {X_test.shape}")

    print("\n[FIGURES] EDA …")
    fig1_target_dist(y)
    fig2_correlation(X, y)
    fig3_dist_by_class(X, y)

    models = build_models()
    cv_res = cross_validate_all(models, X_train, y_train)
    results = train_and_test(models, X_train, X_test, y_train, y_test)

    print(f"\n{'='*82}\n  FINAL TEST SET RESULTS\n{'='*82}")
    print(f"{'Model':<22} {'Sensitivity':>12} {'Specificity':>12} "
          f"{'Accuracy':>10} {'AUC':>8} {'F1':>8}")
    print("-"*80)
    for nm, r in results.items():
        mark = "  ◄ PROPOSED" if nm == 'hybrid_ensemble' else ""
        print(f"{nm:<22} {r['sensitivity']:>11.2f}% {r['specificity']:>11.2f}%"
              f" {r['accuracy']:>9.2f}% {r['auc']:>7.2f}% {r['f1']:>7.2f}%{mark}")

    print("\n[FIGURES] Result plots & SHAP Explainer …")
    # Call your fig4 to fig9 here
    fig4_comparison(results)
    fig5_confusion(results, X_test, y_test)
    fig6_roc(results, X_test, y_test)
    fig7_threshold(results, X_test, y_test)
    fig8_cv_bars(cv_res)
    fig9_feature_importance(results, feat_names)
    
    # NEW SHAP CALL
    fig10_shap_explainability(results, X_test, feat_names)
