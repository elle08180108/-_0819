from __future__ import annotations

import os
import os.path as _op
import json
import time
import glob
import gc
import re
import argparse
from pathlib import Path
from typing import List, Dict, Any, Tuple, Optional
from datetime import datetime

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")  # 防止無螢幕環境報錯
import matplotlib.pyplot as plt

from joblib import Parallel, delayed
import joblib

from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix,average_precision_score, precision_recall_curve
)
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, AdaBoostClassifier
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.linear_model import LogisticRegression
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier    
from catboost import CatBoostClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import StratifiedKFold, KFold


# ======== 顯示與字型設定 ========
pd.set_option('display.max_colwidth', None)
pd.set_option('display.max_columns', None)
plt.rcParams['font.sans-serif'] = ['Microsoft JhengHei', 'Arial Unicode MS', 'Noto Sans CJK TC']
plt.rcParams['axes.unicode_minus'] = False

# ================== 全域參數 ==================
TARGET_RAW_MRS_COL = '出院時mRS'
TARGET_BIN_COL = 'mRS_binary'
YEAR_COL = 'case_year'
ID_COL = '流水號'  
DROP_ID_FEATURE = True

START_YEAR = 2010
END_YEAR = 2022
RANDOM_STATE = 42

ESTIMATOR_CLS = None  

# ========第一區：全域參數與工廠 ========
def set_global_model_class(model_code: str):
    global ESTIMATOR_CLS
    prefix = model_code.split("_")[0].upper() if "_" in model_code else model_code.upper()

    mapping = {
        "DT": DecisionTreeClassifier,
        "RF": RandomForestClassifier,
        "SVM": SVC,
        "LR": LogisticRegression,
        "KNN": KNeighborsClassifier,
        "GBT": GradientBoostingClassifier,
        "ADA": AdaBoostClassifier,
        "XGB": XGBClassifier,
        "LGBM": LGBMClassifier,
        "CB": CatBoostClassifier
    }
    ESTIMATOR_CLS = mapping.get(prefix, DecisionTreeClassifier)


# ======== 第二區：數據處理與單一切片工具 ========
def _ensure_dir(path: str) -> str:
    os.makedirs(path, exist_ok=True)
    return path

def _sanitize_stem(stem: str) -> str:
    return "".join(ch if ch.isalnum() or ch in "._- " else "_" for ch in stem)[:120]

def get_available_years_in_range(df: pd.DataFrame, year_col: str, start_year: int, end_year: int) -> List[int]:
    years = pd.to_numeric(df[year_col], errors='coerce').dropna().astype(int)
    years = years[(years >= start_year) & (years <= end_year)]
    return sorted(years.unique().tolist())

def get_target_slice(years: List[int], mode: str) -> Tuple[Tuple[int, int], int, str]:
    if len(years) < 3:
        raise ValueError(f"資料年份不足三年，無法切分。目前年份: {years}")
    
    if mode == "test":
        # 取最前面兩年當訓練，第三年當測試
        train_start, train_end = years[0], years[1]
        test_year = years[2]
        label = f"{train_start}-{train_end}_Test{test_year}"
        return ((train_start, train_end), test_year, label)
    else:
        # Full 或是 Fast 模式：從起點一路到 2021 當訓練，2022(最後一年)當測試
        train_start = years[0]
        test_year = END_YEAR
        train_end = test_year - 1
        
        if test_year not in years:
            test_year = years[-1]
            train_end = years[-2]

        label = f"{train_start}-{train_end}_Test{test_year}"
        return ((train_start, train_end), test_year, label)

def _lgbm_safe_columns(df: pd.DataFrame) -> Tuple[pd.DataFrame, Dict[str, str]]:
    new_cols = []
    mapping = {}
    for col in df.columns:
        safe_col = re.sub(r'[^\w\s]', '', col).replace(' ', '_')
        if not safe_col: safe_col = f"feat_{len(new_cols)}"
        new_cols.append(safe_col)
        mapping[col] = safe_col
    new_df = df.copy()
    new_df.columns = new_cols
    return new_df, mapping

def to_binary_mrs(x) -> int:
    return 0 if x in [0, 1, 2] else 1

def make_xy(df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.Series]:
    drop_cols = [c for c in [TARGET_RAW_MRS_COL, TARGET_BIN_COL, YEAR_COL, ID_COL] if c in df.columns]
    X = df.drop(columns=drop_cols)
    y = df[TARGET_BIN_COL]
    return X, y

def _add_suffix_to_path(path: str, suffix: Optional[str] = None) -> str:
    if not suffix: return path
    base, ext = os.path.splitext(path)
    return f"{base}{suffix}{ext}"

def _get_model_abbr() -> str:
    cls = ESTIMATOR_CLS
    cls_name = getattr(cls, "__name__", str(cls))
    mapping = {
        "RandomForestClassifier": "RF", "DecisionTreeClassifier": "DT",
        "GradientBoostingClassifier": "GBT", "AdaBoostClassifier": "ADA",
        "SVC": "SVM", "KNeighborsClassifier": "KNN", "LogisticRegression": "LR",
        "XGBClassifier": "XGB", "LGBMClassifier": "LGBM", "CatClassifier":"CB"
    }
    return mapping.get(cls_name, cls_name.upper()[:6])

def _needs_scaler(cls):
    return cls in (SVC, LogisticRegression, KNeighborsClassifier)

# ========第三區：模型構建與評估核心 ========
def _build_estimator(params: dict): 
    cls = ESTIMATOR_CLS
    name = getattr(cls, "__name__", str(cls))
    p = dict(params) if params else {}

    if name == "RandomForestClassifier": p['n_jobs'] = 1
    elif name == "GradientBoostingClassifier": p.pop('n_jobs', None)

    if cls is SVC and "probability" not in p:
        p["probability"] = True
        p.setdefault("random_state", RANDOM_STATE)

    elif name == "AdaBoostClassifier":
        est_params = {k.split("__", 1)[1]: v for k, v in list(p.items()) if k.startswith("estimator__")}
        for k in list(p.keys()):
            if k.startswith("estimator__"):
                p.pop(k)
        base = (DecisionTreeClassifier(random_state=RANDOM_STATE, **est_params)
                if est_params else
                DecisionTreeClassifier(max_depth=1, random_state=RANDOM_STATE))

        if "estimator" not in p and "base_estimator" not in p:
            try: return AdaBoostClassifier(estimator=base, **p)
            except TypeError: return AdaBoostClassifier(base_estimator=base, **p)
        return AdaBoostClassifier(**p)

    if _needs_scaler(cls):
        prefixed = {}
        for k, v in p.items():
            if k.startswith("clf__") or k.startswith("scaler__"): prefixed[k] = v
            else: prefixed["clf__" + k] = v
        pipe = Pipeline([("scaler", StandardScaler(with_mean=False)), ("clf", cls())])
        pipe.set_params(**prefixed)
        return pipe

    return cls(**p)

def _get_score_vector(model, X):
    if hasattr(model, "predict_proba"):
        s = model.predict_proba(X)
        if isinstance(s, np.ndarray) and s.ndim == 2 and s.shape[1] >= 2:
            return s[:, 1]
    if hasattr(model, "decision_function"):
        return np.asarray(model.decision_function(X)).ravel()
    return model.predict(X)

def _classify_from_scores(model, score):
    if hasattr(model, "predict_proba"): return (np.asarray(score).ravel() >= 0.5).astype(int)
    if hasattr(model, "decision_function"): return (np.asarray(score).ravel() >= 0.0).astype(int)
    return np.asarray(score).ravel().astype(int)


# 🌟 包含 TP/TN/FP/FN/Specificity 的終極打包版
def compute_metrics(y_true, y_pred, y_proba):
    y_true, y_pred, y_proba = np.asarray(y_true).ravel(), np.asarray(y_pred).ravel(), np.asarray(y_proba).ravel()
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    
    specificity = float(tn / (tn + fp)) if (tn + fp) > 0 else 0.0
    
    metrics = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "specificity": specificity,
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "TP": int(tp), "TN": int(tn), "FP": int(fp), "FN": int(fn)
    }
    try: metrics["auc"] = float(roc_auc_score(y_true, y_proba))
    except: metrics["auc"] = float('nan')
    try: metrics["pr_auc"] = float(average_precision_score(y_true, y_proba))
    except: metrics["pr_auc"] = float('nan')
    return metrics

# ======== 第五區：視覺化繪圖模組 ========
def plot_roc_auc(y_true, y_score, out_path, title="ROC Curve"):  
    try:        
        from sklearn.metrics import roc_curve, auc
        fpr, tpr, _ = roc_curve(y_true, y_score)
        roc_auc = auc(fpr, tpr)
        plt.figure(figsize=(6,6))
        plt.plot(fpr, tpr, color='blue', lw=2, label=f'ROC curve (AUC = {roc_auc:.3f})')
        plt.plot([0,1], [0,1], color='gray', lw=1, linestyle='--')
        plt.xlim([0.0, 1.0]); plt.ylim([0.0, 1.05])
        plt.xlabel('False Positive Rate'); plt.ylabel('True Positive Rate')
        plt.title(title); plt.legend(loc="lower right"); plt.grid(True)
        plt.tight_layout(); plt.savefig(out_path, dpi=200); plt.close()
    except Exception as e:
        with open(out_path.replace(".png", "_warning.txt"), "w") as f: f.write(f"ROC Fail: {e}")

def plot_pr_curve(y_true, y_proba, save_path: str, title: str = "PR Curve"):
    try:
        precision, recall, _ = precision_recall_curve(y_true, y_proba)
        pr_auc = average_precision_score(y_true, y_proba)
        plt.figure(figsize=(8, 6))
        plt.plot(recall, precision, color='blue', lw=2, label=f'PR curve (AUC = {pr_auc:.4f})')
        if len(y_true) > 0:
            pos_ratio = sum(y_true) / len(y_true)
            plt.plot([0, 1], [pos_ratio, pos_ratio], color='gray', lw=2, linestyle='--', label=f'Baseline ({pos_ratio:.4f})')
        plt.xlim([0.0, 1.0]); plt.ylim([0.0, 1.05])
        plt.xlabel('Recall'); plt.ylabel('Precision')
        plt.title(title); plt.legend(loc="upper right"); plt.grid(True, alpha=0.3)
        plt.savefig(save_path, bbox_inches='tight', dpi=300); plt.close()
    except Exception as e: plt.close()

# ======= 第六區：模型解釋性 (XAI) =======
def calculate_sklearn_permutation_importance(model, X_test, y_test, n_repeats=10, random_state=42, scoring="roc_auc"):
    from sklearn.inspection import permutation_importance
    result = permutation_importance(model, X_test, y_test, n_repeats=n_repeats, random_state=random_state, scoring=scoring)
    df = pd.DataFrame({
        "feature": X_test.columns.tolist(),
        "importance_mean": result.importances_mean,
        "importance_std": result.importances_std,
        "importance_raw": [list(row) for row in result.importances]
    })
    df["mean_abs_importance"] = df["importance_mean"].abs()
    df["adjusted_importance"] = df["importance_mean"].clip(lower=0)
    total_safe = df["adjusted_importance"].sum() if df["adjusted_importance"].sum() > 0 else 1e-12
    df["normalized_importance"] = df["adjusted_importance"] / total_safe
    df = df.sort_values("importance_mean", ascending=False).reset_index(drop=True)
    df["rank"] = np.arange(1, len(df) + 1)
    df["importance_cumsum_pct"] = df["normalized_importance"].cumsum()
    return df

def smart_feature_selection(df, min_cov=0.50, target_cov=0.90):
    if df.empty or "normalized_importance" not in df.columns: return 0, "Error"
    y = df["normalized_importance"].values
    if len(y) <= 2: return len(y), "All"
    x = np.arange(len(y))
    x_norm = (x - x.min()) / (x.max() - x.min())
    y_norm = (y - y.min()) / (y.max() - y.min())
    elbow_idx = np.argmax(np.abs(np.cross(np.vstack((x_norm, y_norm)).T[-1] - np.vstack((x_norm, y_norm)).T[0], 
                                          np.vstack((x_norm, y_norm)).T - np.vstack((x_norm, y_norm)).T[0]))) + 1
    current_coverage = df.iloc[:elbow_idx]["normalized_importance"].sum()
    if current_coverage >= min_cov: return elbow_idx, f"Elbow (Cov={current_coverage:.1%})"
    else: return np.searchsorted(df["normalized_importance"].cumsum().values, target_cov) + 1, f"Cumulative (Target={target_cov:.0%})"

def plot_selected_features(df_selected, out_path, base_name, method_name):
    import matplotlib.pyplot as plt
    import os
    if df_selected is None or len(df_selected) == 0: return
    
    try:
        df_plot = df_selected.iloc[::-1].copy()
        num_features = len(df_plot)
        dynamic_height = min(20, max(5, num_features * 0.35))
        clean_method = method_name.split('(')[0] if '(' in method_name else method_name
        
        # ==========================================
        # 圖一：原本帶有誤差線的圖 (維持原樣)
        # ==========================================
        plt.clf()
        fig1, ax1 = plt.subplots(figsize=(10, dynamic_height))
        x_err = df_plot["importance_std"] if "importance_std" in df_plot.columns else None
        
        ax1.barh(df_plot["feature"], df_plot["importance_mean"], xerr=x_err, 
                 color='skyblue', edgecolor='navy', alpha=0.7, capsize=4)
        ax1.set_xlabel("Permutation Importance (Mean)")
        ax1.set_title(f"Selected Features: {base_name}\nMethod: {clean_method} (Top {num_features})", fontsize=12, pad=15)
        ax1.grid(axis='x', linestyle='--', alpha=0.5)
        
        plt.tight_layout()
        plt.savefig(out_path, dpi=200, bbox_inches='tight')
        plt.close(fig1)

        # ==========================================
        # 圖二：專業乾淨版 (過濾負數、無誤差線、帶數值標籤)
        # ==========================================
        # 產生第二張圖的存檔路徑 (例如: 原本叫 xxx_bar.png -> 變成 xxx_bar_clean.png)
        base_dir, ext = os.path.splitext(out_path)
        clean_out_path = f"{base_dir}_clean{ext}"

        fig2, ax2 = plt.subplots(figsize=(10, dynamic_height))
        
        # 強制過濾負數
        plot_values = df_plot["importance_mean"].clip(lower=0)
        bar_color = '#3A7CA5'
        edge_color = '#2F6690'
        
        bars = ax2.barh(df_plot["feature"], plot_values, 
                        color=bar_color, edgecolor=edge_color, height=0.7, alpha=0.9)
        
        # 美化：移除邊框與淡化網格
        ax2.spines['top'].set_visible(False)
        ax2.spines['right'].set_visible(False)
        ax2.spines['left'].set_color('#CCCCCC')
        ax2.spines['bottom'].set_color('#CCCCCC')
        ax2.xaxis.grid(True, linestyle='--', color='#E0E0E0', alpha=0.7)
        ax2.set_axisbelow(True)

        max_val = plot_values.max()
        if max_val <= 0: max_val = 0.01
        padding = max_val * 0.015
        
        # 在右側加上精準數值
        for bar in bars:
            width = bar.get_width()
            if width > 0:
                ax2.text(width + padding, bar.get_y() + bar.get_height()/2, 
                         f'{width:.4f}', va='center', ha='left', 
                         fontsize=10, color='#333333', fontweight='500')
            else:
                ax2.text(padding, bar.get_y() + bar.get_height()/2, 
                         '0.0000', va='center', ha='left', 
                         fontsize=10, color='#A0A0A0', fontweight='400')

        ax2.set_xlim(0, max_val * 1.15)
        ax2.set_xlabel("Mean Permutation Importance", fontsize=12, fontweight='bold', color='#444444', labelpad=12)
        ax2.set_title(f"Selected Features: {base_name}\nMethod: {clean_method} ", 
                      fontsize=14, fontweight='bold', color='#222222', pad=20)
        
        plt.tight_layout()
        plt.savefig(clean_out_path, dpi=300, bbox_inches='tight')
        plt.close(fig2)

    except Exception as e:
        print(f"[Plot Selected Features Error] {e}")
        try:
            # 萬一遇到錯誤，至少把圖一存下來
            plt.savefig(out_path, dpi=100)
            plt.close()
        except: pass

class FeatureImportanceVisualizer:
    def __init__(self, df: pd.DataFrame, method_name: str, outdir: str, filename_suffix: str = ""):
        self.df = df
        self.method_name = method_name
        self.outdir = outdir
        self.suffix = f"_{filename_suffix}" if filename_suffix else ""
        os.makedirs(outdir, exist_ok=True)
        plt.style.use('seaborn-v0_8-muted') 
        plt.rcParams.update({'font.family': 'sans-serif','font.size': 10,'axes.titlesize': 12,'axes.labelsize': 11,'xtick.labelsize': 9,'ytick.labelsize': 9,'figure.dpi': 300})

    def _get_path(self, name):
        return os.path.join(self.outdir, f"{self.method_name.lower().replace(' ', '_')}_{name}{self.suffix}.png")

    def plot_top_n_bar(self, top_n=20, figsize=(8, 6)):
        tmp = self.df.head(top_n).copy().iloc[::-1] 
        plt.figure(figsize=figsize)
        if 'coef_signed' in tmp.columns:
            colors = ['#d7191c' if x < 0 else '#2b83ba' for x in tmp['coef_signed']]
            plt.barh(tmp['feature'], tmp['coef_signed'], color=colors, alpha=0.8)
            plt.xlabel("Coefficient Value (Impact Direction)")
        else:
            plt.barh(tmp['feature'], tmp['importance_mean'], xerr=tmp['importance_std'], color='#4575b4', alpha=0.8, ecolor='black', capsize=3)
            plt.xlabel("Mean Importance Score")
        plt.title(f"Top {top_n} Features: {self.method_name}")
        plt.grid(axis='x', linestyle='--', alpha=0.7)
        plt.tight_layout()
        plt.savefig(self._get_path("top_bar"), bbox_inches='tight')
        plt.close()

    def plot_cumulative_impact(self, figsize=(8, 5)):
        plt.figure(figsize=figsize)
        x = np.arange(len(self.df))
        plt.plot(x, self.df['importance_cumsum_pct'], marker='o', markersize=4, color='#d73027', linestyle='-', linewidth=1.5, label='Cumulative %')
        plt.fill_between(x, self.df['importance_cumsum_pct'], color='#d73027', alpha=0.1)
        plt.xlabel("Feature Rank")
        plt.ylabel("Cumulative Relative Impact")
        plt.title(f"Cumulative Impact Curve: {self.method_name}")
        plt.ylim(0, 1.05)
        step = max(1, len(x) // 10)
        plt.xticks(np.arange(0, len(x), step))
        plt.grid(True, which='both', linestyle=':', alpha=0.5)
        plt.tight_layout()
        plt.savefig(self._get_path("cumulative_line"), bbox_inches='tight')
        plt.close()

    def plot_combined_view(self, figsize=(10, 6)):
        fig, ax1 = plt.subplots(figsize=figsize)
        x = np.arange(len(self.df))
        ax1.plot(x, self.df['importance_cumsum_pct'], color='#4575b4', marker='s', markersize=3, label="Cumulative Impact", linewidth=1)
        ax1.set_ylabel("Cumulative Impact (%)", color='#4575b4')
        ax1.tick_params(axis='y', labelcolor='#4575b4')
        ax1.set_ylim(0, 1.05)
        ax2 = ax1.twinx()
        ax2.scatter(x, self.df['importance_mean'], color='#d73027', alpha=0.6, s=20, label="Mean Importance")
        ax2.set_ylabel("Mean Importance", color='#d73027')
        ax2.tick_params(axis='y', labelcolor='#d73027')
        step = max(1, len(x) // 10)
        ax1.set_xticks(np.arange(0, len(x), step))
        ax1.set_xlabel("Feature Rank")
        plt.title(f"Feature Impact Distribution: {self.method_name}")
        lines1, labels1 = ax1.get_legend_handles_labels()
        lines2, labels2 = ax2.get_legend_handles_labels()
        ax1.legend(lines1 + lines2, labels1 + labels2, loc='center right')
        plt.tight_layout()
        plt.savefig(self._get_path("combined_analysis"), bbox_inches='tight')
        plt.close()

    def plot_distribution_bar(self, top_n=20, figsize=(8, 8)):
        tmp = self.df.head(top_n).copy().iloc[::-1]
        y_pos = np.arange(len(tmp))
        plt.figure(figsize=figsize)
        plt.barh(y_pos, tmp['importance_mean'], color='skyblue', alpha=0.3, label='Mean Importance')
        for i, raw_values in enumerate(tmp['importance_raw']):
            dots = raw_values[:100] 
            plt.scatter(dots, np.full(len(dots), i), color='#313695', alpha=0.4, s=5, edgecolor='none')
        plt.yticks(y_pos, tmp['feature'])
        plt.xlabel("Importance Value Distribution")
        plt.title(f"{self.method_name}: Top {top_n} Distribution")
        plt.tight_layout()
        plt.savefig(self._get_path("distribution_bar"), bbox_inches='tight')
        plt.close()

    def plot_clean_professional_bar(self, top_n=20, figsize=(10, 8)):
        """5. 純粹且專業的長條圖 (無分布點、無誤差線，自帶數值標籤，過濾負數)"""
        tmp = self.df.head(top_n).copy().iloc[::-1]
        
        # 🌟 關鍵修改：將所有負數強制設為 0，避免出現向左延伸的長條，方便業務解釋
        plot_values = tmp['importance_mean'].clip(lower=0)
        
        fig, ax = plt.subplots(figsize=figsize)
        
        # 使用高質感的湛藍色
        bar_color = '#3A7CA5'
        edge_color = '#2F6690'
        
        # 繪製乾淨的水平長條圖
        bars = ax.barh(tmp['feature'], plot_values, 
                       color=bar_color, edgecolor=edge_color, height=0.7, alpha=0.9)
        
        # --- 美化細節 (Tufte 原則) ---
        # 1. 移除上方和右方的邊框，讓視覺更開闊
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        ax.spines['left'].set_color('#CCCCCC')
        ax.spines['bottom'].set_color('#CCCCCC')
        
        # 2. X軸網格線淡化，並放置於圖形後方
        ax.xaxis.grid(True, linestyle='--', color='#E0E0E0', alpha=0.7)
        ax.set_axisbelow(True) 
        
        # 3. 自動在每個長條圖右側標示具體數值
        max_val = plot_values.max()
        if max_val <= 0:
            max_val = 0.01  # 防呆機制，避免全部特徵都是 0 導致圖表崩潰
            
        padding = max_val * 0.015  # 設定文字與長條圖的微小間距
        
        for bar in bars:
            width = bar.get_width()
            # 大於 0 的正常標示
            if width > 0:
                ax.text(width + padding, 
                        bar.get_y() + bar.get_height()/2, 
                        f'{width:.4f}', 
                        va='center', ha='left', 
                        fontsize=10, color='#333333', fontweight='500')
            # 剛好是 0 (或原本是負數被截斷的)，用淡灰色標示 0.0000
            else:
                ax.text(padding, 
                        bar.get_y() + bar.get_height()/2, 
                        '0.0000', 
                        va='center', ha='left', 
                        fontsize=10, color='#A0A0A0', fontweight='400')
        
        # 擴充 X 軸範圍，確保最右邊的數值標籤不會被切掉，並且強制從 0 開始
        ax.set_xlim(0, max_val * 1.15)
        
        # 4. 標題與標籤設定
        ax.set_xlabel("Mean Permutation Importance", fontsize=12, fontweight='bold', color='#444444', labelpad=12)
        ax.set_title(f"Feature Importance (Top {top_n})\nModel: {self.method_name}", 
                     fontsize=14, fontweight='bold', color='#222222', pad=20)
        
        plt.tight_layout()
        plt.savefig(self._get_path("clean_professional_bar"), dpi=300, bbox_inches='tight')
        plt.close()

    def plot_all(self, top_n=20):
        self.plot_top_n_bar(top_n=top_n)
        self.plot_cumulative_impact()
        self.plot_combined_view()
        self.plot_distribution_bar(top_n=top_n)
        self.plot_clean_professional_bar(top_n=top_n)  # 🌟 記得在這裡呼叫新圖表

# =======第七區：最終模型訓練與解釋 (接受固定超參數版) ========
def train_and_evaluate_final_model(
    df: pd.DataFrame,
    target_slice: tuple[tuple[int, int], int, str],
    best_params: dict[str, Any],
    outdir: str,
    stem: str | None = None,
    model_abbr: str | None = None,
    drop_id_feature: bool = True,
    n_splits: int = 5,
    mode: str = "full",   # 🌟 傳入 mode 判斷是否略過 XAI
    debug: bool = True
):
    os.makedirs(outdir, exist_ok=True)
    debug_log_path = os.path.join(outdir, "debug_retrain_log.txt")
    def _log(msg: str):
        with open(debug_log_path, "a", encoding="utf-8") as f: f.write(f"[{datetime.now()}] {msg}\n")
        if debug: print(msg)

    stem = (stem or "input").replace(" ", "_")
    model_abbr = (model_abbr or _get_model_abbr()).replace(" ", "_")
    
    train_years, test_year, label = target_slice
    _log(f"START Training: {label}; model={model_abbr}; n_splits={n_splits}")

    split_tag = label.replace('-', '_')
    fold_dir = _ensure_dir(os.path.join(outdir, f"model_{split_tag}"))
    test_suffix = f"_{test_year}_{model_abbr}_{stem}"

    try:
        train_mask = (pd.to_numeric(df[YEAR_COL], errors="coerce") >= train_years[0]) & (pd.to_numeric(df[YEAR_COL], errors="coerce") <= train_years[1])
        test_mask = (pd.to_numeric(df[YEAR_COL], errors="coerce") == test_year)
        train_df = df.loc[train_mask].copy().reset_index(drop=True)
        test_df = df.loc[test_mask].copy().reset_index(drop=True)

        _log(f"Data counts: train={len(train_df)}, test={len(test_df)}")

        train_proc = train_df.copy(); test_proc = test_df.copy()
        if drop_id_feature and ID_COL and ID_COL in train_proc.columns:
            train_proc = train_proc.drop(columns=[ID_COL]); test_proc = test_proc.drop(columns=[ID_COL])

        X_tr, y_tr = make_xy(train_proc)
        X_te, y_te = make_xy(test_proc)

        feature_names = X_tr.columns.tolist()

        X_tr_np, y_tr_np = X_tr.values, y_tr.values
        X_te_np, y_te_np = X_te.values, y_te.values

        # 執行內部 K-fold 並保留所有模型
        kf = KFold(n_splits=n_splits, shuffle=True, random_state=RANDOM_STATE)
        fold_metrics, ensemble_models = [], []

        for tr_idx, val_idx in kf.split(X_tr_np): 
            model_fold = _build_estimator(best_params)
            
            model_fold.fit(X_tr_np[tr_idx], y_tr_np[tr_idx])
            ensemble_models.append(model_fold)
            
            score_v = _get_score_vector(model_fold, X_tr_np[val_idx])
            pred_v = _classify_from_scores(model_fold, score_v)
            fold_metrics.append(compute_metrics(y_tr_np[val_idx], pred_v, score_v))

        fold_avg = {k: np.nanmean([fm[k] for fm in fold_metrics]) for k in fold_metrics[0]}
        with open(_add_suffix_to_path(os.path.join(fold_dir, "fold_metrics.json"), test_suffix), 'w', encoding='utf-8') as f:
            json.dump({'fold_metrics': fold_metrics, 'fold_avg': fold_avg}, f, ensure_ascii=False, indent=2)

        # Ensemble 委員會預測
        ensemble_te_scores = [_get_score_vector(emodel, X_te_np) for emodel in ensemble_models]
        score_te = np.mean(ensemble_te_scores, axis=0)
        pred_te = _classify_from_scores(ensemble_models[0], score_te) 
        
        metrics_te = compute_metrics(y_te.values, pred_te, score_te)
        with open(_add_suffix_to_path(os.path.join(fold_dir, 'test_metrics.json'), test_suffix), 'w', encoding='utf-8') as f:
            json.dump(metrics_te, f, ensure_ascii=False, indent=2)
            
        print(f"[{model_abbr}] {label} 測試集 AUC: {metrics_te['auc']:.4f}")
        
        cm = confusion_matrix(y_te.values, pred_te, labels=[0, 1])
        pd.DataFrame(cm, index=["Actual_0", "Actual_1"], columns=["Predicted_0", "Predicted_1"]).to_csv(_add_suffix_to_path(os.path.join(fold_dir, 'confusion_matrix.csv'), test_suffix), encoding='utf-8-sig')

        joblib.dump(ensemble_models, _add_suffix_to_path(os.path.join(fold_dir, 'ensemble_models.joblib'), test_suffix))
        
        ids = test_df[ID_COL] if (ID_COL and ID_COL in test_df.columns) else pd.Series(range(len(test_df)), index=test_df.index)
        pd.DataFrame({(ID_COL or 'row_id'): ids.values, 'y_true': y_te.values, 'y_pred': pred_te, 'y_proba': score_te}).to_csv(_add_suffix_to_path(os.path.join(fold_dir, 'predictions.csv'), test_suffix), index=False, encoding='utf-8-sig')

        plot_roc_auc(y_te.values, score_te, _add_suffix_to_path(os.path.join(fold_dir, 'roc_auc_curve.png'), test_suffix), title=f"ROC (Ensemble) - {label}")
        plot_pr_curve(y_te.values, score_te, _add_suffix_to_path(os.path.join(fold_dir, 'pr_auc_curve.png'), test_suffix), title=f"PR (Ensemble) - {label}")

        # 🌟 根據 mode 決定要不要跑耗時的 Permutation XAI
        if mode == "fast":
            _log("Mode is 'fast'. Skipping Permutation Importance to save time.")
            return

        # ================= Permutation Importance =================
        explainer_model = _build_estimator(best_params)
        explainer_model.fit(X_tr, y_tr)
        suffix = f"_{label}_{model_abbr}"
        
        try:
            _log("Starting Permutation Importance...")
            df_perm = calculate_sklearn_permutation_importance(explainer_model, X_te, y_te, n_repeats=10)
            df_perm.to_csv(os.path.join(fold_dir, f"permutation_importance{suffix}.csv"), index=False, encoding='utf-8-sig')
            FeatureImportanceVisualizer(df_perm, "Permutation", fold_dir, filename_suffix=suffix).plot_all(top_n=30)

            cutoff, method = smart_feature_selection(df_perm)
            df_selected = df_perm.iloc[:cutoff].copy()
            df_selected["selection_method"] = method; df_selected["selection_rank"] = range(1, len(df_selected) + 1)
            df_selected.to_csv(os.path.join(fold_dir, f"selected_features{suffix}.csv"), index=False, encoding='utf-8-sig')
            plot_selected_features(df_selected, os.path.join(fold_dir, f"selected_features_bar{suffix}.png"), f"{label}_{model_abbr}", method)
        except Exception as e: 
            _log(f"Permutation suite failed: {e}")

        _log("SUCCESS: Training Completed.")
    except Exception as e:
        _log(f"CRITICAL ERROR in training: {repr(e)}")

# ================== 主流程 ==================
def main_sklearn(
    model_code: str, 
    csv_path: str, 
    n_splits: int, 
    n_jobs: int, 
    mode: str, 
    keep_groups: str,
    mapping_path: str,
    params_path: str # 🌟 新增：接收固定參數檔
): 
    # 🌟 讀取特徵群組與超參數
    GROUP_COLUMNS = {}
    if mapping_path and os.path.exists(mapping_path):
        with open(mapping_path, "r", encoding="utf-8") as f:
            GROUP_COLUMNS = json.load(f)
            
    BEST_PARAMS = {}
    if params_path and os.path.exists(params_path):
        with open(params_path, "r", encoding="utf-8") as f:
            BEST_PARAMS = json.load(f)

    set_global_model_class(model_code)   
    model_abbr = _get_model_abbr()

    combo_suffix = keep_groups.replace(',', '+') if keep_groups != "all" else "ALL_FEATURES"
    
    current_work_dir = os.path.dirname(os.path.abspath(__file__))
    folder_name = f"Ablation_{model_abbr}_{combo_suffix}_{int(time.time())}"
    out_root = _ensure_dir(os.path.join(current_work_dir, folder_name))
    print(f"[{os.getpid()}] 輸出目錄: {out_root}")

    if not os.path.exists(csv_path): return print(f"找不到檔案: {csv_path}")

    stem = _sanitize_stem(Path(csv_path).stem)
    outdir = _ensure_dir(os.path.join(out_root, stem))

    try:
        print(f"[{os.getpid()}] 處理檔案: {stem} | 模式: {mode}")
        df_in = pd.read_csv(csv_path).copy()

        # 🌟 特徵消融邏輯
        if keep_groups != "all" and GROUP_COLUMNS:
            allowed_groups = keep_groups.split(",")
            features_to_keep = []
            for g in allowed_groups:
                if g in GROUP_COLUMNS:
                    features_to_keep.extend(GROUP_COLUMNS[g])
            
            essential_cols = [TARGET_RAW_MRS_COL, TARGET_BIN_COL, YEAR_COL, ID_COL]
            final_keep_cols = essential_cols + features_to_keep
            final_keep_cols = [c for c in final_keep_cols if c in df_in.columns]
            
            # ⬇️⬇️⬇️ 請把下面這段偵錯程式碼貼在這裡 ⬇️⬇️⬇️
            
            if keep_groups == "Group1,Group2,Group3,Group4": # 當跑全特徵時檢查
                original_features = [c for c in df_in.columns if c not in essential_cols]
                kept_features = [c for c in final_keep_cols if c not in essential_cols]
                missing_features = set(original_features) - set(kept_features)
                if missing_features:
                    print(f"\n🚨🚨🚨 抓到蟲了！你的 CSV 裡有這些特徵，但你漏寫在 GROUP_COLUMNS 裡：")
                    print(f"{missing_features}\n")
                else:
                    print("\n✅ 太棒了！GROUP_COLUMNS 的特徵跟 CSV 完美對齊，一個都沒漏！\n")
                    
            # ⬆️⬆️⬆️ 偵錯程式碼結束 ⬆️⬆️⬆️




            cols_to_drop = [c for c in df_in.columns if c not in final_keep_cols]
            df_in = df_in.drop(columns=cols_to_drop)
            print(f"[Ablation] 保留特徵數量: {len(final_keep_cols) - len(essential_cols)}")

        if TARGET_BIN_COL not in df_in.columns: df_in[TARGET_BIN_COL] = df_in[TARGET_RAW_MRS_COL].apply(to_binary_mrs)
        years = get_available_years_in_range(df_in, YEAR_COL, START_YEAR, END_YEAR)
        
        target_slice = get_target_slice(years, mode)
        
        # 儲存使用的超參數做為紀錄
        with open(os.path.join(outdir, 'used_params.json'), 'w', encoding='utf-8') as f:
            json.dump({'params': BEST_PARAMS}, f, indent=2)

        # 🌟 直接訓練，跳過 Optuna
        train_and_evaluate_final_model(
            df=df_in, 
            target_slice=target_slice, 
            best_params=BEST_PARAMS, 
            outdir=outdir, 
            stem=stem, 
            model_abbr=model_abbr, 
            n_splits=n_splits,
            mode=mode   # 將 mode 傳進去，如果是 fast 就不跑 XAI
        )

    except Exception as e:
        import traceback
        with open(os.path.join(outdir, "_CRASH_REPORT.txt"), "w", encoding="utf-8") as f: f.write(traceback.format_exc())
        print(f"❌ 發生錯誤，已寫入 CRASH_REPORT")
    finally:
        gc.collect()

# ================== CLI 接收端 ==================
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Sklearn Worker Process (Fixed Params)")
    parser.add_argument("--model", type=str, required=True)
    parser.add_argument("--csv", type=str, required=True)
    parser.add_argument("--cores", type=int, default=4)
    # 🌟 新增 fast 模式 (跑滿年分但不做 XAI)
    parser.add_argument("--mode", type=str, default="full", choices=["test", "full", "fast"])
    parser.add_argument("--nsplits", type=int, default=5)
    
    parser.add_argument("--keep_groups", type=str, default="all")
    parser.add_argument("--mapping", type=str, default="") 
    parser.add_argument("--params", type=str, default="") # 🌟 接收固定參數 JSON 路徑
    

    # 👇 加上這兩行，讓亂數種子對齊 P1
    parser.add_argument("--seed", type=int, default=42) 
    args = parser.parse_args()

    RANDOM_STATE = args.seed  # 確保 KFold 每次切法一樣
    args = parser.parse_args()


    main_sklearn(
        model_code=args.model,
        csv_path=args.csv,
        n_splits=args.nsplits,
        n_jobs=args.cores,
        mode=args.mode,               
        keep_groups=args.keep_groups, 
        mapping_path=args.mapping,
        params_path=args.params
    )