import os
import json
from dotenv import load_dotenv
from openai import OpenAI
import gradio as gr
import pandas as pd
import numpy as np
from scipy.stats import kurtosis
from sklearn.neighbors import KernelDensity
from sklearn.mixture import GaussianMixture
from scipy.stats import f_oneway
from scipy.stats import chi2_contingency
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import LabelEncoder
import pandas as pd

def statistical_summary(df):
    numeric_df = df.select_dtypes(include='number')  
    summary = numeric_df.describe().to_dict()        
    return summary

def skewness(df):
    sk = df.skew(numeric_only=True)

    direction = {}
    for col, val in sk.items():
        if val > 0:
            direction[col] = "Right-skewed"
        elif val < 0:
            direction[col] = "Left-skewed"
        else:
            direction[col] = "Symmetric"
    
    return sk, direction

def outlier_detector(df):
    numeric_cols = df.select_dtypes(include='number')
    outlier_info = {}
    for col in numeric_cols:
        Q1 = numeric_cols[col].quantile(0.25)
        Q3 = numeric_cols[col].quantile(0.75)
        IQR = Q3 - Q1
        lower = Q1 - 1.5 * IQR
        upper = Q3 + 1.5 * IQR
        outliers = df[(df[col] < lower) | (df[col] > upper)][col]
        outlier_info[col] = {
            "IQR": IQR,
            "Lower Bound": lower,
            "Upper Bound": upper,
            "Outlier Count": outliers.count(),
            "Outlier Percentage": round((outliers.count() / len(df)) * 100, 2)
        }
    return outlier_info

def detect_distribution(col):
    col = col.dropna()
    skew = col.skew()
    kurt = kurtosis(col)

    # Detect modality using GMM
    gmm = GaussianMixture(n_components=3, random_state=0)
    gmm.fit(col.values.reshape(-1, 1))
    probs = gmm.predict_proba(col.values.reshape(-1, 1))
    peaks = np.sum(gmm.weights_ > 0.2)  # number of strong peaks (heuristic)

    if abs(skew) < 0.5 and abs(kurt) < 1 and peaks == 1:
        dist_type = "Normal"
    elif peaks > 1:
        dist_type = "Multimodal"
    elif (col.max() - col.min()) / col.std() > 5:
        dist_type = "Uniform-like"
    else:
        dist_type = "Skewed Right" if skew > 0 else "Skewed Left"

    return {
        "skewness": round(skew, 3),
        "kurtosis": round(kurt, 3),
        "peaks": int(peaks),
        "distribution": dist_type
    }

def detect_distributions(df):
    numeric_df = df.select_dtypes(include='number')
    result = {}

    for col in numeric_df:
        result[col] = detect_distribution(numeric_df[col])

    return result

def recommend_transformations(dist_info):
    dist_type = dist_info["distribution"]
    recommendations = []

    if dist_type == "Skewed Right":
        recommendations = ["Log Transform", "Square Root Transform", "Box-Cox"]
    elif dist_type == "Skewed Left":
        recommendations = ["Reverse + Log Transform", "Yeo-Johnson"]
    elif dist_type == "Normal":
        recommendations = ["Standardization (Z-Score)"]
    elif dist_type == "Uniform-like":
        recommendations = ["Min-Max Scaling"]
    elif dist_type == "Multimodal":
        recommendations = ["Cluster First", "Avoid Transformations"]

    return recommendations


def transformation_summary(df):
    dist_results = detect_distributions(df)
    summary = {}

    for col, info in dist_results.items():
        summary[col] = {
            "Distribution": info["distribution"],
            "Skewness": info["skewness"],
            "Kurtosis": info["kurtosis"],
            "Recommended Transformations": recommend_transformations(info)
        }

    return summary

def analyze_numeric_numeric(df):
    numeric_cols = df.select_dtypes(include='number').columns
    results = {}

    for i, col1 in enumerate(numeric_cols):
        for col2 in numeric_cols[i+1:]:
            pearson = df[[col1, col2]].corr(method="pearson").iloc[0,1]
            spearman = df[[col1, col2]].corr(method="spearman").iloc[0,1]

            # Pattern detection
            if abs(pearson) > 0.7:
                relation = "Strong Linear"
            elif abs(spearman) > 0.7 and abs(pearson) < 0.7:
                relation = "Strong Non-linear"
            elif abs(pearson) < 0.3:
                relation = "Weak or None"
            else:
                relation = "Moderate Linear"

            multicol = abs(pearson) > 0.8

            results[f"{col1} vs {col2}"] = {
                "Pearson": round(pearson, 3),
                "Spearman": round(spearman, 3),
                "Pattern": relation,
                "Multicollinearity Risk": multicol
            }

    return results

def analyze_numeric_categorical(df):
    numeric = df.select_dtypes(include='number').columns
    categorical = df.select_dtypes(include=['object', 'category']).columns
    results = {}

    for num in numeric:
        for cat in categorical:
            groups = [df[df[cat] == c][num].dropna() for c in df[cat].unique()]
            means = df.groupby(cat)[num].mean().to_dict()
            medians = df.groupby(cat)[num].median().to_dict()

            # ANOVA only if >= 2 groups
            if len(groups) >= 2:
                try:
                    anova_p = f_oneway(*groups).pvalue
                except:
                    anova_p = None
            else:
                anova_p = None

            # Outliers per category (IQR)
            outliers = {}
            for c in df[cat].unique():
                subset = df[df[cat] == c][num]
                Q1, Q3 = subset.quantile(0.25), subset.quantile(0.75)
                IQR = Q3 - Q1
                lb, ub = Q1 - 1.5 * IQR, Q3 + 1.5 * IQR
                outliers[str(c)] = ((subset < lb) | (subset > ub)).sum()

            results[f"{num} vs {cat}"] = {
                "Means per Category": means,
                "Medians per Category": medians,
                "ANOVA_p_value": round(anova_p, 4) if anova_p else None,
                "Category Outliers": outliers
            }

    return results

def analyze_categorical_categorical(df):
    categorical = df.select_dtypes(include=['object', 'category']).columns
    results = {}

    for i, col1 in enumerate(categorical):
        for col2 in categorical[i+1:]:
            table = pd.crosstab(df[col1], df[col2])
            chi2, p, _, _ = chi2_contingency(table)

            results[f"{col1} vs {col2}"] = {
                "Contingency Table": table.to_dict(),
                "Chi-square Statistic": round(chi2, 3),
                "p-value": round(p, 4),
                "Dependent?": p < 0.05
            }

    return results

def full_bivariate_analysis(df):
    return {
        "Numeric vs Numeric": analyze_numeric_numeric(df),
        "Numeric vs Categorical": analyze_numeric_categorical(df),
        "Categorical vs Categorical": analyze_categorical_categorical(df)
    }

def analyze_classification_target(df, target):
    result = {}

    # 1. Class distribution
    counts = df[target].value_counts()
    ratio = counts.max() / counts.min() if len(counts) > 1 else 1

    result["Class Distribution"] = counts.to_dict()
    result["Class Imbalance Ratio"] = round(ratio, 3)
    result["Majority Class %"] = round((counts.max() / len(df)) * 100, 2)

    # 2. Numeric feature separability via ANOVA
    numeric = df.select_dtypes(include='number').columns
    numeric_sep = {}

    classes = df[target].unique()
    groups = {cls: df[df[target] == cls] for cls in classes}

    for col in numeric:
        if col == target:
            continue
        
        samples = [groups[c][col].dropna() for c in classes]

        if len(samples) >= 2:
            try:
                p = f_oneway(*samples).pvalue
                numeric_sep[col] = round(p, 4)
            except:
                numeric_sep[col] = None

    result["Numeric Feature Separability (ANOVA p-value)"] = numeric_sep

    # 3. Categorical feature separability via Chi-square
    categorical = df.select_dtypes(include=['object', 'category']).columns
    cat_sep = {}

    for col in categorical:
        if col == target:
            continue

        table = pd.crosstab(df[col], df[target])

        try:
            _, p, _, _ = chi2_contingency(table)
            cat_sep[col] = round(p, 4)
        except:
            cat_sep[col] = None

    result["Categorical Feature Separability (Chi-square p-value)"] = cat_sep

    return result

def analyze_regression_target(df, target):
    col = df[target].dropna()
    result = {}

    # 1. Distribution stats
    result["Mean"] = round(col.mean(), 3)
    result["Median"] = round(col.median(), 3)
    result["Skewness"] = round(col.skew(), 3)
    result["Kurtosis"] = round(col.kurt(), 3)

    # 2. Extreme values using IQR
    Q1, Q3 = col.quantile(0.25), col.quantile(0.75)
    IQR = Q3 - Q1
    lb, ub = Q1 - 1.5 * IQR, Q3 + 1.5 * IQR
    outlier_count = ((col < lb) | (col > ub)).sum()

    result["Outlier Count (IQR)"] = int(outlier_count)
    result["Outlier %"] = round((outlier_count / len(col)) * 100, 2)

    # 3. Correlation with numeric features
    numerics = df.select_dtypes(include='number')
    corr = numerics.corr()[target].drop(target)

    result["Correlations with Features"] = corr.round(3).to_dict()

    return result

def analyze_target(df, target):
    if df[target].dtype == 'object' or df[target].dtype.name == 'category':
        task = "Classification"
        results = analyze_classification_target(df, target)
    else:
        task = "Regression"
        results = analyze_regression_target(df, target)

    return {
        "Task Type": task,
        "Analysis": results
    }

def extract_business_insights(df, target=None):
    insights = []

    # -----------------------------
    # 1. Identify Key Drivers (Correlation / ANOVA / Chi-Square)
    # -----------------------------
    if target:
        # If target is numeric → Regression
        if pd.api.types.is_numeric_dtype(df[target]):
            corr = df.corr()[target].sort_values(ascending=False)
            top_drivers = corr.iloc[1:6]    # excluding target itself

            insights.append("Top correlated features impacting the target (Regression):")
            for feature, val in top_drivers.items():
                insights.append(f"- {feature}: correlation = {round(val, 3)}")

        # If target is categorical → Classification
        else:
            # Compute separability using mean per class
            num_cols = df.select_dtypes(include='number').columns
            insights.append("Important numeric features showing differences between classes:")

            for col in num_cols:
                means = df.groupby(target)[col].mean()
                range_gap = means.max() - means.min()
                if range_gap > df[col].std() * 0.5:
                    insights.append(f"- {col}: strong class separation")

    # -----------------------------
    # 2. Detect Anomalies or Unusual Patterns
    # -----------------------------
    insights.append("\nPatterns worth attention:")

    # Skewed columns
    for col in df.select_dtypes(include='number'):
        if abs(df[col].skew()) > 1:
            insights.append(f"- {col} is highly skewed → transformation may help")

    # Sudden category spikes
    for col in df.select_dtypes(include='object'):
        top_freq = df[col].value_counts(normalize=True).iloc[0]
        if top_freq > 0.8:
            insights.append(f"- {col} has dominant category ({round(top_freq*100,1)}%)")

    # Outliers
    for col in df.select_dtypes(include='number'):
        q1, q3 = df[col].quantile([0.25, 0.75])
        iqr = q3 - q1
        outliers = df[(df[col] < q1 - 1.5*iqr) | (df[col] > q3 + 1.5*iqr)]
        if len(outliers) > 0.05 * len(df):
            insights.append(f"- {col} contains many outliers")

    # -----------------------------
    # 3. Executive-Style Summary
    # -----------------------------
    insights.append("\nStakeholder-Friendly Insights Examples:")

    if target:
        if pd.api.types.is_numeric_dtype(df[target]):
            insights.append("• Higher values in correlated numeric features tend to increase the target.")
        else:
            insights.append("• Certain feature groups show strong differences between classes.")

    insights.append("• Skewed features may require transformation to improve model stability.")
    insights.append("• Outliers in major numeric columns may strongly influence predictions.")

    return "\n".join(insights)

def detect_data_issues(df, target=None):
    warnings = []

    # ---------------------------------------------------
    # 1. Leakage Risk (features too correlated with target)
    # ---------------------------------------------------
    if target and target in df.columns:
        if pd.api.types.is_numeric_dtype(df[target]):
            corr = df.corr()[target].abs().sort_values(ascending=False)
            leak_candidates = corr[(corr > 0.90) & (corr.index != target)].index.tolist()
            if leak_candidates:
                warnings.append("⚠ Potential leakage risk: features extremely correlated with target:")
                for col in leak_candidates:
                    warnings.append(f"   - {col} (corr > 0.90)")
        else:
            # For classification target → check duplicates of target mapping
            for col in df.columns:
                if col != target and df[col].nunique() == df[target].nunique():
                    if df.groupby(col)[target].nunique().max() == 1:
                        warnings.append(f"⚠ Leakage: {col} perfectly maps to the target.")

    # ---------------------------------------------------
    # 2. Overlapping Categories (near-duplicates)
    # Example: "male", "Male", "MALE", "mAle"
    # ---------------------------------------------------
    cat_cols = df.select_dtypes(include='object').columns
    for col in cat_cols:
        normalized = df[col].astype(str).str.lower().str.strip()
        if normalized.nunique() < df[col].nunique():
            warnings.append(f"⚠ Overlapping categories detected in {col} (case/spacing differences).")

    # ---------------------------------------------------
    # 3. Sparse High-Cardinality Columns
    # Example: ID-like columns or columns with too many unique values
    # ---------------------------------------------------
    for col in df.columns:
        if df[col].nunique() > 0.5 * len(df):  # 50% unique = likely ID
            warnings.append(f"⚠ High-cardinality column: {col} (behaves like an ID).")
        elif df[col].nunique() > 100:
            warnings.append(f"⚠ Sparse column: {col} has {df[col].nunique()} unique values.")

    # ---------------------------------------------------
    # 4. Units Mismatch (km vs meters, kg vs grams)
    # No exact detecting possible → heuristic:
    # Identify columns that differ by consistent magnitude (10x, 100x, 1000x)
    # ---------------------------------------------------
    num_cols = df.select_dtypes(include='number').columns
    for col in num_cols:
        if df[col].max() > 10000 and df[col].median() < 100:  
            warnings.append(f"⚠ Possible unit mismatch in {col}: large max but small median (e.g., meters vs km).")

    # ---------------------------------------------------
    # 5. Wrong Time Zone / Datetime Inconsistency
    # Example: timestamps out of logical range
    # ---------------------------------------------------
    dt_cols = df.select_dtypes(include='datetime').columns
    for col in dt_cols:
        year_min = df[col].dt.year.min()
        year_max = df[col].dt.year.max()

        if year_min < 1980 or year_max > 2050:
            warnings.append(f"⚠ Suspicious datetime range in {col} (possible timezone/unit issue).")

        if df[col].dt.tz is None:
            warnings.append(f"⚠ Datetime column {col} has no timezone — may cause merging errors.")

    # ---------------------------------------------------
    # Final summary
    # ---------------------------------------------------
    if not warnings:
        warnings.append("No major data issues detected.")

    return "\n".join(warnings)

def select_informative_columns(df, target, max_num=5, max_cat=10):
    numeric_cols = df.select_dtypes(include='number').columns.tolist()
    cat_cols = df.select_dtypes(include=['object', 'category']).columns.tolist()

    selected_numeric = []
    selected_categorical = []

    # Numeric selection
    if pd.api.types.is_numeric_dtype(df[target]):
        corr = df[numeric_cols].corr()[target].abs().sort_values(ascending=False)
        selected_numeric = corr.index[1:max_num+1].tolist()  # skip target itself
    else:
        # Classification: ANOVA p-value
        p_values = {}
        for col in numeric_cols:
            groups = [df[df[target]==c][col] for c in df[target].unique()]
            if len(groups) >= 2:
                try:
                    p = f_oneway(*groups).pvalue
                    p_values[col] = p
                except:
                    continue
        selected_numeric = sorted(p_values, key=p_values.get)[:max_num]

    # Categorical selection
    p_values_cat = {}
    for col in cat_cols:
        table = pd.crosstab(df[col], df[target])
        try:
            _, p, _, _ = chi2_contingency(table)
            p_values_cat[col] = p
        except:
            continue
    selected_categorical = [col for col in sorted(p_values_cat, key=p_values_cat.get)[:max_cat]]

    return selected_numeric, selected_categorical
