import pandas as pd
import numpy as np
from langchain.tools import tool


@tool
def run_eda(filepath: str) -> str:
    """
    Runs Exploratory Data Analysis on a CSV file.
    Returns shape, descriptive statistics, null counts, and data types.
    Use this first to understand the dataset.
    """
    try:
        df = pd.read_csv(filepath)
        shape = f"Shape: {df.shape[0]} rows × {df.shape[1]} columns"
        stats = df.describe(include='all').round(2).to_string()
        nulls = df.isnull().sum()
        null_info = nulls[nulls > 0].to_string() if nulls.sum() > 0 else "No missing values found ✅"
        dtypes = df.dtypes.to_string()
        return f"{shape}\n\n--- Data Types ---\n{dtypes}\n\n--- Descriptive Statistics ---\n{stats}\n\n--- Missing Values ---\n{null_info}"
    except Exception as e:
        return f"Error running EDA: {str(e)}"


@tool
def get_column_info(filepath: str) -> str:
    """
    Returns column names, data types, and sample values from a CSV file.
    Useful to understand what columns exist before deeper analysis.
    """
    try:
        df = pd.read_csv(filepath)
        info_lines = []
        for col in df.columns:
            dtype = str(df[col].dtype)
            sample = df[col].dropna().head(3).tolist()
            info_lines.append(f"• {col} ({dtype}): sample values → {sample}")
        return "\n".join(info_lines)
    except Exception as e:
        return f"Error getting column info: {str(e)}"


@tool
def generate_correlation(filepath: str) -> str:
    """
    Returns a correlation matrix for all numeric columns in a CSV file.
    Useful for identifying relationships between variables.
    """
    try:
        df = pd.read_csv(filepath)
        numeric_df = df.select_dtypes(include=[np.number])
        if numeric_df.empty:
            return "No numeric columns found for correlation analysis."
        corr = numeric_df.corr().round(3)
        # Highlight strong correlations
        strong = []
        cols = corr.columns.tolist()
        for i in range(len(cols)):
            for j in range(i + 1, len(cols)):
                val = corr.iloc[i, j]
                if abs(val) >= 0.5:
                    direction = "positive" if val > 0 else "negative"
                    strong.append(f"  • {cols[i]} ↔ {cols[j]}: {val} ({direction})")
        strong_summary = "\n".join(strong) if strong else "  No strong correlations (|r| ≥ 0.5) found."
        return f"--- Correlation Matrix ---\n{corr.to_string()}\n\n--- Strong Correlations (|r| ≥ 0.5) ---\n{strong_summary}"
    except Exception as e:
        return f"Error generating correlation: {str(e)}"


@tool
def get_top_values(filepath: str) -> str:
    """
    Returns the top 5 most frequent values for each categorical column.
    Useful for understanding categorical distributions.
    """
    try:
        df = pd.read_csv(filepath)
        cat_cols = df.select_dtypes(include=['object', 'category']).columns.tolist()
        if not cat_cols:
            return "No categorical columns found."
        result = []
        for col in cat_cols:
            top = df[col].value_counts().head(5)
            result.append(f"\n📌 {col}:\n" + "\n".join([f"  {v}: {c}" for v, c in top.items()]))
        return "\n".join(result)
    except Exception as e:
        return f"Error getting top values: {str(e)}"


@tool
def detect_outliers(filepath: str) -> str:
    """
    Detects outliers in numeric columns using the IQR method.
    Returns count of outliers per column and example outlier values.
    """
    try:
        df = pd.read_csv(filepath)
        numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
        if not numeric_cols:
            return "No numeric columns found for outlier detection."
        results = []
        for col in numeric_cols:
            Q1 = df[col].quantile(0.25)
            Q3 = df[col].quantile(0.75)
            IQR = Q3 - Q1
            lower = Q1 - 1.5 * IQR
            upper = Q3 + 1.5 * IQR
            outliers = df[(df[col] < lower) | (df[col] > upper)][col]
            count = len(outliers)
            if count > 0:
                examples = outliers.head(3).tolist()
                results.append(f"  • {col}: {count} outliers detected (e.g. {examples}), range: [{lower:.2f}, {upper:.2f}]")
            else:
                results.append(f"  • {col}: no outliers ✅")
        return "--- Outlier Detection (IQR Method) ---\n" + "\n".join(results)
    except Exception as e:
        return f"Error detecting outliers: {str(e)}"
