# LLM-Based Data Analysis Assistant

An LLM-powered data analysis assistant that automates exploratory data analysis (EDA) on tabular datasets using OpenAI function calling.  
The system separates **LLM reasoning** from **deterministic statistical computation** to ensure correctness and reliability.

## Project Overview

This project implements a tool-augmented LLM workflow where:
- The LLM acts as a **reasoning and orchestration layer**
- Predefined Python tools perform **all statistical and analytical computations**
- Users interact via natural language to trigger automated EDA workflows

The assistant is designed to reduce repetitive EDA effort while maintaining transparency and reproducibility.


## Key Design Principle

> **LLM decides *what* analysis to run.  
Python tools decide *how* results are computed.**

This prevents hallucination and ensures all outputs are statistically sound.

## Architecture

1. User uploads a CSV dataset
2. Dataset metadata is shared with the LLM
3. The LLM selects appropriate analysis tools via function calling
4. Python tools execute deterministic statistical logic
5. Results are returned and summarized for the user

## Implemented Analysis Tools

### 🔹 Exploratory Data Analysis
- Statistical summaries (mean, std, percentiles)
- Skewness detection and interpretation
- IQR-based outlier detection

### 🔹 Distribution & Transformation Analysis
- Skewness, kurtosis, and modality detection
- Distribution classification (Normal, Skewed, Multimodal, Uniform-like)
- Automated transformation recommendations (Log, Box-Cox, Scaling)

### 🔹 Bivariate Analysis
- Numeric vs Numeric: Pearson & Spearman correlation
- Numeric vs Categorical: ANOVA
- Categorical vs Categorical: Chi-square test

### 🔹 Target-Aware Analysis
- Automatic detection of classification vs regression tasks
- Class imbalance checks
- Feature separability analysis
- Correlation analysis with target variable

### 🔹 Data Quality & Risk Detection
- Data leakage detection
- High-cardinality feature warnings
- Category overlap detection
- Unit mismatch heuristics
- Datetime inconsistency checks

### 🔹 Business Insight Extraction
- Key driver identification
- Anomaly and pattern detection
- Stakeholder-friendly insight summaries

## 🧪 Example Use Cases

- Rapid EDA for new datasets
- Feature diagnostics before model building
- Data quality validation
- Analyst productivity enhancement
- Educational tool for understanding statistical relationships

## Tech Stack

- Python
- Pandas, NumPy, SciPy
- Scikit-learn
- OpenAI Function Calling
- Gradio (UI)

## Scope & Limitations

- Focused on tabular data only
- Designed for EDA, not full ML pipeline training
- Distribution detection uses heuristics, not formal goodness-of-fit tests
- Not a fully autonomous agent (no planning or memory)

## Key Takeaway

This project demonstrates how LLMs can be safely integrated into data workflows by:
- Leveraging tool calling for orchestration
- Keeping all numerical computation deterministic
- Producing explainable, reproducible analysis results
