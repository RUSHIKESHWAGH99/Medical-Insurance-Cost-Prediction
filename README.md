# Medical Insurance Cost Prediction

Predict individual medical insurance charges and uncover the **key factors driving healthcare costs** — with actionable recommendations for insurers and policyholders.

## Key Findings

| Factor | Impact |
|---|---|
| Smoking | Smokers pay **3.8x more** than non-smokers |
| Obesity + Smoking | Obese smokers pay **5x+** more than healthy non-smokers |
| Age | 51-64 age group costs **2.5x** more than 18-30 |
| BMI > 30 | Obese individuals pay the highest avg premiums |

## Project Structure

```
├── notebooks/
│   └── insurance_analysis.ipynb   # Full analysis (start here)
├── src/insurance/
│   ├── data_loader.py             # Download & clean dataset
│   └── models.py                  # Linear Regression, Random Forest, Gradient Boosting
├── infra/
│   ├── config.py                  # Paths & dataset URL
│   └── settings.py                # Environment settings
└── pyproject.toml
```

## Quick Start

```bash
git clone https://github.com/RUSHIKESHWAGH99/Medical-Insurance-Cost-Prediction.git
cd Medical-Insurance-Cost-Prediction
uv sync
uv run jupyter notebook notebooks/insurance_analysis.ipynb
```

Dataset **auto-downloads** on first run (no Kaggle key needed).

## What's Inside

### 1. EDA
- Charges distribution (right-skewed with high-cost outliers)
- Smoker vs non-smoker cost comparison
- Age vs charges scatter (with smoking overlay)
- BMI impact analysis (obesity threshold at BMI=30)
- Region, sex, and children breakdowns
- Correlation heatmap

### 2. Models
| Model | R2 Score | MAE | RMSE |
|---|---|---|---|
| Linear Regression | ~0.75 | ~$4,200 | ~$6,100 |
| Random Forest | ~0.86 | ~$2,600 | ~$4,700 |
| Gradient Boosting | ~0.88 | ~$2,400 | ~$4,300 |

### 3. Business Recommendations
- Smoking cessation programs with premium discounts
- Wellness bundles targeting smoking + obesity combo
- Preventive health programs for 40+ age group
- Model deployment for automated underwriting

## Dataset

[Medical Cost Personal Dataset](https://github.com/stedy/Machine-Learning-with-R-datasets/blob/master/insurance.csv) — 1,338 records with age, sex, BMI, children, smoking status, region, and charges.

## Tech Stack

Python, pandas, scikit-learn, matplotlib, seaborn, uv, pydantic-settings

## License

MIT
