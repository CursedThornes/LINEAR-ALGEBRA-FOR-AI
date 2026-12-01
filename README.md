# Linear Algebra for AI - Final Project

**Group 9, BSIT-2114**

This project applies linear algebra and regression techniques to analyze Gen Z social media usage behavior and daily watch time. The target variable is `daily_watch_min`, representing daily watch time in minutes.

## Project Description

The program:

- Loads and analyzes Dataset B (`Dataset_B_GenZ.csv`)
- Optionally analyzes Dataset A (`dataset_A.csv`) when it is available
- Splits data into training and test sets before preprocessing
- Standardizes predictors using training-set statistics only
- Computes rank, Gram matrices, matrix determinants, and matrix conditioning
- Calculates and demonstrates PCA components
- Trains full OLS, PCA-reduced OLS, ridge, and baseline models
- Compares models using test RMSE and R-squared
- Generates console results, a log file, and diagnostic plots

## Dataset

The current workspace includes:

- `Dataset_B_GenZ.csv` - 130 rows and 6 predictors
- `dataset_A.csv` - optional Dataset A input

Dataset B columns:

| Column | Description |
|---|---|
| `genz_id` | Respondent identifier; excluded from modeling |
| `age_years` | Age in years |
| `platforms_used` | Number of social media platforms used |
| `avg_session_min` | Average social media session length |
| `night_usage_flag` | Night usage indicator |
| `screen_before_sleep_min` | Screen time before sleep |
| `mental_health_score_1to10` | Mental health score from 1 to 10 |
| `daily_watch_min` | Daily watch time in minutes; target variable |

Dataset A will run automatically if `dataset_A.csv` is placed in the project folder.

## Requirements

<<<<<<< HEAD
- Python 3.14 (the workspace is configured to use the project's `.venv`)
=======
- Python 3.11 or later
>>>>>>> e76dfa4a7a34c820fba64ae689e5c6fe59a24dac
- NumPy
- pandas
- Matplotlib
- scikit-learn

<<<<<<< HEAD
Create the environment and install the dependencies from PowerShell:

```powershell
py -3.14 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
=======
Install the dependencies with:

```powershell
py -3.11 -m pip install numpy pandas matplotlib scikit-learn
>>>>>>> e76dfa4a7a34c820fba64ae689e5c6fe59a24dac
```

## Running the Project

<<<<<<< HEAD
In VS Code, open this project folder, select `.venv` as the Python interpreter if it is not selected automatically, then click **Run Python File**. The project workspace settings point to this environment.

Or run it from PowerShell:

```powershell
.\.venv\Scripts\python.exe .\group9_final_project.py
=======
From the project folder, run:

```powershell
py -3.11 group9_final_project.py
>>>>>>> e76dfa4a7a34c820fba64ae689e5c6fe59a24dac
```

## Generated Outputs

The program creates:

<<<<<<< HEAD
- `results_log_<dataset>.txt` - detailed numerical and model results
=======
- `results_log.txt` - detailed numerical and model results
>>>>>>> e76dfa4a7a34c820fba64ae689e5c6fe59a24dac
- `scree_<dataset>.png` - explained variance and cumulative variance
- `pca_<dataset>.png` - PCA scatter plot
- `pred_vs_actual_<dataset>.png` - predicted versus actual target values
- `residuals_<dataset>.png` - residual analysis plot
<<<<<<< HEAD
- `weights_<dataset>.png` - standardized OLS feature weights
=======
>>>>>>> e76dfa4a7a34c820fba64ae689e5c6fe59a24dac

The dataset suffix is `b` for Dataset B and `a` for Dataset A.

## Method

The project follows this workflow:

1. Load and validate the datasets.
2. Remove identifier columns.
<<<<<<< HEAD
3. Split the data using an 80/20 train-test split and a fixed random seed.
=======
3. Split the data using a 75/25 train-test split and a fixed random seed.
>>>>>>> e76dfa4a7a34c820fba64ae689e5c6fe59a24dac
4. Fit the scaler, PCA, OLS, and ridge models using training data only.
5. Evaluate models once using the held-out test data.
6. Select ridge regularization strength through five-fold cross-validation on the training data.

## Notes

- All preprocessing is fitted on training data only.
- The test set is used only for final model evaluation.
- PCA eigenvalues and variance ratios are based on standardized training features.
- Dataset A is optional and is skipped if it is not present.
