# California Housing Price Prediction

A machine learning regression pipeline that predicts median house values in California districts using the sklearn California Housing dataset. Compares three models and selects the best performer automatically.

## Model Comparison

| Model | R² | RMSE | MAE |
|---|---|---|---|
| Linear Regression | 0.6055 | 0.7317 | 0.5332 |
| Random Forest | 0.8152 | 0.5009 | 0.3276 |
| **Gradient Boosting** | **0.8231** | **0.4899** | **0.3194** |

Best model: **Gradient Boosting Regressor** with R² = 0.8231

## Features

- **11 input features** including 3 engineered ratio features
- Automated model selection based on R² score
- Residual analysis and feature importance visualization (notebook)
- Serialized model for fast inference via `predict.py`

### Engineered Features

| Feature | Description |
|---|---|
| `rooms_per_household` | Average rooms / average occupancy |
| `bedrooms_ratio` | Average bedrooms / average rooms |
| `population_per_household` | Population / average occupancy |

## Tech Stack

- Python 3.10+
- scikit-learn (models, preprocessing, metrics)
- pandas / numpy (data wrangling)
- matplotlib / seaborn (visualization)
- joblib (model serialization)

## Usage

### Install dependencies

```bash
pip install -r requirements.txt
```

### Train the model

```bash
python train.py
```

Saves the best model to `models/best_model.pkl`.

### Run predictions

```bash
python predict.py
```

### Explore the analysis

```bash
jupyter notebook notebook.ipynb
```

## Project Structure

```
house-price-prediction/
├── train.py              # Training pipeline
├── predict.py            # Inference script
├── notebook.ipynb        # EDA + model comparison notebook
├── models/
│   └── best_model.pkl    # Serialized best model (git-ignored)
├── requirements.txt
├── .gitignore
└── README.md
```

## Dataset

The [California Housing dataset](https://scikit-learn.org/stable/datasets/real_world.html#california-housing-dataset) contains 20,640 samples with 8 features derived from the 1990 U.S. Census. The target variable is the median house value for California districts, expressed in hundreds of thousands of dollars.
