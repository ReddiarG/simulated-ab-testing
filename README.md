# A/B Testing Simulation: Popularity vs Collaborative Filtering

## Project Overview

This project demonstrates a comprehensive **offline A/B testing framework** for recommendation systems using the MovieLens 1M dataset. 

I simulate a real-world scenario comparing two distinct recommendation strategies:

- **Control Group (A)**: Popularity-based baseline using Bayesian average ratings
- **Treatment Group (B)**: Collaborative filtering using SVD matrix factorization

The simulation evaluates which approach drives higher user engagement through **Click-Through Rate (CTR)** analysis, providing insights into the trade-offs between simplicity and personalization in recommendation systems.

## Key Highlights

- **End-to-End Pipeline**: Complete data preprocessing, model training, A/B testing simulation, and statistical analysis
- **Production-Ready Code**: Modular architecture with proper configuration management and logging
- **Statistical Rigor**: Proper experimental design with random assignment and significance testing
- **Business Impact**: Quantifies the value of personalization vs. simplicity in recommendation systems
- **Real-World Relevance**: Addresses common challenges in recommendation system evaluation

## Business Problem & Solution

### Problem Statement
In recommendation systems, there's often a tension between:
- **Simplicity**: Easy-to-implement baselines that work well for popular items
- **Personalization**: Complex models that adapt to individual user preferences

How do we measure which approach actually drives better user engagement?

### Solution Approach
I designed an offline A/B testing simulation that:
1. **Simulates realistic user behavior** using ground truth ratings as click signals
2. **Randomly assigns users** to control (popularity) vs treatment (SVD) groups
3. **Measures engagement** through Click-Through Rate (CTR)
4. **Provides statistical validation** using Welch's t-test for significance testing

## Technical Architecture

### Data Pipeline
```
MovieLens 1M → Data Preprocessing → Train/Test Split → Model Training → A/B Simulation → Analysis
```

### Core Components

#### 1. **Data Preparation** (`src/data_prep.py`)
- Loads and validates MovieLens 1M dataset
- Implements temporal splitting (80/20) to avoid data leakage
- Filters cold-start users/items to ensure evaluation validity
- Remaps indices for efficient computation

#### 2. **Recommendation Models**

**Popularity Baseline** (`src/recommenders/popularity.py`):
- Uses Bayesian average ratings to handle sparse items
- Formula: `BayesianAvg(i) = (C·μ + ni·r̄i) / (C + ni)`
- Provides stable, non-personalized recommendations

**SVD Collaborative Filtering** (`src/recommenders/svd.py`):
- Matrix factorization: `R ≈ P·Q^T`
- Hyperparameter tuning via grid search
- Personalized recommendations per user

#### 3. **A/B Testing Simulation** (`src/simulate/`)
- **Random Assignment**: 50/50 split between control and treatment
- **Click Model**: Simulates clicks based on rating thresholds (≥4 = click)
- **Statistical Testing**: Welch's t-test for significance validation

## Results & Insights

### Key Findings

1. **Overall Performance**: Popularity baseline outperforms SVD (CTR: 16.8% vs 12.0%)
   - Popularity model benefits from recommending globally well-rated items
   - SVD struggles with sparse user-item interactions

2. **Personalization Value**: When focusing on rated items only, SVD shows advantage (CTR: 89.3% vs 84.2%)
   - Demonstrates personalization value when sufficient data exists
   - Highlights the importance of user-item interaction density

3. **Statistical Significance**: Both comparisons show p < 0.05, indicating robust findings

### Business Implications
- **Cold-start scenarios**: Popularity baselines provide reliable performance
- **Mature systems**: Personalization adds measurable value with sufficient data
- **Resource allocation**: Simple baselines may be sufficient for early-stage products

## Technical Skills Demonstrated

### Data Science & ML
- **Recommendation Systems**: Matrix factorization, collaborative filtering, popularity baselines
- **Statistical Analysis**: A/B testing, significance testing, experimental design
- **Data Engineering**: ETL pipelines, temporal data handling, sparse matrix operations

### Software Engineering
- **Modular Design**: Clean separation of concerns with configurable components
- **Configuration Management**: Centralized settings for reproducible experiments
- **Data Formats**: Efficient storage using Parquet for large datasets
- **Code Quality**: Type hints, documentation, error handling

### Analysis & Visualization
- **Exploratory Data Analysis**: Comprehensive dataset understanding
- **Statistical Modeling**: Proper experimental design and validation
- **Business Communication**: Clear interpretation of technical results

## Project Structure

```
movielens-ab/
├── src/                          # Core implementation
│   ├── data_prep.py              # Data preprocessing pipeline
│   ├── recommenders/             # Recommendation models
│   │   ├── popularity.py         # Bayesian average baseline
│   │   └── svd.py               # SVD collaborative filtering
│   └── simulate/                # A/B testing simulation
│       ├── run_ab.py            # Experiment orchestration
│       └── click_model.py       # Click simulation
├── notebooks/                    # Analysis notebooks
│   ├── 01_eda.ipynb             # Exploratory data analysis
│   ├── 02_models.ipynb          # Model comparison
│   └── 03_simulation.ipynb      # A/B test results
├── experiments/                  # Experiment outputs
│   ├── configs/settings.py      # Configuration management
│   ├── logs/                    # A/B test logs
│   └── outputs/                 # Model outputs
└── data/                        # Processed datasets
```

## Getting Started

### Prerequisites
```bash
pip install -r requirements.txt
```

### Running the Pipeline

1. **Data Preparation**:
   ```bash
   python src/data_prep.py
   ```

2. **Train Models**:
   ```bash
   python src/recommenders/popularity.py
   python src/recommenders/svd.py
   ```

3. **Run A/B Simulation**:
   ```bash
   python src/simulate/run_ab.py
   python src/simulate/click_model.py
   ```

4. **Analysis**: Open the Jupyter notebooks for detailed analysis

## Dataset Information

- **Source**: MovieLens 1M dataset
- **Size**: ~1M ratings from 6K users on 4K movies
- **Time Period**: 2000-2003
- **Preprocessing**: Filtered to users/items with ≥20 interactions
- **Split**: Temporal 80/20 train/test split

## Future Enhancements

- **Advanced Click Models**: Position bias, probabilistic click simulation
- **Online Learning**: Real-time model updates during A/B testing
- **Multi-Armed Bandits**: Dynamic traffic allocation
- **Deep Learning**: Neural collaborative filtering models
- **Causal Inference**: Advanced methods for handling selection bias

## What did I learn through this project?

- **End-to-end ML pipeline** development
- **Statistical rigor** in experimental design
- **Business acumen** in translating technical results to actionable insights
- **Production considerations** in recommendation system deployment
- **Communication skills** in presenting complex technical concepts clearly

Overall capabilities in **Product Data Science** where technical depth meets business impact.
