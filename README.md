# Carbon-Aware Workload Scheduling in Data Centers

An end-to-end machine learning project that predicts carbon emissions associated with data center workloads and recommends workload placement based on predicted environmental impact.

The project combines exploratory data analysis, machine learning, scalable data processing, and an interactive Streamlit application to support carbon-aware scheduling decisions.

## Project Overview

Data centers consume significant amounts of energy, and their carbon emissions can vary depending on workload intensity, server configuration, cooling efficiency, geographic region, and other operational factors.

This project analyzes 10,000 data center telemetry records to identify factors influencing carbon emissions and develop predictive models that support more sustainable workload placement decisions.

## Technologies Used

- Python
- NumPy and Pandas
- scikit-learn
- XGBoost
- Apache Spark (PySpark and MLlib)
- Databricks
- Streamlit
- Plotly
- Joblib

## Project Architecture

The project was implemented in four phases:

### Phase 1: Data Cleaning and Exploratory Data Analysis

- Cleaned and analyzed 10,000 data center telemetry records.
- Handled missing values and categorical features.
- Investigated relationships between workload characteristics, infrastructure configuration, and carbon emissions.
- Visualized emission patterns across geographic regions, server types, and time periods.

### Phase 2: Machine Learning

Explored and evaluated six machine learning algorithms:

- Linear Regression
- Random Forest
- XGBoost
- Support Vector Regression (SVR)
- K-Nearest Neighbors (KNN)
- K-Means Clustering

XGBoost achieved the best regression performance and was selected as the primary model for the final application.

### Phase 3: Scalable Data Processing

- Implemented data processing pipelines using Apache Spark and Databricks.
- Organized data into Bronze, Silver, and Gold layers.
- Used Spark MLlib for machine learning experimentation.

### Phase 4: Carbon-Aware Scheduling Advisor

Developed an interactive Streamlit application that allows users to:

- Predict carbon emissions for individual workloads.
- Compare 12 scheduling scenarios across four region labels and three time periods.
- Identify scenarios with the lowest predicted emissions.
- Upload CSV files for batch predictions.
- Explore data using interactive visualizations.
- Compare machine learning model performance.
- Experiment with XGBoost hyperparameters.
- Download prediction results.

## Model Performance

The dataset was divided into 8,000 training records and 2,000 testing records.

| Model | RMSE (kg) | MAE (kg) | R² |
| --- | ---: | ---: | ---: |
| XGBoost | 8.887 | 5.635 | 0.681 |
| Random Forest | 9.012 | 5.754 | 0.672 |
| Linear Regression | 9.156 | 5.906 | 0.661 |

XGBoost achieved the lowest prediction error among the three models integrated into the final application.

## Dataset

Green AI Data Center Telemetry Dataset

Source: https://www.kaggle.com/datasets/deeplumiere/green-ai-data-center-telemetry-dataset

The dataset contains 10,000 observations with features related to:

- CPU and memory utilization
- Workload intensity
- Network throughput
- Server type
- Cooling efficiency
- Power Usage Effectiveness (PUE)
- Data center region
- Time of day
- Carbon emissions

## Installation and Usage

1. Clone the repository:

```bash
git clone https://github.com/shreyak1406/carbon-aware-workload-scheduling.git
cd carbon-aware-workload-scheduling/src/phase4
```

2. Download the dataset from Kaggle and place it inside the `data` directory as `DIC_Proj1_dataset.csv`.

3. Install the required dependencies:

```bash
pip install -r requirements.txt
```

4. Train the machine learning models:

```bash
python train_models.py
```

5. Launch the Streamlit application:

```bash
streamlit run app.py
```

## Key Features

- Carbon emission prediction
- Machine learning model comparison
- Carbon-aware workload placement recommendations
- Batch prediction through CSV uploads
- Interactive dashboards and visualizations
- Feature importance analysis
- Scalable data processing pipelines

## Limitations

The application provides model-based carbon emission estimates rather than measured carbon savings from real-world deployment. It currently uses historical or simulated telemetry data and does not incorporate live electricity grid carbon intensity, real-time server availability, or workload latency constraints.

## Future Improvements

- Integration with real-time carbon intensity APIs
- Automated workload scheduling
- Cloud deployment
- Integration of additional infrastructure constraints
- Model monitoring and automated retraining

## Contributors

- Shreya Kamandla
- Jitendar Reddy Kanna
- Naga Vamsi Parimi

Developed as part of the Data Intensive Computing course at the University at Buffalo.
