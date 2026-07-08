<div align="center">

# 🏠 House Price Prediction

### A Machine Learning + Streamlit Web App for Predicting Residential House Prices

<br>

![Python](https://img.shields.io/badge/Python-3.9%2B-blue?style=for-the-badge&logo=python)
![Streamlit](https://img.shields.io/badge/Streamlit-Web%20App-ff4b4b?style=for-the-badge&logo=streamlit)
![Machine Learning](https://img.shields.io/badge/Machine%20Learning-Regression-purple?style=for-the-badge)
![scikit-learn](https://img.shields.io/badge/scikit--learn-Model-orange?style=for-the-badge&logo=scikitlearn)
![Open Source](https://img.shields.io/badge/Open%20Source-Contributions%20Welcome-brightgreen?style=for-the-badge)

<br>

> **Predict house sale prices using real housing features, preprocessing, regression modeling, and an interactive Streamlit interface.**

<br>

</div>

---

## 📌 Table of Contents

- [About the Project](#-about-the-project)
- [Project Demo](#-project-demo)
- [Key Features](#-key-features)
- [Tech Stack](#-tech-stack)
- [Dataset](#-dataset)
- [Project Structure](#-project-structure)
- [How the Project Works](#-how-the-project-works)
- [Installation](#-installation)
- [How to Run the App](#-how-to-run-the-app)
- [How to Train the Model](#-how-to-train-the-model)
- [Model Details](#-model-details)
- [Screenshots](#-screenshots)
- [Known Limitations](#-known-limitations)
- [Contribution Guide](#-contribution-guide)
- [Good First Issues](#-good-first-issues)
- [Roadmap](#-roadmap)
- [Pull Request Checklist](#-pull-request-checklist)
- [License](#-license)
- [Author](#-author)

---

## 🌟 About the Project

**House Price Prediction** is a machine learning project that predicts the sale price of a house based on property-related features such as lot area, living area, overall quality, year built, basement size, floor area, zoning, sale type, exterior material, garage type, neighborhood, and other housing details.

The project includes both:

1. **Model training and preprocessing code** using Python, Pandas, NumPy, and scikit-learn.
2. **A Streamlit web application** where users can enter house details and get a predicted sale price.

This project is useful for beginners and contributors who want to learn:

- Data cleaning
- Feature engineering
- Handling missing values
- Encoding categorical variables
- Scaling numerical features
- Regression modeling
- Model serialization using `joblib`
- Building an ML web app using Streamlit

---

## 🎯 Project Demo

The Streamlit app allows users to enter house details and predict the estimated sale price.

Example input fields include:

- Lot Area
- Ground Living Area
- Overall Quality
- Overall Condition
- Year Built
- Basement Area
- First Floor Area
- Second Floor Area
- Zoning
- Sale Type
- Exterior Material
- Garage Type
- Neighborhood

After submitting the form, the app displays:

- Predicted sale price
- Model output in log-price format

---

## ✨ Key Features

| Feature | Description |
|---|---|
| 🏠 House price prediction | Predicts residential house sale price |
| 📊 Data preprocessing | Handles missing values, outliers, scaling, and encoding |
| 🔢 Regression model | Uses machine learning regression for prediction |
| 🧹 Feature engineering | Applies log transformation and categorical encoding |
| 💾 Saved model | Uses `house_price_model.pkl` for predictions |
| ⚖️ Saved scaler | Uses `scaler.pkl` for consistent feature scaling |
| 🌐 Streamlit UI | Simple interactive web app |
| 📁 Local dataset | Includes `train.csv` dataset |
| 🤝 Open contribution ready | README includes roadmap, issues, and PR checklist |

---

## 🛠️ Tech Stack

| Category | Tools / Libraries |
|---|---|
| Programming Language | Python |
| Data Handling | Pandas, NumPy |
| Visualization | Matplotlib, Seaborn |
| Machine Learning | scikit-learn |
| Model Saving | Joblib |
| Web App | Streamlit |
| Dataset | Housing price dataset in CSV format |

---

## 📊 Dataset

The project uses a housing dataset stored as:

```text
train.csv
```

The dataset contains residential property features such as:

- Lot size
- Living area
- Number of rooms
- Basement size
- Garage details
- Year built
- Neighborhood
- Sale condition
- Sale price

The target column is:

```text
SalePrice
```

The model learns patterns from the dataset and predicts the expected house sale price for new inputs.

---

## 📂 Project Structure

```text
HOUSE-PRICE-PREDICTION-main/
│
├── app.py                    # Streamlit web application
├── house_price.py             # Data preprocessing, training, evaluation, and model saving
├── train.csv                  # Housing dataset
├── house_price_model.pkl      # Trained machine learning model
├── scaler.pkl                 # Fitted scaler used for prediction
└── README.md                  # Project documentation
```

---

## ⚙️ How the Project Works

### 1. Load the Dataset

The training script loads the housing dataset from `train.csv`.

### 2. Clean the Data

The preprocessing pipeline performs operations such as:

- Removing extreme outliers
- Checking missing values
- Dropping columns with too many missing values
- Filling missing numerical values
- Handling categorical values

### 3. Feature Engineering

Important transformations include:

- Log transformation of skewed columns such as `SalePrice`, `LotArea`, and `GrLivArea`
- Encoding categorical columns
- Mapping ordinal quality-related features
- Preparing final feature matrix

### 4. Train the Model

The model is trained using regression techniques from scikit-learn.

### 5. Save Model and Scaler

The trained model and scaler are saved as:

```text
house_price_model.pkl
scaler.pkl
```

### 6. Run Streamlit App

The Streamlit app loads:

- The trained model
- The scaler
- The training data metadata

Then it builds a feature vector from user input and predicts the sale price.

---

## 🚀 Installation

### 1. Clone the Repository

```bash
git clone https://github.com/<your-username>/<your-repo-name>.git
cd HOUSE-PRICE-PREDICTION-main
```

### 2. Create a Virtual Environment

#### Windows

```bash
python -m venv .venv
.venv\Scripts\activate
```

#### macOS / Linux

```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Install Dependencies

```bash
pip install streamlit pandas numpy scikit-learn matplotlib seaborn joblib
```

Recommended: create a `requirements.txt` file with:

```text
streamlit
pandas
numpy
scikit-learn
matplotlib
seaborn
joblib
```

Then install using:

```bash
pip install -r requirements.txt
```

---

## ▶️ How to Run the App

Run the Streamlit app:

```bash
streamlit run app.py
```

Then open the local URL shown in the terminal, usually:

```text
http://localhost:8501
```

---

## 🧪 How to Train the Model

Run the training script:

```bash
python house_price.py
```

After successful training, it generates:

```text
house_price_model.pkl
scaler.pkl
```

These files are used by `app.py` for prediction.

### Important Note

In the current training script, the dataset path may be hard-coded for a local computer path. For better portability, contributors can update it to:

```python
raw_data = pd.read_csv("train.csv")
```

This will make the project easier to run on any machine.

---

## 🤖 Model Details

The project currently uses a regression-based machine learning pipeline.

Current workflow includes:

- Train-test split
- Standard scaling
- Linear Regression model
- Evaluation using regression metrics

Evaluation metrics used in the training script include:

| Metric | Meaning |
|---|---|
| MSE | Mean Squared Error |
| MAE | Mean Absolute Error |
| RMSE | Root Mean Squared Error |
| R² Score | Model fit quality |

---

## 📸 Screenshots

You can add screenshots here after running the app.

Example:

```markdown
![App Screenshot](assets/app-screenshot.png)
```

Suggested screenshots:

- Home page of Streamlit app
- Input form
- Prediction result
- Model evaluation plots

---

## ⚠️ Known Limitations

This project is useful for learning and demonstration, but it has some limitations.

| Limitation | Explanation |
|---|---|
| Hard-coded training path | `house_price.py` may need a relative dataset path |
| No `requirements.txt` yet | Dependencies should be added for easier setup |
| Basic model | Current model can be improved with advanced algorithms |
| Limited UI inputs | Streamlit app uses selected important features only |
| No model comparison | Other models like Random Forest, XGBoost, or Ridge can be tested |
| No automated tests | Unit tests can be added for preprocessing and prediction logic |
| No deployment config | Docker or cloud deployment files can be added |

---

## 🤝 Contribution Guide

Contributions are welcome.

This project is beginner-friendly and open for improvements in documentation, UI, machine learning, code quality, testing, and deployment.

### How to Contribute

1. Fork the repository
2. Clone your fork
3. Create a new branch
4. Make your changes
5. Test the project locally
6. Commit your changes
7. Push your branch
8. Open a Pull Request

### Contribution Commands

```bash
git clone https://github.com/<your-username>/<your-repo-name>.git
cd HOUSE-PRICE-PREDICTION-main

git checkout -b feature/your-feature-name
```

After making changes:

```bash
git add .
git commit -m "Add: your meaningful commit message"
git push origin feature/your-feature-name
```

Then open a Pull Request on GitHub.

---

## 🌱 Good First Issues

New contributors can start with these tasks:

- [ ] Add `requirements.txt`
- [ ] Replace hard-coded dataset path with relative path
- [ ] Add screenshots to README
- [ ] Improve Streamlit UI layout
- [ ] Add more input fields in the app
- [ ] Add model performance section
- [ ] Add comments and docstrings
- [ ] Add data preprocessing functions
- [ ] Add automated tests
- [ ] Add a Dockerfile
- [ ] Add GitHub Actions workflow
- [ ] Add comparison with other ML models

---

## 🗺️ Roadmap

Planned or suggested improvements:

### Documentation

- [ ] Add project screenshots
- [ ] Add setup video or GIF
- [ ] Add dataset explanation
- [ ] Add model explanation diagram

### Machine Learning

- [ ] Try Ridge Regression
- [ ] Try Lasso Regression
- [ ] Try Random Forest Regressor
- [ ] Try Gradient Boosting
- [ ] Add cross-validation
- [ ] Add feature importance analysis
- [ ] Add hyperparameter tuning

### Web App

- [ ] Improve UI design
- [ ] Add sidebar instructions
- [ ] Add input validation
- [ ] Add prediction explanation
- [ ] Add downloadable prediction report
- [ ] Add charts for selected inputs

### Engineering

- [ ] Add `requirements.txt`
- [ ] Add `.gitignore`
- [ ] Add unit tests
- [ ] Add Docker support
- [ ] Add GitHub Actions CI
- [ ] Refactor preprocessing into reusable functions

---

## ✅ Pull Request Checklist

Before submitting a Pull Request, please make sure:

- [ ] The app runs locally
- [ ] The code does not break existing functionality
- [ ] New dependencies are added to `requirements.txt`
- [ ] Documentation is updated if needed
- [ ] Code is clean and readable
- [ ] Large unnecessary files are not added
- [ ] The PR title clearly explains the change
- [ ] The PR description explains what was changed and why

---

## 🧾 Suggested Commit Message Style

Use clear commit messages:

```text
Add: requirements.txt
Fix: dataset path issue
Improve: Streamlit UI layout
Docs: update README setup instructions
Refactor: preprocessing pipeline
```

---

## ❓ FAQ

### Why is the predicted price shown in rupees?

The app formats the final prediction with the rupee symbol. The original dataset values may represent sale prices from the dataset source, so contributors can update the currency formatting if required.

### Can I use a better model?

Yes. You can try Random Forest, XGBoost, Gradient Boosting, Ridge Regression, or Lasso Regression and compare results.

### Can this be deployed?

Yes. The Streamlit app can be deployed on platforms that support Python apps, or packaged using Docker.

### Why are `.pkl` files included?

The `.pkl` files store the trained model and scaler so the app can make predictions without retraining every time.

---

## 📜 License

This project currently does not include a license file.

Recommended open-source licenses:

- MIT License
- Apache License 2.0
- BSD 3-Clause License

Please add a `LICENSE` file before accepting major external contributions.

---

## 👨‍💻 Author

Created and maintained by the project owner.

Contributions, suggestions, and improvements are welcome.

---

<div align="center">

## ⭐ Support the Project

If this project helped you learn machine learning or Streamlit, please consider giving it a ⭐ on GitHub.

### 🏠 House Price Prediction

**Learn ML • Build Projects • Contribute Open Source**

</div>
