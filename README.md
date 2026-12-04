# Influential-Negative-Reviews-NLP
An explainable NLP framework for identifying and analysing influential negative customer reviews.
Explainable NLP for Influential Negative Reviews in Women's Clothing E-Commerce

1. Project Overview

This project is part of an MSc dissertation in Data Science and Artificial Intelligence. It explores the application of Natural Language Processing (NLP) and Explainable Artificial Intelligence (XAI) to the analysis of customer reviews in women's clothing e-commerce.

The research focuses on identifying influential negative customer reviews and examining textual patterns that may contribute to model predictions. It also explores differences in review-related patterns across customer age groups and product departments.

The project uses the Women's Clothing E-Commerce Reviews dataset from Kaggle and includes a DistilBERT-based text classification pipeline and supplementary explainability analyses.

2. Project Components

This repository contains two separate components.

A. Research Analysis Notebook

File: `notebooks/Research_Analysis.ipynb`

The Jupyter Notebook contains the main research code and analysis workflow, including:

- Dataset loading and data preparation.
- Text preprocessing and tokenisation.
- Fine-tuning a DistilBERT model for binary text classification.
- Model evaluation and decision-threshold analysis.
- SHAP-based explainability analysis.
- Exploratory analysis of review patterns across age groups and product departments.
- Keyword-based exploration of customer complaint themes.


B. Interactive Dashboard Prototype

File: `mini_app/app.py`

This component is a standalone dashboard prototype with real data from the project developed using Streamlit.

It provides an illustrative interface with the following sections:

- Dashboard
- Data Analysis
- AI Insights
- Demographics
- Trends
- Live Analysis


Live Demo: [Open the Interactive Dashboard](https://huggingface.co/spaces/sonia2005/fashion-sentiment-analysis)

3. Dataset

The research is based on the *Women's E-Commerce Clothing Reviews* dataset, available on Kaggle.

Source: [Women's E-Commerce Clothing Reviews – Kaggle](https://www.kaggle.com/datasets/nicapotato/womens-ecommerce-clothing-reviews)

The original dataset contains 23,486 customer reviews and includes information such as review text, product ratings, customer age, positive feedback count and product department.

The dataset is not included in this repository. Users should obtain it from the original Kaggle source.

The current notebook expects the CSV file to be named:

`Womens Clothing E-Commerce Reviews.csv`

4. Technologies and Libraries

The project uses the following technologies and tools:

- Python
- Google Colab
- PyTorch
- Hugging Face Transformers
- DistilBERT
- SHAP
- Pandas and NumPy
- Scikit-learn
- Matplotlib and Seaborn
- Streamlit
- Plotly

5. How to Use the Repository

Research Notebook

1. Open `Research_Analysis.ipynb` in Google Colab.
2. Download the dataset from Kaggle.
3. Upload the CSV file to the Colab working environment using the expected filename.
4. Review the notebook configuration and execute the cells in sequence.

Interactive Dashboard

The dashboard can be accessed through the hosted demonstration link above.

Alternatively, the source code is available in the `mini_app` directory. The dashboard is developed with Streamlit and uses sample data for demonstration.

6. Limitations

The repository is being refined to ensure consistency between the research implementation and the final dissertation methodology.

7. Academic Context

This repository accompanies an MSc dissertation project in Data Science and Artificial Intelligence.

The project explores how NLP and explainability techniques can support the analysis of customer feedback in e-commerce settings.
