# Mini Project – Regression Methods in Data Mining

This repository contains a mini-project focused on exploring and implementing different regression methods in data mining.  
The goal is to **compare regression techniques** on real-world datasets and evaluate their performance.

---

## 📌 Project Objectives
- Discover various regression methods used in data mining.
- Implement and compare multiple regression techniques.
- Analyze model performance using appropriate evaluation metrics.
- Understand the strengths, limitations, and applicability of each method.

---

## 📂 Project Structure
- `mult.py` → **Multiple Linear Regression** applied to employee attrition dataset (`Age`, `DistanceFromHome` → `Attrition`).  
  - Visualized in **3D** with regression plane.  
  - Metrics: MSE, R², coefficients, intercept.

- `poly2.py` → **Polynomial Regression** (degree 3) applied to predict attrition from `DistanceFromHome`.  
  - Non-linear relationship modeling.  
  - Metrics: MSE, R².  
  - Visualized with fitted regression curve.

- `logis2.py` → **Logistic Regression** applied to housing dataset.  
  - Preprocessing includes label encoding and scaling.  
  - Evaluated using **classification report, confusion matrix, and ROC curve**.

- `Mini projet Regression.pdf` → Theoretical study and detailed project plan, including:
  - Overview of regression methods.
  - Criteria for choosing regression models.
  - Comparative analysis framework.

---

## ⚙️ Installation & Requirements
Clone the repository and install the dependencies:

```bash
git clone https://github.com/your-username/mini-project-regression.git
cd mini-project-regression
pip install -r requirements.txt
