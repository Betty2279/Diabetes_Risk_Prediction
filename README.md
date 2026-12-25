1. Project Overview
This project develops a machine learning-based system for predicting diabetes-related status using demographic, health, and lifestyle indicators.

Five machine learning algorithms were implemented and evaluated. An optimized Support Vector Machine (SVM) model was selected and integrated into a web application developed using Streamlit.

The application allows users to enter health-related information and receive a predicted result along with general health recommendations.
2. Objectives
- Analyze health indicators associated with diabetes.
- Apply different machine learning algorithms for diabetes prediction.
- Compare model performance using multiple evaluation metrics.
- Optimize the selected SVM model to improve positive-case detection.
- Develop an interactive web application for diabetes risk prediction.
3. Dataset
The project uses the CDC Diabetes Health Indicators Dataset, derived from the 2015 Behavioral Risk Factor Surveillance System (BRFSS).
- Total records: 253,680
- Input features: 21
- Target variable: Diabetes_binary
- Class 0: No diabetes
- Class 1: Diabetes or prediabetes
The dataset contains demographic, health, healthcare access, and lifestyle information.

Dataset source: CDC Diabetes Health Indicators Dataset on Kaggle
4. Machine Learning Algorithms
Five classification algorithms were implemented:
1. Logistic Regression
2. Decision Tree
3. Random Forest
4. Support Vector Machine (SVM)
5. Neural Network (Multilayer Perceptron)
5. Model Performance
The models were evaluated using Accuracy, Precision, Recall, F1-score, ROC-AUC, PR-AUC, and probability RMSE.
Model	Accuracy	Precision	Recall	F1-score
Logistic Regression	86.08%	51.74%	15.03%	23.30%
Decision Tree	79.70%	28.74%	29.96%	29.34%
Random Forest	82.76%	39.53%	42.64%	41.02%
SVM	72.46%	30.77%	76.66%	43.92%
Neural Network	86.36%	56.04%	14.12%	22.56%
Optimized SVM Results
The SVM model was calibrated using sigmoid probability calibration and optimized with a classification threshold of 0.127.
Metric	Result
Accuracy	70.83%
Precision	29.78%
Recall	79.10%
F1-score	43.27%
ROC-AUC	0.8171
PR-AUC	0.3957
Probability RMSE	0.3176
The optimized model achieved 79.10% recall, demonstrating its ability to identify a larger proportion of positive cases. However, its relatively low precision indicates that further assessment is necessary for individuals classified as potentially positive.
6. Technologies Used
- Python
- Pandas
- NumPy
- Scikit-learn
- Matplotlib
- Seaborn
- Streamlit
- Joblib
- Jupyter Notebook
7. Project Structure
Diabetes_Risk_Prediction/
│
├── app.py
├── requirements.txt
├── .gitignore
│
├── models/
│   └── optimized_svm.pkl
│
├── notebooks/
│   ├── 01_Exploratory_Data_Analysis.ipynb
│   └── Diabetes_Risk_Prediction.ipynb
│
├── graphs/
│   ├── diabetes_class_distribution.png
│   ├── diabetes_by_age.png
│   ├── diabetes_by_bmi.png
│   ├── confusion_matrix_comparison.png
│   └── ...
│
└── reports/
    ├── final_model_comparison.csv
    └── ...


8. Installation and Usage
Clone the repository
git clone https://github.com/Betty2279/Diabetes_Risk_Prediction.git


Navigate to the project directory
cd Diabetes_Risk_Prediction


Create a virtual environment
python -m venv .venv


Activate the environment
Windows:
.venv\Scripts\activate


Install dependencies
pip install -r requirements.txt


Run the application
streamlit run app.py


9. Limitations
- The dataset is derived from a US population survey.
- The target combines diabetes and prediabetes.
- The dataset relies on self-reported health information.
- The model has not been validated using Ethiopian health data.
- The application is a research prototype and is not intended to replace professional medical diagnosis.
10. Future Improvements
- Evaluate the model using Ethiopian health datasets.
- Explore additional machine learning algorithms.
- Improve model interpretability.
- Validate the application using locally representative health data.

11. Author
Bethelhem Wendosen Zeleke
GitHub: Betty2279
