# Responsible AI & Machine Learning Engineering Lab

End-to-end AI portfolio project covering classical search, supervised ML, NLP, customer segmentation, responsible AI and Docker deployment.

## Scenario
Northwind Lending — a fictional lending company. All datasets are synthetic. This project is for educational purposes only, not real credit decisions.

## Technologies
- Python 3.12, NumPy, pandas, scikit-learn
- BFS, UCS, A* search
- Logistic Regression and model tuning
- TF-IDF text classification
- K-means clustering and PCA
- Fairness metrics and model card
- FastAPI and Docker

## Results
- A* path cost: 30; expanded 31 nodes versus 176 for BFS
- Tuned loan model ROC AUC: 0.7614
- NLP macro-F1: 0.9226
- K-means: 4 clusters, ARI 0.9933
- Fairness disparate impact: 0.5961 to 0.9176
- Automated validation: 12 passed, 0 failed

## API
GET /health, POST /predict, POST /predict/batch

## Validation
Run ./validate.sh

## Disclaimer
All results are based on synthetic data and are not evidence of real-world lending performance or fairness.
