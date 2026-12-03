# Credit Card Customer Segmentation — README

## Project
Unsupervised segmentation of credit-card customers using K-Means, Agglomerative Hierarchical Clustering, and DBSCAN.

## Files
- `CreditCardSegmentation_UnsupervisedLearning(2).ipynb` — project notebook (keep your original notebook alongside this README).
- `Project_Summary.md` — concise findings and key metrics.
- `Credit_Card_Segmentation_Project_Report.docx` — editable project report.
- `Credit_Card_Segmentation_Project_Report.pdf` — shareable report.
- Model artifacts, if generated from the executed notebook:
  - `cc_scaler.pkl`
  - `cc_segmentation_model.pkl`
  - optional metadata / persona mapping file.

## Dataset
The notebook reads `CC GENERAL.csv`. Put the CSV in the same working directory as the notebook, or update the path in the dataset-loading cell. The notebook drops `CUST_ID` before modelling.

## Environment
Recommended packages:
```bash
pip install pandas numpy matplotlib seaborn scikit-learn scipy joblib jupyter
```

Run Jupyter:
```bash
jupyter notebook
```
Open the notebook and execute cells in order from Step 1 through Step 6.

## Notebook workflow
1. Load and inspect the data; remove the customer identifier.
2. Explore distributions, correlations, utilisation, cash advances, and zero-purchase customers.
3. Engineer behavioural features; cap IQR outliers; apply `log1p`; standardize features.
4. Train and profile K-Means.
5. Train and profile Ward Agglomerative clustering.
6. Tune, train, and profile DBSCAN.
7. Compare internal metrics and check K-Means stability.

## Results from the documented notebook run
- Customers: 8,950; duplicate rows: 0.
- K-Means: 2 clusters; sizes 3,264 and 5,686; Silhouette 0.2234 in the algorithm comparison table.
- Agglomerative: Ward linkage, 4 clusters; Silhouette 0.1645.
- DBSCAN: `eps=0.5`, `min_samples=10`; 7 clusters; 8,467 noise points (94.60%); Silhouette 0.5391 calculated only on non-noise observations.
- K-Means stability: mean Silhouette approximately 0.2143 across random states 0, 7, 21, 42, and 99.

## Important scoring / deployment notes
- Use the exact same feature order and preprocessing at inference time as during training.
- In this notebook, the final scaled matrix has 22 features. It includes the four engineered behavioural features and `PURCHASE_TO_CREDIT_LIMIT`.
- The notebook applies `log1p` to: `BALANCE`, `PURCHASES`, `ONEOFF_PURCHASES`, `INSTALLMENTS_PURCHASES`, `CASH_ADVANCE`, `CREDIT_LIMIT`, `PAYMENTS`, and `MINIMUM_PAYMENTS`.
- The notebook caps upper outliers using IQR limits for `BALANCE`, `PURCHASES`, `CASH_ADVANCE`, `CREDIT_LIMIT`, and `PAYMENTS`. Save and reuse the fitted cap values for new customers; do not recompute them on each incoming record.
- `StandardScaler` must be the fitted scaler from training. Never fit a new scaler on one customer or on production data at prediction time.
- A `KMeans` model supports `.predict()` for new records. A fitted `AgglomerativeClustering` model generally does not provide `.predict()` for unseen records. DBSCAN also does not provide a standard native `.predict()` method.
- The notebook's DBSCAN Silhouette and Davies–Bouldin metrics exclude noise points, whereas K-Means and Agglomerative metrics use all rows. Interpret the comparison carefully.
- The notebook's Step 6 average rank ties K-Means and DBSCAN (1.6667); K-Means is first in the table and is the notebook's reported recommendation. K-Means segments all customers, while DBSCAN marks 94.60% as noise.

## Reproducibility
The results in the report are based on the saved outputs in the uploaded notebook. Rerunning may produce slightly different results if package versions, source data, preprocessing, or random seeds change.

## Data and privacy
Do not commit customer-level data, identifiers, credentials, or private banking information to a public repository. Share only approved, aggregated results.
