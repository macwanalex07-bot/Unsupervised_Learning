# Credit Card Customer Segmentation — Project Summary

## Project overview
This project applies unsupervised learning to the CC GENERAL credit-card customer dataset. The notebook reports **8,950 customers** and removes the `CUST_ID` identifier before modelling. The resulting behavioural dataset contains 17 original numeric features. After customer-level ratio and four engineered behavioural features are added, the notebook scales **22 features**.

## Work completed
1. **Exploratory analysis:** inspected the dataset, checked missing values/duplicates, plotted distributions and correlations, reviewed purchase-to-credit-limit utilisation, cash-advance customers, and customers with zero purchases.
2. **Feature engineering and preprocessing:** created monthly average purchase, monthly average cash advance, limit usage, payment-to-minimum-payment ratio, and purchase-to-credit-limit ratio; capped upper IQR outliers in five monetary features; applied `log1p` to eight monetary columns; standardized the feature matrix.
3. **Dimensionality reduction:** optional PCA retained 15 components and explained approximately **95.51%** of variance. The clustering runs shown in the notebook use the 22-dimensional scaled feature matrix.
4. **K-Means:** selected **k=2**. Final cluster sizes: 3,264 and 5,686. The notebook assigned the personas **Cash-Advance Reliant** (cluster 0) and **Transactors** (cluster 1).
5. **Agglomerative clustering:** Ward linkage with 4 clusters. Cluster sizes: 4,222; 2,540; 1,873; and 315. The notebook assigned Premium Revolvers, Cash-Advance Reliant, and Regular Customers personas.
6. **DBSCAN:** grid search selected `eps=0.5`, `min_samples=10`. It found 7 non-noise clusters and 8,467 noise observations (**94.60%** of the dataset).
7. **Model comparison and stability:** compared internal clustering metrics and ran K-Means with five random states.

## Key exploratory findings
- Duplicate rows reported: **0**.
- Customers with `PURCHASES == 0`: **2,044 (22.84%)**.
- Correlations above the notebook's 0.70 absolute threshold:
  - `ONEOFF_PURCHASES` and `PURCHASES`: **0.9168**
  - `PURCHASES_FREQUENCY` and `PURCHASES_INSTALLMENTS_FREQUENCY`: **0.8629**
  - `CASH_ADVANCE_FREQUENCY` and `CASH_ADVANCE_TRX`: **0.7996**
- The five IQR-capped columns and counts were: BALANCE 194; PURCHASES 391; CASH_ADVANCE 486; CREDIT_LIMIT 10; PAYMENTS 402.
- StandardScaler verification showed feature means approximately 0 and standard deviations 1.

## Final algorithm comparison
| Algorithm | Parameters | Clusters | Silhouette | Davies–Bouldin | Calinski–Harabasz | Noise |
|---|---|---:|---:|---:|---:|---:|
| K-Means | k=2, k-means++, n_init=20, max_iter=500, random_state=42 | 2 | 0.2234 | 1.7259 | 2094.3185 | 0.00% |
| Agglomerative | n_clusters=4, Ward linkage | 4 | 0.1645 | 1.7770 | 1312.2441 | 0.00% |
| DBSCAN | eps=0.5, min_samples=10, Euclidean | 7 | 0.5391 | 0.4263 | 552.2164 | 94.60% |

The notebook's average-rank calculation places K-Means and DBSCAN in a tie (1.6667), with K-Means appearing first in the sorted table. The notebook therefore reports **K-Means** as the overall recommended algorithm. This is a practical choice for assigning all customers to segments; DBSCAN has stronger Silhouette and Davies–Bouldin values on its non-noise subset, but classifies nearly 95% of customers as noise. Note that DBSCAN metrics are calculated after excluding noise, so these scores are not directly comparable to the metrics calculated on all observations for K-Means and Agglomerative.

## K-Means stability
Across random states 0, 7, 21, 42, and 99, the notebook reports a mean Silhouette Score of approximately **0.2143** and standard deviation rounded to **0.0000**. Inertia was approximately 159,555.37–159,555.39. The notebook concludes that K-Means is highly stable for these tested settings.

## Business interpretation
The notebook's K-Means profiles distinguish a larger Transactors group (5,686 customers; mean purchases 1,472.02; mean cash advance 247.53) and a Cash-Advance Reliant group (3,264 customers; mean purchases 186.50; mean cash advance 2,252.89). Potential actions include rewards/cashback for active transactors and responsible repayment support plus closer monitoring for cash-advance-reliant customers. These are descriptive segments, not credit-risk decisions.

## Limitations and next steps
- The notebook's DBSCAN result leaves only 483 customers in clusters and marks 8,467 as noise; this limits its usefulness for broad campaign segmentation.
- K-Means has only two segments in the selected solution. Consider validating the number of clusters with business stakeholders and testing additional segmentation features.
- Add suitable customer-level data such as income band, age band, credit score, repayment/late-payment history, card type, transaction recency/frequency, and acquisition channel, subject to governance and privacy requirements.
- Persist the complete preprocessing pipeline (imputation, outlier caps, log transforms, feature construction, scaler, and model) together. A scaler/model file alone is not sufficient to safely score raw customer records.
- The uploaded notebook documents Steps 1–6. It does not show a completed Step 7 export/prediction run; follow the README instructions to save and load artifacts from the executed notebook.

## Source
Prepared from the uploaded Jupyter notebook `CreditCardSegmentation_UnsupervisedLearning(2).ipynb`, using its executed outputs. Values above reflect that notebook run and may change if the notebook is rerun with different preprocessing or parameters.
