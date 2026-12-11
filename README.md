# Softcomputing_a_datamining-2026

## **Python Plotting**
- Using basic python, matplotlib, numpy to fetch data and plot out 2D and 3D graph  
---
# Supervised Learning  
to train unknown data with **labeled data**
  
## 1. **KNN ( K-Nearest Neighbors ) :**
classify by finding nearest neighbors  
 &emsp;&emsp;**- pros:**   
 &emsp;&emsp;&emsp;simple for implementation  
 &emsp;&emsp;&emsp;no need training time  
 &emsp;&emsp;&emsp;Suitable for irregular decision boundaries    
 &emsp;&emsp;**- cons:**  
 &emsp;&emsp;&emsp;slow prediction *(each prediction need to recalculate the distance)*  
 &emsp;&emsp;&emsp;sensitive to noise *(need standard scaler)*  
 &emsp;&emsp;&emsp;susceptible to the curse of dimensionality  
 &emsp;&emsp;&emsp;*(distance metrics become distorted in high-dimensional spaces)*  
 
- Standard Scaler  → to ensure all features stand the same weight   
 &emsp;&emsp;&emsp;&emsp;&emsp;&emsp;&emsp;→ calculate "Euclidean Distance"  
  &emsp;&emsp;&emsp;&emsp;&emsp;&emsp;&emsp;→ find the closest **K** data  
- **Feature:**
  * boundary irregularly serrated
  * If K is too small ---> easily influenced by noise **(overfitting)**
  * If K is too large --> boundary is too blurry **(underfitting)**
  * K usually choose **odd numbers** to avoid even


## 2. **NB ( Naive Bayes ) :**
classify by calculating the possibility(條件機率)  
&emsp;&emsp;**- pros:**    
&emsp;&emsp;&emsp;fast in training and prediction   
&emsp;&emsp;&emsp;perform well in high-dimensional data  
&emsp;&emsp;&emsp;perform well even in small training sets  
&emsp;&emsp;**- cons:**  
&emsp;&emsp;&emsp;rely on assumption (rarely achieve in reality)  
- **Assume : data are independent to each other**  
- Bayes’ theorem :  

$$
\text{Posterior} = \frac{\text{Likelihood} \times \text{Prior}}{\text{Evidence}}
$$

$$
P(C=c \mid \mathbf{x}) = \frac{P(\mathbf{x} \mid C=c) \cdot P(C=c)}{P(\mathbf{x})}
$$

- Explain :  
  - Prior probability : overall probability of class C __ P(C)
  - Evidence : overall probability of feature x __P(x)
  - Posterior : given feature x, the probability of class C __ P(C|x)  
 &emsp; &emsp; &emsp; **→ the Ans. we want**
  - Likelihood : in class C the probability of feature x __ P(x|C)

$$
P(x_j \mid C=c) = \frac{1}{\sqrt{2 \pi \sigma_{c,j}^2}} \exp \left( -\frac{(x_j - \mu_{c,j})^2}{2 \sigma_{c,j}^2} \right)
$$

* In Gaussian Distribution (常態/鐘形分布) : 
  * Mean (μ): average && the highest point in distribution  
&emsp;&emsp;&emsp; the more data closer to mean → likelihood get higher
  * Variance (σ²): the dispersion of dataset (變異數 → 離散程度)


## 3. **SVM ( Support Vector Machine ) :**  
classify by finding the **maximum Margin**   
&emsp;&emsp;**- pros:**   
&emsp;&emsp;&emsp;Effective in high-dimensional spaces    
&emsp;&emsp;&emsp;less prone to overfitting  
&emsp;&emsp;&emsp;Can use on non-linear boundaries using Kernel Trick  
&emsp;&emsp;**- cons:**  
&emsp;&emsp;&emsp;slow to train on very large datasets  
&emsp;&emsp;&emsp;"black-box" model: hard to explain why classify like that  
&emsp;&emsp;&emsp;Sensitive to hyperparameter (C, Kernel) and requires scaling  
- Hyperplane : a plane best separates classes  
- Margin : the distance between Hyperplane and data points closest to the hyperplane from each class (Support Vectors)  
&emsp;&emsp;&emsp;&emsp; use **Soft Margin** → to avoid influence from noise
- Support Vectors : data points lie on or within margin boundaries  
&emsp;&emsp;&emsp; &emsp; → directly influence the position of the hyperplane

- Explanation :
  * **Hard Margin SVM:** For perfectly linearly separable data; no misclassifications allowed.
  * **Soft Margin SVM:** For non-linearly separable data or when tolerating some misclassifications/margin violations; uses slack variables ($\xi_i$) and a regularization parameter ($C$)
 
* **Dual Problem:** The optimization formulation that is typically solved, leading to the use of kernel functions
  
* **Kernel Trick:** Allows SVM to learn non-linear decision boundaries  
&emsp;&emsp;&emsp; → mapping data to higher-dimensional where might linearly separable  
&emsp;&emsp;&emsp; → without computing the high-dimensional coordinates  
&emsp;&emsp;&emsp; → simply using dot product :  
  
$$
K(x_i, x_j) = \phi(x_i) \cdot \phi(x_j)
$$


* **KKT Conditions:** Explain the relationship between the Lagrange multipliers ($\alpha_i$) and the data points (support vectors vs. non-support vectors).

---
# Unsupervised Learning :  

## 1. **K-Mean :**    
- **(Distance-based) --> faster but get higher error rate**
- An unsupervised machine learning algorithm   
- Used to partition an unlabeled dataset in to **K** distinct clusters   
- Objective : Minimize the **Within-Cluster Sum of Squares (WCSS)**  
&emsp;&emsp;&emsp;→ indicates tighter, more compact clusters

$$
\text{WCSS} = \sum_{j=1}^{K} \sum_{x_p \in C_j} \|x_p - c_j\|^2
$$  

* Method:
1. **Initialization :** Choose the number of clusters $K$ and randomly select $K$ initial centroids from the dataset.  
2. **Assignment:** Calculate the **Euclidean distance** from each data point to all centroids, assigning each point to its nearest cluster.
3. **Update:** Recalculate each centroid's position by taking the **mean** of all data points assigned to that cluster.
4. **Iteration:** Repeat the **Assignment** and **Update** steps until convergence:
   * Centroids stabilize (no significant movement).
   * Cluster assignments stop changing.
   * Maximum number of iterations is reached.

* Choosing Optimal $K$ :
  * **Elbow Method:** Plot **WCSS (Inertia)** across a range of $K$ values and identify the "elbow point" where the rate of decrease sharply slows down.
  * **Silhouette Score:** Measures both cluster cohesion and separation, ranging from **-1 to +1**:
    * **Close to `+1`:** Well-clustered and clearly separated from neighboring clusters.
    * **Close to `0`:** On or near the decision boundary between clusters.
    * **Close to `-1`:** Likely assigned to the wrong cluster.


* **Hyperparameter $K$:** Must be manually specified (`n_clusters` in `scikit-learn`).
* **Feature Scaling:** Always standardize features (e.g., `StandardScaler`) prior to training, as Euclidean distance is sensitive to feature magnitudes.



## 2. **DBSCAN (Density-Based Spatial Clustering of Application with noise) :**  
- **(Density-based) --> slower but with higher accuracy**
  
  
---
*To Be continued......*


