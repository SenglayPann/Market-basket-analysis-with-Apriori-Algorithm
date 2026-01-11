# Market Basket Analysis using Apriori Algorithm

## Group Assignment Report

**Subject**: Product Recommendation System
**Date**: January 8, 2026

---

### 1. Introduction

The objective of this project is to develop a **Product Recommendation System** using **Market Basket Analysis (MBA)**. By analyzing transaction data from a grocery dataset, we aim to identify frequent patterns in customer purchasing behavior. We utilize the **Apriori Algorithm** to generate association rules that predict what a customer is likely to buy based on their current selection.

### 2. Dataset Description

- **Source**: `Groceries_dataset.csv`
- **Structure**: The dataset contains transaction records with the following key attributes:
  - `Member_number`: Unique identifier for the customer.
  - `Date`: Date of the transaction.
  - `itemDescription`: Name of the product purchased.
- **Preprocessing**: The raw data is transactional (long format). For the Apriori algorithm, we transformed it into a basket format where each row represents a unique transaction (grouped by `Member_number` and `Date`), and columns represent unique items with binary values (1 if present, 0 otherwise).

### 3. Methodology

#### 3.1. Association Rule Mining

We used **Association Rule Mining** to discover relationships between items. The core metrics used are:

- **Support**: The frequency of the itemset appearing in the dataset.
- **Confidence**: The likelihood of item Y being purchased given item X is purchased.
- **Lift**: The ratio of the observed support to that expected if X and Y were independent. A lift > 1 indicates a positive association.

#### 3.2. Apriori Algorithm

The Apriori algorithm was selected for its efficiency in finding frequent itemsets in large datasets. It operates on the principle that "if an itemset is frequent, then all of its non-empty subsets must also be frequent."

#### 3.3. Tech Stack

- **Language**: Python 3.8
- **Libraries**:
  - `pandas`: Data manipulation and aggregation.
  - `mlxtend` (v0.23.4): Implementation of Apriori and association rules.
  - `streamlit`: Interactive web application for the user interface.

### 4. Implementation Process

1.  **Data Loading & Cleaning**: Loaded the CSV and checked for missing values.
2.  **Transaction Grouping**: Grouped products by `Member_number` and `Date` to define a single "shopping basket".
3.  **One-Hot Encoding**: Converted the categorical item lists into a sparse boolean matrix.
4.  **Model Training**:
    - Applied `apriori` with a minimum support threshold (e.g., 0.001).
    - Generated rules using `association_rules` with a minimum lift threshold.
5.  **User Interface**: Developed a Streamlit app to allow users to select a product and view recommendations dynamically.

### 5. Results & Analysis

The model successfully generated over **1200 association rules**. Based on the Lift metric, we identified several strong product associations.

**Sample Top Rules:**
| Antecedents (If you buy...) | Consequents (Likely to buy...) | Lift Score | Analysis |
| :--- | :--- | :--- | :--- |
| **Yogurt, Whole Milk** | **Sausage** | **2.18** | Strong correlation; suggests breakfast or meal planning patterns. |
| **Sausage, Whole Milk** | **Yogurt** | **1.91** | Reinforces the cluster of dairy and meat products. |
| **Specialty Chocolate** | **Citrus Fruit** | **1.65** | An interesting niche association. |

**Application Demo:**
The interactive application correctly recommends relevant items. For example, selecting "Whole Milk" suggests "Yogurt", "Sausage", and "Rolls/Buns", which aligns with common grocery shopping habits.

### 6. Conclusion

We have successfully implemented a functional Product Recommendation System. The Apriori algorithm proved effective in uncovering hidden patterns within the grocery data. The Streamlit interface makes these insights accessible and actionable. This project demonstrates the practical application of data mining techniques in retail analytics to improve cross-selling strategies and customer experience.
