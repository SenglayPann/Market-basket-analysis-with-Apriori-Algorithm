# Product Recommendation System using Apriori Algorithm

This project implements a **Market Basket Analysis** product recommendation system using the **Apriori Algorithm**. It analyzes grocery transaction data to find frequent itemsets and generate association rules.

## Features

- **Backend**: Python script using `mlxtend` to generate rules.
- **Frontend**: Interactive **Streamlit** web application for easy interaction.
- **Analysis**: Finds strong associations between products (e.g., _Buying Sausage -> Buying Whole Milk_).

## Prerequisites

- Python 3.8 or higher

## Setup Instructions

1.  **Clone the repository** (if applicable) or download the project files.

2.  **Create and Activate Virtual Environment**:

    ```bash
    python3 -m venv venv
    source venv/bin/activate  # On macOS/Linux
    # venv\Scripts\activate   # On Windows
    ```

3.  **Install Dependencies**:
    The project relies on specific versions of libraries (especially `mlxtend`).
    ```bash
    pip install mlxtend==0.23.4 pandas streamlit watchdog
    ```

## How to Run

### Run the Interactive App

To launch the Streamlit web interface:

```bash
streamlit run app.py
```

The app will open automatically in your browser (usually at `http://localhost:8501`).

### Run the CLI Script

To see the model output and recommendations in the terminal:

```bash
python apriori_recommendation.py
```

## Project Structure

- `app.py`: Main Streamlit application file.
- `apriori_recommendation.py`: Core logic for data processing and model generation.
- `Groceries_dataset.csv`: Source dataset.
- `Assignment_Report.md`: Detailed report on the project's methodology and results.

## Key Technologies

- **Python**: Core programming language.
- **Pandas**: Data manipulation.
- **Mlxtend**: Association rule mining (Apriori).
- **Streamlit**: Web application framework.
