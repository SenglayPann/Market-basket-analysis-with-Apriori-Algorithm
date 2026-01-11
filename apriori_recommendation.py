import pandas as pd
from mlxtend.frequent_patterns import apriori
from mlxtend.frequent_patterns import association_rules

def load_data(file_path):
    """Loads the dataset from a CSV file."""
    try:
        df = pd.read_csv(file_path)
        return df
    except FileNotFoundError:
        print(f"Error: File not found at {file_path}")
        return None

def preprocess_data(df):
    """
    Preprocesses the dataframe to be suitable for Apriori.
    Groups by Member_number and Date to create transactions.
    """
    # Group by Member_number and Date, then list items
    transactions = df.groupby(['Member_number', 'Date'])['itemDescription'].apply(list).reset_index(name='items')
    
    # One-hot encoding
    # We use a set of all unique items to create the columns
    all_items = set(item for sublist in transactions['items'] for item in sublist)

    encoded_data = []
    for items in transactions['items']:
        row = {item: (1 if item in items else 0) for item in all_items}
        encoded_data.append(row)
        
    encoded_df = pd.DataFrame(encoded_data)
    # Ensure boolean type for memory efficiency and apriori compatibility (though apriori handles 0/1)
    # Using bool is preferred in newer mlxtend versions, but 0/1 integers work too.
    # Let's stick to 0/1 integers as it's often more standard for basic implementations, 
    # but mlxtend often warns to use bool. Let's use bool to be safe and modern.
    encoded_df = encoded_df.astype(bool)
    
    return encoded_df

def generate_rules(encoded_df, min_support=0.01, min_threshold=1.0):
    """
    Generates association rules using Apriori.
    """
    # meaningful frequent itemsets
    # min_support needs to be tuned. 0.01 might be too high or too low depending on dataset sparsity.
    # Let's start with 0.001 to ensure we get some rules, then we can filter.
    # The user didn't specify, but 38k rows with many items might be sparse.
    frequent_itemsets = apriori(encoded_df, min_support=0.001, use_colnames=True)
    
    if frequent_itemsets.empty:
        print("No frequent itemsets found with the current support threshold.")
        return pd.DataFrame()

    # Generate rules
    # metric='lift' is common for recommendation
    rules = association_rules(frequent_itemsets, metric="lift", min_threshold=min_threshold)
    return rules

def recommend_products(input_item, rules, top_n=5):
    """
    Recommends products based on a given item using the generated rules.
    """
    if rules.empty:
        return []

    # Filter rules where the input_item is in the antecedents
    # antecedents are frozensets
    recommendations = rules[rules['antecedents'].apply(lambda x: input_item in x)]
    
    # Sort by confidence or lift
    recommendations = recommendations.sort_values(by=['confidence', 'lift'], ascending=False)
    
    # Get top_n consequents
    top_recs = []
    seen = set()
    
    for _, row in recommendations.iterrows():
        for item in row['consequents']:
            if item not in seen and item != input_item:
                top_recs.append(item)
                seen.add(item)
                if len(top_recs) >= top_n:
                    break
        if len(top_recs) >= top_n:
            break
            
    return top_recs

def main():
    file_path = 'Groceries_dataset.csv'
    print(f"Loading data from {file_path}...")
    df = load_data(file_path)
    
    if df is not None:
        print("Preprocessing data...")
        # Check if expected columns exist
        if 'Member_number' not in df.columns or 'Date' not in df.columns or 'itemDescription' not in df.columns:
            print("Error: Dataset missing required columns (Member_number, Date, itemDescription)")
            return

        encoded_df = preprocess_data(df)
        print(f"Data preprocessed. Shape: {encoded_df.shape}")
        
        print("Generating association rules...")
        rules = generate_rules(encoded_df, min_support=0.001, min_threshold=0.01) # Lower threshold to ensure rules
        print(f"Generated {len(rules)} rules.")
        
        if not rules.empty:
            # Sort rules by lift to see strong associations
            print("\nTop 5 Rules by Lift:")
            print(rules.sort_values(by='lift', ascending=False).head(5)[['antecedents', 'consequents', 'support', 'confidence', 'lift']])

            test_items = ['whole milk', 'sausage', 'yogurt', 'soda']
            print("\n--- Product Recommendations ---")
            for item in test_items:
                if item in encoded_df.columns:
                    recs = recommend_products(item, rules)
                    print(f"Recommendations for '{item}': {recs}")
                else:
                    print(f"Item '{item}' not found in dataset columns.")
        else:
            print("No rules generated. Try lowering min_support.")

if __name__ == "__main__":
    main()
