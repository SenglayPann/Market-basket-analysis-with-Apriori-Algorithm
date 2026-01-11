import streamlit as st
import pandas as pd
from apriori_recommendation import load_data, preprocess_data, generate_rules, recommend_products

# Page config
st.set_page_config(
    page_title="Market Basket Analysis",
    page_icon="🛒",
    layout="wide"
)

# Title and Description
st.title("🛒 Product Recommendation System")
st.markdown("""
This application uses **Market Basket Analysis** (Apriori Algorithm) to recommend products based on your selection.
Select a product to see what other customers frequently bought with it!
""")

# Load Data and Model
@st.cache_data
def get_rules():
    file_path = 'Groceries_dataset.csv'
    df = load_data(file_path)
    if df is not None:
        # Check columns
        if not all(col in df.columns for col in ['Member_number', 'Date', 'itemDescription']):
            st.error("Dataset missing required columns!")
            return None, None
            
        encoded_df = preprocess_data(df)
        # Using the same parameters as in the script
        rules = generate_rules(encoded_df, min_support=0.001, min_threshold=0.01)
        
        # Get list of unique items for dropdown
        unique_items = sorted(list(encoded_df.columns))
        return rules, unique_items
    return None, None

with st.spinner("Training model and generating rules... (this may take a moment)"):
    rules, unique_items = get_rules()

if rules is not None and unique_items:
    st.sidebar.header("User Input")
    
    # Dropdown for product selection
    selected_item = st.sidebar.selectbox(
        "Select a Product",
        unique_items,
        index=unique_items.index('whole milk') if 'whole milk' in unique_items else 0
    )
    
    col1, col2 = st.columns([2, 1])
    
    with col1:
        st.subheader(f"Recommendations for '{selected_item}'")
        
        if st.button("Get Recommendations", type="primary"):
            recommendations = recommend_products(selected_item, rules, top_n=5)
            
            if recommendations:
                st.success(f"Found {len(recommendations)} recommendations!")
                for i, rec in enumerate(recommendations, 1):
                    st.write(f"**{i}. {rec}**")
            else:
                st.info("No strong recommendations found for this item yet. Try another one!")

    with col2:
        st.subheader("Top Associations")
        st.markdown("Here are some interesting rules found in the dataset:")
        
        # Display top 5 rules by lift
        top_rules = rules.sort_values(by='lift', ascending=False).head(10)
        
        # Format for display
        display_rules = top_rules.copy()
        display_rules['antecedents'] = display_rules['antecedents'].apply(lambda x: ', '.join(list(x)))
        display_rules['consequents'] = display_rules['consequents'].apply(lambda x: ', '.join(list(x)))
        
        st.dataframe(
            display_rules[['antecedents', 'consequents', 'lift']].rename(columns={'lift': 'Lift Score'}),
            hide_index=True
        )

else:
    st.error("Failed to load data or generate rules. Please check the dataset.")

# Footer
st.markdown("---")
st.markdown("Built with Streamlit & mlxtend")
