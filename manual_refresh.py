import pandas as pd
import os
from analyse import run_analysis
import random

# Specify the directory where you want to save the output file
output_directory = r"C:\Users\shank\OneDrive\Desktop\senti"

# Ensure the directory exists, create it if not
os.makedirs(output_directory, exist_ok=True)

# Define the output file path
output_csv = os.path.join(output_directory, 'sentiment_output.csv')

# Function to sample random tweets from the selected brand's dataset
def sample_random_tweets(input_csv='brand_data/nike.csv', output_csv='sampled_tweets.csv', n=100):
    df = pd.read_csv(input_csv)
    if 'text' not in df.columns:
        raise ValueError("CSV must contain a 'text' column")
    # Sample n random rows without setting random_state for fresh randomness
    sampled = df.sample(n=min(n, len(df)))
    sampled.to_csv(output_csv, index=False)
    print(f"[✓] Sampled {len(sampled)} tweets -> {output_csv}")

# Main function to run the refresh pipeline
def manual_refresh_pipeline(brand):
    print(f"🔁 Manual Tweet Refresh Started for {brand}...")
    input_file = f'brand_data/{brand}.csv'  # Get the brand-specific file
    sample_random_tweets(input_csv=input_file)  # Randomly sample 100 rows from the dataset
    run_analysis(input_file='sampled_tweets.csv', output_file=output_csv)  # Perform sentiment analysis and save output
    print(f"✅ Sentiment analysis complete! Output saved to {output_csv}")

if __name__ == "__main__":
    # You can replace 'nike' with any brand (e.g., 'adidas', 'puma', 'new_balance')
    manual_refresh_pipeline('nike')  # Default to Nike brand
