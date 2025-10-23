from flask import Flask, render_template, request, redirect, url_for
import os
import pandas as pd
from analyse import run_analysis  # Import your analysis logic
from manual_refresh import manual_refresh_pipeline  # Import the refresh logic

app = Flask(__name__)

# Function to get the appropriate dataset based on user input
def get_brand_file(brand):
    # Priority to sampled_tweets.csv if it exists
    if os.path.exists('sampled_tweets.csv'):
        return 'sampled_tweets.csv'
    else:
        # Check for brand-specific file
        brand_file = f'brand_data/{brand}.csv'
        if os.path.exists(brand_file):
            return brand_file
        else:
            return None  # Handle case where file doesn't exist

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/analyze', methods=['POST'])
def analyze():
    brand = request.form['brand']  # Get the brand selected by the user
    brand_file = get_brand_file(brand)  # Get the corresponding file

    if brand_file:
        # Run the analysis on the selected brand's dataset
        manual_refresh_pipeline(brand)  # Use the manual_refresh function to run the pipeline
        return redirect(url_for('result'))  # Redirect to result page after analysis
    else:
        return "Brand file not found!", 404

@app.route('/result')
def result():
    # Pass the brand name to the template (optional)
    brand_name = request.args.get('brand', 'unknown')  # You can pass brand dynamically if needed
    return render_template('result.html', brand_name=brand_name)

@app.route('/api/data')
def api_data():
    # Read the final output
    df = pd.read_csv('sentiment_output.csv')

    # Calculate stats
    sentiment_counts = df['sentiment'].value_counts().to_dict()

    # Ensure 'Month', 'Location', and 'Quarter' columns exist
    if 'Month' not in df.columns:
        df['Month'] = pd.to_datetime(df['Timestamp']).dt.strftime('%B')

    if 'Quarter' not in df.columns:
        df['Quarter'] = pd.to_datetime(df['Timestamp']).dt.to_period('Q').astype(str)

    monthly_counts = df.groupby(['Month', 'sentiment']).size().unstack(fill_value=0).to_dict()
    location_counts = df.groupby(['Location', 'sentiment']).size().unstack(fill_value=0).to_dict()
    retweet_counts = df.groupby(['Quarter', 'sentiment'])['Retweet_Count'].sum().unstack(fill_value=0).to_dict()

    return {
        'sentiment_counts': sentiment_counts,
        'monthly_counts': monthly_counts,
        'location_counts': location_counts,
        'retweet_counts': retweet_counts
    }


if __name__ == '__main__':
    app.run(debug=True)
