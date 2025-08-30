# Sentiment Analysis and Visualization for aclImdb Dataset
import os
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import nltk
from nltk.sentiment import SentimentIntensityAnalyzer
from collections import Counter

nltk.download('vader_lexicon')

# Helper to load reviews from aclImdb

def load_reviews(base_path, max_per_group=1000):
    data = []
    for split in ['train', 'test']:
        for sentiment in ['pos', 'neg']:
            folder = os.path.join(base_path, split, sentiment)
            if not os.path.exists(folder):
                continue
            count = 0
            for fname in os.listdir(folder):
                if fname.endswith('.txt'):
                    with open(os.path.join(folder, fname), encoding='utf-8') as f:
                        review = f.read()
                    # Movie ID from filename (simulate movie grouping)
                    movie_id = fname.split('_')[0]
                    data.append({
                        'review': review,
                        'sentiment': sentiment,
                        'movie_id': movie_id,
                        'split': split
                    })
                    count += 1
                    if count >= max_per_group:
                        break
    return pd.DataFrame(data)

# Sentiment analysis

def analyze_sentiment(df):
    sia = SentimentIntensityAnalyzer()
    df['compound'] = df['review'].apply(lambda x: sia.polarity_scores(x)['compound'])
    df['polarity'] = df['compound'].apply(lambda x: 'pos' if x > 0.2 else ('neg' if x < -0.2 else 'neutral'))
    return df

# Rank top 5 movies with most polarized reviews

def get_most_polarized_movies(df):
    movie_polarity = df.groupby('movie_id')['polarity'].value_counts().unstack(fill_value=0)
    movie_polarity['polarized_score'] = abs(movie_polarity.get('pos', 0) - movie_polarity.get('neg', 0))
    top5 = movie_polarity.sort_values('polarized_score', ascending=False).head(5)
    return top5

# Simulate significant event: split by train/test as before/after

def analyze_trends(df):
    trends = df.groupby(['split', 'polarity']).size().unstack(fill_value=0)
    return trends

# Swarm plot visualization

def plot_swarm(df, out_path):
    plt.figure(figsize=(10, 6))
    sns.swarmplot(x='polarity', y='compound', data=df, hue='split')
    plt.title('Sentiment Polarity Distribution (Swarm Plot)')
    plt.savefig(out_path)
    plt.close()

if __name__ == "__main__":
    base_path = "aclImdb"
    df = load_reviews(base_path, max_per_group=1000)
    df = analyze_sentiment(df)
    top5 = get_most_polarized_movies(df)
    trends = analyze_trends(df)
    plot_swarm(df, "sentiment_swarm_plot.png")
    # Save results
    top5.to_csv("top5_polarized_movies.csv")
    trends.to_csv("sentiment_trends.csv")
    with open("sentiment_trends.txt", "w") as f:
        f.write("Top 5 Most Polarized Movies:\n")
        f.write(top5.to_string())
        f.write("\n\nSentiment Trends Before/After Event (train/test):\n")
        f.write(trends.to_string())
    print("Analysis complete. Results saved.")
