# Movie Sentiment Trends Analysis

## Overview
This project analyzes and visualizes sentiment trends in movie reviews using the IMDb aclImdb dataset. It ranks the most polarized movies, examines sentiment trends before and after significant events, and visualizes sentiment polarity distribution with a swarm plot.

## Features
- **Sentiment Analysis**: Uses NLTK's VADER to score review sentiment.
- **Polarization Ranking**: Identifies the top 5 movies with the most polarized reviews.
- **Trend Analysis**: Compares sentiment trends before/after a simulated event (using train/test split).
- **Swarm Plot Visualization**: Shows the distribution of sentiment polarity.
- **Unit Tests**: Ensures reliability of analysis functions.

## Why Sampled Data?
The aclImdb dataset is very large, containing tens of thousands of reviews. To ensure fast processing and visualization, especially in resource-constrained environments, we limited the analysis to 1000 reviews per split/sentiment. This approach:
- **Speeds up execution**
- **Prevents memory issues**
- **Still provides meaningful insights**

If you wish to analyze the full dataset, simply increase the `max_per_group` parameter in `load_reviews()`.

## Deliverables
- `sentiment_analysis.py`: Main analysis and visualization script
- `test_sentiment_analysis.py`: Unit tests for core functions
- `sentiment_swarm_plot.png`: Swarm plot of sentiment polarity
- `top5_polarized_movies.csv`: Top 5 polarized movies
- `sentiment_trends.csv` & `sentiment_trends.txt`: Sentiment trends summary

## How to Run
1. Install dependencies:
   ```bash
   pip install pandas matplotlib seaborn nltk
   ```
2. Run the analysis:
   ```bash
   python sentiment_analysis.py
   ```
3. Run the tests:
   ```bash
   python -m unittest test_sentiment_analysis.py
   ```

## Visualization Example
![Swarm Plot](sentiment_swarm_plot.png)

## Aesthetic & Design
- Clean code structure
- Clear documentation
- Visualizations for easy interpretation
- Fast, reproducible results

---
**Created by:** Movie Sentiment Trends Team

## References
- **Dataset:** [Large Movie Review Dataset - Stanford University](https://ai.stanford.edu/~amaas/data/sentiment/)
- **Libraries:** pandas, matplotlib, nltk, seaborn
