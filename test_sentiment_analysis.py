import unittest
import pandas as pd
from sentiment_analysis import analyze_sentiment, get_most_polarized_movies, analyze_trends

class TestSentimentAnalysis(unittest.TestCase):
    def setUp(self):
        self.df = pd.DataFrame([
            {'review': 'Great movie!', 'sentiment': 'pos', 'movie_id': '1', 'split': 'train'},
            {'review': 'Terrible movie.', 'sentiment': 'neg', 'movie_id': '1', 'split': 'test'},
            {'review': 'Loved it!', 'sentiment': 'pos', 'movie_id': '2', 'split': 'train'},
            {'review': 'Worst ever.', 'sentiment': 'neg', 'movie_id': '2', 'split': 'test'},
            {'review': 'Okay film.', 'sentiment': 'pos', 'movie_id': '3', 'split': 'train'},
        ])

    def test_analyze_sentiment(self):
        result = analyze_sentiment(self.df.copy())
        self.assertIn('compound', result.columns)
        self.assertIn('polarity', result.columns)
        self.assertTrue(set(result['polarity']).issubset({'pos', 'neg', 'neutral'}))

    def test_get_most_polarized_movies(self):
        df_sent = analyze_sentiment(self.df.copy())
        top5 = get_most_polarized_movies(df_sent)
        self.assertTrue(len(top5) <= 5)
        self.assertIn('polarized_score', top5.columns)

    def test_analyze_trends(self):
        df_sent = analyze_sentiment(self.df.copy())
        trends = analyze_trends(df_sent)
        self.assertIsInstance(trends, pd.DataFrame)
        self.assertTrue('pos' in trends.columns or 'neg' in trends.columns)

if __name__ == "__main__":
    unittest.main()
