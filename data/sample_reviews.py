import pandas as pd
import numpy as np
import random

print("Making fake review dataset...")

reviews = []
for i in range(200):
    if i < 100:
        reviews.append({
            'review_text': 'This product works great. Good value for money.',
            'rating': 4,
            'is_fake': 0,
            'account_age_days': 500,
            'total_reviews': 50,
            'verified_purchase': 1,
            'helpful_votes': 10
        })
    else:
        reviews.append({
            'review_text': 'AMAZING!!! BEST EVER!!! MUST BUY!!! PERFECT!!!',
            'rating': 5,
            'is_fake': 1,
            'account_age_days': 2,
            'total_reviews': 1,
            'verified_purchase': 0,
            'helpful_votes': 0
        })

df = pd.DataFrame(reviews)
df.to_csv('data/fake_reviews_dataset.csv', index=False)

print("DONE! Created 200 reviews")
print("100 genuine, 100 fake")
print("Saved to: data/fake_reviews_dataset.csv")