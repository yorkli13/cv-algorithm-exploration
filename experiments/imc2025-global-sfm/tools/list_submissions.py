from kaggle.api.kaggle_api_extended import KaggleApi

api = KaggleApi()
api.authenticate()
subs = api.competition_submissions("image-matching-challenge-2025-ongoing")
print("count", len(subs))
for s in subs[:10]:
    print(s)
