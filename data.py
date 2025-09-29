import pandas as pd
import nltk
nltk.download('punkt')

# Load dataset
real = pd.read_csv('politifact_real.csv')
real['text'] = real['title'].astype(str).str.replace(r'http\S+|www\S+|https\S+', '', regex=True).str.strip()
real['label'] = 1
real = real[['text','label']]
real.to_csv('processed_politifact_real.csv', index=False)

fake = pd.read_csv('politifact_fake.csv')
fake['text'] = fake['title'].astype(str).str.replace(r'http\S+|www\S+|https\S+', '', regex=True).str.strip()
fake['label'] = 0
fake = fake[['text','label']]
fake.to_csv('processed_politifact_fake.csv', index=False)

combined = pd.concat([real, fake], ignore_index=True).drop_duplicates(subset='text')
combined.to_csv('combined_politifact_labeled.csv', index=False)