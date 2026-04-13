import pickle
import pandas as pd

# pkl 불러오기
with open('aihub_dataset_cleaned.pkl', 'rb') as f:
    data = pickle.load(f)

# CSV로 저장
data.to_csv('aihub_dataset_total1.csv', index=False)

check = pd.read_csv('aihub_dataset_total.csv')
check.head()