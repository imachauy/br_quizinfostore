import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from collections import Counter
from itertools import chain

typetext='textbook'
# 1. CSVファイルの読み込み
csv1 = pd.read_csv('2025_{}.csv'.format(typetext))
csv2 = pd.read_csv('{}_keyword.csv'.format(typetext))

# 2. idで結合
df = pd.merge(csv1, csv2, on='id')

# 3. keyword列（カンマ区切り）をリスト化
df['keyword_list'] = df['keyword'].fillna('').apply(
    lambda x: [kw.strip() for kw in x.split(',') if kw.strip()]
)

# 4. すべてのキーワードをフラット化して出現回数カウント
all_keywords = list(chain.from_iterable(df['keyword_list']))
kw_counter = Counter(all_keywords)

valid_keywords = {k for k, v in kw_counter.items() if v > 0}

# 5. 有効キーワードのみ残す
df['filtered_keyword_list'] = df['keyword_list'].apply(
    lambda kws: [kw for kw in kws if kw in valid_keywords]
)

# 6. 集約したい単元を指定
unit_col = "main_units"  # 必要に応じて sub_units, subsub_units もOK

# 7. 単元ごとに有効キーワードをスペース区切りテキスト化
unit_keywords = df.groupby(unit_col)['filtered_keyword_list'].apply(
    lambda lists: " ".join(chain.from_iterable(lists))
)

# 8. TF-IDF計算
vectorizer = TfidfVectorizer()
tfidf_matrix = vectorizer.fit_transform(unit_keywords)

# 9. データフレーム化
tfidf_df = pd.DataFrame(
    tfidf_matrix.toarray(),
    index=unit_keywords.index,
    columns=vectorizer.get_feature_names_out()
)

# 10. CSV出力
tfidf_df.to_csv('tfidf_result.csv', encoding='utf-8-sig')