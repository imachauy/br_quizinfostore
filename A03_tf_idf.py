import json
import math
import csv
import sys
from collections import defaultdict

# ==========================================
# 1. 設定
# ==========================================
INPUT_JSON = "parent_contentpage.json"
OUTPUT_CSV = "unit_tfidf_matrix_normalized.csv"

# ==========================================
# 2. JSONデータの読み込み
# ==========================================
print(f"読み込み中: {INPUT_JSON} ...")
try:
    with open(INPUT_JSON, 'r', encoding='utf-8') as f:
        docs = json.load(f)
except FileNotFoundError:
    print(f"エラー: {INPUT_JSON} が見つかりません。")
    sys.exit(1)

# ==========================================
# 3. 前処理: 有効データの抽出
# ==========================================
valid_docs = []
for d in docs:
    if d.get('unit_id') and d.get('keywords'):
        valid_docs.append(d)

total_docs = len(valid_docs)
print(f"有効なドキュメント数: {total_docs}")

if total_docs == 0:
    print("処理対象のデータがありません。終了します。")
    sys.exit(0)

# ==========================================
# 4. DF (Document Frequency) の計算
# ==========================================
doc_freq = defaultdict(int)
all_words_set = set()

for doc in valid_docs:
    keywords = doc['keywords']
    for word in keywords.keys():
        doc_freq[word] += 1
        all_words_set.add(word)

sorted_words = sorted(list(all_words_set))
print(f"ユニークキーワード数: {len(sorted_words)}")

# ==========================================
# 5. IDF (Inverse Document Frequency) の計算
# ==========================================
idf_table = {}
for word in sorted_words:
    df = doc_freq[word]
    idf_table[word] = math.log((total_docs + 1) / (df + 1)) + 1

# ==========================================
# 6. TF-IDF計算 と Unitごとの集計
# ==========================================
# { unit_id: { word: 合計スコア } }
unit_aggregated = defaultdict(lambda: defaultdict(float))

print("TF-IDF計算およびUnitごとの集計中...")

for doc in valid_docs:
    unit_id = doc['unit_id']
    keywords = doc['keywords']
    
    for word, count in keywords.items():
        tf = count
        idf = idf_table[word]
        tfidf = tf * idf
        unit_aggregated[unit_id][word] += tfidf

# ==========================================
# 7. 行の正規化（和を1にする処理） ★追加部分
# ==========================================
print("各行の和が1になるように正規化中...")

# unit_aggregated の中身を直接書き換える、または出力時に計算する
# ここでは出力時に計算しやすいように、データ構造はそのままでCSV出力時に処理します

# ==========================================
# 8. CSVファイルへの出力
# ==========================================
print(f"CSV書き出し中: {OUTPUT_CSV} ...")

sorted_units = sorted(unit_aggregated.keys())

try:
    with open(OUTPUT_CSV, 'w', encoding='utf-8', newline='') as f:
        writer = csv.writer(f)
        
        # ヘッダー
        header = ['unit_id'] + sorted_words
        writer.writerow(header)
        
        for uid in sorted_units:
            scores = unit_aggregated[uid]
            
            # この行(Unit)のスコア合計を計算
            row_sum = sum(scores.values())
            
            row = [uid]
            
            for word in sorted_words:
                raw_score = scores.get(word, 0.0)
                
                # 正規化: 合計で割る
                if row_sum > 0:
                    normalized_score = raw_score / row_sum
                else:
                    normalized_score = 0.0
                
                row.append(normalized_score)
            
            writer.writerow(row)
            
    print(f"完了: {len(sorted_units)}件のUnitデータを保存しました。")

except Exception as e:
    print(f"書き込みエラー: {e}")