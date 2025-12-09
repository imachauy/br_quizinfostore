# -*- coding: utf-8 -*-
import csv
import re
import unicodedata
import json
import sys
from neo4j import GraphDatabase

# ==========================================
# 1. 設定
# ==========================================
URI = "bolt://localhost:7687"
AUTH = ("neo4j", "password")
INPUT_CSV = "parent_contents_id.csv"
OUTPUT_JSON = "parent_contentpage.json"

# クエリ定義（変更なし）
query = """
    UNWIND $batch_ids AS target_id
    MATCH (b:Book {contents_id: target_id})
    MATCH (bs:BookSection)-[:PART_OF]->(b)

    CALL {
        WITH bs
        MATCH (bs)-[r:RELATED_TO]->(sub:Unit)
        WHERE toInteger(sub.unit_id) > 300000000 
          AND toInteger(sub.unit_id) < 400000000
        RETURN sub AS subunit
        ORDER BY r.ratio DESC
        LIMIT 1
    }

    OPTIONAL MATCH (subunit)-[:PART_OF]->(parent:Unit)
    WHERE toInteger(parent.unit_id) > 200000000 
      AND toInteger(parent.unit_id) < 300000000

    MATCH (bs)-[rc:CONTAINS]->(c:Concept)
    WITH bs, subunit, parent, c, rc
    
    RETURN 
        bs.contentssection_id AS contentssection_id,
        bs.contents AS contents,
        subunit.unit_id AS subunit_id,
        parent.unit_id AS unit_id,
        collect([c.concept_name, rc.num]) AS keyword_pairs
"""

# ==========================================
# 2. CSV読み込み (標準ライブラリ csv を使用)
# ==========================================
print("CSVファイルを読み込んでいます...")
target_ids = []

try:
    with open(INPUT_CSV, 'r', encoding='utf-8') as f:
        reader = csv.DictReader(f)
        
        # 行ごとに処理
        for row in reader:
            # 'contents_id'列が存在し、かつ空でない場合に追加
            val = row.get('contents_id')
            if val and val.strip():
                target_ids.append(val.strip())
                
    # 重複を除去してリストに戻す (setを使用)
    target_ids = list(set(target_ids))
    print(f"対象ID数: {len(target_ids)}")

except FileNotFoundError:
    print(f"エラー: ファイル '{INPUT_CSV}' が見つかりません。")
    sys.exit(1)
except Exception as e:
    print(f"CSV読み込みエラー: {e}")
    sys.exit(1)

# ==========================================
# 3. Neo4jデータ取得
# ==========================================
print("Neo4jに接続中...")
results = []

try:
    with GraphDatabase.driver(URI, auth=AUTH) as driver:
        records, summary, keys = driver.execute_query(
            query, 
            batch_ids=target_ids,
            database_="neo4j"
        )
        
        for record in records:
            keywords_dict = {item[0]: item[1] for item in record["keyword_pairs"]}
            
            data = {
                "contentssection_id": record["contentssection_id"],
                "contents": record["contents"] if record["contents"] else "",
                "subunit_id": record["subunit_id"] if record["subunit_id"] else "",
                "unit_id": record["unit_id"] if record["unit_id"] else "",
                "keywords": keywords_dict
            }
            results.append(data)

except Exception as e:
    print(f"Neo4j接続またはクエリエラー: {e}")
    sys.exit(1)

# ==========================================
# 4. JSON出力
# ==========================================
try:
    with open(OUTPUT_JSON, 'w', encoding='utf-8') as f:
        json.dump(results, f, indent=4, ensure_ascii=False)
    
    print(f"成功: {len(results)}件のデータを '{OUTPUT_JSON}' に保存しました。")
    
except Exception as e:
    print(f"ファイル書き込みエラー: {e}")

# ==========================================
# 5. Keyword並べ
# ==========================================

math_keywords = []
with open('node.csv', 'r', encoding='utf-8') as f:
    reader = csv.DictReader(f)
    
    for row in reader:
        try:
            # node_id を数値に変換して比較
            if int(row['node_id']) > 989999999:
                # 条件を満たせば node 列を追加
                if row['node']:
                    math_keywords.append(row['node'])
        except ValueError:
            # node_id が空欄や数値以外だった場合はスキップ
            continue

sorted_keywords = sorted(math_keywords, key=len, reverse=True)

# ==========================================
# 5. Keyword並べ
# ==========================================

def normalize(text):
    return unicodedata.normalize("NFKC", text).replace('\n', '').replace('　', '').replace(' ', '')

def keyword_1(id_, text):
    norm_text = normalize(text)
    found = []
    temp_text = norm_text[:]  # 変数名を変えるだけ（textを壊さないため）

    for kw in range(len(sorted_keywords)):
        if sorted_keywords[kw] in temp_text:
            found.append(sorted_keywords[kw])
            temp_text = temp_text.replace(sorted_keywords[kw], " " * len(sorted_keywords[kw]))

    return ", ".join(found)