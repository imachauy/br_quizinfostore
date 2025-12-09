import re
import sys
import os
import io
import json
import ast
import base64
import csv
import datetime
from pathlib import Path
from statistics import median

import numpy as np
from pdf2image import convert_from_bytes, convert_from_path
from neo4j import GraphDatabase
from openai import OpenAI
from sklearn.metrics.pairwise import cosine_similarity

# ==========================================
# 0. クラス定義: PageUnitEstimator
# (単元推定を行うためのクラス)
# ==========================================
class PageUnitEstimator:
    def __init__(self, neo4j_uri, neo4j_auth, openai_api_key, reference_json_path, tfidf_csv_path):
        """初期化: データベース接続と参照データのメモリへの読み込み"""
        self.driver = GraphDatabase.driver(neo4j_uri, auth=neo4j_auth)
        self.client = OpenAI(api_key=openai_api_key)
        
        # 1. 教科書データ(Reference JSON)の読み込み
        print(f"Loading reference data from {reference_json_path}...")
        try:
            with open(reference_json_path, 'r', encoding='utf-8') as f:
                raw_data = json.load(f)
        except Exception as e:
            print(f"Error loading JSON: {e}")
            raw_data = []

        self.reference_records = []
        vsm_list = []

        # VSMのパースと有効データの抽出
        for record in raw_data:
            vsm_val = record.get('vsm')
            vec = None
            
            # VSMがリストか文字列かを判定してnumpy配列化
            if isinstance(vsm_val, list):
                if len(vsm_val) > 0:
                    vec = np.array(vsm_val)
            elif isinstance(vsm_val, str) and vsm_val.strip():
                try:
                    parsed = ast.literal_eval(vsm_val)
                    if len(parsed) > 0:
                        vec = np.array(parsed)
                except:
                    pass
            
            if vec is not None:
                self.reference_records.append(record)
                vsm_list.append(vec)
        
        # 行列化 (計算高速化)
        if vsm_list:
            self.reference_vsm_matrix = np.vstack(vsm_list)
        else:
            self.reference_vsm_matrix = np.array([])
        
        # 2. TF-IDF行列の読み込み (CSV)
        # 構造: {unit_id: {keyword: score, ...}, ...}
        print(f"Loading TF-IDF matrix from {tfidf_csv_path}...")
        self.tfidf_data = {}
        self.tfidf_keywords = set()
        
        try:
            with open(tfidf_csv_path, 'r', encoding='utf-8') as f:
                reader = csv.DictReader(f)
                # ヘッダーからキーワード一覧を取得 (unit_id以外)
                if reader.fieldnames:
                    self.tfidf_keywords = set(reader.fieldnames) - {'unit_id'}
                
                for row in reader:
                    uid = row.get('unit_id')
                    if uid:
                        # スコアをfloatに変換して格納
                        scores = {}
                        for k, v in row.items():
                            if k != 'unit_id':
                                try:
                                    val = float(v)
                                    if val > 0: # 0より大きいものだけ保持（メモリ節約）
                                        scores[k] = val
                                except:
                                    pass
                        self.tfidf_data[str(uid)] = scores
        except Exception as e:
            print(f"Error loading CSV: {e}")

        # 3. Concept辞書のロード
        print("Loading concepts from Neo4j...")
        self.concepts = self._fetch_concepts()

    def close(self):
        self.driver.close()

    def _fetch_concepts(self):
        query = """
        MATCH (c:Concept)
        WHERE toInteger(c.concept_id) > 989999999
        RETURN c.concept_name AS name
        """
        with self.driver.session() as session:
            result = session.run(query)
            concepts = [record["name"] for record in result]
        return sorted(concepts, key=len, reverse=True)

    def _extract_keywords_recursive(self, text):
        text_info_tmp = text
        extracted_counts = {}
        for concept_name in self.concepts:
            if not text_info_tmp: break
            count = text_info_tmp.count(concept_name)
            if count > 0:
                extracted_counts[concept_name] = count
                text_info_tmp = text_info_tmp.replace(concept_name, "")
        return extracted_counts

    def _get_embedding(self, text):
        """内部計算用"""
        text = text.replace("\n", " ")
        if not text: return np.zeros(1536)
        response = self.client.embeddings.create(
            input=[text],
            model="text-embedding-3-small"
        )
        return response.data[0].embedding

    def process_page(self, text_info, contentssection_id, pre_calculated_vsm=None):
        # Step 1: Keyword Extraction
        keywords_counts = self._extract_keywords_recursive(text_info)
        detected_keywords = list(keywords_counts.keys())
        
        # Step 2: Embedding
        if pre_calculated_vsm is not None:
            vsm = np.array(pre_calculated_vsm).reshape(1, -1)
        else:
            vsm = np.array(self._get_embedding(text_info)).reshape(1, -1)

        # Step 3: Unit Estimation
        
        # 3-1. TF-IDF Filtering
        valid_keywords = [kw for kw in detected_keywords if kw in self.tfidf_keywords]
        candidate_parent_unit_ids = set()
        
        if valid_keywords:
            # 各Unitについて、抽出されたキーワードのTF-IDFスコア合計を計算
            for uid, scores_map in self.tfidf_data.items():
                total_score = sum(scores_map.get(kw, 0.0) for kw in valid_keywords)
                if total_score > 0:
                    candidate_parent_unit_ids.add(uid)

        # 3-2. VSM Similarity
        if self.reference_vsm_matrix.size == 0:
            return []
            
        similarities = cosine_similarity(vsm, self.reference_vsm_matrix)[0]
        
        # 3-3 & 3-4. Aggregation (Filtering and Grouping)
        # {(unit_id, subunit_id): [similarity_values]}
        grouped_sims = {}

        for i, record in enumerate(self.reference_records):
            uid = str(record.get('unit_id', ''))
            
            # TF-IDFフィルタが有効で、かつ候補に含まれていない場合はスキップ
            if candidate_parent_unit_ids and uid not in candidate_parent_unit_ids:
                continue
                
            sub_id = str(record.get('subunit_id', ''))
            if not uid or not sub_id:
                continue

            sim = similarities[i]
            
            key = (uid, sub_id)
            if key not in grouped_sims:
                grouped_sims[key] = []
            grouped_sims[key].append(sim)

        if not grouped_sims:
            print(f"  [Estimator] Warning: No unit candidates found for {contentssection_id}")
            return []

        # 中央値の計算とスコアリング
        results = []
        for (parent_id, sub_id), sim_values in grouped_sims.items():
            # 降順ソートしてTop3を取得
            sim_values.sort(reverse=True)
            top_n_values = sim_values[:3]
            
            if not top_n_values: continue
            score = median(top_n_values)
            
            results.append({
                "unit_id": parent_id,
                "subunit_id": sub_id,
                "score": score
            })
            
        # 全体スコアでソートしてTop3を返す
        sorted_results = sorted(results, key=lambda x: x['score'], reverse=True)[:3]
        
        # Step 4: Connect to Neo4j
        self._connect_to_neo4j(contentssection_id, sorted_results)
        return sorted_results

    def _connect_to_neo4j(self, contentssection_id, candidates):
        # ★修正: ratioとrankのみを属性として付与
        query = """
        MATCH (bs:BookSection {contentssection_id: $bs_id})
        MATCH (u:Unit {unit_id: $target_unit_id})
        MERGE (bs)-[r:RELATED_TO]->(u)
        SET r.ratio = $score, 
            r.rank = $rank
        """
        with self.driver.session() as session:
            for i, cand in enumerate(candidates, 1):
                target_id = cand['subunit_id']
                if target_id:
                    session.run(query, 
                                bs_id=contentssection_id,
                                target_unit_id=target_id,
                                score=float(cand['score']),
                                rank=i)
                    print(f"  [Estimator] Connected {contentssection_id} -> SubUnit: {target_id} (Score: {cand['score']:.4f})")


# ==========================================
# 1. 設定・入力データ
# ALL DATA INCLUDED
# ==========================================
# Neo4j接続設定
URI = "bolt://localhost:7687"
AUTH = ("neo4j", "password")

# API Key
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")

# 参照データのパス設定
REFERENCE_JSON_PATH = "parent_contentpage.json"
TFIDF_CSV_PATH = "unit_tfidf_matrix_normalized.csv"

# 入力パラメータ
contents_id = "book_001"
contents_name = "未来への数学"
school_id = "sc_999"
course_name = "2024年度中学1年[数学]標準コース"

# PDFデータの読み込み
pdf_path = "sample.pdf"
try:
    with open(pdf_path, "rb") as f:
        pdf_data = f.read()
except FileNotFoundError:
    print(f"エラー: PDFファイル '{pdf_path}' が見つかりません。")
    sys.exit(1)

# APIクライアント初期化
client = OpenAI(api_key=OPENAI_API_KEY)

# ==========================================
# 2. 抽出関数の定義 (OCR / Vision API)
# ==========================================
def encode_image(pil_image):
    buffer = io.BytesIO()
    pil_image.save(buffer, format="JPEG")
    img_bytes = buffer.getvalue()
    base64_str = base64.b64encode(img_bytes).decode("utf-8")
    return base64_str

def extract_info_from_image_raw(pdf_one_page_image):
    base64_image = encode_image(pdf_one_page_image)
    
    # query_text: 数式・文章抽出用
    query_text = '''
        あなたの仕事は画像に含まれている文章を抽出してテキストで出力することです。
        以下の画像には数学の問題・解答が書かれています。この画像に載っているテキストを出力してください。
        - 解答の過程は、書いてある文字を出力すること。
        - 数式はmathjax形式を使って出力すること。数学記号はmathjaxで用いられている記号の表記を使うこと。
        - 分数の部分を明確に書くこと。例えば、\\frac14 ではなく、 \\frac{}{}{} と書く。 \\frac12x^2 ではなく、 \\frac{}{}{}x^2 と書く。
        - markdownは必要ありません。
        - 書いてある文字がすべて抽出できない場合は、抽出できた文字のみを出力すること。
        - 画像に含まれるテキストをそのまま出力することができない場合は、なぜできないのか説明してください。
    '''.format(r"{1", r"}{4", r"}", r"{1", r"}{2", r"}")
    
    completion_text = client.chat.completions.create(
      model="o4-mini",
      messages=[
        {
          "role": "user",
          "content": [
            {"type": "text", "text": query_text},
            {"type": "image_url", "image_url": {"url":  f"data:image/jpeg;base64,{base64_image}"}},
          ],
        }
      ],
    )
    text_info = completion_text.choices[0].message.content

    # query_image: 図形説明用
    query_image = '''
        あなたの仕事は画像に含まれている図の説明をテキストで出力することです。
        以下の画像には数学の問題・解答が書かれています。この画像に載っているテキストを出力してください。
        - 適切かつ一意に決まる表現を与えなければならない。
        - 辺の長さや座標など、図を描くために必要な情報をすべて出力すること。
        - 数式はmathjax形式を使って出力すること。
        - 分数の部分を明確に書くこと。例えば、\\frac14 ではなく、 \\frac{}{}{} と書く。 \\frac12x^2 ではなく、 \\frac{}{}{}x^2 と書く。
        - markdownは必要ありません。
        - 出力することができない場合は、なぜできないのか説明してください。
        - 文章を書き起こさず、図のみを説明してください。
        '''.format(r"{1", r"}{4", r"}", r"{1", r"}{2", r"}")
        
    completion_image = client.chat.completions.create(
      model="o4-mini",
      messages=[
        {
          "role": "user",
          "content": [
            {"type": "text", "text": query_image},
            {"type": "image_url", "image_url": {"url":  f"data:image/jpeg;base64,{base64_image}"}},
          ],
        }
      ],
    )
    image_info = completion_image.choices[0].message.content

    return text_info, image_info

# ==========================================
# 3. 前処理: メタデータの抽出
# ==========================================
print("メタデータを抽出中...")

match_subject = re.search(r'\[(.*?)\]', course_name)
subject = match_subject.group(1) if match_subject else ""

match_year = re.search(r'年度(.*?)年', course_name)
school_year = (match_year.group(1) + "年") if match_year else ""

print(f"  - Subject: {subject}")
print(f"  - School Year: {school_year}")

# ==========================================
# 4. メイン処理 (Neo4j登録、画像変換、単元推定)
# ==========================================
print("処理を開始します...")

# 単元推定クラスの初期化
print("単元推定モジュールを初期化中...")
estimator = PageUnitEstimator(URI, AUTH, OPENAI_API_KEY, REFERENCE_JSON_PATH, TFIDF_CSV_PATH)

# Book登録用のDriver接続
driver = GraphDatabase.driver(URI, auth=AUTH)

query_create_book = """
CREATE (b:Book {
  contents_id: $contents_id,
  contents_name: $contents_name,
  subject: $subject,
  difficulty_level: "",
  type: "",
  school_year: $school_year,
  school_id: $school_id
})
"""

try:
    # 4-1. Bookノードの作成
    with driver.session() as session:
        session.run(query_create_book, 
                    contents_id=contents_id, 
                    contents_name=contents_name,
                    subject=subject, 
                    school_year=school_year, 
                    school_id=school_id)
        print(f"Bookノードを作成しました: {contents_name}")

    # 4-2. PDF画像の変換
    print("PDFを画像に変換中 (450dpi)...")
    images = convert_from_bytes(pdf_data, dpi=450, fmt='jpeg')
    print(f"  - ページ数: {len(images)}")

    # 4-3. 各ページの処理
    print("各ページの処理を開始します...")
    
    query_create_section = """
    MATCH (b:Book {contents_id: $contents_id})
    CREATE (bs:BookSection {
      contentssection_id: $contentssection_id,
      contents_id: $contents_id,
      page_start: $page_start,
      page_end: $page_end,
      contents: $contents,
      images: $images,
      vsm: $vsm
    })
    CREATE (bs)-[:PART_OF]->(b)
    """

    with driver.session() as session:
        for i, image in enumerate(images, start=1):
            page_id = i
            
            # 1. 画像からテキスト・画像情報を抽出 (OpenAI Vision API)
            text_info, image_info = extract_info_from_image_raw(image)
            
            # 2. VSM (Embedding) の計算
            text_for_embedding = text_info.replace("\n", " ")
            if text_for_embedding:
                resp = client.embeddings.create(input=[text_for_embedding], model="text-embedding-3-small")
                vsm_vector = resp.data[0].embedding # list of float
            else:
                vsm_vector = []

            # 3. ID生成
            contentssection_id = f"{contents_id}_{page_id}_{page_id}"
            
            # 4. Neo4jへの書き込み (BookSection)
            session.run(query_create_section,
                        contentssection_id=contentssection_id,
                        contents_id=contents_id,
                        page_start=page_id,
                        page_end=page_id,
                        contents=text_info,
                        images=image_info,
                        vsm=vsm_vector)
            
            print(f"  - Page {page_id} BookSection登録完了 (ID: {contentssection_id}, VSM格納済)")

            # 5. 単元推定と紐付け処理
            # 計算済みのvsm_vectorを渡して、再計算を防止する
            print(f"    - 単元推定を実行中...")
            estimator.process_page(text_info, contentssection_id, pre_calculated_vsm=vsm_vector)

    print("全ての処理が完了しました。")

except Exception as e:
    print(f"エラーが発生しました: {e}")
finally:
    # リソースの解放
    if 'driver' in locals():
        driver.close()
    if 'estimator' in locals():
        estimator.close()