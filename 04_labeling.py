### メイン単元をつけた後、その中からサブ単元をつける
import csv
import numpy as np
import ast
from collections import defaultdict
from statistics import median


def cosine_similarity(a, b):
    # a, b: shape=(1, n)
    return np.dot(a, b.T) / (np.linalg.norm(a) * np.linalg.norm(b))

def filter_selected_units_by_grade(selected_units, reference_csv_path, target_grade):
    # 1. gradeに該当するmain_unitsの一覧を取得
    valid_main_units = set()
    with open(reference_csv_path, encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            if 'grades' in row and str(row['grades']) == str(target_grade):
                if 'main_units' in row:
                    valid_main_units.add(row['main_units'])
    # 2. selected_unitsのうちmain_unitが該当するものだけ抽出
    filtered_selected_units = [(unit, score) for unit, score in selected_units if unit in valid_main_units]
    return filtered_selected_units

def top_similar_rows(target, reference_csv_path, selected_units=[], main_units=None, top_n=10):
    if isinstance(target['vsm'], str):
        vsm1 = np.array(ast.literal_eval(target['vsm'])).reshape(1, -1)
    else:
        vsm1 = np.array(target['vsm']).reshape(1, -1)

    use_grade = 'grades' in target
    target_grade = str(target['grades']) if use_grade else None

    unit_only_list=[]
    
    # main_unitのみキーワード抽出
    if main_units==None:
        if selected_units:
            if target_grade:
                print("selected_units")
                print(selected_units)
                filtered_selected_units = filter_selected_units_by_grade(selected_units, reference_csv_path, target_grade)
                if filtered_selected_units:
                    # 最大スコアを取得
                    max_score = filtered_selected_units[0][1]
                    # 最大スコアのalpha倍より大きいものだけ正規化して残す
                    alpha = 0.75
                    filtered_selected_units = [
                        (unit, score / max_score) for unit, score in filtered_selected_units
                        if score > (max_score * alpha)
                    ]
                    print("filtered_selected_units")
                    print(filtered_selected_units)
            else:
                filtered_selected_units = selected_units
            unit_only_list = [unit for unit, _ in filtered_selected_units]
    
    rows = []
    similarities = []

    with open(reference_csv_path, encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            # main_unitsの値が指定されている場合のみmain_unitsで絞り、sub_unitsもチェック
            if main_units is not None:
                if 'main_units' not in row or row['main_units'] != main_units:
                    continue
                # sub_unitsが"章末問題"または""の行は除外
                if 'sub_units' in row and (row['sub_units'] == "章末問題" or row['sub_units'] == ""):
                    continue
            # main_unitsがNoneの場合はmain_unitsについての制限を行う
            else:
                if selected_units and filtered_selected_units:
                    if 'main_units' not in row or row['main_units'] not in unit_only_list:
                        continue

            if use_grade:
                if 'grades' not in row:
                    continue
                if str(row['grades']) != target_grade:
                    continue
            try:
                vsm2 = np.array(ast.literal_eval(row["vsm"])).reshape(1, -1)
                sim = cosine_similarity(vsm1, vsm2)[0][0]
                row_copy = row.copy()
                if 'vsm' in row_copy:
                    del row_copy['vsm']
                row_copy["similarity"] = sim
                rows.append(row_copy)
                similarities.append(sim)
            except Exception as e:
                continue

    sorted_indices = np.argsort(similarities)[::-1][:top_n]
    result = [rows[idx] for idx in sorted_indices]
    return result

def similarity_median_by_main_units_top3_sorted(rows):
    """
    rows: [{'main_units': ..., 'similarity': ...}, ...] のリスト
    return: [(main_units, similarity_median_top3), ...] のリスト（median_top3の降順ソート。最大値の半分以下は除外）
    """
    main_unit_values = defaultdict(list)
    for row in rows:
        main_unit = row['main_units']
        sim = float(row['similarity'])
        main_unit_values[main_unit].append(sim)

    # 各main_unitごとに上位3つの中央値を計算
    median_main_units = []
    for k, vlist in main_unit_values.items():
        if vlist:
            # similarityが大きい順にソートして上位3つ
            top3 = sorted(vlist, reverse=True)[:3]
            med = median(top3)
            median_main_units.append((k, med))

    # ソートしてリスト化
    sorted_main_units = sorted(median_main_units, key=lambda x: x[1], reverse=True)

    # 最大値の95%以下のものは除外
    if sorted_main_units:
        max_median = sorted_main_units[0][1]
        threshold = max_median * 0.95
        filtered_main_units = [(k, v) for k, v in sorted_main_units if v > threshold]
    else:
        filtered_main_units = []

    return filtered_main_units

def similarity_median_by_sub_units_sorted(rows, main_units_value, unit_cnt):
    sub_unit_values = defaultdict(list)
    for row in rows:
        if row.get('main_units') == main_units_value:
            sub_unit = row.get('sub_units', '')
            sim = float(row['similarity'])
            sub_unit_values[sub_unit].append(sim)

    # 中央値リストを作成
    sub_unit_medians = []
    for k, vlist in sub_unit_values.items():
        if vlist:
            med = median(vlist)
            sub_unit_medians.append((k, med))

    # 中央値降順でソート
    sorted_sub_units = sorted(sub_unit_medians, key=lambda x: x[1], reverse=True)

    if int(unit_cnt) == 1:
        # 最大値の95%以下のものは除外
        if sorted_sub_units:
            max_median = sorted_sub_units[0][1]
            threshold = max_median * 0.95
            filtered_sub_units = [(k, v) for k, v in sorted_sub_units if v > threshold]
        else:
            filtered_sub_units = []
        return filtered_sub_units
    else:
        # 最大値のみ返す
        return sorted_sub_units[:1]

def all_subsub_similarity(target, reference_csv_path, main_unit, sub_unit):
    """
    target: 検索元のrow
    reference_csv_path: csvファイルパス
    main_unit, sub_unit: 指定値
    return: [{"subsub_units": subsub_unit, "similarity": sim, "id": id, ...}, ...]
            ただしsubsub_unit==""のものは含めない
    """
    result = []
    if isinstance(target['vsm'], str):
        vsm1 = np.array(ast.literal_eval(target['vsm'])).reshape(1, -1)
    else:
        vsm1 = np.array(target['vsm']).reshape(1, -1)

    with open(reference_csv_path, encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            if row.get("main_units") == main_unit and row.get("sub_units") == sub_unit:
                subsub = row.get("subsub_units", "")
                if subsub == "":
                    continue  # 空文字は含めない
                try:
                    vsm2 = np.array(ast.literal_eval(row["vsm"])).reshape(1, -1)
                    sim = cosine_similarity(vsm1, vsm2)[0][0]
                    result.append({"subsub_units": subsub, "similarity": sim, "id": row.get("id", "")})
                except Exception:
                    continue
    return result

def filter_similarity_subsub_units_from_ranks(subsub_ranks, main_unit, sub_unit, subunit_cnt):
    """
    subsub_ranks: [{'subsub_units': ..., 'similarity': ...}, ...] のリスト
    main_unit, sub_unit: 現在探索しているユニット名（実際の計算では未使用）
    subunit_cnt: int
    return: [(subsub_unit, similarity_median), ...]（降順）
    """

    value_dict = defaultdict(list)

    for row in subsub_ranks:
        subsub = row.get("subsub_units", "")
        sim = float(row.get("similarity", 0))
        if subsub == "":
            continue
        value_dict[subsub].append(sim)

    # 中央値を計算
    median_items = []
    for k in value_dict:
        med = median(value_dict[k])
        median_items.append((k, med))
    median_items = sorted(median_items, key=lambda x: x[1], reverse=True)

    if subunit_cnt == 1:
        if len(median_items) == 1:
            return median_items
        else:
            return median_items[:2]
        # 下記は今は使われない（コメントアウトしておきます）
        # if median_items:
        #     max_med = median_items[0][1]
        #     threshold = max_med / 2
        #     filtered = [(k, v) for k, v in median_items if v > threshold]
        # else:
        #     filtered = []
        # return filtered
    else:
        # 最大値のみ返す
        return median_items[:1]

def summarize_top3(summary_items):
    """
    summary_items: [(main_unit, sub_unit, subsub_unit, similarity), ...]
    similarityが大きい順にソートし、
    最大値の95%以下を除外し、上から3つ返す

    return: [(main_unit, sub_unit, subsub_unit, similarity), ...]（最大3件）
    """
    # 1. similarity降順ソート
    summary_items_sorted = sorted(summary_items, key=lambda x: x[3], reverse=True)

    if not summary_items_sorted:
        return []

    # 2. 最大値の95%以下は除外
    max_similarity = summary_items_sorted[0][3]
    threshold = max_similarity * 0.95
    filtered = [item for item in summary_items_sorted if item[3] > threshold]

    # 3. 上から3件だけ返す
    return filtered[:3]

# 使用例
reference_csv_path = "2025_textbook.csv"
exercisebook_csv = "2025_exercisebook_.csv"
output_txt = "output.txt"
keyword_csv = "exercisebook_keyword.csv"
merged_csv = "merged_exercisebook.csv"

# 1. まずkeyword側をid→row辞書にする
id_to_kwrow = {}
with open(keyword_csv, encoding="utf-8") as f:
    reader = csv.DictReader(f)
    for row in reader:
        id_to_kwrow[row["id"]] = row

# 2. exercisebook側を読み込みつつ、idでマージ
with open(exercisebook_csv, encoding="utf-8") as f_in, \
     open(merged_csv, "w", encoding="utf-8-sig", newline="") as f_out:
    reader = csv.DictReader(f_in)
    # ヘッダーをまとめる
    header1 = reader.fieldnames  # id, vsm, grades
    # id_to_kwrowの最初の行からheader2を取得（extracted_text, keyword）
    for v in id_to_kwrow.values():
        header2 = [k for k in v.keys() if k != "id"]
        break
    merged_fieldnames = header1 + header2

    writer = csv.DictWriter(f_out, fieldnames=merged_fieldnames)
    writer.writeheader()

    for row in reader:
        id_ = row["id"]
        merged_row = dict(row)
        if id_ in id_to_kwrow:
            for k in header2:
                merged_row[k] = id_to_kwrow[id_][k]
        else:
            # 無い場合は空欄
            for k in header2:
                merged_row[k] = ""
        writer.writerow(merged_row)

with open("output.txt", "w", encoding="utf-8") as out:
    out.write("")

# ------ TF-IDFスコア表の読み込み ------
tfidf_result_csv = "tfidf_result.csv"  # ここを必要なファイル名に
unit_list = []
keyword_list = []
tfidf_matrix = []

# 1. tfidf_result.csv読み込み
with open(tfidf_result_csv, encoding='utf-8-sig') as f:
    reader = csv.reader(f)
    header = next(reader)
    keyword_list = header[2:]
    for row in reader:
        unit_list.append(row[0])
        tfidf_matrix.append([float(x) for x in row[2:]])
tfidf_matrix = np.array(tfidf_matrix)
keyword_to_index = {kw: i for i, kw in enumerate(keyword_list)}

# まとめたタグの保存用（例: {id: ["mainunit_subunit_subsubunit", ...], ...}）
row_tags = {}
tag_dict = {}

with open(merged_csv, encoding="utf-8") as f:
    reader = csv.DictReader(f)
    reader.fieldnames = [h.replace('\ufeff', '') for h in reader.fieldnames]
    for row in reader:
        summary_items = []
        with open(output_txt, "a", encoding="utf-8") as out:
            row = {k.replace('\ufeff', ''): v for k, v in row.items()}
            out.write("#########{}#########\n".format(str(row["id"])))

            # --- 1. キーワードベース推定 ---
            kws = [kw.strip() for kw in row.get("keyword", "").split(',') if kw.strip()]
            indices = [keyword_to_index[kw] for kw in kws if kw in keyword_to_index]

            main_units_candidate = []
            main_units_candidate_units = set()

            if indices:
                scores = tfidf_matrix[:, indices].sum(axis=1)
                main_units_candidate = [
                    (unit, score) for unit, score in zip(unit_list, scores) if score > 0.0
                ]

                main_units_candidate.sort(key=lambda x: x[1], reverse=True)
                for unit, score in main_units_candidate:
                    out.write(f"predicted_main_unit: {unit} (score: {score:.6f})\n")
                out.write("\n")
            else:
                main_units_candidate = []
                out.write("【keywordベース推定不可 → top_similar_rows fallback】\n")

            # --- 2. top_similar_rowsでフォールバック ---
            top10 = top_similar_rows(row, reference_csv_path, selected_units=main_units_candidate, top_n=10)
            main_units_sorted = similarity_median_by_main_units_top3_sorted(top10)

            # main_units_candidate_unitsに含まれるものだけ抜き出す
            filtered_main_units_list = [
                (unit, score) for (unit, score) in main_units_sorted if unit in main_units_candidate_units
            ]

            out.write("----- MAIN -----\n")
            if filtered_main_units_list:
                out.write("【some filtered】\n")
                main_units_sorted = filtered_main_units_list
                for unit, score in filtered_main_units_list:
                    out.write(f"main_units: {unit}, similarity_sum: {score:.6f}\n")
            else:
                out.write("【none filtered】\n")
                for unit, score in main_units_sorted:
                    out.write(f"main_units: {unit}, similarity_sum: {score:.6f}\n")
            out.write("\n")

            # 3. sub_unitsごとにsimilarityの和
            unit_cnt = 0
            subunit_cnt = 0
            for main_unit, sim_sum in main_units_sorted:
                unit_cnt += 1
                # --- main_unitごとに再検索top10（コメントアウト例）---
                # out.write(f"===== main_units: {main_unit} の再検索top10 =====\n")
                refined_top10 = top_similar_rows(row, reference_csv_path, main_units=main_unit, top_n=10)
                # --- refined_top10の出力（不要ならコメントアウト）---
                # for i, trow in enumerate(refined_top10, 1):
                #     out.write(f"{i}: ")
                #     out.write(", ".join([f"{k}: {trow[k]}" for k in trow]))
                #     out.write("\n")
                # out.write("\n")

                sub_units_sorted = similarity_median_by_sub_units_sorted(refined_top10, main_unit, unit_cnt)
                out.write(f"---- {main_unit} - SUB ----\n")
                for sub_unit, sub_sim_sum in sub_units_sorted:
                    subunit_cnt += 1
                    out.write(f"  sub_unit: {sub_unit}, similarity_sum: {sub_sim_sum:.6f}\n")

                    # subsub_unit
                    subsub_ranks = all_subsub_similarity(row, reference_csv_path, main_unit, sub_unit)
                    if subsub_ranks:
                        out.write(f"    ---- {sub_unit} - SUBSUB ----\n")
                        subsub_ranks = sorted(subsub_ranks, key=lambda x: x["similarity"], reverse=True)
                        subsub_units_sorted = filter_similarity_subsub_units_from_ranks(
                            subsub_ranks, main_unit, sub_unit, unit_cnt*subunit_cnt)
                        for subsub_unit, subsub_sim_sum in subsub_units_sorted:
                            out.write(f"      subsub_unit: {subsub_unit}, similarity_sum: {subsub_sim_sum:.6f}\n")
                            # まとめリストにも追加
                            summary_items.append(
                                (main_unit, sub_unit, subsub_unit, subsub_sim_sum)
                            )
                            top3_summary = summarize_top3(summary_items)
                            if top3_summary:
                                main, sub, subsub, sim = top3_summary[0]  # ← 1件だけ取り出す
                                tag_dict[row["id"]] = {
                                    "main_units": main,
                                    "sub_units": sub,
                                    "subsub_units": subsub
                                }
                            else:
                                tag_dict[row["id"]] = {
                                    "main_units": "",
                                    "sub_units": "",
                                    "subsub_units": ""
                                }
                            
                    else:
                        out.write(f"    ---- subsub_units該当なし ----\n")
                out.write("\n")

            # 最後にまとめを出力
            if top3_summary:
                out.write("---- 付与された単元 ----\n")
                for main, sub, subsub, sim in top3_summary:
                    out.write(f"{main}, {sub}, {subsub}: {sim:.6f}\n")
                out.write("\n")

with open("2025_exercisebook_.csv", encoding="utf-8") as fin, \
     open("2025_exercisebook_tagged.csv", "w", encoding="utf-8", newline='') as fout:
    reader = csv.DictReader(fin)
    new_fields = ["main_units", "sub_units", "subsub_units"]
    fieldnames = reader.fieldnames + [f for f in new_fields if f not in reader.fieldnames]
    writer = csv.DictWriter(fout, fieldnames=fieldnames)
    writer.writeheader()
    for row in reader:
        tags = tag_dict.get(row["id"], {"main_units": "", "sub_units": "", "subsub_units": ""})
        row["main_units"] = tags["main_units"]
        row["sub_units"] = tags["sub_units"]
        row["subsub_units"] = tags["subsub_units"]
        writer.writerow(row)