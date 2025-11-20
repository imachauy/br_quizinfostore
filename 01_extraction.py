import os
from pathlib import Path
from pdf2image import convert_from_path
from openai import OpenAI
import base64
import csv
import datetime

# 1. 現在の日付と時刻を取得
now = datetime.datetime.now()
date_str = now.strftime('%y%m%d')

########################## settings ################################
DATE = date_str
PDF_PATH = "./test_pdf"
IMAGE_PATH = './image_file'

INPUT_PDF = "" # pdf_file
INPUT_CONTENTS_ID = "1001" # contents_id
INPUT_PAGE = "" # page

OUTPUT_FILE_1 = DATE + "extract_result.csv" # local_file
OUTPUT_FILE_2 = DATE + "label_result.csv" # local_file

# API
client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
models = ["gpt-3.5-turbo", "gpt-4-turbo", "gpt-4o", "gpt-4o-mini", "o1-preview", "o4-mini", "gpt-4.5-preview-2025-02-27", "gpt-5"]
modelnum = 7

# poppler/binを環境変数PATHに追加する
poppler_dir = Path(__file__).parent.absolute() / "poppler/bin"
os.environ["PATH"] += os.pathsep + str(poppler_dir)

# Function to encode the image
def encode_image(image_path):
  with open(image_path, "rb") as image_file:
    return base64.b64encode(image_file.read()).decode('utf-8')

def extract_info_from_image_raw(url, contents_id, page_no):
    result = []
    # Getting the base64 string
    base64_image = encode_image(url)
    for i in range(2):
        if i == 0:
            query = '''
            あなたの仕事は画像に含まれている文章を抽出してテキストで出力することです。
            以下の画像には数学の問題・解答が書かれています。この画像に載っているテキストを出力してください。
            - 解答の過程は、書いてある文字を出力すること。
            - 数式はmathjax形式を使って出力すること。数学記号はmathjaxで用いられている記号の表記を使うこと。
            - 分数の部分を明確に書くこと。例えば、\\frac14 ではなく、 \\frac{}{}{} と書く。 \\frac12x^2 ではなく、 \\frac{}{}{}x^2 と書く。
            - markdownは必要ありません。
            - 書いてある文字がすべて抽出できない場合は、抽出できた文字のみを出力すること。
            - 画像に含まれるテキストをそのまま出力することができない場合は、なぜできないのか説明してください。
            '''.format(r"{1", r"}{4", r"}", r"{1", r"}{2", r"}")
        else:
            query = '''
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
        completion = client.chat.completions.create(
          model="o4-mini",
          messages=[
            {
              "role": "user",
              "content": [
                {
                  "type": "text",
                  "text": query,
                },
                {
                  "type": "image_url",
                  "image_url": {
                    "url":  f"data:image/jpeg;base64,{base64_image}"
                  },
                },
              ],
            }
          ],
        )
        ans = completion.choices[0].message.content
        if i == 0:
            result.append(contents_id)
            result.append(page_no)
            result.append(ans)
            result.append(ans.replace("\n","\\\\").replace("\\", "\\\\"))
        else:
            result.append(ans)
            result.append(ans.replace("\n","\\\\").replace("\\", "\\\\"))
    with open(OUTPUT_FILE_1, "a") as f:
        writer = csv.writer(f)
        writer.writerow(result)
    return

for filename in os.listdir(IMAGE_PATH):
    file_path = os.path.join(IMAGE_PATH, filename)
    if os.path.isfile(file_path):  # ファイルかどうか確認
        os.remove(file_path)

with open(OUTPUT_FILE_1, "w") as f:
        writer = csv.writer(f)
        writer.writerow(["contents_id", "page_no", "extracted_text","extracted_text_spaceomitted","figure_description","figure_description_spaceomitted"])

# PDFファイルリスト
pdf_folder = Path(PDF_PATH)
pdf_paths = list(pdf_folder.glob('*.pdf'))

# PDFファイルのパス
for i in range(len(pdf_paths)):
    pdf_path = pdf_paths[i]

    # PDF -> Image に変換（450dpi）
    pages = convert_from_path(str(pdf_path), 450)

    # 画像ファイルを１ページずつ保存
    image_dir = Path("./image_file")
    for i, page in enumerate(pages):
        file_name = pdf_path.stem + "_{:04d}".format(i + 1) + ".jpeg"
        image_path = image_dir / file_name
        # JPEGで保存
        page.save(str(image_path), "JPEG")

# pdf_file フォルダのパス
img_folder = "./image_file"

# テキストを画像から抽出
for img_file in sorted(os.listdir(img_folder)):
    if img_file.endswith(".jpeg"):  # .jpegで終わるファイルのみ対象
        img_path = os.path.join(img_folder, img_file)
        page_no = img_file.replace(".jpeg", "")[-4:]
        extract_info_from_image_raw(img_path, INPUT_CONTENTS_ID, page_no)