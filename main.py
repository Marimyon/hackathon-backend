from contextlib import asynccontextmanager
import hashlib
import os
import re
from typing import List, Optional

import numpy as np
import pymysql
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from pymysql.cursors import DictCursor
from sklearn.cluster import KMeans
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler

CATEGORIES = ["家電", "ファッション", "本・雑誌", "その他"]
CONDITIONS = ["新品・未使用", "目立った傷や汚れなし", "やや傷や汚れあり"]


def get_db():
  user = os.environ["MYSQL_USER"]
  password = os.environ["MYSQL_PWD"]
  host = os.environ["MYSQL_HOST"]
  database = os.environ["MYSQL_DATABASE"]

  common_kwargs = {
      "user": user,
      "password": password,
      "database": database,
      "charset": "utf8mb4",
      "cursorclass": DictCursor,
      "autocommit": False,
  }

  m = re.fullmatch(r"unix\((.+)\)", host.strip())
  if m:
    return pymysql.connect(unix_socket=m.group(1), **common_kwargs)

  return pymysql.connect(host=host, port=3306, **common_kwargs)


def hash_password(password: str, salt: Optional[str] = None) -> str:
  salt_hex = salt or os.urandom(16).hex()
  digest_hex = hashlib.pbkdf2_hmac(
      "sha256",
      password.encode("utf-8"),
      salt_hex.encode("utf-8"),
      100_000,
  ).hex()
  return f"{salt_hex}${digest_hex}"


def verify_password(password: str, stored_hash: str) -> bool:
  try:
    salt_hex, expected_hex = stored_hash.split("$", 1)
  except ValueError:
    return False
  actual_hex = hashlib.pbkdf2_hmac(
      "sha256",
      password.encode("utf-8"),
      salt_hex.encode("utf-8"),
      100_000,
  ).hex()
  return hashlib.compare_digest(actual_hex, expected_hex)


def encode_item_for_clustering(item: dict) -> List[float]:
  cat_str = item.get("category") or "その他"
  cond_str = item.get("condition") or item.get("condition_name") or "目立った傷や汚れなし"
  price_val = max(int(item.get("price") or 1), 1)
  log_price = float(np.log1p(price_val))

  cat_one_hot = [1.0 if c == cat_str else 0.0 for c in CATEGORIES]
  cond_idx = (
      float(CONDITIONS.index(cond_str)) if cond_str in CONDITIONS else 1.0
  )
  return [log_price, cond_idx] + cat_one_hot


def encode_item_for_pair(item: dict) -> List[float]:
  cat_str = item.get("category") or "その他"
  cond_str = item.get("condition") or item.get("condition_name") or "目立った傷や汚れなし"
  price_val = max(int(item.get("price") or 1), 1)
  log_price = float(np.log1p(price_val))
  cat_idx = float(CATEGORIES.index(cat_str)) if cat_str in CATEGORIES else 3.0
  cond_idx = (
      float(CONDITIONS.index(cond_str)) if cond_str in CONDITIONS else 1.0
  )
  cluster_val = float(item.get("cluster_id") or 0)
  return [log_price, cat_idx, cond_idx, cluster_val]


# --- 教師なし学習：KMeansによる商品クラスタリング ---
def compute_clusters(items: List[dict]) -> dict[int, int]:
  if not items:
    return {}
  if len(items) < 2:
    return {int(it["id"]): 0 for it in items}

  raw_X = np.array(
      [encode_item_for_clustering(it) for it in items], dtype=float
  )
  scaled_X = StandardScaler().fit_transform(raw_X)
  n_clusters = min(3, len(items))
  model = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
  labels = model.fit_predict(scaled_X)
  return {int(it["id"]): int(label) for it, label in zip(items, labels)}


# --- 教師あり学習：RandomForestによる関連商品予測 ---
def predict_related_items(
    target_item: dict,
    candidates: List[dict],
    all_items: List[dict],
    orders: List[dict],
) -> List[dict]:
  if not candidates:
    return []

  user_purchases: dict[int, List[int]] = {}
  for o in orders:
    user_purchases.setdefault(int(o["user_id"]), []).append(int(o["item_id"]))

  purchased_pairs = set()
  for bought_ids in user_purchases.values():
    for i in range(len(bought_ids)):
      for j in range(len(bought_ids)):
        if i != j:
          purchased_pairs.add((bought_ids[i], bought_ids[j]))

  X_train = []
  y_train = []
  for a in all_items:
    for b in all_items:
      if int(a["id"]) == int(b["id"]):
        continue
      same_cat = 1.0 if a.get("category") == b.get("category") else 0.0
      same_cluster = (
          1.0 if int(a.get("cluster_id") or 0) == int(b.get("cluster_id") or 0) else 0.0
      )
      in_orders = (
          1.0 if (int(a["id"]), int(b["id"])) in purchased_pairs else 0.0
      )
      feat = encode_item_for_pair(a) + encode_item_for_pair(b) + [same_cat, same_cluster]
      label = 1 if (in_orders or (same_cat and same_cluster)) else 0
      X_train.append(feat)
      y_train.append(label)

  if len(set(y_train)) < 2:
    sorted_cands = sorted(
        candidates,
        key=lambda c: (
            0 if c.get("category") == target_item.get("category") else 1,
            abs(int(c["price"]) - int(target_item["price"])),
        ),
    )[:3]
    return [{**c, "score": 0.5} for c in sorted_cands]

  clf = RandomForestClassifier(n_estimators=50, random_state=42)
  clf.fit(np.array(X_train, dtype=float), np.array(y_train, dtype=int))

  X_test = []
  for c in candidates:
    same_cat = (
        1.0 if target_item.get("category") == c.get("category") else 0.0
    )
    same_cluster = (
        1.0
        if int(target_item.get("cluster_id") or 0)
        == int(c.get("cluster_id") or 0)
        else 0.0
    )
    X_test.append(
        encode_item_for_pair(target_item)
        + encode_item_for_pair(c)
        + [same_cat, same_cluster]
    )

  probs = clf.predict_proba(np.array(X_test, dtype=float))[:, 1]

  scored = []
  for c, p in zip(candidates, probs):
    scored.append({**c, "score": round(float(p), 3)})

  scored.sort(key=lambda x: x["score"], reverse=True)
  return scored[:3]


def init_db() -> None:
  conn = get_db()
  try:
    with conn.cursor() as cur:
      cur.execute("""
                CREATE TABLE IF NOT EXISTS `USER` (
                    id INT AUTO_INCREMENT PRIMARY KEY,
                    email VARCHAR(255) UNIQUE NOT NULL,
                    password VARCHAR(255) NOT NULL
                );
                """)
      cur.execute("""
                CREATE TABLE IF NOT EXISTS `items` (
                    id INT AUTO_INCREMENT PRIMARY KEY,
                    title VARCHAR(255) NOT NULL,
                    category VARCHAR(255) NOT NULL,
                    condition_name VARCHAR(255) DEFAULT '目立った傷や汚れなし',
                    price INT NOT NULL,
                    description TEXT,
                    imageUrl VARCHAR(512),
                    cluster_id INT DEFAULT 0,
                    sold BOOLEAN DEFAULT FALSE
                );
                """)
      cur.execute("""
                CREATE TABLE IF NOT EXISTS `orders` (
                    id INT AUTO_INCREMENT PRIMARY KEY,
                    user_id INT NOT NULL,
                    item_id INT NOT NULL,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                );
                """)

      cur.execute("SELECT COUNT(*) AS cnt FROM `items`")
      if cur.fetchone()["cnt"] == 0:
        samples = [
            (
                "ノイズキャンセリング ヘッドホン 黒",
                "家電",
                "目立った傷や汚れなし",
                9800,
                "通勤用に数回使用したワイヤレスヘッドホンです。",
                "https://placehold.co/400x400/png?text=Headphones",
            ),
            (
                "デニムジャケット オーバーサイズ M",
                "ファッション",
                "やや傷や汚れあり",
                3400,
                "春先にぴったりの定番デニムジャケット。",
                "https://placehold.co/400x400/png?text=Jacket",
            ),
            (
                "UIデザイン入門 書籍セット",
                "本・雑誌",
                "新品・未使用",
                2200,
                "基礎から学べるUI/UXデザイン書籍2冊セット。",
                "https://placehold.co/400x400/png?text=Books",
            ),
        ]
        cur.executemany(
            """
                    INSERT INTO `items` (title, category, condition_name, price, description, imageUrl)
                    VALUES (%s, %s, %s, %s, %s, %s)
                    """,
            samples,
        )
        cur.execute("SELECT * FROM `items`")
        clusters = compute_clusters(cur.fetchall())
        for iid, cid in clusters.items():
          cur.execute(
              "UPDATE `items` SET cluster_id = %s WHERE id = %s", (cid, iid)
          )

    conn.commit()
  finally:
    conn.close()


@asynccontextmanager
async def lifespan(app: FastAPI):
  init_db()
  yield


app = FastAPI(title="Flea ML API", lifespan=lifespan)

allowed_origins_env = os.environ.get("CORS_ORIGINS", "*")
allowed_origins = (
    ["*"]
    if allowed_origins_env.strip() == "*"
    else [o.strip() for o in allowed_origins_env.split(",") if o.strip()]
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=allowed_origins,
    allow_credentials=allowed_origins != ["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


class AuthIn(BaseModel):
  email: str
  password: str


class ItemIn(BaseModel):
  title: str
  category: str
  condition: str = "目立った傷や汚れなし"
  price: int
  description: str = ""


class OrderIn(BaseModel):
  user_id: int
  item_id: int


def format_item(row: dict) -> dict:
  cat = row["category"]
  return {
      "id": str(row["id"]),
      "title": row["title"],
      "category": cat,
      "condition": row.get("condition_name") or "目立った傷や汚れなし",
      "price": int(row["price"]),
      "description": row.get("description") or "",
      "imageUrl": row.get("imageUrl")
      or f"https://placehold.co/400x400/png?text={cat}",
      "cluster_id": int(row.get("cluster_id") or 0),
      "sold": bool(row.get("sold")),
  }


@app.post("/register")
def register(data: AuthIn):
  email_clean = data.email.strip().lower()
  if not email_clean or not data.password:
    raise HTTPException(
        status_code=400, detail="メールアドレスとパスワードを入力してください"
    )

  pw_hash = hash_password(data.password)
  conn = get_db()
  try:
    with conn.cursor() as cur:
      try:
        cur.execute(
            "INSERT INTO `USER` (email, password) VALUES (%s, %s)",
            (email_clean, pw_hash),
        )
        new_id = cur.lastrowid
        conn.commit()
        cur.execute("SELECT id, email FROM `USER` WHERE id = %s", (new_id,))
        return cur.fetchone()
      except Exception:
        conn.rollback()
        raise HTTPException(
            status_code=400, detail="登録済みまたは不正な入力です"
        )
  finally:
    conn.close()


@app.post("/login")
def login(data: AuthIn):
  email_clean = data.email.strip().lower()
  conn = get_db()
  try:
    with conn.cursor() as cur:
      cur.execute(
          "SELECT id, email, password FROM `USER` WHERE email = %s",
          (email_clean,),
      )
      u = cur.fetchone()
      if not u or not verify_password(data.password, u["password"]):
        raise HTTPException(status_code=401, detail="認証に失敗しました")
      return {"id": u["id"], "email": u["email"]}
  finally:
    conn.close()


@app.get("/items")
def list_items():
  conn = get_db()
  try:
    with conn.cursor() as cur:
      cur.execute("SELECT * FROM `items` ORDER BY id DESC")
      return [format_item(r) for r in cur.fetchall()]
  finally:
    conn.close()


@app.post("/items")
def create_item(data: ItemIn):
  title_clean = data.title.strip()
  if not title_clean:
    raise HTTPException(status_code=400, detail="商品名を入力してください")
  if data.price <= 0:
    raise HTTPException(
        status_code=400, detail="価格は1円以上で入力してください"
    )

  cat = data.category if data.category in CATEGORIES else "その他"
  cond = data.condition if data.condition in CONDITIONS else "目立った傷や汚れなし"
  img_url = f"https://placehold.co/400x400/png?text={cat}"

  conn = get_db()
  try:
    with conn.cursor() as cur:
      cur.execute(
          """
                INSERT INTO `items` (title, category, condition_name, price, description, imageUrl)
                VALUES (%s, %s, %s, %s, %s, %s)
                """,
          (
              title_clean,
              cat,
              cond,
              data.price,
              data.description.strip(),
              img_url,
          ),
      )
      new_id = cur.lastrowid

      cur.execute("SELECT * FROM `items`")
      all_rows = cur.fetchall()
      clusters = compute_clusters(all_rows)
      for iid, cid in clusters.items():
        cur.execute(
            "UPDATE `items` SET cluster_id = %s WHERE id = %s", (cid, iid)
        )

      conn.commit()
      cur.execute("SELECT * FROM `items` WHERE id = %s", (new_id,))
      return format_item(cur.fetchone())
  finally:
    conn.close()


@app.get("/items/{item_id}/recommendations")
def recommendations(item_id: int):
  conn = get_db()
  try:
    with conn.cursor() as cur:
      cur.execute("SELECT * FROM `items` WHERE id = %s", (item_id,))
      target_row = cur.fetchone()
      if not target_row:
        raise HTTPException(status_code=404, detail="商品が見つかりません")

      cur.execute(
          "SELECT * FROM `items` WHERE id != %s AND sold = FALSE", (item_id,)
      )
      cand_rows = cur.fetchall()

      cur.execute("SELECT * FROM `items`")
      all_rows = cur.fetchall()

      cur.execute("SELECT user_id, item_id FROM `orders`")
      orders = cur.fetchall()
  finally:
    conn.close()

  target = format_item(target_row)
  candidates = [format_item(r) for r in cand_rows]
  all_items = [format_item(r) for r in all_rows]
  return predict_related_items(target, candidates, all_items, orders)


@app.post("/orders")
def buy_item(data: OrderIn):
  conn = get_db()
  try:
    with conn.cursor() as cur:
      cur.execute("SELECT id FROM `USER` WHERE id = %s", (data.user_id,))
      if not cur.fetchone():
        raise HTTPException(status_code=404, detail="ユーザーが見つかりません")

      cur.execute(
          "SELECT * FROM `items` WHERE id = %s FOR UPDATE", (data.item_id,)
      )
      item_row = cur.fetchone()
      if not item_row:
        raise HTTPException(status_code=404, detail="商品が見つかりません")
      if item_row["sold"]:
        raise HTTPException(status_code=400, detail="この商品は売り切れです")

      cur.execute(
          "UPDATE `items` SET sold = TRUE WHERE id = %s", (data.item_id,)
      )
      cur.execute(
          "INSERT INTO `orders` (user_id, item_id) VALUES (%s, %s)",
          (data.user_id, data.item_id),
      )
      order_id = cur.lastrowid
      conn.commit()

      cur.execute("SELECT * FROM `orders` WHERE id = %s", (order_id,))
      order_row = cur.fetchone()
      cur.execute("SELECT * FROM `items` WHERE id = %s", (data.item_id,))
      updated_item = format_item(cur.fetchone())

      return {
          "message": "購入が完了しました",
          "order": order_row,
          "item": updated_item,
      }
  except Exception:
    conn.rollback()
    raise
  finally:
    conn.close()