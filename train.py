import pandas as pd
import lightgbm as lgb
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score

# ======================
# 读取数据
# ======================

users = pd.read_csv(
    "data/ml-1m/users.dat",
    sep="::",
    engine="python",
    names=["user_id", "gender", "age", "occupation", "zip"],
)

movies = pd.read_csv(
    "data/ml-1m/movies.dat",
    sep="::",
    engine="python",
    encoding="latin1",
    names=["movie_id", "title", "genres"],
)

ratings = pd.read_csv(
    "data/ml-1m/ratings.dat",
    sep="::",
    engine="python",
    names=["user_id", "movie_id", "rating", "timestamp"],
)

print("users:", len(users))
print("movies:", len(movies))
print("ratings:", len(ratings))

# ======================
# 构造标签
# rating >= 4 => 喜欢
# rating <= 3 => 不喜欢
# ======================

ratings["label"] = (ratings["rating"] >= 4).astype(int)

# ======================
# 合并表
# ======================

df = ratings.merge(users, on="user_id")
df = df.merge(movies, on="movie_id")

print("merged:", len(df))

# ======================
# 简化电影类型
# 只取第一个 genre
# ======================

df["genre"] = df["genres"].str.split("|").str[0]

# ======================
# 类别编码
# ======================

df["gender"] = df["gender"].astype("category").cat.codes
df["genre"] = df["genre"].astype("category").cat.codes

# ======================
# 特征
# ======================

features = [
    "gender",
    "age",
    "occupation",
    "genre",
]

X = df[features]
y = df["label"]

# ======================
# 切分训练集
# ======================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
)

# ======================
# LightGBM Dataset
# ======================

train_data = lgb.Dataset(X_train, label=y_train)

# ======================
# 参数
# ======================

params = {
    "objective": "binary",
    "metric": "auc",
    "learning_rate": 0.05,
    "num_leaves": 31,
    "verbose": -1,
}

# ======================
# 训练
# ======================

model = lgb.train(
    params,
    train_data,
    num_boost_round=100,
)

# ======================
# 评估
# ======================

pred = model.predict(X_test)

auc = roc_auc_score(y_test, pred)

print(f"AUC = {auc:.4f}")

# ======================
# 保存模型
# ======================

model.save_model("model.txt")

print("saved => model.txt")