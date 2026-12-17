# Зайнуллин Тимур группа БИ252

import pandas as pd
import scipy.stats as stats
from scipy.stats import chi2_contingency, linregress

df = pd.read_csv("spain.csv", parse_dates=["Date"])

print(df.head().to_string())
print("Размер таблицы:", df.shape)
df.info()
print("Пропуски по столбцам:")
print(df.isna().sum())
print("Полные дубликаты:", df.duplicated().sum())
print("Повторы по дате и командам:", df.duplicated(["Date", "home", "visitor"]).sum())

df["total"] = df["hgoal"] + df["vgoal"]
df["result"] = "Ничья"
df.loc[df["hgoal"] > df["vgoal"], "result"] = "Победа хозяев"
df.loc[df["hgoal"] < df["vgoal"], "result"] = "Победа гостей"

numbers = df[["hgoal", "vgoal", "total"]]
categories = df[["home", "visitor", "HT", "FT", "tier", "round", "group", "result"]]
print("Количественные признаки:", numbers.columns.tolist())
print("Категориальные признаки:", categories.columns.tolist())
print("Временные признаки: Date, Season. Текстовый признак: notes")

stats = pd.DataFrame()
stats["Среднее"] = numbers.mean()
stats["Медиана"] = numbers.median()
stats["Мода"] = numbers.mode().iloc[0]
stats["Дисперсия"] = numbers.var()
stats["Стандартное отклонение"] = numbers.std()
stats["Размах"] = numbers.max() - numbers.min()
stats["Межквартильный размах"] = numbers.quantile(0.75) - numbers.quantile(0.25)
stats["Асимметрия"] = numbers.skew()
stats["Эксцесс"] = numbers.kurt()
print("\nОписательные характеристики")
print(stats.round(4).to_string())

frequency = pd.DataFrame()
frequency["Матчи"] = df["result"].value_counts()
frequency["Доля, %"] = df["result"].value_counts(normalize=True) * 100
print("\nЧастоты исходов матчей")
print(frequency.round(2))

goals = pd.DataFrame()
goals["Матчи"] = df["total"].value_counts().sort_index()
goals["Доля, %"] = df["total"].value_counts(normalize=True) * 100
print("\nЧастоты по числу голов за матч")
print(goals.round(3))

halves = df.dropna(subset=["HT"]).copy()
ht = halves["HT"].str.split("-", expand=True).astype(int)
halves["first"] = ht[0] + ht[1]
halves["second"] = halves["total"] - halves["first"]
halves["at_break"] = "Ничья"
halves.loc[ht[0] > ht[1], "at_break"] = "Ведут хозяева"
halves.loc[ht[0] < ht[1], "at_break"] = "Ведут гости"

table = pd.crosstab(halves["at_break"], halves["result"])
print("\nСчёт к перерыву и исход матча, число матчей:", len(halves))
print(table)
print("\nДоли исходов внутри каждой строки, %")
print((pd.crosstab(halves["at_break"], halves["result"], normalize="index") * 100).round(2))

chi2, p, dof, expected = chi2_contingency(table)
print("\nКритерий независимости положения к перерыву и исхода матча")
print("Хи-квадрат:", round(chi2, 3))
print("Степени свободы:", dof)
print(p, "p < 0.001")
print("При уровне значимости 0.05 отвергаем гипотезу о независимости, положение к перерыву и исход зависят")

x = halves["first"]
y = halves["second"]
print("\nКорреляции числа голов в первом и втором таймах")
print("Пирсон:", round(x.corr(y, method="pearson"), 5))
print("Спирмен:", round(x.corr(y, method="spearman"), 5))
print("Кендалл:", round(x.corr(y, method="kendall"), 5))

model = linregress(x, y)
predicted = model.intercept + model.slope * x
r2 = 1 - ((y - predicted) ** 2).sum() / ((y - y.mean()) ** 2).sum()
print("\nЛинейная регрессия")
print(f"Голы во втором тайме = {model.intercept:.5f} {model.slope:+.5f} * голы в первом тайме")
print(f"R**2 = {r2:.6f}")