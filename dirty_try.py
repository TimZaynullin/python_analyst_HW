# Зайнуллин Тимур группа БИ252

import pandas as pd

df = pd.read_csv("/Users/zaynullintimur/PycharmProjects/HSE_python_analytics/dirty_customers.csv")

clean = df.drop_duplicates(subset="customer_id").copy()
clean = clean.drop(columns="unused_flag")

names = clean["full_name"].str.strip().str.title()
names = names.str.replace(r"\s+", " ", regex=True)

unique_names = names.dropna().drop_duplicates()
short_names = unique_names.str[:-1]
corrections = pd.Series(unique_names.values, index=short_names.values)
clean["full_name"] = names.map(corrections).fillna(names)

email = clean["email"].str.strip().str.lower()
valid_email = email.str.fullmatch(r"[^@\s]+@[^@\s.]+\.[^@\s]+", na=False)
clean["email"] = email.mask(valid_email)

age = pd.to_numeric(clean["age"], errors="coerce")
age = age.mask((age < 0) | (age > 100))
median_age = age.median()
clean["age"] = age.fillna(median_age)

amount = pd.to_numeric(clean["order_amount"], errors="coerce")
amount = amount.mask((amount < 0) | (amount > 1_000_000))
mean_amount = round(amount.mean(), 2)
clean["order_amount"] = amount.fillna(mean_amount)

clean["account_status"] = clean["account_status"].str.strip().str.lower()
country = clean["country"].str.strip().str.lower()
clean["country"] = country.replace({
    "usa": "United States",
    "u.s.a.": "United States",
    "united states": "United States",
    "uk": "United Kingdom",
    "united kingdom": "United Kingdom",
})

# date = clean["signup_date"].str.strip()
# iso = pd.to_datetime(date, format="%Y-%m-%d", errors="coerce")
# text = pd.to_datetime(date, format="%B %d, %Y", errors="coerce")
# day_first = pd.to_datetime(date, format="%d-%m-%Y", errors="coerce")
# month_first = pd.to_datetime(date, format="%m/%d/%Y", errors="coerce")
# clean["signup_date"] = iso.fillna(text).fillna(day_first).fillna(month_first)

date = clean["signup_date"].str.strip()
clean["signup_date"] = pd.to_datetime(date, format="mixed", errors="coerce")

notes = clean["notes"].str.replace("\x00", "", regex=False).str.strip()
notes = notes.str.replace("ReciÃ©ved", "Received", regex=False)
placeholders = ["sample", "test", "lorem ipsum dolor sit amet", "�� corrupted note �"]
clean["notes"] = notes.replace(placeholders, pd.NA)

print("Строк до очистки:", len(df))
print("Строк после очистки:", len(clean))
print("Повторяющихся ID:", clean["customer_id"].duplicated().sum())
print("Пропуски по столбцам:")
print(clean.isna().sum())
print(clean.head().to_string())
