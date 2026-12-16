# Зайнуллин Тимур группа БИ252

import pandas as pd

df = pd.read_csv("/Users/zaynullintimur/PycharmProjects/HSE_python_analytics/dirty_customers.csv", engine="python")

clean = df.drop_duplicates(subset="customer_id").copy()
clean = clean.drop(columns="unused_flag")

names = clean["full_name"].str.strip().str.title()
names = names.str.replace(r"\s+", " ", regex=True)

clean["full_name"] = names.replace({
    "Alice Johnso": "Alice Johnson",
    "Bob Smit": "Bob Smith",
    "Carol Whit": "Carol White",
    "David Brow": "David Brown",
    "Eve Davi": "Eve Davis",
    "Frank Mille": "Frank Miller",
    "Grace Wilso": "Grace Wilson",
    "Hank Moor": "Hank Moore",
    "Ivy Taylo": "Ivy Taylor",
    "Jack Anderso": "Jack Anderson",
})

email = clean["email"].str.strip().str.lower()
valid_email = email.str.fullmatch(r"[^@\s]+@[^@\s.]+\.[^@\s]+", na=False)
clean["email"] = email.where(valid_email)

age = pd.to_numeric(clean["age"], errors="coerce")
age = age.mask((age < 0) | (age > 100))
median_age = age.median()
clean["age"] = age.fillna(median_age)

amount = pd.to_numeric(clean["order_amount"], errors="coerce")
amount = amount.mask((amount < 0) | (amount == 1_000_000))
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

date = clean["signup_date"].str.strip()
iso = pd.to_datetime(date, format="%Y-%m-%d", errors="coerce")
text = pd.to_datetime(date, format="%B %d, %Y", errors="coerce")
day_first = pd.to_datetime(date, format="%d-%m-%Y", errors="coerce")
month_first = pd.to_datetime(date, format="%m/%d/%Y", errors="coerce")
clean["signup_date"] = iso.fillna(text).fillna(day_first).fillna(month_first)

notes = clean["notes"].str.replace("\x00", "", regex=False).str.strip()
notes = notes.str.replace("ReciÃ©ved", "Received", regex=False)
placeholders = ["sample", "test", "lorem ipsum dolor sit amet", "�� corrupted note �"]
clean["notes"] = notes.replace(placeholders, pd.NA)

print("Строк до очистки:", len(df))
print("Строк после очистки:", len(clean))
print("Повторяющихся ID:", clean["customer_id"].duplicated().sum())
print("Пропуски по столбцам:")
print(clean.isna().sum())
print(clean.head().to_string(index=False))
