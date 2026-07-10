# Databricks notebook source
import pandas as pd

# Nejdříve zkontrolujeme jaké soubory jsou v DBFS
files = dbutils.fs.ls('/FileStore/tables/')
for f in files:
    print(f.path)

# COMMAND ----------

import pandas as pd

# Čteme přes Spark - nativní způsob v Databricks
vm_spark = spark.read.format("csv") \
    .option("header", "true") \
    .option("inferSchema", "true") \
    .load("dbfs:/FileStore/tables/vm_final.csv")

# Převedeme Spark DataFrame na Pandas DataFrame
vm = vm_spark.toPandas()

# Odstraníme řádky kde vcpu = 0
vm = vm[vm['vcpu'] > 0].copy()

print(f"Načteno řádků: {len(vm)}")
print(f"Sloupce: {vm.columns.tolist()}")
display(vm.head(5))

# COMMAND ----------

from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans

X = vm[['retailPrice', 'price_per_vcpu']].copy()

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

print(f"Data připravena: {X_scaled.shape[0]} řádků")
print(f"Průměr po škálování: {X_scaled.mean().round(3)}")

# COMMAND ----------

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

# Spouštíme k-means pro různý počet skupin
inertias = []
K_range = range(2, 9)

for k in K_range:
    km = KMeans(n_clusters=k, random_state=42, n_init=10)
    km.fit(X_scaled)
    inertias.append(km.inertia_)

# Kreslíme graf
fig, ax = plt.subplots(figsize=(8, 4))
ax.plot(K_range, inertias, 'bo-', linewidth=2, markersize=8)
ax.set_xlabel('Počet skupin (k)')
ax.set_ylabel('Inertia')
ax.set_title('Metoda lokte — výběr optimálního k')
ax.grid(True, alpha=0.3)

display(fig)
plt.close()

# COMMAND ----------

from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

# Škálujeme znovu pro jistotu
X = vm[['retailPrice', 'price_per_vcpu']].copy()
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Spouštíme k-means se 3 skupinami
km_final = KMeans(n_clusters=3, random_state=42, n_init=10)
vm['cluster'] = km_final.fit_predict(X_scaled)

# Výsledky
print("Počet VM v každé skupině:")
print(vm['cluster'].value_counts().sort_index())

# Převedeme sloupce na čísla
vm['retailPrice'] = pd.to_numeric(vm['retailPrice'], errors='coerce')
vm['price_per_vcpu'] = pd.to_numeric(vm['price_per_vcpu'], errors='coerce')
vm['vcpu'] = pd.to_numeric(vm['vcpu'], errors='coerce')

# Teď zobrazíme průměrné hodnoty
print("Průměrné hodnoty podle skupiny:")
print(vm.groupby('cluster')[['retailPrice', 'price_per_vcpu', 'vcpu']].mean().round(3))

# COMMAND ----------

# Graf k-means skupin
fig, ax = plt.subplots(figsize=(10, 6))

colors = ['#378ADD', '#E24B4A', '#1D9E75']
labels = ['Skupina 0 - Standardní (13998 VM)',
          'Skupina 1 - Výkonné (352 VM)',
          'Skupina 2 - Specializované (18 VM)']

for i in range(3):
    mask = vm['cluster'] == i
    ax.scatter(
        vm[mask]['price_per_vcpu'],
        vm[mask]['retailPrice'],
        c=colors[i],
        label=labels[i],
        alpha=0.5,
        s=20
    )

ax.set_xlabel('Cena za jádro ($/vCPU/hod)')
ax.set_ylabel('Celková cena ($/hod)')
ax.set_title('K-means shlukování Azure VM — 3 skupiny')
ax.legend()
ax.grid(True, alpha=0.3)

display(fig)
plt.close()

# COMMAND ----------

import statsmodels.api as sm

# Převedeme kategorické proměnné na čísla
vm_ols = pd.get_dummies(
    vm[['vcpu', 'retailPrice', 'vm_type', 'armRegionName']],
    columns=['vm_type', 'armRegionName'],
    drop_first=True
)

print("Sloupce pro OLS regresi:")
print(vm_ols.columns.tolist())

# COMMAND ----------

import statsmodels.api as sm
import numpy as np

# Převedeme všechny sloupce na čísla
vm_ols_clean = vm_ols.copy()
for col in vm_ols_clean.columns:
    vm_ols_clean[col] = pd.to_numeric(vm_ols_clean[col], errors='coerce')

# Odstraníme řádky s prázdnými hodnotami
vm_ols_clean = vm_ols_clean.dropna()

print(f"Řádků pro OLS: {len(vm_ols_clean)}")

# Závislá proměnná
y = vm_ols_clean['retailPrice'].astype(float)

# Nezávislé proměnné
X_ols = vm_ols_clean.drop('retailPrice', axis=1).astype(float)

# Přidáme konstantu
X_ols = sm.add_constant(X_ols)

# Spustíme OLS model
model = sm.OLS(y, X_ols).fit()

print(model.summary())

# COMMAND ----------

# Deskriptivní statistika
print("=== CELKOVÁ STATISTIKA ===")
print(vm[['vcpu', 'retailPrice', 'price_per_vcpu']].describe().round(3))

print("\n=== PRŮMĚRNÁ CENA PODLE REGIONU ===")
region_stats = vm.groupby('armRegionName')['retailPrice'].agg(
    ['mean', 'median', 'min', 'max', 'count']
).round(3).sort_values('mean', ascending=False)
print(region_stats)

print("\n=== PRŮMĚRNÁ CENA PODLE TYPU VM ===")
type_stats = vm.groupby('vm_type')['retailPrice'].agg(
    ['mean', 'median', 'min', 'max', 'count']
).round(3).sort_values('mean', ascending=False)
print(type_stats)