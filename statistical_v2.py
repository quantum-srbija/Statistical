#!/usr/bin/env python
# -*- coding: utf-8 -*-

from __future__ import absolute_import, division, print_function, unicode_literals


"""
Loto Skraceni Sistemi 
https://www.lotoss.info
ABBREVIATED LOTTO SYSTEMS
"""


"""
Statistical Lotto/Lottery Prediction 
GradientBoostingRegressor

svih 4584 izvlacenja Loto 7/39 u Srbiji
30.07.1985.- 20.03.2026.
"""

import argparse

import numpy as np
import pandas as pd


from scipy import stats
import seaborn as sns
import matplotlib as mpl
import matplotlib.pyplot as plt

from qiskit_machine_learning.utils import algorithm_globals
import random


from sklearn.ensemble import GradientBoostingRegressor

_LOTO_CSV = "/Users/4c/Desktop/GHQ/data/loto7hh_4584_k23.csv"
_ap = argparse.ArgumentParser(add_help=False)
_ap.add_argument("--no-plot", action="store_true")
_ARGS, _ = _ap.parse_known_args()

# Loto 7/39 ograničenja po poziciji (kao u drugim skriptama)
_MIN_POS = [1, 2, 3, 4, 5, 6, 7]
_MAX_POS = [33, 34, 35, 36, 37, 38, 39]


# =========================
# Seed za reproduktivnost
# =========================
SEED = 39
np.random.seed(SEED)
random.seed(SEED)
algorithm_globals.random_seed = SEED

# 1. Učitaj loto podatke
df = pd.read_csv(_LOTO_CSV, encoding="utf-8")





# Pretpostavljamo da prve 7 kolona sadrže brojeve lutrije
df = df.iloc[:, :7]
_num_cols = list(df.columns)

# Kreiranje ulaznih (X) i izlaznih (y) podataka (v2: bez nasumičnog train_test_split na vremenskom nizu)
X = df.shift(1).dropna().values
y = df.iloc[1:].values




# sns.distplot(df.sum(axis=1), fit=stats.gamma)




mpl.rc("figure", figsize=(12, 12))

if not _ARGS.no_plot:
    sns.countplot(x=_num_cols[0], data=df)
    plt.show()
    sns.countplot(x=_num_cols[1], data=df)
    plt.show()
    sns.countplot(x=_num_cols[2], data=df)
    plt.show()
    sns.countplot(x=_num_cols[3], data=df)
    plt.show()
    sns.countplot(x=_num_cols[4], data=df)
    plt.show()
    sns.countplot(x=_num_cols[5], data=df)
    plt.show()
    sns.countplot(x=_num_cols[6], data=df)
    plt.show()

###################################



# v2: vremenski lanac — ulaz = prethodno izvlačenje (7 brojeva), izlaz = broj na poziciji j u sledećem
X_seq = df.iloc[:-1][_num_cols].values
x_last = df.iloc[-1:][_num_cols].values

final = []

print()
for j, cname in enumerate(_num_cols):
    y_seq = df.iloc[1:][cname].values
    reg = GradientBoostingRegressor(random_state=SEED)
    reg.fit(X_seq, y_seq)
    pred = reg.predict(x_last)[0]
    final.append(pred)
    print(f"Prediction of Ball {j + 1} is [{pred}] ")

    
print()



"""
Prediction of Ball 1 is [5.63250995097364] 
Prediction of Ball 2 is [9.890229483801267] 
Prediction of Ball 3 is [x] 
Prediction of Ball 4 is [19.300564375714384] 
Prediction of Ball 5 is [y] 
Prediction of Ball 6 is [z] 
Prediction of Ball 7 is [35.24128167807896] 
"""

print()
_pred_int = np.round(np.asarray(final)).astype(int)
for _k in range(7):
    _pred_int[_k] = int(np.clip(_pred_int[_k], _MIN_POS[_k], _MAX_POS[_k]))
print("Predicted Numbers:", _pred_int.tolist())
print(" ".join(str(int(x)) for x in _pred_int))
print()
S = float(_pred_int.sum())
print(f"Sum of numbers: {S}")
print(f"Sum is good!") if S >= 120 and S <= 190 else print(f"Sum of prediction is out of ideal range. Re-run prediction.")
print()

"""
Predicted Numbers: [6, 10, x, 19, y, z, 35]
6 10 x 19 y z 35

Sum of numbers: 140.0
Sum is good!
"""



"""
python3 statistical_v2.py 
python3 statistical_v2.py --no-plot
"""



"""
--no-plot — preskače sve countplot + show().
Predikcija: X_seq = svi redovi osim poslednjeg, x_last = poslednji red; za svaku od 7 kolona GradientBoostingRegressor(random_state=SEED) uči y_seq = ta kolona u sledećem izvlačenju, predict(x_last) — jedna predikcija po poziciji, bez y_pred[bindex] i bez duplikat-grane.
Nema final.sort() — redosled ostaje pozicija 1…7.
Zaokruživanje + clip na _MIN_POS / _MAX_POS kao kod Loto 7/39; ispis liste i jednog reda sa razmacima; zbir računat od ispravljenih celih brojeva.
"""




"""
=== Qiskit Version Table ===
Software                       Version        
---------------------------------------------
qiskit                         1.4.4          
qiskit_machine_learning        0.8.3          

=== System Information ===
Python version                 3.11.13        
OS Apple                       Darwin 
"""








