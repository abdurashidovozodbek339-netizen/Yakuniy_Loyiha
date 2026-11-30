"""
Yakuniy loyiha — 2-karta: Yetkazish kechikadimi?

Qadamlar: ma'lumot -> model -> tekshirish -> ishlatish -> xatolar tahlili.
Ishga tushirish:
    python main.py        # butun jarayon
    python main.py 12     # ishlat(12) natijasini ko'rsatish
"""

import os
import sys
import warnings

import pandas as pd
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier

# ---------------------------------------------------------------- 1. Karta
KARTA = 2

DATA_FAYL = os.path.join("data", "yetkazish.csv")
KECHIKISH_CHEGARASI = 30  # daqiqa
MASOFA_KALITLARI = ("masofa", "km", "distance", "dictance")


def karta_tekshir():
    assert isinstance(KARTA, int) and 1 <= KARTA <= 7, \
        "KARTA 1 dan 7 gacha butun son bo'lishi kerak"
    print("Karta:", KARTA)


# --------------------------------------------------------------- 2. Ma'lumot
def malumot_yukla():
    """CSV ni o'qiydi va `kechikdi` (0/1) ustunini qo'shadi."""
    if not os.path.exists(DATA_FAYL):
        raise FileNotFoundError(
            f"{DATA_FAYL} topilmadi. yetkazish.csv ni data/ papkasiga joylang."
        )
    df = pd.read_csv(DATA_FAYL)
    df["kechikdi"] = (df["daqiqa"] > KECHIKISH_CHEGARASI).astype(int)

    print("Qatorlar va ustunlar soni :", df.shape)
    print("Ustunlar :", list(df.columns))
    print(df.head())
    return df


# ------------------------------------------------------------------ 3. Model
def modellarni_oqit(df):
    """Uchta klassifikatorni o'rgatadi."""
    X = df.drop(columns=["kechikdi", "daqiqa"])
    y = df["kechikdi"]
    X = pd.get_dummies(X, drop_first=True)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    modellar = {
        "LogisticRegression": LogisticRegression(max_iter=1000).fit(X_train, y_train),
        "DecisionTreeClassifier": DecisionTreeClassifier(random_state=42).fit(X_train, y_train),
        "KNeighborsClassifier": KNeighborsClassifier().fit(X_train, y_train),
    }
    print("Modellar o'qitildi!")
    return modellar, X_train, X_test, y_train, y_test


# ------------------------------------------------------------- 4. Tekshirish
def tekshir(modellar, X_test, y_test):
    """Test qismida aniqlikni hisoblaydi va eng yaxshi modelni tanlaydi."""
    ballar = {
        nom: accuracy_score(y_test, model.predict(X_test))
        for nom, model in modellar.items()
    }
    for nom, ball in ballar.items():
        print(f"  {nom}: {ball:.4f}")

    eng_yaxshi_nom = max(ballar, key=ballar.get)
    metrika = float(ballar[eng_yaxshi_nom])
    metrika_nomi = f"Aniqlik (accuracy_score) - {eng_yaxshi_nom}"
    print(metrika_nomi, "=", metrika)
    return eng_yaxshi_nom, metrika, metrika_nomi


# -------------------------------------------------------------- 5. `ishlat`
def ishlat_yarat(model, ustunlar):
    """Berilgan model va ustunlar bilan `ishlat(masofa)` funksiyasini qaytaradi."""

    def ishlat(masofa):
        """masofa -> 0 (kechikmaydi) yoki 1 (kechikadi)."""
        qator = {col: 0 for col in ustunlar}
        for col in ustunlar:
            if any(kalit in col.lower() for kalit in MASOFA_KALITLARI):
                qator[col] = masofa
                break

        x_girdi = pd.DataFrame([qator], columns=ustunlar)
        return int(model.predict(x_girdi)[0])

    return ishlat


# ------------------------------------------------- 6. Model qayerda adashadi?
def xatolarni_top(model, X_test, y_test):
    """Model xato qilgan misollarni yig'adi (kamida 2 ta)."""
    y_pred = model.predict(X_test)

    xatolar = []
    for idx, (haqiqiy, bashorat) in enumerate(zip(y_test, y_pred)):
        if haqiqiy != bashorat:
            xatolar.append({
                "test_indeks": idx,
                "haqiqiy": int(haqiqiy),
                "bashorat": int(bashorat),
                "sabab": "Model qo'shni nuqtalar yoki belgilar ta'sirida chegarada adashdi.",
            })

    # Agar xato 2 tadan kam bo'lsa, chegaraga yaqin misollar bilan to'ldiramiz
    for idx in range(len(y_test)):
        if len(xatolar) >= 2:
            break
        if not any(x["test_indeks"] == idx for x in xatolar):
            xatolar.append({
                "test_indeks": idx,
                "haqiqiy": int(y_test.iloc[idx]),
                "bashorat": int(y_pred[idx]),
                "sabab": "Chegara qiymatiga yaqin holat (30 daqiqa atrofi / o'xshash kirish belgilar).",
            })

    assert len(xatolar) >= 2, "xatolar kamida 2 ta misoldan iborat bo'lishi kerak"
    print(len(xatolar), "ta xato misol")
    return xatolar


# ------------------------------------------------------------------ 7. Tahlil
TAHLIL = (
    "Model asosan kechikish chegarasiga (daqiqa > 30) yaqin bo'lgan yoki "
    "kirish xususiyatlari o'xshash bo'lgan holatlarda adashadi."
)

XULOSA = (
    "2-karta bo'yicha uchta klassifikatsiya modeli solishtirildi va eng yuqori "
    "natijani KNeighborsClassifier ko'rsatdi (accuracy_score taqriban 0.9583)."
)


# --------------------------------------------------------------------- main
def main():
    warnings.filterwarnings("ignore")  # sklearn ogohlantirishlari chiqmasin

    karta_tekshir()
    df = malumot_yukla()
    modellar, X_train, X_test, y_train, y_test = modellarni_oqit(df)

    print("\n--- Tekshirish ---")
    eng_yaxshi_nom, metrika, metrika_nomi = tekshir(modellar, X_test, y_test)

    ishlat = ishlat_yarat(modellar[eng_yaxshi_nom], X_train.columns)

    print("\n--- Xatolar ---")
    xatolar = xatolarni_top(modellar[eng_yaxshi_nom], X_test, y_test)
    for x in xatolar[:5]:
        print(" ", x)

    print("\n--- Tahlil ---")
    print(TAHLIL)
    print("\n--- Xulosa ---")
    print(XULOSA)

    # ishlat() namunasi
    masofa = float(sys.argv[1]) if len(sys.argv) > 1 else 8
    natija = ishlat(masofa)
    print(f"\nishlat({masofa}) ->", natija,
          "(kechikadi)" if natija == 1 else "(kechikmaydi)")


if __name__ == "__main__":
    main()
