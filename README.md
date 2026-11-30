# Yakuniy loyiha — 2-karta: Yetkazish kechikadimi?

Ma'lumot → model → tekshirish → ishlatish → model qayerda adashadi.

## Tuzilishi

```
yakuniy_loyiha/
├── main.py            # butun loyiha (1–7 qadamlar)
├── requirements.txt   # kutubxonalar
├── README.md
├── .gitignore
└── data/
    └── yetkazish.csv  # ma'lumotlar (120 qator: km, daqiqa)
```

## Ishga tushirish

```bash
pip install -r requirements.txt
python main.py          # butun jarayon + ishlat(8) namunasi
python main.py 12       # ishlat(12): masofa=12 uchun bashorat
```

## `ishlat` natijasi

- `0` — yetkazish kechikmaydi (<= 30 daqiqa)
- `1` — yetkazish kechikadi (> 30 daqiqa)

## Eslatma

`ishlat(masofa)` faqat masofa ustunini o'zgartiradi, boshqa belgilar 0 ga teng
qilib olinadi (daftardagi asl yechim bilan bir xil).

## GitHub ga yuklash

```bash
cd yakuniy_loyiha
git init
git add .
git commit -m "Yakuniy loyiha: yetkazish kechikadimi?"
git branch -M main
git remote add origin https://github.com/<foydalanuvchi>/<repo-nomi>.git
git push -u origin main
```

## Natijalar (test qismida)

| Model | Aniqlik |
|---|---|
| LogisticRegression | 0.8333 |
| DecisionTreeClassifier | 0.7500 |
| KNeighborsClassifier | 0.9583 |
