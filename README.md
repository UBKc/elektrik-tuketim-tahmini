# Elektrik Tüketimi Tahmini: Basit Yöntemler, LightGBM ve LSTM

*Day-ahead hourly forecasting of a single household's electricity use (UCI Individual Household Electric Power Consumption, 2006-2010). At midnight each model predicts the next 24 hours. Compared with the best simple baseline (7-day same-hour average, MAE 0.430 kW), LightGBM reaches MAE 0.411 kW and an LSTM 0.399 kW; LightGBM has the lowest RMSE. The gains are modest because a single household is very noisy.*

Portfolyomdaki projeler görüntü ve metin üzerineydi. Zaman serisi tahminini hiç denememiştim. Merak ettiğim şey şuydu: **tek bir evin elektrik tüketimini ertesi gün için ne kadar iyi tahmin edebiliriz, ve derin öğrenme burada basit yöntemlerden gerçekten daha iyi mi?**

## Veri

[UCI Individual Household Electric Power Consumption](https://archive.ics.uci.edu/dataset/235/individual+household+electric+power+consumption) (CC BY 4.0). Fransa'da bir evin Aralık 2006 - Kasım 2010 arası dakikalık ölçümleri, yaklaşık 2 milyon satır. Ben sadece toplam aktif gücü (kW) kullandım.

- Dakikalık veriyi **saatlik ortalamaya** çevirdim. Bir saatin yarısından azı ölçülmüşse o saati eksik saydım.
- 34.560 saatin 431'i eksik. Modellerin girdisi için bu boşlukları doğrusal olarak doldurdum, ama **hatayı sadece gerçekten ölçülmüş saatlerde hesapladım**. Boşluğu iki ucundan doldurduğum için, ölçülmüş 3.345 test saatinin 8'inde girdiye sonraki ölçüm de karışıyor. O günleri çıkarınca MAE LightGBM'de 0,4109, LSTM'de 0,3990 oluyor, sıralama değişmiyor.
- Bölmeyi zamana göre yaptım, karıştırmadım:

| | Tarih | Gün |
|---|---|---|
| Eğitim | 2006-12-17 → 2009-12-31 | 1.111 |
| Doğrulama | 2010-01-01 → 2010-06-30 | 181 |
| Test | 2010-07-01 → 2010-11-25 | 148 |

Test setinde 3.552 saatin 3.345'i ölçülmüş (207 saat eksik: 120'si Ağustos'ta, 87'si Eylül'de). Test dönemindeki ortalama tüketim 0,925 kW.

## Problem

Her gün gece 00:00'da, o güne kadarki veriyi kullanarak **önümüzdeki 24 saati** tahmin ediyorum. Yani 23:00 tahmini 24 saat sonrası için yapılmış oluyor.

## Yöntemler

**Basit yöntemler (karşılaştırma için):**
- dünün aynı saati
- geçen haftanın aynı saati
- son 7 günün aynı saatlerinin ortalaması

**LightGBM (`lgbm.py`):** Her (gün, saat) bir satır. Özellikler: saat, haftanın günü, ay, yılın günü, dünkü/2 gün önceki/1 ve 2 hafta önceki aynı saat, dünün ortalaması, en büyüğü ve son saati, son 7 günün ortalaması ve aynı saatlerinin ortalaması. 24 saat için tek model. Ağaç sayısını doğrulama setinde erken durdurmayla seçtim (355 ağaç).

**LSTM (`lstm.py`):** Son 168 saati (1 hafta) ve saat/gün bilgisini (sin-cos) alıp 24 saati birden veren 2 katmanlı LSTM (64 gizli birim, 53 bin parametre). Eğitimde her saati başlangıç noktası olarak kullandım (26 bin örnek), değerlendirmede sadece gece yarısını. L1 kaybı, AdamW, 40 epoch, en iyi epoch'u doğrulama MAE'sine göre seçtim. Ekran kartında 7 dakika.

## Sonuçlar

Test seti, 148 gün:

| Yöntem | MAE (kW) | RMSE (kW) |
|---|---|---|
| Geçen haftanın aynı saati | 0,561 | 0,811 |
| Dünün aynı saati | 0,489 | 0,745 |
| Son 7 günün aynı saat ortalaması | 0,430 | 0,604 |
| LightGBM | 0,411 | **0,572** |
| **LSTM** (seed 0) | **0,399** | 0,607 |
| LSTM (seed 1) | 0,399 | 0,605 |

LightGBM'i ikinci kez çalıştırınca birebir aynı sonucu verdi. LSTM'i farklı seed ile tekrar eğittim, fark 0,001 kW.

![örnek hafta](sonuclar/ornek_hafta.png)

![saate göre hata](sonuclar/saate_gore_hata.png)

## Çıkardığım sonuçlar

- **İyi bir basit yöntemi geçmek zor.** Son 7 günün ortalaması, makine öğrenmesi modellerine çok yakın. LightGBM MAE'yi %4, LSTM %7 düşürüyor. Tek bir evin tüketimi çamaşır makinesi, fırın gibi cihazlara göre ani sıçramalar yapıyor ve bunları bir gün önceden bilmek mümkün değil. Örnek haftadaki 2 kW'lık sivri tepeleri hiçbir model yakalayamıyor.
- **"En iyi model" hangi ölçüye baktığına göre değişiyor.** LSTM'i L1 kaybıyla eğittim, bu yüzden MAE'de önde. LightGBM kare hatayla eğitildi, RMSE'de önde. L1 kaybı ortancaya yakın, daha "düşük" tahminler üretiyor (örnek hafta grafiğinde yeşil çizgi gece daha alçakta). Hangisinin daha iyi olduğu, büyük hatanın ne kadar kötü sayıldığına bağlı.
- **Hata saate göre çok değişiyor.** Gece 00-05 arası hata yaklaşık 0,21 kW, akşam 18-21 arası 0,57 kW. Akşamları insanlar evde ve cihaz kullanımı düzensiz.
- **LightGBM'de en önemli özellik son 7 günün aynı saat ortalaması** (kazancın %38'i). Yani model büyük ölçüde zaten en iyi basit yöntemi alıp üzerine düzeltme yapıyor.
- **LSTM çabuk ezberliyor.** Doğrulama hatası 9-10. epoch'ta en düşük, sonra yükseliyor. 40 epoch'un çoğu boşa gitti; en iyi epoch'u doğrulamaya göre seçtiğim için sonuca etkisi olmadı.

## Dosyalar

| Dosya | Ne işe yarıyor |
|---|---|
| `veri.py` | dakikalık veriyi saatliğe çevirme, eksikler, zaman bölmesi, hata ölçüsü |
| `lgbm.py` | LightGBM |
| `lstm.py` | LSTM |
| `karsilastir.py` | basit yöntemler, tablo ve grafikler |
| `sonuclar/` | sonuçlar (json) ve test tahminleri (npy) |

## Çalıştırma

Sadece `lstm.py` NVIDIA ekran kartı istiyor. Windows'ta normal kurulum PyTorch'un işlemci sürümünü getirdiği için önce CUDA sürümünü kurmak gerekiyor. `lstm.py` çalıştırılmayacaksa ilk satır atlanabilir.

```
pip install torch --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt
# household_power_consumption.txt dosyasini UCI sayfasindan indirip data/ klasorune koy
python lgbm.py
python lstm.py
python lstm.py --seed 1 --ek _s1
python karsilastir.py
```

## Lisans

Kod MIT. Veri seti CC BY 4.0 (Hebrail ve Berard, UCI Machine Learning Repository).
