# Son rapor: doğrulananlar, belirsizlikler ve varsayımlar

Bu rapor makaleye girmeyen her şeyi içerir: neyi nasıl doğruladığımı, neyin belirsiz kaldığını ve hangi kararları kendim verdiğimi. Aşama aşama alınan kararların ayrıntısı `docs/decisions.md` dosyasındadır.

## 1. Doğrulananlar

### Kaynaklar
- **DOI ile doğrulanan 22 kaynak.** Yazar, başlık, dergi, cilt, sayfa ve yıl Crossref kaydıyla karşılaştırıldı (21.12.2026). Kullanıcının verdiği DOI'lerin hepsi doğru çıktı.
- **DOI'si olmayan iki kaynak.** Holm (1979) ve Holland (1975) OpenAlex kaydından doğrulandı. Holland'ın yayıncısı (University of Michigan Press, 1975) ayrıca bir ACM kitap incelemesinin başlığında geçiyor.
- **Okuyarak doğrulanan PDF'ler.**
  - MA makalesi: Denklem 6–22, Bölüm 4.1 ve Ek A Tablo A1'deki parametreler. Tablo 9'da Sphere için MA ortalaması 1.1777E-07, medyanı 2.9511E-10.
  - ANS makalesi (arXiv:1401.3376v3): Algorithm 1, Denklem 1–3, m = 20, σ = 0.5.
  - Piotrowski (2018), Bölüm 5.1–5.3 ve 6:
    - ANS'yi PSO'nun sadeleştirilmiş bir türevi olarak tanımlıyor.
    - Yapısal yanlılık testi yapıyor: 1000 koşu, her koordinat için KS testi, sonuçlar Tablo 2'de.
    - n parametresinin seçimini zor buluyor.
    - Resmî MATLAB kodu ile makale arasındaki farkları (yeniden başlatma, sınır dışı noktayı yeniden örnekleme) gösteriyor.
- **Dış kontrolle (ChatGPT, Aralık 2026) teyit edilenler.**
  - Kononova vd. 2015: yapısal yanlılığın tanımı, U(0,1) rastgele amaç fonksiyonu ve her boyut için ayrı KS testi. Makalemizde Piotrowski üzerinden yazdığımız anlatımla uyumlu.
  - MA makalesi Tablo 9: Sphere için MA değerleri (ortalama 1.1777E-07, medyan 2.9511E-10), 50 tekrar, 95.000 NFE.
- **İlgili çalışmalar bölümü.** Her cümle yalnızca o çalışmanın kendi özetinde ya da başlığında yazanı söylüyor:
  - Mohanty & Fahnestock 2021: arXiv özeti.
  - Luo vd. 2022, Dung & Tjahjowidodo 2017, Cheng vd. 2024: OpenAlex özetleri (Cheng vd. için sonradan tam metin de okundu).

### Kod ve sonuçlar
- **B-spline:** Kendi Cox–de Boor uygulamamız SciPy'nin `BSpline` sonucundan en fazla 1e-12 sapıyor (birim testleri).
- **Makaledeki kuadratik B-spline formülü:** Eşit aralıklı düğümlerde B = Q_m / 2 eşitliğini sayısal olarak denedim; fark 2e-15.
- **Birim testleri:** 21 testin hepsi geçiyor. Kapsam:
  - B-spline
  - onarım operatörü
  - bütçe sayacı
  - Sphere ve Rastrigin eşikleri
- **Ana deney:** 600 koşunun hepsi tam 20.000 değerlendirme kullandı. Tasarım matrisi hiçbir koşuda rank kaybına uğramadı.
- **Metindeki sayılar:** `experiments/check_paper_numbers.py` kısa makaledeki 23 sayıyı sonuç dosyalarından yeniden hesaplıyor; hepsi tutuyor (24 sayfalık uzun sürüm `paper/long_version/` içinde). Tabloların hepsi `make_tables.py`, şekillerin hepsi `make_figures.py` ile yalnızca `results/` klasöründen üretiliyor.
- **Derleme:** `pdflatex` + `bibtex` hatasız. Taşan kutu (overfull box) ve tanımsız atıf yok.

## 2. Belirsiz kalanlar ve dış kontrol (ChatGPT) sonrası durum

1. **Cheng vd. (2024): çözüldü, özgünlük cümlesi değişti.** Tam metni (dergi sitesindeki PDF) kendim okudum:
   - Künye doğru: 52(S1): 269–279.
   - Karar değişkenleri iç düğüm konumları (Denklem 24: RMSE(k), k = [k_{l+1}, …, k_M]). Katsayılar her düğüm vektörü için en küçük kareler ile hesaplanıyor. Yani yöntem, problemimize çok yakın.
   - "Değiştirilmiş MA" dedikleri, MA makalesindeki iyileştirmelerin (hız sınırı, yerçekimi katsayısı, sönümleme, yavru mutasyonu) aynısı.
   - Karşılaştırma yalnızca PSO ile, 200 iterasyon. ANS yok.

   Bu yüzden sizin verdiğiniz özgünlük cümlesi ("neither MA nor ANS has previously been applied to free-knot B-spline approximation") MA için doğru değildi. Cümleyi şöyle değiştirdim: ANS bu probleme daha önce uygulanmadı; MA ile ANS doğrudan karşılaştırılmadı; MA'nın düğüm yerleştirmede bulduğumuz tek önceki kullanımı Cheng vd.'dir. Önceki metindeki "değiştirilmiş MA kullandılar, biz orijinalini" farkı da yanlıştı; çıkardım.
2. **Shi & Eberhart (1998): düzeltildi.** 0,9 → 0,4 takvimini bu makaleye bağlamıştım. ChatGPT kontrolüne göre makale bu takvimi kullanmıyor. Makaleyi kendim göremedim, ama güvenli tarafta kalmak için metni değiştirdim: Shi & Eberhart'a yalnızca eylemsizlik ağırlığı kavramı için atıf var, 0,9 → 0,4 takvimi "bizim seçimimiz" olarak yazılı.
3. **Kapalı erişimli dört çalışma: kısmen zenginleştirildi.** Yoshimoto (BIC ile düğüm sayısı seçimi; süreksiz ve sivri noktalı veriler), Ülker & Arslan (kesikli kombinatoryal problem, AIC) ve Gálvez 2015 (düğüm sayısı ve konumu birlikte) için birer ayrıntı ekledim. Bu ayrıntıların her biri iki bağımsız kaynakta geçiyor: Semantic Scholar'ın otomatik özeti ve ChatGPT'nin yayıncı önizlemesi. Tam metinleri yine görülmedi. Gálvez 2015'in BIC kullandığı yalnızca ChatGPT'de geçtiği için eklemedim.
4. **Künye ayrıntıları: çözüldü.** ChatGPT JSTOR ve Springer kayıtlarından şunları doğruladı:
   - Wilcoxon 1945: sayfalar 80–83.
   - Holm 1979: 6(2). Sayı numarası künyeye eklendi.
   - Piegl & Tiller: 2. baskı.
5. **MA'nın yeniden üretimi.** Makaleye sadık sürümümüz Sphere-50D'de 5 koşuda ortalama 8.75e-6, medyan 9.36e-9 veriyor. Makalede 50 koşuda ortalama 1.18e-7, medyan 2.95e-10. Fark yaklaşık iki büyüklük mertebesi. Muhtemel nedenleri:
   - Makalenin belirtmediği ayrıntılar (C1–C8) yazarların kodundan alındı.
   - Koşu sayısı az; ortalamayı tek bir kötü koşu belirliyor.
   Yazarların koduna göre ayarlanmış sürüm 2.88e-14'e iniyor. Bu durumu makalede açıkça yazdım.
6. **Yapısal yanlılık sonuçlarının kapsamı.** Sonuçlar sınır işleme yöntemine (hepsinde kırpma) bağlı. Piotrowski'den farklı bir ayarda çalıştırıldı: biz D = 6 ve 20.000 değerlendirme kullandık, Piotrowski D = 30 ve 300.000 değerlendirme kullanmış. ANS için sonuçlar örtüşüyor, ancak doğrudan karşılaştırılabilir değil.
7. **F4 (chirp).** 200.000 değerlendirmede bile hiçbir algoritma en iyi bilinen çözüme güvenilir biçimde ulaşmadı (ANS koşuların %6–10'unda). DE bu bütçede ANS'yi yakalıyor, MA ise hiç iyileşmiyor.
8. **Turkish-humanizer.** Bu skill Türkçe metinler için yazılmış, makale ise İngilizce. Skill'in ilkelerini makaleye uyguladım:
   - sade cümle
   - iddiaların gücünü koruma
   - kaynakta olmayanı eklememe
   - şişirme ve gereksiz kalıplardan kaçınma

   Skill'in kendisini bu Türkçe rapora uyguladım.

## 2b. Ek deneyler ve ana analizde düzeltilen hata (22.12.2026)

- **Düzeltilen hata.** Aynı çözümü bulan koşuların SSE değerleri yuvarlama yüzünden 1e-16 düzeyinde farklı çıkıyor. Eski analiz bu farkları gerçek fark gibi sıralıyordu. SSE'ler artık 9 anlamlı basamağa yuvarlanıyor ve bağ düzeltmeli test kullanılıyor. 30 karşılaştırmanın 3'ü değişti:
  - F1, ANS–PSO: "=" iken "−" oldu.
  - F2, ANS–PSO: "+" iken "=" oldu.
  - F3, MA–ANS: "−" iken "=" oldu.

  ANS'nin kazanma/beraberlik/kayıp sayısı 8/7/0'dan 6/8/1'e, MA'nınki 3/2/10'dan 3/3/9'a değişti. Makaledeki ilgili cümlelerin hepsi güncellendi.
- **Ek deneyler.** Gerçek fonksiyona göre hata, etki büyüklüğü, 150 veri setli gürültü deneyi ve F4'te büyük bütçe.
- **Ana bulgu.** SSE'yi en iyi ANS düşürüyor, en kötü MA. Gerçek fonksiyona yakınlıkta ise ortalama sırası en iyi olan MA. Açıklamamız, fazla düğümle iyi optimize etmenin gürültüyü de uydurmaya yol açması. Bunu ayrıca sınadık (aşağıdaki madde).
- **BIC ile seçilen K.** 150 veri setinin her birinde K, BIC ile seçilip deney tekrarlandı. MA'nın gerçek hatadaki üstünlüğü kayboldu: ortalama sıralar ANS 2,18, PSO 2,30, MA 2,31, DE 3,22 ve ilk üçü arasında anlamlı fark yok. %10 gürültüde gerçek hata ANS'de %12,4, PSO'da %10,4, DE'de %14,0 düştü. K, dört yöntemin en iyi SSE'sinden seçildi; tek bir yöntem kullanan biri farklı bir K bulabilir.
- **GPU sürümü.** Aynı kuralları uyguluyor ama rastgele sayı üreteci farklı. Bu yüzden CPU sonuçlarıyla tek tek değil, dağılım olarak uyuşuyor (20 testin hiçbiri anlamlı değil).
- **Yeni kaynak.** Vargha & Delaney (2000): künye Crossref'ten, A ölçüsünün tanımı OpenAlex'teki özetten doğrulandı. Tam metni okunmadı.

## 3. Varsayımlar ve kendi kararlarım

**Problem tanımı**
- Test fonksiyonları F0–F5 bize ait tanımlar; literatürden alınmadı.
- N = 200 nokta, gürültü σ = 0,05 × (max f − min f).
- K değerleri: F1–F3 için 6, F4 için 12, F5 için 4.
- Düğümler arası en küçük aralık δ = iki veri aralığı.
- Kısıtlar ceza ile değil onarım ile karşılanıyor (Baldwin tipi onarım). Gerekçesi makalenin 3.4. bölümünde.

**Algoritmalar**
- **MA:** Makalenin belirtmediği ayrıntılar yazarların MATLAB kodundan alındı (C1–C8). Kod ile makale çeliştiğinde makaleye uyuldu (D1–D5). Mutasyon adımı σ ortak ayar sürecinde seçildi; bu sizin isteğinizdi. g = 0,8 sabit tutuldu; bu da sizin onayınızla.
- **ANS:** n ortak ayar sürecinde seçildi (sizin onayınızla). Sınır işleme kırpma. Yeniden başlatma yok, çünkü makalede böyle bir mekanizma yok.
- **PSO / DE:** Popülasyon 40, MA'nın toplam popülasyonuna eşit. PSO'da w 0,9'dan 0,4'e doğrusal azalıyor. DE, DE/rand/1/bin.
- **Ortak ayar:** Her algoritma için 3 aday, ayrı bir F0 fonksiyonunda 10'ar koşu; en düşük medyan seçildi. Hiçbir algoritmanın lehine ayrı bir ayar yapılmadı.

**Deney ve istatistik**
- Hit toleransı göreli 1e-6.
- Wilcoxon için işaretli sıra testi değil sıra toplamı testi kullanıldı, Holm düzeltmesiyle (α = 0,05).
- Friedman testinin 150 bloklu sürümü yalnızca ikincil bir bakış olarak raporlandı.
- Yapısal yanlılık testi 1000 koşu ve D = 6 ile yapıldı. 5. aşamada 50 koşudan 1000'e çıkarıldı; değişiklik dört algoritmaya aynı uygulandı.
- BIC deneyinde her ayar için 5 koşu yapıldı. Bu, maliyet nedeniyle ana çalışmadakinden az.

## 4. Yeniden üretilebilirlik

`python experiments/run_all.py` bütün adımları sırayla çalıştırır: testler, deneyler, şekiller, tablolar, sayı kontrolü ve PDF derlemesi. Seed'lerin listesi README'de.

Bu raporu yazmadan önce bütün hattı sıfırdan bir kez daha çalıştırdım. Sonucu aşağıda:

- (Ek deneylerden önceki tam çalıştırma) Bütün adımlar hatasız tamamlandı: 19 birim testi geçti, makaledeki 38 sayının 38'i tuttu, PDF derlendi. Toplam süre 2512 saniye (yaklaşık 42 dakika, 12 iş parçacığı).
- Yeni çalıştırmanın ürettiği 27 sonuç dosyası önceki çalıştırmanınkilerle karşılaştırıldı. Çalışma süresi sütunları dışında hepsi birebir aynı.

## Makale sürümleri

- `paper/main.pdf`: kısa sürüm, İngilizce
- `paper/main_tr.pdf`: kısa sürüm, Türkçe (tablo ve şekiller `experiments/make_turkish.py` ile aynı sonuç dosyalarından üretilir)
- `paper/long_version/main.pdf`: uzun sürüm, İngilizce
