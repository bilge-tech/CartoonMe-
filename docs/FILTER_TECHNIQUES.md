# Cartoon Me! — Filtreler ve Teknikler Rehberi

Bu rehber, uygulamadaki **10 filtrenin** her adımını ve kullandıkları **görüntü işleme tekniklerini** sunuma hazırlık için açıklar. Her şey koddaki gerçek uygulamaya göre yazılmıştır; dosya yolları ve parametre adları uygulamadakiyle aynıdır.

Nasıl okunmalı:

1. **Bölüm 1** tek sayfalık özet.
2. **Bölüm 2** her filtrenin adım adım nasıl çalıştığını, ayarlarının ne yaptığını ve jürinin sorabileceği soruları anlatır.
3. **Bölüm 3** teknik sözlüğüdür: birden fazla filtrede kullanılan bir teknik (örneğin Gaussian blur) burada **bir kez** detaylı anlatılır, filtrelerde ona `→ [T5]` gibi bir işaretle atıf yapılır.
4. **Bölüm 4** Technical Analysis panelindeki ölçütleri açıklar.

Ortak görüntü formatı: bütün filtreler `(yükseklik, genişlik, 3)` boyutlu, RGB sırasında, `uint8` (0–255) bir NumPy dizisi alır ve aynı formatta **yeni** bir dizi döndürür. Giriş resmi asla değiştirilmez.

---

## 1. Özet

| # | Filtre | Dosya | Kategori | Kullandığı teknikler |
|---|---|---|---|---|
| 1 | **Cartoon Me Pro** | `filters/cartoon.py` | ⭐ Course Essentials, **yarışma filtresi** | Bilateral, K-means, XDoG, çarpımsal karıştırma |
| 2 | **Pencil Sketch** | `filters/sketch.py` | ⭐ Course Essentials | Gri tonlama, ters çevirme, Gaussian, color dodge, karıştırma |
| 3 | **Pixel Art** | `filters/pixel_art.py` | ⭐ Course Essentials | Alan küçültme, uniform renk azaltma, en yakın komşu büyütme |
| 4 | **Cartoon Night** | `filters/cartoon_night.py` | 🎬 Cartoon Worlds | K-means, gökyüzü bulma (bağlı bileşenler + Sobel doku), gece paleti, distance transform, ışık hâlesi, XDoG |
| 5 | **Spider-Verse Comic** | `filters/spider_verse.py` | 🎬 Cartoon Worlds | K-means, halftone noktalar, tarama, XDoG + erozyon, kanal kayması |
| 6 | **Studio Ghibli** | `filters/ghibli.py` | 🎬 Cartoon Worlds | Mean shift, LAB ışık, HSV gökyüzü, kahverengi XDoG, kâğıt dokusu |
| 7 | **Painting Palette** | `filters/painting_palette.py` | 🎨 Creative Effects + **Find the Painting oyunu** | LAB dönüşümü, Reinhard renk aktarımı, karıştırma |
| 8 | **Time Machine** | `filters/time_machine.py` | 🎨 Creative Effects | 4 dönem: gradient map, sepia matrisi + gren + vinyet, Bayer dithering, Cartoon Me Pro |
| 9 | **Neon Glow** | `filters/neon_glow.py` | 🎨 Creative Effects | Sobel, HSV, dilation, Gaussian hale, toplamalı karıştırma |
| 10 | **Pop Art** | `filters/pop_art.py` | 🎨 Creative Effects | Kontrast germe, ton seviyeleri, palet eşleme, Canny, döşeme |

PDF'teki zorunlu teknik türleri ve onları karşılayan filtreler:

| PDF'in istediği | Projede nerede |
|---|---|
| Smoothing | Bilateral (Cartoon, Cartoon Night, Spider-Verse), Gaussian (Sketch, Neon), Mean shift (Ghibli), Median (bölge temizliği) |
| Edge detection | XDoG (Cartoon, Cartoon Night, Spider-Verse, Ghibli), Sobel (Neon, Cartoon Night'ın doku testi), Canny (Pop Art) |
| Intensity transformation | Color dodge (Sketch), kontrast germe (Pop Art, Time Machine), sepia matrisi (Time Machine), gece paleti (Cartoon Night) |
| Color quantization | K-means (Cartoon), uniform (Pixel Art), ton seviyeleri (Pop Art), 4 renk palet (Time Machine) |
| Resizing | Pixel Art, Time Machine 1989, büyük fotoğrafın yüklemede küçültülmesi |

---

## 2. Filtreler

### 2.1 Cartoon Me Pro — yarışma filtresi

**Fikir:** Fotoğrafı az sayıda düz renge indir ve nesnelerin etrafına mürekkep gibi çizgiler çek.

**Adımlar:**

1. **Bilateral filtre, art arda 3 kez** `→ [T3]`
   Kedi tüyü veya cilt gözenekleri gibi ince dokular silinir, ama nesnelerin sınırları keskin kalır. Bir kez yetmez; üst üste uygulamak dokuyu daha çok düzleştirir.
2. **K-means ile renk gruplama** `→ [T12]`
   Fotoğraf, *kendi renklerinden* seçilen K renkle (varsayılan 10) yeniden boyanır. Her piksel kendisine en yakın küme merkezinin rengini alır.
3. **XDoG ile çizgiler** `→ [T9]`
   Yumuşatılmış resmin gri tonu iki farklı genişlikte Gaussian ile bulanıklaştırılır ve ikisi çıkarılır. Fark sadece kenarlarda negatife düşer; orası mürekkep olur.
4. **Çarpma** `→ [T23]`
   `sonuç = renkler × çizgi_haritası`. Çizgi haritası kâğıtta 1, mürekkepte 0'a yakındır.

**Ayarlar:**

| Ayar | Aralık | Etkisi |
|---|---|---|
| Smoothing Passes | 1–5 (3) | Bilateral kaç kez uygulanır. Arttıkça daha düz, daha "boyanmış" görünür |
| Number of Colours | 4–20 (10) | K-means'teki K. Az renk = daha çizgi film, çok renk = fotoğrafa yakın |
| Line Thickness | 0.8–3.0 (1.4) | XDoG'daki σ. Büyüdükçe çizgiler kalınlaşır ve küçük detaylar kaybolur |
| Line Strength | 0–1 (1) | 0'da çizgi yok, 1'de tam koyu çizgi |

**Neden eski cartoon'dan iyi:**
- Eski sürüm Canny kullanıyordu. Canny her ince dokuyu kenar sandığı için tüyler kirli siyah lekelere dönüşüyordu.
- XDoG çizgileri yumuşatılmış resimden çıkar ve yumuşak bir eşik kullanır; çizgiler temiz ve kalınlığı doğal biçimde değişen konturlar olur.
- Eski sürüm renkleri her kanalı eşit aralıklara bölerek azaltıyordu (uniform). K-means ise fotoğrafa uygun renkleri seçer.

**Muhtemel sorular:**
- *Neden XDoG, neden Canny değil?* Canny ikili (0/1) ve 1 piksel kalınlığında kenar verir, dokuya da çok duyarlıdır. XDoG yumuşak geçişli, kalınlığı ayarlanabilir çizgiler verir; çizim stiline daha uygundur.
- *Neden çizgileri orijinal resimden değil, yumuşatılmış resimden alıyorsunuz?* Orijinal resimde tüy ve cilt dokusu da çizgiye dönüşürdü.
- *Koyu bölgeler neden kararmıyor?* Düz bölgelerde iki bulanıklık birbirine eşittir ve fark tam 0 çıkar. Eşik sıfırın biraz altında (−0.002) olduğu için düz alanlarda çizgi çizilmez. İlk denemede formülde 0.98 katsayısı vardı ve karanlık alanlar yanlışlıkla çizgi sanılıyordu; bu yüzden katsayıyı 1 yaptık.
- *Hız?* 1600 piksellik fotoğrafta yaklaşık 0,3 saniye.

---

### 2.2 Pencil Sketch

**Fikir:** Fotoğrafı açık renk kâğıt üzerinde kurşun kalem çizimine benzet.

**Adımlar:**

1. **Gri tonlama** `→ [T1]`
2. **Ters çevirme:** `ters = 255 − gri` `→ [T15]`
3. **Tersi Gaussian ile bulanıklaştırma** `→ [T5]`
4. **Color dodge (renk soldurma):** `sonuç = gri × 255 / (255 − bulanık_ters)` `→ [T15]`
   Düz bölgelerde payda küçülür ve sonuç beyaza yaklaşır (kâğıt). Kenarlarda gri değer ile bulanık değer farklı olduğu için koyu kalır (kalem izi).
5. **Karıştırma:** `sonuç = (1 − yoğunluk) × gri + yoğunluk × dodge` `→ [T21]`
6. Gri sonuç, ortak formata uymak için 3 kanala kopyalanır.

**Ayarlar:** Blur Strength (3–41, tek sayı; çekirdek ne kadar büyükse çizgiler o kadar kalın ve yumuşak), Sketch Intensity (0–1).

**Muhtemel soru:** *Neden çekirdek boyutu tek sayı?* Çekirdeğin bir merkez pikseli olması gerekir; çift boyutta merkez yoktur.

---

### 2.3 Pixel Art

**Fikir:** Eski oyunlardaki gibi büyük, az renkli bloklar.

**Adımlar:**

1. **Alan interpolasyonuyla küçültme** (`INTER_AREA`) `→ [T19]`
   Resim `piksel_boyutu` kat küçültülür. Her yeni piksel, birleşen piksellerin ortalamasıdır.
2. **Uniform renk azaltma** `→ [T11]`
   Her kanal eşit aralıklı seviyelere yuvarlanır (8 seviye → kanal başına 0, 36, 73, … 255).
3. **En yakın komşu ile büyütme** (`INTER_NEAREST`) `→ [T20]`
   Her küçük piksel kare bir bloğa kopyalanır; kenarlar yumuşatılmaz, bloklar keskin kalır.

**Ayarlar:** Pixel Size (1–64), Color Levels per Channel (2–32).

**Muhtemel soru:** *Büyütmede neden bilinear değil de en yakın komşu?* Bilinear bloklar arasında yumuşak geçiş üretir ve piksel görünümünü bozar.

---

### 2.4 Painting Palette (Find the Painting oyunu)

**Fikir:** Fotoğrafa ünlü bir tablonun (Van Gogh, Hokusai, Vermeer, Klimt, Monet, Munch) renk havasını ver.

**Adımlar:**

1. Fotoğrafı ve tabloyu **LAB** renk uzayına çevir `→ [T1]`
2. Her kanal (L, A, B) için iki resmin **ortalamasını ve standart sapmasını** hesapla.
3. **Reinhard formülü** `→ [T18]`:

   ```
   yeni = (piksel − ort_foto) × min(std_tablo / std_foto, 3) + ort_tablo
   ```

4. Renk gücü kadar orijinalle karıştır, sonra RGB'ye geri çevir.

**Ayarlar:** Painting (6 tablodan biri), Colour Strength (0–1).

**Find the Painting oyunu:** Uygulama rastgele bir fotoğrafı rastgele bir tablonun renkleriyle boyar ve 4 seçenek gösterir. Sınıf hangi tablo olduğunu tahmin eder. Cevaptan sonra fotoğrafın, tablonun ve sonucun LAB ortalamaları bir tabloda gösterilir: sonucun ortalamaları tablonunkine eşitlenmiştir.

**Muhtemel sorular:**
- *Neden RGB değil de LAB?* RGB'de üç kanal birbirine bağlıdır: maviyi değiştirmek parlaklığı da değiştirir. LAB'da parlaklık (L) ve renk (A: yeşil↔kırmızı, B: mavi↔sarı) neredeyse bağımsızdır, her kanalı ayrı ayarlamak mümkün olur.
- *Neden oranı 3 ile sınırladınız?* Siyah-beyaz bir fotoğrafın renk kanallarının standart sapması sıfıra çok yakındır. Formül bu küçük sayıya bölünce minik gürültüyü dev renk lekelerine (gökkuşağı gürültüsüne) dönüştürür. Ay fotoğrafında bu hatayı gördük ve oranı sınırlayarak düzelttik.

---

### 2.5 Time Machine (4 dönem)

**Fikir:** Fotoğrafı başka bir dönemde çekilmiş gibi göster. Her dönem projedeki bir filtreyi tekrar kullanır ve üstüne tek bir yeni fikir ekler.

| Dönem | Adımlar | Tekrar kullanılan | Yeni fikir |
|---|---|---|---|
| **1890 Siyanotip** | Gri tonlama → kontrast germe → gradient map (koyu lacivertten açık kâğıt rengine) → hafif gren → vinyet | Gri tonlama | Gradient map `→ [T16]` |
| **1920 Sepya** | Sepia renk matrisi `→ [T17]` → Gaussian gürültü (gren) → vinyet | Renk matrisi | Gren `→ [T25]` + vinyet `→ [T21]` |
| **1989 El Konsolu** | 160 piksele küçültme → gri + kontrast germe → Bayer dithering ile 4 seviye → 4 yeşil tonluk palet → en yakın komşu büyütme | Pixel Art adımları | Bayer dithering `→ [T14]` |
| **2020 Anime** | Cartoon Me Pro, 8 renk | Cartoon Me Pro | — |

**Ayarlar:** Era (dönem), Era Strength (0–1; orijinalle karıştırma oranı).

**Muhtemel sorular:**
- *Gren neden her seferinde aynı?* Rastgele sayı üreteci sabit bir tohumla (seed 0) başlatılıyor; aynı girdi her zaman aynı çıktıyı verir.
- *Dithering olmadan ne olurdu?* 4 seviyeye yuvarlanan geçişler (yüzdeki gölge gibi) sert bantlara dönüşürdü. Dithering bu geçişleri iki tonun dama deseniyle taklit eder.

---

### 2.6 Neon Glow

**Fikir:** Karanlık zeminde parlayan neon tabelalar gibi kontur çizgileri.

**Adımlar:**

1. Gri tonlama ve **Sobel** ile yatay (`gx`) ve dikey (`gy`) türevler `→ [T7]`
2. **Gradyan büyüklüğü:** `√(gx² + gy²)` × kenar parlaklığı → 0–1 arası kenar maskesi
3. **HSV'de renkleri canlandırma:** doygunluk ×1.9 + 45, parlaklık en az 190 `→ [T13]`
4. Neon çekirdek = canlı renkler × kenar maskesi
5. **Dilation** (3×3) ile çekirdeği kalınlaştırma `→ [T10]`, ardından **Gaussian blur** ile hale `→ [T5]`
6. **Toplamalı karıştırma:** `karartılmış_orijinal + çekirdek + 0.85 × hale` `→ [T24]`

**Ayarlar:** Glow Spread (hale çekirdeği 3–31), Edge Brightness (1–4), Background Visibility (0–0.6).

**Muhtemel soru:** *Neden çarpma değil toplama?* Işık birikir; toplama parlak alanları daha da parlatır ve gerçek bir ışık parlaması gibi görünür.

---

### 2.7 Pop Art

**Fikir:** Andy Warhol tarzı, 2×2 ızgarada farklı canlı paletlerle tekrarlanan portre.

**Adımlar:**

1. Gri tonlama ve **kontrast germe** (en koyu 0, en açık 255) `→ [T15]`
2. **Ton seviyelerine bölme:** `seviye = gri × N // 256` (N = 2–6) `→ [T11]`
3. **Canny** ile kenarlar (önce 3×3 Gaussian) `→ [T8]`
4. **Palet eşleme:** her seviye, 4 sabit renkten ara değerlemeyle (interpolasyon) üretilen paletten bir renk alır `→ [T13b]`
5. Kenar pikselleri koyulaştırılır (kontur gücü kadar).
6. **2×2 döşeme:** resim 4 kez küçültülür (`INTER_AREA`), her kopya farklı bir paletle boyanıp yan yana dizilir `→ [T26]`

**Ayarlar:** Tone Levels (2–6), Layout (Warhol 2×2 / tek kare), Outline Strength (0–1).

---

### 2.8 Ortak temel: cartoon stillerinin yapı taşları (`filters/_cartoon_tools.py`)

Cartoon Night ve Spider-Verse, Cartoon Me Pro'nun parçalarını ve bu dosyadaki iki küçük aracı tekrar kullanır.

| Araç | Ne yapar | Teknikler |
|---|---|---|
| `flat_regions` | Fotoğrafı 560 piksele küçültür, 3 kez bilateral ile yumuşatır, K-means ile bölgelere ayırır, median ile temizler, etiket haritasını en yakın komşu ile büyütüp tekrar median uygular. Sonuç: büyük, temiz renk bölgeleri. | `[T19] [T3] [T12] [T38] [T20]` |
| `adjust_lab` | LAB'da ışık (`L' = lift + gain × L`) ve renk (`A', B' = chroma × A/B + kaydırma`) ayarı. Stillerin paletini belirler. | `[T1]` |

**Muhtemel soru:** *Bölgeleri neden küçük kopyada hesaplıyorsunuz?* Tam çözünürlükte K-means her tüy telini, her kırışıklığı ayrı bölge yapar ve sonuç parçalı olur. Küçük kopyada bu detaylar zaten yoktur, bölgeler büyük ve temiz çıkar. Etiketler büyütülürken **en yakın komşu** kullanılır, çünkü etiket bir renk değil bir sınıf numarasıdır; 2 ile 5 arasında 3.5 diye bir sınıf olamaz.

---

### 2.9 Cartoon Night — animasyon filmi gecesi

**Fikir:** Gündüz çekilmiş bir fotoğrafı, bir animasyon filminin gece sahnesine çevir: düz lacivert renkler, konturlu yıldızlar, hilal ay ve sarı yanan pencereler. Gerçekçi bir gece değil, **cartoon** bir gece.

**Adımlar:**

1. **Düz renk bölgeleri** (`flat_regions`, 10 renk) `→ [T12]`
2. **Gökyüzünü bul** (400 piksellik sabit boyutta) `→ [T29] [T7] [T28]`
   - Gökyüzü rengi: **mavi** (B, R'den belirgin şekilde büyük) ya da **açık ve renksiz** (bulutlu gök). Turuncu gibi doygun renkler hiçbir zaman gökyüzü olmaz.
   - Gökyüzü renkli bütün pikseller birlikte bağlı bileşenlere ayrılır. Renk geçişli bir gökyüzü K-means'te birkaç banda bölünse bile tek parça kalır.
   - Bir parça gökyüzüdür, eğer üst kenara değiyorsa, resmin en az %15'ini kaplıyorsa ve **pürüzsüzse** (ortanca Sobel gradyanı < 13,5).
   - Morfolojik kapama küçük delikleri (kuş, ince dal) doldurur; maske orijinal boyuta büyütülür.
3. **Gece paleti:** sadece ~10 K-means rengi değiştirilir: `L' = 6 + karanlık × L`, renk × 0.6, B − 18 (maviye kayma) `→ [T1]`
4. **Gece gökyüzü:** yukarıdan ufka koyu laciverden açık maviye dikey geçiş `→ [T21]`, sabit tohumla rastgele yerleştirilen konturlu dört köşeli yıldızlar ve hilal ay. Ayın yeri **distance transform** ile seçilir: gökyüzünde kenarlara en uzak nokta, yani en geniş boş alan `→ [T39]`
5. **Işıklar:** ortalama rengi çok açık (≥ 190) ve **sıcak** (kırmızı, maviden en az 20 fazla) olan, küçük ve derli toplu bölgeler (pencere, lamba) sarı yanar. Etraflarına Gaussian bulanıklığıyla ışık hâlesi eklenir `→ [T29] [T5] [T24]`
6. **Mürekkep çizgileri** (XDoG) `→ [T9]`

**Ayarlar:** Night Darkness (0.25–0.75), Number of Stars (0–200), Show Moon (açık/kapalı).

**Muhtemel sorular:**
- *Gökyüzünü nasıl buluyorsunuz, yapay zekâ mı?* Hayır; renk, bağlantı ve doku kuralları. Gökyüzü mavi ya da beyazdır, resmin üstüne bağlıdır ve pürüzsüzdür. Bu üç kural birlikte çimeni, zemini, kıyafetleri ve duvarları eler.
- *Neden ortalama değil ortanca doku?* Dalların arasından görünen bir gökyüzünde dal kenarları ortalamayı yükseltir, ama piksellerin çoğu pürüzsüz olduğu için ortanca düşük kalır.
- *Neden sabit 400 piksel?* Sobel gradyanı çözünürlüğe bağlıdır; aynı fotoğraf farklı boyutlarda farklı doku değeri verir. Testi hep aynı boyutta yapmak eşiklerin her fotoğrafta aynı anlama gelmesini sağlar. Bunu kedi fotoğrafının 700 pikselde geçip 300 pikselde başarısız olduğunu görünce düzelttik.
- *Neden sadece 10 rengi değiştiriyorsunuz?* K-means fotoğrafı zaten 10 renge indirdiği için gece paletine geçmek 10 rengi dönüştürmek demek; milyonlarca pikseli tek tek işlemeye gerek yok.
- *Bilinen sınır:* Gökyüzü görünmeyen fotoğraflarda (stüdyo portresi, iç mekân) yıldız ve ay çıkmaz; sahne sadece gece tonuna döner. Renksiz düz bir stüdyo fonu bazen gökyüzü sayılabilir ve portrenin arkasına yıldızlı bir gece fonu gelir.

---

### 2.10 Spider-Verse Comic

**Fikir:** *Örümcek-Adam: Örümcek Evrenine Geçiş* filminin çizgi roman baskısı estetiği: nokta (halftone) gölgeler, tarama çizgileri, kalın mürekkep ve kayık basılmış renkler.

**Adımlar:**

1. **Canlı düz renkler:** K-means bölgeleri, LAB'da renk × 1.6 `→ [T12] [T1]`
2. **Halftone noktalar:** 45° döndürülmüş bir nokta ızgarası; her noktanın yarıçapı o bölgenin karanlığıyla büyür `→ [T32]`
3. **Tarama:** en koyu bölgelerde (karanlık > 0.65) çapraz çizgiler `→ [T33]`
4. **Kalın mürekkep:** σ = 2 ile XDoG, ardından 2×2 erozyon `→ [T9] [T34]`
5. **Baskı kayması:** kırmızı kanal 5 piksel sağa, mavi kanal 5 piksel sola kaydırılır `→ [T35]`

**Ayarlar:** Number of Colours (5–12), Halftone Dot Size (5–18), Print Offset (0–10).

**Muhtemel sorular:**
- *Noktaların yarıçapı neden karanlığın karekökü?* Karartma etkisi noktanın **alanıyla** orantılıdır (alan = π r²). Alanın karanlıkla doğru orantılı olması için yarıçap karekökle büyümelidir.
- *Neden 45 derece?* Gerçek baskıda da kullanılan açı. 0 derecelik ızgara göze yatay ve dikey çizgiler gibi görünür, 45 derecede desen daha az fark edilir.

---

### 2.11 Studio Ghibli

**Fikir:** Elle boyanmış sahneler: yumuşak renk lekeleri, havadar pastel ışık, derin mavi gökyüzü, siyah değil kahverengi ince çizgiler ve hafif kâğıt dokusu.

**Adımlar:**

1. **Mean shift ile boyama:** 520 piksellik kopyada iki geçiş, ardından bilinear büyütme `→ [T36] [T37]`
2. **Havadar ışık (LAB):** `L' = 26 + 0.8 L` (gölgeler açılır), renk × 1.25, B + 4 (altın sarısı sıcak ışık) `→ [T1]`
3. **Gökyüzü:** HSV'de ton değeri 90–130 (camgöbeğinden maviye) olan piksellerin doygunluğu × 1.35 `→ [T13]`
4. **Kahverengi çizgiler:** ince XDoG, siyah yerine `(70, 45, 30)` rengine doğru karıştırılır `→ [T9] [T21]`
5. **Kâğıt dokusu:** bulanıklaştırılmış Gaussian gürültü parlaklığı ±%4 oynatır `→ [T25]`

**Ayarlar:** Paint Softness (15–60; mean shift'in renk yarıçapı), Line Strength (0–1).

**Muhtemel soru:** *Mean shift ile bilateral arasındaki fark ne?* İkisi de kenarı koruyarak yumuşatır. Bilateral her pikseli komşularının ağırlıklı ortalamasıyla değiştirir. Mean shift ise her pikseli renk ve konumu benzer olan piksellerin yoğunlaştığı yere doğru **tekrar tekrar kaydırır**; sonuçta benzer renkler tek bir düz lekede birleşir. Boyanmış görünümü veren bu birleşme.

---

## 3. Teknik sözlüğü

Her teknik bir kez burada anlatılır; filtreler buraya `[Tn]` ile atıf yapar.

### Renk ve ton

**[T1] Renk uzayı dönüşümleri**
- **Gri tonlama:** `Y = 0.299 R + 0.587 G + 0.114 B`. Göz yeşile en duyarlı, maviye en az duyarlı olduğu için katsayılar eşit değildir.
- **HSV:** Hue (renk tonu), Saturation (doygunluk), Value (parlaklık). Doygunluğu veya parlaklığı rengi bozmadan tek başına değiştirmek için kullanılır.
- **LAB:** L parlaklık (0–100), A yeşil↔kırmızı, B mavi↔sarı. Kanallar neredeyse bağımsızdır ve renk farkları insan algısına daha yakın ölçülür.
- *Kullanıldığı yer:* hemen her filtre; HSV → Neon, Ghibli; LAB → Painting Palette ve cartoon stillerinin paletleri.

**[T11] Uniform renk azaltma**
Her kanal eşit aralıklı seviyelere yuvarlanır: `adım = 255 / (seviye − 1)`, `yeni = round(değer / adım) × adım`. 256 olası değer için tablo bir kez hesaplanır ve `cv2.LUT` ile bütün resme uygulanır (look-up table, çok hızlı).
- Avantajı: basit ve hızlı. Dezavantajı: fotoğrafın içeriğine bakmaz; mavi gökyüzü fotoğrafında bile kırmızıya ayrılan seviyeler boşa gider.
- *Kullanıldığı yer:* Pixel Art (kanal başına), Pop Art (gri ton seviyeleri).

**[T12] K-means renk gruplama** (`filters/_kmeans.py`)
1. Hız için resimden rastgele 20.000 piksel seçilir (tohum sabit, sonuç tekrarlanabilir).
2. OpenCV `kmeans`, bu pikselleri K kümeye ayırır. Başlangıç merkezleri k-means++ ile birbirinden uzak seçilir; algoritma "her pikseli en yakın merkeze ata → merkezi kümesinin ortalamasına taşı" adımlarını tekrar eder. En iyi sonuç için 3 deneme yapılır.
3. Merkezler parlaklığa göre sıralanır, sonra resmin **bütün** pikselleri en yakın merkeze (RGB'de Öklid mesafesi) atanır.
- Uniform azaltmadan farkı: renkler fotoğrafın kendi renklerinden seçilir. 10 renkle bile fotoğraf doğal görünür.
- *Kullanıldığı yer:* Cartoon Me Pro (ve dolayısıyla Time Machine 2020 Anime).

**[T13] HSV doygunluk ayarı**
HSV'ye çevir, S kanalını bir katsayıyla çarp (gerekirse sabit ekle), 0–255'e kırp, RGB'ye geri dön. Rengin tonu değişmez, sadece canlılığı değişir.
- *Kullanıldığı yer:* Neon Glow (×1.9 + 45), Studio Ghibli (mavi tonlarda ×1.35).

**[T13b] Palet eşleme**
Her piksele, sabit bir renk listesinden (palet) bir renk verilir. Hangi rengin seçileceği pikselin ton seviyesine bağlıdır.
- *Kullanıldığı yer:* Pop Art (4 renkten ara değerlenen paletler), Time Machine 1989 (4 yeşil ton).

**[T14] Ordered (Bayer) dithering**
4×4'lük Bayer matrisi 0–1 arası eşik değerleri içerir ve resim boyunca tekrar eder. Her pikselde `seviye = floor(gri × 3 + eşik)`. Arada kalan bir gri, komşu piksellerde bazen alt bazen üst seviyeye yuvarlanır. Uzaktan bakınca göz bu iki tonu karıştırır ve ara tonu görür. Az renkle (burada 4) daha çok ton varmış gibi gösterir.
- *Kullanıldığı yer:* Time Machine 1989 El Konsolu.

**[T15] Yoğunluk dönüşümleri**
- **Ters çevirme:** `255 − değer` (negatif).
- **Kontrast germe:** `(değer − min) / (max − min)`. En koyu piksel 0, en açık piksel 255 (veya 1) olur; soluk fotoğraflar tam aralığı kullanır.
- **Color dodge:** `alt × 255 / (255 − üst)`. Üst katman açıldıkça payda küçülür ve sonuç parlar. Pencil Sketch'te kâğıt beyazlığını üretir.
- *Kullanıldığı yer:* Pencil Sketch, Pop Art, Time Machine (1890, 1989).

**[T16] Gradient map**
Kontrast gerilmiş gri değer (0–1), iki renk arasındaki doğrunun üstünde bir nokta seçer: `renk = (1 − g) × koyu_renk + g × açık_renk`. Siyanotipte koyu renk Prusya mavisi, açık renk kâğıt beyazıdır. Tek boyutlu bir renk tablosudur.
- *Kullanıldığı yer:* Time Machine 1890 Siyanotip.

**[T17] Renk matrisi (sepia)**
Her piksel `[R, G, B]` vektörüdür; 3×3 bir matrisle çarpılır (bkz. Time Machine 1920). Her yeni kanal, eski üç kanalın ağırlıklı toplamıdır. NumPy'da bütün resim tek bir `rgb @ M.T` işlemiyle dönüştürülür.
- *Kullanıldığı yer:* Time Machine 1920.

**[T18] Reinhard renk aktarımı**
LAB uzayında her kanalın ortalaması ve standart sapması hedef resme eşitlenir: önce çıkarıp bölerek kaynağın renk karakteri "sıfırlanır", sonra çarpıp ekleyerek hedefinki uygulanır. Bizim eklememiz: büyütme oranı en fazla 3 kat, siyah-beyaz fotoğraflarda gürültünün patlamasını önlemek için.
- *Kullanıldığı yer:* Painting Palette, Find the Painting.

### Yumuşatma ve filtreleme

**[T3] Bilateral filtre**
Her piksel, komşularının ağırlıklı ortalamasıyla değiştirilir. Ağırlık **iki şeye** bağlıdır:
1. **Uzaklık:** yakın komşular daha çok etkiler (Gaussian gibi).
2. **Renk benzerliği:** rengi çok farklı olan komşu (kenarın öbür tarafı) neredeyse hiç etkilemez.

Bu yüzden düz bölgeler yumuşar ama kenarlar korunur ("edge-preserving smoothing"). Parametreler: çap 9, renk sigma 50, uzay sigma 7.
- *Kullanıldığı yer:* Cartoon Me Pro (3 kez).

**[T5] Gaussian blur**
Her piksel, komşularının çan eğrisi (Gaussian) ağırlıklı ortalamasıdır: `w(x, y) ∝ exp(−(x² + y²) / 2σ²)`. Yakın komşular daha çok etkiler. σ (veya çekirdek boyutu) büyüdükçe bulanıklık artar. Kenarları korumaz, her şeyi eşit yumuşatır.
- *Kullanıldığı yer:* Pencil Sketch, Neon Glow (hale), Cartoon Me Pro (XDoG'un içinde), Pop Art (Canny öncesi).

### Kenar tespiti

**[T7] Sobel**
3×3'lük iki türev çekirdeği yatay ve dikey parlaklık değişimini ölçer:

```
gx: [-1 0 1; -2 0 2; -1 0 1]     gy: gx'in transpozu
büyüklük = √(gx² + gy²)
```

Değişimin büyük olduğu yerler kenardır. Sonuç sürekli bir değerdir (ikili değil), bu yüzden kenarın gücüyle orantılı parlaklık verir.
- *Kullanıldığı yer:* Neon Glow, Cartoon Night (gökyüzünün pürüzsüzlük testi).

**[T8] Canny**
Çok aşamalı klasik kenar bulucu:
1. Gaussian ile gürültüyü azalt.
2. Sobel ile gradyanı ve yönünü bul.
3. **Non-maximum suppression:** kenarları 1 piksel kalınlığa incelt.
4. **Çift eşik + histerezis:** güçlü kenarları (yüksek eşik, burada 150) kabul et; zayıf kenarları (alt eşik, 60) sadece güçlü bir kenara bağlıysa tut.

Sonuç ikili (0/255), 1 piksel kalınlığında kenar haritasıdır.
- *Kullanıldığı yer:* Pop Art (konturlar), Technical Analysis (kenar yoğunluğu).

**[T9] XDoG (eXtended Difference of Gaussians)**
Winnemöller ve arkadaşlarının 2012'de yayımladığı stilize çizim tekniği.

```
D    = G_σ(gri) − G_1.6σ(gri)                  iki bulanıklığın farkı
çizgi = 1                         eğer D ≥ ε    (kâğıt)
çizgi = 1 + tanh(φ · (D − ε))     değilse       (yumuşak geçişle mürekkep)
```

- Bir kenar boyunca dar bulanıklık kenarı yakından takip eder, geniş bulanıklık takip edemez. Fark, kenarın koyu tarafında negatife düşer; orası çizgi olur.
- Düz bölgelerde iki bulanıklık eşittir, `D = 0`. ε = −0.002 olduğu için çizgi çizilmez.
- `tanh` sert bir eşik yerine yumuşak geçiş verir; çizgilerin kenarları kesik kesik değil pürüzsüz olur. φ = 150 geçişin keskinliğini belirler.
- σ (Line Thickness) çizgi kalınlığını belirler.
- *Kullanıldığı yer:* Cartoon Me Pro.

### Morfoloji

**[T10] Morfolojik genişletme (dilation)**
Her piksel, komşuluğundaki (burada 3×3) **en büyük** değeri alır. Parlak bölgeler ve çizgiler kalınlaşır.
- *Kullanıldığı yer:* Neon Glow (neon çekirdeğini kalınlaştırma).

### Yeniden boyutlandırma ve geometri

**[T19] Alan interpolasyonuyla küçültme (`INTER_AREA`)**
Yeni her piksel, ona düşen eski piksellerin ortalamasıdır. Küçültmede aliasing'i (titreşen desenler, kayıp ince çizgiler) önleyen en uygun yöntemdir.
- *Kullanıldığı yer:* Pixel Art, Time Machine 1989, Pop Art (döşeme), yüklemede büyük fotoğrafın 1600 piksele küçültülmesi.

**[T20] En yakın komşu büyütme (`INTER_NEAREST`)**
Yeni her piksel, en yakın eski pikselin değerini kopyalar; ara değer üretmez. Keskin kare bloklar oluşur.
- *Kullanıldığı yer:* Pixel Art, Time Machine 1989.

**[T26] Döşeme (tiling)**
Küçültülmüş kopyalar ızgara şeklinde birleştirilir (`np.concatenate`). Toplam boyut girişle tam aynı olacak şekilde hesaplanır.
- *Kullanıldığı yer:* Pop Art (2×2 Warhol).

### Karıştırma ve kompozisyon

**[T21] Doğrusal / alfa karıştırma (maskeli dahil)**
`sonuç = (1 − α) × A + α × B`. α sabitse (yoğunluk ayarları) bütün resim aynı oranda karışır. α bir **maske** ise her piksel farklı oranda karışır:
- **Vinyet:** α merkezden uzaklığın karesiyle artar ve köşeler kararır (Time Machine 1890 ve 1920).
- *Kullanıldığı yer:* Sketch, Painting Palette, Time Machine, Cartoon Night (gökyüzü geçişi), Studio Ghibli (kahverengi çizgiler).

**[T23] Çarpımsal karıştırma**
`sonuç = A × B` (B 0–1 arası). B = 1 olan yer değişmez, B = 0 olan yer siyah olur. Mürekkebi kâğıda basmak gibidir.
- *Kullanıldığı yer:* Cartoon Me Pro (çizgiler × renkler).

**[T24] Toplamalı karıştırma**
`sonuç = A + B`, 255'e kırpılır. Işık birikmesini taklit eder; parlak üstüne parlak daha parlak olur.
- *Kullanıldığı yer:* Neon Glow, Cartoon Night (ışık hâlesi).

### Gürültü

**[T25] Gaussian gürültü (film greni)**
Her piksele ortalaması 0 ve standart sapması σ olan normal dağılımlı rastgele bir sayı eklenir (1920'de σ = 18, 1890'da σ = 8). Eski filmlerin kumlu dokusunu taklit eder. Tohum sabit olduğu için sonuç tekrarlanabilir.
- *Kullanıldığı yer:* Time Machine 1890 ve 1920.

### Cartoon stilleri için eklenen teknikler

**[T28] Morfolojik açma ve kapama**
- **Açma (opening)** = önce erozyon, sonra dilation. Kernelden küçük beyaz lekeleri siler, büyük şekillere dokunmaz.
- **Kapama (closing)** = önce dilation, sonra erozyon. Kernelden küçük siyah delikleri doldurur (ten maskesinde gözler ve kaşlar).
- *Kullanıldığı yer:* Cartoon Night (gökyüzü maskesindeki delikleri kapama).

**[T29] Bağlı bileşenler (connected components)**
İkili bir maskede birbirine değen beyaz pikseller tek bir "bileşen" olarak etiketlenir; her bileşenin alanı, çevreleyen dikdörtgeni ve üst kenara değip değmediği ölçülür.
- *Kullanıldığı yer:* Cartoon Night (üst kenara bağlı büyük gökyüzü parçaları; küçük ve derli toplu ışık bölgeleri).

**[T32] Halftone (Ben-Day noktaları)**
Baskıda gri tonlar farklı büyüklükte noktalarla elde edilir. Koordinatlar 45° döndürülür (`u = (x + y)/√2`, `v = (x − y)/√2`) ve nokta boyutuna göre modülo alınarak her pikselin ızgara hücresindeki yeri bulunur. Hücre merkezine uzaklığı yarıçaptan küçük olan pikseller noktanın içindedir. Yarıçap = `boyut/2 × √karanlık`.
- *Kullanıldığı yer:* Spider-Verse Comic.

**[T33] Tarama (hatching)**
`(x − y) mod 7 < 2` koşulu her 7 pikselde bir 2 piksel kalınlığında çapraz çizgi üretir. Sadece en karanlık bölgelere uygulanır; çizgi romanlardaki kalemle gölgelendirmeyi taklit eder.
- *Kullanıldığı yer:* Spider-Verse Comic.

**[T34] Morfolojik erozyon**
Dilation'ın tersi: her piksel komşuluğundaki **en küçük** değeri alır. Çizgi haritasında mürekkep 0'a yakın olduğu için erozyon mürekkebi büyütür, yani çizgiler kalınlaşır.
- *Kullanıldığı yer:* Spider-Verse Comic (2×2).

**[T35] RGB kanal kayması**
Renkli baskıda her renk ayrı bir kalıpla basılır. Kalıplar tam hizalanmazsa kenarlarda renkli hayaletler oluşur. Kırmızı kanal sağa, mavi kanal sola `np.roll` ile kaydırılarak bu etki taklit edilir.
- *Kullanıldığı yer:* Spider-Verse Comic.

**[T36] Mean shift filtreleme**
Her piksel, (konum + renk) uzayında belirli bir yarıçap içindeki piksellerin ortalamasına doğru kaydırılır ve bu, piksel hareket etmeyi bırakana kadar tekrarlanır. Konum yarıçapı (16 piksel) ne kadar uzağa bakılacağını, renk yarıçapı (Paint Softness) hangi renklerin "benzer" sayılacağını belirler. Benzer renkler düz lekelerde birleşir, farklı renkler arasındaki kenarlar korunur.
- *Kullanıldığı yer:* Studio Ghibli.

**[T37] Bilinear büyütme**
Yeni her piksel, en yakın 4 eski pikselin uzaklığa göre ağırlıklı ortalamasıdır. En yakın komşunun tersine yumuşak geçiş üretir; Ghibli'de boya lekelerinin kenarlarını yumuşatmak için tercih edilir.
- *Kullanıldığı yer:* Studio Ghibli.

**[T38] Median filtre**
Her piksel, komşuluğundaki değerlerin **ortancasıyla** değiştirilir. Tek tük farklı değerleri (tuz-biber gürültüsü, etiket haritasındaki minik adacıklar) tamamen siler, kenarları bulanıklaştırmaz. Etiket haritalarında ortalama anlamsız olduğu için (sınıf numaralarının ortalaması alınmaz) ortanca tercih edilir.
- *Kullanıldığı yer:* `flat_regions` (Cartoon Night, Spider-Verse).

**[T39] Distance transform**
İkili bir maskedeki her beyaz pikselin en yakın siyah piksele uzaklığını hesaplar. En büyük değer, maskenin "en derin", yani kenarlardan en uzak noktasıdır.
- *Kullanıldığı yer:* Cartoon Night (ay, gökyüzünün en geniş boş noktasına konur ve yarıçapı o boşluğa göre seçilir).

---

## 4. Technical Analysis paneli (`analysis.py`)

Her filtre uygulandığında orijinal ve işlenmiş resim şu ölçütlerle karşılaştırılır:

| Ölçüt | Nasıl hesaplanır | Ne gösterir |
|---|---|---|
| **Yoğunluk histogramı** | Gri tonlamadaki her değerin (0–255) piksellerin yüzde kaçı olduğu | Resmin genel olarak karardığını veya açıldığını; ortalama parlaklık değişimi de yazılır |
| **Histogram mesafesi** | İki histogramın farkının mutlak toplamının yarısı (%0 = aynı, %100 = tamamen farklı) | Ton dağılımının ne kadar değiştiği |
| **Benzersiz renk sayısı** | Her RGB üçlüsü tek bir 24 bitlik sayıya paketlenip farklı değerler sayılır | Renk azaltmanın gerçekten çalıştığını. Kedi fotoğrafında: orijinal 123.402 renk, Pixel Art 48, Cartoon Me Pro çizgisiz tam 10, çizgilerle yaklaşık 3.300 (yumuşak `tanh` geçişli çizgiler ara tonlar ekler) |
| **Kenar yoğunluğu** | Canny kenarı olan piksellerin yüzdesi | Filtrenin detayı artırıp azalttığını |
| **RGB kanal ortalamaları** | Her kanalın ortalaması | Renk tonu kaymalarını (Time Machine'in sepya döneminde mavi düşer, kırmızı artar) |
| **İşlem süresi** | Her filtre adımının milisaniye cinsinden süresi | Canlı yarışma için hız |

---

## 5. Sunum için iş bölümü önerisi

Bütün üyelerin her şeyi ezberlemesi gerekmez. Herkesin **2-3 filtreyi derinlemesine**, geri kalanları da Bölüm 1'deki tablo düzeyinde bilmesi yeterlidir. Bölüm 2.8'deki ortak yapı taşlarını herkes bilmeli; Cartoon Night ve Spider-Verse onlara dayanıyor.

| Üye | Derinlemesine | Sözlükte sorumlu olduğu teknikler |
|---|---|---|
| 1 | Cartoon Me Pro, Cartoon Night | T3, T9, T12, T28, T29, T38, T39 |
| 2 | Pencil Sketch, Neon Glow | T5, T7, T10, T13, T15, T24 |
| 3 | Pixel Art, Pop Art | T8, T11, T13b, T19, T20, T26 |
| 4 | Spider-Verse Comic, Studio Ghibli | T32, T33, T34, T35, T36, T37 |
| 5 | Painting Palette + oyun, Time Machine + Technical Analysis | T1, T14, T16, T17, T18, T21, T25, Bölüm 4 |
