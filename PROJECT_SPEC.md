# Cartoon Me! – Creative Photo Filter Battle

> Original planning brief. See sections 13–14 for course requirements and deliverables, and [README.md](README.md) for current behavior and setup.

Üniversitede CS4007 Digital Image Processing dersi için 5 kişilik bir ekip olarak iki haftalık bir proje geliştiriyoruz. Ben kullanıcı arayüzü, sistem entegrasyonu ve Sepia Filter algoritmasından sorumluyum.

Şu anda yalnızca projenin temelini oluşturmak istiyorum. Diğer ekip üyeleri kendi görüntü işleme algoritmalarını daha sonra geliştirecek. Cuma günü ekip toplantısında ek özelliklere karar vereceğiz.

Açık olan proje klasöründe aşağıdaki gereksinimlere uygun bir uygulama oluştur. Sadece kod önerme; gerekli dosyaları doğrudan oluştur, bağımlılıkları yükle ve uygulamayı test et.

## 1. Project Overview

Project Name: Cartoon Me!

Kullanıcıların kendi fotoğraflarını yükleyebildiği, klasik Digital Image Processing algoritmalarıyla farklı sanatsal filtreler uygulayabildiği ve sonuçları indirebildiği interaktif bir fotoğraf düzenleme uygulaması geliştiriyoruz.

Uygulamanın tamamı klasik görüntü işleme yöntemlerini kullanmalı. Generative AI, pretrained image generation models veya harici AI editing API kullanılmamalı.

## 2. Technologies

- Python
- OpenCV
- NumPy
- Streamlit
- Pillow
- Matplotlib
- Git / GitHub

Uygulama tamamen localde çalışmalı ve kurulum tamamlandıktan sonra internet bağlantısına ihtiyaç duymamalı.

macOS ve Windows ile uyumlu olmalı. Python virtual environment (.venv) oluştur ve bağımlılıkları requirements.txt dosyasına ekle.

Gereksiz kütüphaneler kullanma. Veritabanı, kullanıcı hesabı, login sistemi, backend sunucusu veya harici API oluşturma.

## 3. Project Structure

Aşağıdaki modüler proje yapısını oluştur:

```text
CartoonMe/
├── app.py
├── filters/
│   ├── __init__.py
│   ├── sepia.py
│   ├── cartoon.py
│   ├── sketch.py
│   └── pixel_art.py
├── utils/
│   ├── __init__.py
│   ├── image_utils.py
│   └── filter_loader.py
├── assets/
│   └── styles.css
├── tests/
│   ├── test_filters.py
│   └── test_image_utils.py
├── test_images/
│   └── .gitkeep
├── .streamlit/
│   └── config.toml
├── analysis.py
├── .gitignore
├── requirements.txt
└── README.md
```

Gerekli küçük iyileştirmeleri yapabilirsin ancak proje yapısını gereksiz yere karmaşıklaştırma.

Cartoon, Pencil Sketch ve Pixel Art algoritmalarını geliştirme. Bunlar diğer ekip üyelerinin sorumluluğunda olacak. Bu dosyaları açıklayıcı yorumlar ve ortak standarda uygun, henüz tamamlanmamış bağlantı noktalarıyla oluştur.

Şimdilik yalnızca Sepia Filter gerçek anlamda çalışan bir filtre olacak.

## 4. Dynamic Filter Loading System

Projenin en önemli özelliklerinden biri kolayca yeni filtre eklenebilmesi olmalı.

Her ekip üyesi istediği kadar filtre geliştirebilmeli. Örneğin bir ekip üyesi neon.py, emboss.py veya negative.py isimli yeni bir dosya oluşturabilmeli.

Yeni filtre ortak kod standardına uygun olduğu sürece uygulama:

- Filtreyi otomatik algılamalı.
- Filtreyi seçim menüsüne otomatik eklemeli.
- Filtrenin adını ve açıklamasını göstermeli.
- Filtrenin parametrelerine göre otomatik slider veya uygun input bileşeni oluşturmalı.
- Apply Filter butonuna basıldığında ilgili algoritmayı çalıştırmalı.

Yeni bir filtre eklemek için app.py dosyasının değiştirilmesi gerekmemeli.

Her filtre dosyasında ortak bir metadata standardı oluştur. Metadata içerisinde şu bilgiler bulunmalı:

- Unique filter ID
- Display name
- Description
- DIP techniques
- Parameters
- Parameter types
- Minimum values
- Maximum values
- Default values
- Step values
- Implementation status

Tamamlanmamış filtreleri gerçek çalışan filtreler gibi gösterme. Bunları devre dışı bırak veya "Coming Soon" olarak işaretle.

Filtre yükleme sırasında bir modülde hata oluşursa bütün uygulamanın çökmesini engelle ve anlaşılır bir hata mesajı göster.

## 5. Shared Image Processing Standards

Tüm ekip üyelerinin kullanacağı ortak görüntü formatı:

- Input: NumPy ndarray
- Output: NumPy ndarray
- Color format: RGB
- Data type: uint8
- Pixel range: 0–255
- Shape: (height, width, 3)

Her filtre dosyasında ortak bir fonksiyon standardı kullan:

```python
def apply(image, **params):
    ...
```

Kurallar:

- Filtreler orijinal input görüntüsünü doğrudan değiştirmemeli.
- Her filtre yeni bir görüntü matrisi döndürmeli.
- OpenCV BGR formatı kullanılıyorsa gerekli dönüşümler filtre içerisinde yapılmalı.
- Grayscale sonuçlar ortak RGB çıktı formatına dönüştürülmeli.
- Filtreler içerisinde Streamlit arayüz kodu bulunmamalı.
- Dosya yükleme ve export işlemleri filtre algoritmalarından bağımsız olmalı.
- Filtreler daha önce görülmemiş farklı boyutlardaki fotoğraflarda çalışabilmeli.
- Hardcoded görüntüler veya önceden hazırlanmış sonuçlar kullanılmamalı.

Bu standartları README dosyasında detaylı olarak açıkla.

## 6. My Image Processing Algorithm – Sepia Filter

Benim sorumluluğum olan sepia.py dosyasını geliştir.

Sepia dönüşümünü hazır bir sanatsal filtre fonksiyonu kullanarak değil, RGB kanallarına matematiksel dönüşüm uygulayarak gerçekleştir.

Kullanılacak formüller:

R_new = 0.393R + 0.769G + 0.189B

G_new = 0.349R + 0.686G + 0.168B

B_new = 0.272R + 0.534G + 0.131B

Sonuçların 0–255 aralığında kalmasını sağla.

Ayarlanabilir iki parametre ekle:

1. Sepia Intensity: 0.0–1.0, default 1.0
2. Brightness: 0.5–1.5, default 1.0

Intensity parametresi orijinal görüntü ile sepia görüntüsünü belirlenen oranda birleştirmeli.

Brightness parametresi görüntü parlaklığını değiştirmeli.

Kodun içerisinde formülleri, matris işlemlerini, clipping işlemini ve parametrelerin etkisini açıklayan yorum satırları kullan.

Ben bu algoritmayı ders sunumunda anlatacağım. Bu nedenle gereksiz karmaşık kod yazma ve algoritmanın matematiksel mantığının anlaşılabilir olmasını sağla.

## 7. User Interface Design

Uygulamanın tüm arayüzü İngilizce olmalı.

Modern ve profesyonel bir creative photo studio tasarımı oluştur.

Tasarım özellikleri:

- Dark mode
- Koyu lacivert veya koyu gri arka plan
- Mor, mavi ve pembe vurgu renkleri
- Modern gradient detaylar
- Yuvarlatılmış köşeler
- Okunaklı yazılar
- Geniş fotoğraf düzenleme alanı
- Minimal ve düzenli görünüm
- Gereksiz animasyonlardan uzak tasarım
- İnternetten yüklenen font veya görsellere bağımlı olmamalı

### Header

- Cartoon Me!
- Creative Photo Studio
- Kısa bir proje açıklaması

### Left Control Panel

- Upload Image
- JPG, JPEG ve PNG desteği
- Filter Selection
- Dynamic Filter Parameters
- Apply Filter
- Undo
- Reset Image
- Reset Parameters

Seçilen filtreye göre parametre alanları otomatik değişmeli.

### Main Workspace

Orijinal ve işlenmiş fotoğrafları eşit büyüklükte yan yana göster.

Sol taraf:
- Original Image

Sağ taraf:
- Processed Image

Fotoğrafların aspect ratio değerlerini koru. Görüntüleri esnetme veya gereksiz şekilde kırpma.

Fotoğraf yüklenmediğinde düzenli bir empty state göster.

### Filter History

Uygulanan filtrelerin sırasını gösteren bir alan oluştur.

Her işlem için uygulanan filtrenin adını ve parametre değerlerini sakla.

### Export

- Download PNG
- Download JPG

İndirilen dosya gerçek işlenmiş görüntü olmalı. Ekran görüntüsü veya arayüz görüntüsü olmamalı.

## 8. Sequential Filter Application

Kullanıcı bir fotoğrafa birden fazla filtreyi üst üste uygulayabilmeli.

Örneğin:

Original Image → Cartoon → Sepia → Pixel Art

Her yeni filtre bir önceki filtrenin çıktısına uygulanmalı.

Kurallar:

- Orijinal fotoğraf her zaman korunmalı.
- Apply Filter her tıklandığında seçilen filtre mevcut işlenmiş görüntüye uygulanmalı.
- Slider değerlerini değiştirmek tek başına yeni bir filtre işlemi başlatmamalı.
- Undo son uygulanan filtreyi geri almalı.
- Reset Image bütün filtreleri kaldırarak orijinal görüntüye dönmeli.
- Reset Parameters yalnızca seçilen filtrenin parametrelerini varsayılan değerlerine döndürmeli.
- Filter History uygulanan işlemleri doğru sırada göstermeli.
- Yeni fotoğraf yüklendiğinde önceki fotoğrafın işlem geçmişi temizlenmeli.
- Export her zaman ekranda gösterilen güncel sonucu indirmeli.

Streamlit session_state kullanarak görüntüleri, parametreleri ve işlem geçmişini yönet.

Gereksiz bellek kullanımını önle.

## 9. Technical Analysis

Arayüzde ileride teknik analizlerin eklenebileceği bir Technical Analysis bölümü için yer ayır.

Olası analizler:

- Intensity Histogram
- Processing Time
- Unique Color Count
- Edge Density
- Parameter Comparison

Şimdilik bu analizleri geliştirme. analysis.py dosyasında açıklayıcı yorumlar ve bağlantı noktaları oluştur.

Gerçek olmayan değerler veya sahte grafikler gösterme.

## 10. Future Features

Aşağıdaki özelliklere ekip toplantısında karar verilecek:

- Additional creative filters
- Game or audience interaction
- Surprise Me
- Guess the Filter
- Advanced technical analysis
- Additional interface improvements

Şimdilik bunları geliştirme.

Art Battle Mode, süre sayacı, oylama, puanlama veya ayrı bir yarışma sistemi oluşturma.

Ancak mevcut proje mimarisi bu özelliklerin ileride eklenmesine izin vermeli.

## 11. Team Responsibilities

Geçici görev dağılımı:

Member 1:
- Interface
- System Integration
- Sepia Filter
- README
- Shared project infrastructure

Member 2:
- Cartoon Filter
- Optional additional filters

Member 3:
- Pencil Sketch Filter
- Optional additional filters

Member 4:
- Pixel Art Filter
- Optional additional filters

Member 5:
- Creative Filters
- Technical Analysis
- Optional additional filters

Görev dağılımı cuma günü ekip toplantısında kesinleşecek.

Her ekip üyesi istediği kadar farklı filtre geliştirebilir. Proje sabit sayıda filtreyle sınırlandırılmamalı.

## 12. README.md

README dosyası bütün ekip üyelerinin ortak proje rehberi olacak.

Ekip üyeleri kendi AI coding assistant araçlarına bu README dosyasını verecek ve buna uygun kod geliştirecek.

README dosyasını İngilizce ve detaylı hazırla.

Aşağıdaki başlıkları ekle:

- Project Overview
- Course Requirements
- Project Structure
- Technologies
- Team Responsibilities
- Installation for macOS
- Installation for Windows
- How to Run the Application
- Shared Image Format Standards
- Filter Metadata Standard
- Filter Function Standard
- How to Create a New Filter
- How to Add Adjustable Parameters
- How Dynamic Filter Loading Works
- Sequential Filter Application
- GitHub Collaboration Workflow
- Testing Instructions
- AI Usage Policy
- Competition Rules
- Required Deliverables
- Current Development Status
- Future Features

Yeni filtre eklemek isteyen bir ekip üyesinin takip edeceği adımları örnek bir filtre dosyası üzerinden açıkla. Çalışan Sepia filtresini referans olarak kullan.

AI coding assistants için ayrıca şu kuralları belirt:

- Read the README before writing code.
- Follow the shared image format.
- Follow the filter metadata standard.
- Do not modify other team members' filters unnecessarily.
- Do not redesign the application architecture.
- Do not modify app.py when adding a standard filter.
- Keep algorithms independent from the user interface.
- Use classical Digital Image Processing techniques.
- Do not use generative image models or external image editing APIs.

## 13. Official Course Requirements

Projenin tamamlanmış versiyonu aşağıdaki zorunlu gereksinimleri karşılamalı:

- Working interactive application
- User-selected photograph upload
- Cartoon effect
- Pencil-sketch effect
- Pixel-art effect
- At least three meaningful DIP techniques
- Smoothing
- Edge detection
- Intensity transformation
- Color quantization
- Resizing
- At least two adjustable processing parameters
- Side-by-side original and processed views
- Export option
- Original filters or creative combinations
- Game or audience-interaction element
- At least one meaningful technical analysis
- Successful operation on previously unseen inputs
- No hardcoded outputs
- All members must understand the algorithms

AI coding assistants may be used for code generation, debugging, interface design, learning and documentation. However, the submitted application must itself execute the relevant image processing algorithms.

No source-code modification is allowed during the live competition.

Bu gereksinimleri README dosyasına ekle ancak hepsini şu anda gerçekleştirmeye çalışma. Tamamlanan ve ileride yapılacak özellikleri birbirinden ayır.

## 14. Required Deliverables

README içerisinde şu teslim gereksinimlerini belirt:

- Complete source code and necessary application files
- README with dependencies and installation instructions
- Project report, maximum 10 pages
- Objectives
- Algorithms
- Workflow
- Sample results
- Technical analysis
- Creative features
- Each member's contribution
- Redistributable sample input images
- Demonstration video, maximum 5 minutes
- Submission through LMS before the project presentation

Teslim tarihi henüz açıklanmadı.

## 15. GitHub Preparation

.gitignore oluştur.

Aşağıdaki dosya ve klasörlerin GitHub'a yüklenmesini engelle:

- .venv
- __pycache__
- .DS_Store
- .pytest_cache
- .env
- Temporary files
- User-uploaded private photographs

Mevcut Git reposu yoksa local Git reposu başlatabilirsin.

Ancak benim onayım olmadan GitHub remote repository oluşturma, commit veya push yapma.

## 16. Testing

Proje tamamlandıktan sonra:

1. Python ortamını kontrol et.
2. Virtual environment oluştur.
3. Gerekli kütüphaneleri yükle.
4. Import ve syntax hatalarını kontrol et.
5. Sepia algoritmasını test et.
6. Görüntü yükleme altyapısını test et.
7. RGB formatı ve uint8 dönüşümlerini test et.
8. Dinamik filtre algılama sistemini test et.
9. Filtrelerin üst üste uygulanmasını test et.
10. Undo ve Reset işlemlerini test et.
11. PNG ve JPG export işlemlerini test et.
12. Streamlit uygulamasının açıldığını kontrol et.
13. Tespit edilen hataları düzelt.

Testlerde küçük sentetik NumPy görüntüleri kullanabilirsin. Test amacıyla oluşturulan görüntüleri gerçek proje çıktısı olarak sunma.

Gerçekleştirmediğin testleri başarılı olarak raporlama.

Uygulama şu komutla çalıştırılabilmeli:

```bash
python -m streamlit run app.py
```

## 17. Final Instructions

Gereksiz özellikler geliştirme. Şu anda amacımız tamamlanmış bir yarışma projesi değil, çalışan ve kolayca genişletilebilen sağlam bir proje temeli oluşturmak.

Önce kısa bir uygulama planı oluştur ve ardından dosyaları doğrudan oluştur. Yalnızca plan sunup durma.

İşlem sonunda bana Türkçe olarak:

- Oluşturduğun dosyaları
- Tamamlanan özellikleri
- Henüz geliştirilmemiş özellikleri
- Çalıştırdığın testleri ve sonuçlarını
- Sepia algoritmasının nasıl çalıştığını
- Uygulamayı nasıl başlatacağımı
- Yeni bir filtrenin nasıl ekleneceğini

açıkla.

Kodların bilgisayar mühendisliği öğrencilerinin anlayabileceği, okunabilir ve modüler bir yapıda olmasına dikkat et.
