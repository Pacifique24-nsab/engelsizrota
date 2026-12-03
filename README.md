# EngelsizRota · Akıllı Engel & Rota Asistanı

Engelli bireyler için yapay zekâ destekli erişilebilir yaya rotası ve engel uyarı asistanı.
Kırıkkale Üniversitesi · Gazi AI Tech 2026 Final · Akıllı Şehirler

**Canlı uygulama:** https://pacifique24-nsab.github.io/engelsizrota/

## Nasıl kullanılır / How to use
1. Bağlantıyı Chrome'da açın (telefon, iPad, dizüstü, MacBook — hepsi çalışır).
2. **Kamera kaynağı:** “Bu cihazın kamerası” → kullanmak istediğiniz kamerayı seçin.
3. **Aktif ML / AI Motoru:** “Bu cihazda (COCO-SSD · GPU / WebGL)”.
4. **▶ Kamerayı başlat** → kamera ve konum iznine **İzin ver**.

Nesne tespiti cihazın kendi ekran kartında (GPU) çalışır; sunucu veya IP adresi gerekmez.
Object detection runs on the device's own GPU in the browser — no server or IP address needed.

## Özellikler / Features
- Canlı kamera + HUD kutuları (COCO-SSD, TensorFlow.js, WebGL)
- Çok duyulu uyarı merkezi (Türkçe sesli uyarı, bip, titreşim)
- Haritada engel işaretleme ve engelden kaçınan rota (OSRM + Leaflet)
- Lenovo Legion Glasses için Gözlük HUD modu
- GeoJSON engel raporu

## YOLO sunucusu: 33 engel türü + dış hat (isteğe bağlı)
Daha güçlü tespit için `yolo-server/` klasöründeki sunucuyu herhangi bir bilgisayarda çalıştırın
(NVIDIA GPU, Apple GPU veya CPU). Varsayılan model **YOLOE-26**: eğitim gerektirmeden merdiven, bordür, çukur/bozuk zemin,
koni, bariyer, direk, araç, insan… dahil 33 engel türünü tanır ve dış hatlarını çizer.
Windows'ta `baslat-windows.bat`, Mac'te `baslat-mac.command`. Ayrıntılar: [yolo-server/README.md](yolo-server/README.md).

## Yerel donanım modu / Local hardware mode
Deneyap Kart kamerası, mesafe sensörü ve YOLO sunucusu yerel ağda `http://` ile çalışır.
Tarayıcılar `https://` sayfadan `http://` cihazlara erişimi engellediği için bu modlar
uygulama yerel sunucudan (ör. `http://localhost:8000` veya sunucu bilgisayarın / Raspberry Pi'nin adresi) açıldığında kullanılır.

## Ekip
Arda Mira Demirci · Elif Kaplan · Kübra Aydın · Meriç Aydoğdu
Danışmanlar: Doç. Dr. Hacı Mehmet Alakaş · Dr. Öğr. Üyesi Mustafa Yurdakul
