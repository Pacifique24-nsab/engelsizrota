# Legion YOLOv8 sunucusu

EngelsizRota sayfasına **YOLOv8** tespiti sağlayan küçük Python sunucusu.
Lenovo Legion'da **NVIDIA GPU (CUDA)**, MacBook'ta **Apple GPU (MPS)**, GPU yoksa **CPU** kullanır — kendisi seçer.

```
Tarayıcı (Legion webcam)  ──JPEG kareler──▶  server.py (YOLOv8, GPU)  ──JSON tespitler──▶  HUD + sesli uyarı + harita
```

## 1. Kurulum ve çalıştırma

**Lenovo Legion (Windows):**
1. [Python 3.12](https://www.python.org/downloads/) kurun ("Add python.exe to PATH" kutusunu işaretleyin).
2. `legion-server` klasöründe **`baslat-windows.bat`** dosyasına çift tıklayın.
   İlk açılışta paketleri kurar (birkaç dakika). Sonraki açılışlarda doğrudan başlar.
3. Pencerede `GPU (CUDA) hazir: True` ve `Donanım: GPU (CUDA): NVIDIA ...` yazmalı.
   `False` yazıyorsa NVIDIA sürücüsünü güncelleyin; gerekirse PyTorch komutunu
   [pytorch.org](https://pytorch.org/get-started/locally/) seçicisinden (Windows · Pip · CUDA) alın.
4. Windows Güvenlik Duvarı sorarsa **Özel ağlar** için izin verin (aynı Wi-Fi'deki cihazlar bağlanabilsin).

**MacBook:** `legion-server` klasöründe **`baslat-mac.command`** dosyasına çift tıklayın
(veya Terminal'de `./baslat-mac.command`).

**Elle:**
```bash
pip install -r requirements.txt
python server.py
```

## 2. Sayfada kullanma
1. Sunucuyu çalıştıran bilgisayarda tarayıcıda **http://localhost:8000** açın (aynı uygulama, sunucudan gelir).
2. **Kamera kaynağı:** "Bu cihazın kamerası" → Legion webcam'ini seçin → **▶ Kamerayı başlat**.
3. **Aktif ML / AI Motoru:** "Lenovo Legion GPU (YOLOv8 WebSocket)" → **Legion Bağlan**.
4. "Kamera karelerini Legion'a gönder" işaretli kalsın. Model kutusunda **YOLOv8 · GPU** görünür.

GitHub Pages bağlantısından da (`https://pacifique24-nsab.github.io/engelsizrota/`) aynı bilgisayardaki
sunucuya `ws://localhost:8000/ws` ile bağlanılabilir; Chrome "yerel ağ / bu cihaz" izni sorarsa **İzin ver**.

## 3. Seçenekler
| Komut | Ne yapar |
|---|---|
| `python server.py --model best.pt` | Kendi eğittiğiniz modeli kullanır (basamak, çukur, bordür… sınıfları otomatik Türkçeleşir) |
| `python server.py --model yolov8s.pt` | Daha doğru ama daha yavaş hazır model |
| `python server.py --source "http://deneyap.local:81/stream"` | **Deneyap kamerasını sunucu okur**, tespitleri tüm sayfalara yayınlar, görüntüyü `/stream` adresinden verir |
| `python server.py --source 0` | Sunucu bilgisayarın kendi kamerasını okur (o zaman tarayıcıda kamerayı açmayın) |
| `python server.py --conf 0.4 --imgsz 480` | Güven eşiği / hız ayarı |

Adresler: `/` uygulama · `/ws` WebSocket · `/health` durum · `/stream` ve `/capture` sunucu kamerası (yalnızca `--source` ile).

## 4. Aynı Wi-Fi'deki diğer cihazlar
Başlangıç ekranındaki `http://<IP>:8000` adresini iPad/telefonda açabilirsiniz. Bu adres **http** olduğu için o cihazların
kendi kamerası ve GPS'i açılmaz; görüntü ve tespit için sunucunun `--source` kamerasını kullanın
(Kamera kaynağı: Deneyap → adres `http://<IP>:8000/stream`, ML: Legion).
