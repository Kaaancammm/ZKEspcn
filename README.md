## Genel Bakış
`v2.0` sürümü, düşük çözünürlüklü (`320x240`) ve JPEG sıkıştırmalı kolonoskopi video akışlarını gerçek zamanlı olarak 4 kat (`1280x960`) ölçekleyen **RESPCN V2** mimarisini, ağ paket kayıplarını telafi eden **XOR FEC** katmanını ve 3 panelli canlı karşılaştırma arayüzünü içerir.

## Mimari ve Teknik Yenilikler
* **RESPCN V2 Ağı:** Genişletilmiş evrişim (`dilation=2`), ECA kanal dikkat mekanizması ve PixelShuffle katmanlarıyla 74.131 parametrelik hafif yapı.
* **Kayıp Fonksiyonu:** Doku keskinliğini ve damar sınırlarını korumak için Charbonnier ve Sobel Kenar Kaybı bileşimi.
* **Görüntü Kararlılığı:** Bicubic taban kolunda kenar koruyan bilateral ön filtreleme ve hareket kontrollü zamansal yumuşatma (`EMA`).
* **Ağ Dayanıklılığı:** UDP akışı üzerinde 4'lü grup yapısına sahip XOR Forward Error Correction (`FEC_GRUP = 4`) ile tek paket kayıplarının anlık onarımı.

## Deneysel Performans Metrikleri
Model, HyperKvasir veri setindeki 358 eğitim videosundan elde edilen 14.137 kare ile 60 epoch eğitilmiş ve daha önce görülmemiş 15 bağımsız test videosu (2.250 kare) üzerinde doğrulanmıştır:

| Metrik | Bicubic (Temel) | RESPCN V2 | Kazanım / Sonuç |
| :--- | :---: | :---: | :---: |
| **Ortalama PSNR** | 28,95 dB | **29,55 dB** | **+0,591 dB** (15/15 videoda üstün) |
| **Ortalama SSIM** | 0,8807 | **0,8954** | **+0,0147** (15/15 videoda üstün) |
| **Model Çıkarım Süresi (T4 GPU)** | — | **6,34 ms** | **158 FPS** |
| **Uçtan Uca Yerel Akış (CUDA)** | — | **17–19 ms** | **~55 FPS** (Ön/son işleme dahil) |
| **Kare Kaybı (%4 Paket Kaybı)** | %31,6 (79/250) | **%5,2 (13/250)** | **%83,5 kayıp azalması** (81 paket onarıldı) |

## Sürüm İçeriği
* `canli_yayin_v2.py`: Temel Bicubic, RESPCN V2 + EMA ve 10x Fark Haritası panellerini yan yana gösteren canlı UDP yayın ve analiz uygulaması (`N` ile sonraki vaka, `Q` ile çıkış).
* `video_indir.py`: HyperKvasir veri setinin farklı klinik kategorilerinden örnek test videolarını indiren yardımcı betik.
* `residual_espcn_4x_v2.pth`: Tam veri seti üzerinde eğitilmiş model ağırlık dosyası.
* `gercek_kolonoskopi_test.mp4`: Ek indirme gerektirmeden doğrudan test yapılabilmesi için örnek kolonoskopi videosu.

## Hızlı Kurulum ve Çalıştırma
```powershell
uv venv
uv pip install torch torchvision --index-url [https://download.pytorch.org/whl/cu124](https://download.pytorch.org/whl/cu124)
uv pip install opencv-python numpy requests urllib3 remotezip

# Farklı klinik vaka videoları indirmek için:
uv run video_indir.py

# 3 panelli canlı karşılaştırma akışını başlatmak için:
uv run canli_yayin_v2.py
