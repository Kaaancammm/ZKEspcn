import math
import os
import random
import socket
import struct
import threading
import time

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

# =====================================================================
# 1. DOSYA VE AKIŞ AYARLARI
# =====================================================================
ZKESPCN_AGIRLIK_ADAYLARI = ["zkespcn_4x.pth", "residual_espcn_4x_v2.pth"]
V1_ADAY_DOSYALAR = ["residual_espcn_4x_v1.pth", "residual_espcn_4x.pth", "espcn_4x_v1.pth"]
VIDEO_KLASORU = "test_videolari"
CIKTI_VIDEO = "sonuc_v1_vs_zkespcn.mp4"

MODEL_ZKESPCN_YOLU = next((p for p in ZKESPCN_AGIRLIK_ADAYLARI if os.path.exists(p)), None)
if MODEL_ZKESPCN_YOLU is None:
    raise FileNotFoundError("ZKESPCN ağırlık dosyası bulunamadı!")
MODEL_V1_YOLU = next((p for p in V1_ADAY_DOSYALAR if os.path.exists(p)), None)
if MODEL_V1_YOLU is None:
    raise FileNotFoundError(
        "V1 ağırlık dosyası bulunamadı! Kıyas için gerçek eğitilmiş V1 ağırlığı gerekir "
        "(import sırasında mini eğitim yapmak adil bir kıyas vermez).")

video_listesi = []
if os.path.exists(VIDEO_KLASORU):
    video_listesi = sorted([
        os.path.join(VIDEO_KLASORU, f)
        for f in os.listdir(VIDEO_KLASORU)
        if f.lower().endswith((".mp4", ".avi"))
    ])
if not video_listesi and os.path.exists("gercek_kolonoskopi_test.mp4"):
    video_listesi = ["gercek_kolonoskopi_test.mp4"]
if not video_listesi:
    raise FileNotFoundError("Oynatılacak video bulunamadı!")

UDP_IP = "127.0.0.1"
UDP_PORT = 9997
PANEL_W, PANEL_H = 480, 360   # 3 Panel yan yana -> 1440x360
LR_W, LR_H = 320, 240
REF_W, REF_H = 640, 480       # referans (HR) çözünürlüğü; metrikler bu boyutta hesaplanır
JPEG_KALITE = 90

# NOT: Gerçek bir mimari ablation için RESIDUAL_GAIN=1.0 ve KESKINLESTIRME_GUCU=0 ile de koş.
# V1 gain=1 ile eğitildi, ZKESPCN burada gain=RESIDUAL_GAIN ile çalışıyor.
RESIDUAL_GAIN = 1.25
KESKINLESTIRME_GUCU = 0.25    # HER İKİ modele de aynı uygulanır

PARCA_BOYUTU = 1200
FEC_GRUP = 4
SIMULE_PAKET_KAYBI = 0.04
SEED = 0                      # tekrarlanabilir paket kaybı
HR_HAVUZU_MAX = 30
OTOMATIK_GECIS_KARE = 250


# =====================================================================
# 2. MODEL MİMARİLERİ (DÜZ RESPCN V1 vs ZKESPCN)
# =====================================================================
class ResidualESPCN4xV1(nn.Module):
    """İlk prototip: Standart padding=1, ECA yok."""
    def __init__(self, scale=4):
        super().__init__()
        self.scale = scale
        self.conv1 = nn.Conv2d(3, 64, kernel_size=5, padding=2)
        self.conv2 = nn.Conv2d(64, 64, kernel_size=3, padding=1)
        self.conv3 = nn.Conv2d(64, 32, kernel_size=3, padding=1)
        self.conv4 = nn.Conv2d(32, 3 * (scale ** 2), kernel_size=3, padding=1)
        self.pixel_shuffle = nn.PixelShuffle(scale)

    def forward(self, x):
        base = F.interpolate(x, scale_factor=self.scale, mode="bicubic", align_corners=False)
        res = F.relu(self.conv1(x))
        res = F.relu(self.conv2(res))
        res = F.relu(self.conv3(res))
        res = self.pixel_shuffle(self.conv4(res))
        return (base + res).clamp(0.0, 1.0)


class ECA(nn.Module):
    def __init__(self, k=3):
        super().__init__()
        self.conv = nn.Conv1d(1, 1, kernel_size=k, padding=k // 2, bias=False)

    def forward(self, x):
        y = x.mean(dim=(2, 3)).unsqueeze(1)
        y = torch.sigmoid(self.conv(y)).transpose(1, 2).unsqueeze(-1)
        return x * y


class ZKESPCN(nn.Module):
    """Gelişmiş sürüm: Dilation=2 + ECA kanal dikkati."""
    def __init__(self, scale=4, dilation=2):
        super().__init__()
        self.scale = scale
        self.conv1 = nn.Conv2d(3, 64, kernel_size=5, padding=2)
        self.conv2 = nn.Conv2d(64, 64, kernel_size=3, padding=dilation, dilation=dilation)
        self.conv3 = nn.Conv2d(64, 32, kernel_size=3, padding=dilation, dilation=dilation)
        self.eca = ECA(k=3)
        self.conv4 = nn.Conv2d(32, 3 * (scale ** 2), kernel_size=3, padding=dilation, dilation=dilation)
        self.pixel_shuffle = nn.PixelShuffle(scale)

    def forward(self, x, residual_gain=1.25):
        base = F.interpolate(x, scale_factor=self.scale, mode="bicubic", align_corners=False)
        res = F.relu(self.conv1(x))
        res = F.relu(self.conv2(res))
        res = F.relu(self.conv3(res))
        res = self.eca(res)
        res = self.pixel_shuffle(self.conv4(res))
        return (base + residual_gain * res).clamp(0.0, 1.0)


torch.backends.cudnn.benchmark = True
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def agirlik_yukle(model, yol):
    # strict=True: anahtar/şekil uyuşmazsa hata verir, sessizce yanlış katman yüklemez
    model.load_state_dict(torch.load(yol, map_location=device, weights_only=True), strict=True)
    return model.to(device).eval()


model_v1 = agirlik_yukle(ResidualESPCN4xV1(), MODEL_V1_YOLU)
model_zkespcn = agirlik_yukle(ZKESPCN(), MODEL_ZKESPCN_YOLU)
print(f"[BAŞARILI] Düz RESPCN V1 ({MODEL_V1_YOLU}) vs ZKESPCN ({MODEL_ZKESPCN_YOLU}) yüklendi | Donanım: {device}")


# =====================================================================
# 2b. GPU YARDIMCILARI
# =====================================================================
_SIGMA = 1.1
_R = int(3 * _SIGMA + 0.5)
_gx = torch.arange(-_R, _R + 1, dtype=torch.float32)
_gk = torch.exp(-_gx ** 2 / (2 * _SIGMA ** 2))
_gk = (_gk / _gk.sum()).to(device)


def keskinlestir_gpu(img):
    """Luma unsharp mask; metrik ve ekran aynı görüntüyü kullansın, iki modele de aynı uygulansın."""
    if KESKINLESTIRME_GUCU <= 0:
        return img
    y = 0.299 * img[:, 0:1] + 0.587 * img[:, 1:2] + 0.114 * img[:, 2:3]
    p = F.pad(y, (_R,) * 4, mode="reflect")
    b = F.conv2d(p, _gk.view(1, 1, 1, -1))
    b = F.conv2d(b, _gk.view(1, 1, -1, 1))
    return (img + KESKINLESTIRME_GUCU * (y - b)).clamp(0.0, 1.0)


def bgr_to_tensor(bgr):
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    return torch.from_numpy(rgb).permute(2, 0, 1).unsqueeze(0).to(device).float().div_(255.0)


def tensor_to_bgr(t):
    rgb = t.squeeze(0).clamp(0, 1).mul(255).round().byte().permute(1, 2, 0).cpu().numpy()
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)


def senkron():
    if device.type == "cuda":
        torch.cuda.synchronize()


def olc(fn, x):
    senkron()
    t0 = time.perf_counter()
    with torch.autocast(device_type=device.type, enabled=(device.type == "cuda")):
        y = fn(x)
    senkron()
    return y.float(), max((time.perf_counter() - t0) * 1000.0, 0.01)


def v1_calistir(x):
    return model_v1(x)


def zk_calistir(x):
    return model_zkespcn(x, residual_gain=RESIDUAL_GAIN)


with torch.inference_mode():   # ısınma
    _d = torch.rand(1, 3, LR_H, LR_W, device=device)
    for _ in range(3):
        olc(v1_calistir, _d)
        olc(zk_calistir, _d)


# =====================================================================
# 3. UDP VE XOR FEC
# =====================================================================
yayin_aktif = True
duraklatildi = False
alici_hazir = threading.Event()
sonraki_video_istegi = threading.Event()
aktif_video_etiketi = f"[1/{len(video_listesi)}] {os.path.basename(video_listesi[0])}"

hr_havuzu = {}
hr_kilit = threading.Lock()
BASLIK = struct.Struct("!IHHBI")


def _xor(parcalar):
    x = 0
    for p in parcalar:
        x ^= int.from_bytes(p, "big")
    return x.to_bytes(PARCA_BOYUTU, "big")


def paketle(kare_id, veri):
    toplam = len(veri)
    parcalar = [veri[i:i + PARCA_BOYUTU].ljust(PARCA_BOYUTU, b"\x00") for i in range(0, toplam, PARCA_BOYUTU)]
    n = len(parcalar)
    paketler = [BASLIK.pack(kare_id, i, n, 0, toplam) + p for i, p in enumerate(parcalar)]
    for g in range(0, n, FEC_GRUP):
        paketler.append(BASLIK.pack(kare_id, g // FEC_GRUP, n, 1, toplam) + _xor(parcalar[g:g + FEC_GRUP]))
    return paketler


class KareToplayiciFEC:
    def __init__(self):
        self.kareler = {}
        self.son_id = -1
        self.kayip_kare = 0
        self.fec_kurtarma = 0

    def ekle(self, paket):
        if len(paket) < BASLIK.size:
            return None
        kid, no, n, tur, toplam = BASLIK.unpack(paket[:BASLIK.size])
        yuk = paket[BASLIK.size:]
        if len(yuk) != PARCA_BOYUTU or kid <= self.son_id:
            return None

        k = self.kareler.setdefault(kid, {"n": n, "len": toplam, "veri": {}, "parite": {}})
        (k["parite"] if tur == 1 else k["veri"])[no] = yuk

        for eski in [i for i in self.kareler if i < kid - 5]:
            del self.kareler[eski]

        for g in range(math.ceil(n / FEC_GRUP)):
            idx = range(g * FEC_GRUP, min(n, (g + 1) * FEC_GRUP))
            eksik = [i for i in idx if i not in k["veri"]]
            if len(eksik) == 1 and g in k["parite"]:
                diger = [k["veri"][i] for i in idx if i != eksik[0]]
                k["veri"][eksik[0]] = _xor(diger + [k["parite"][g]])
                self.fec_kurtarma += 1

        if len(k["veri"]) == n:
            jpeg = b"".join(k["veri"][i] for i in range(n))[:k["len"]]
            if self.son_id != -1 and kid > self.son_id + 1:
                self.kayip_kare += (kid - self.son_id - 1)
            self.son_id = kid
            del self.kareler[kid]
            return kid, jpeg
        return None


# =====================================================================
# 4. YAYINCI
# =====================================================================
def yayinci_baslat():
    global yayin_aktif, aktif_video_etiketi
    alici_hazir.wait()
    rng = random.Random(SEED)
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)

    v_idx = 0
    kare_id = 0
    bos_klip = 0

    while yayin_aktif:
        yol = video_listesi[v_idx % len(video_listesi)]
        aktif_video_etiketi = f"[{v_idx % len(video_listesi) + 1}/{len(video_listesi)}] {os.path.basename(yol)}"

        cap = cv2.VideoCapture(yol)
        klip_karesi = 0
        atlandi = False

        if cap.isOpened():
            fps = min(cap.get(cv2.CAP_PROP_FPS) or 25.0, 30.0)
            kare_suresi = 1.0 / fps
            sonraki_t = time.perf_counter()
            uyarildi = False

            while yayin_aktif:
                if duraklatildi:
                    time.sleep(0.02)
                    sonraki_t = time.perf_counter()
                    continue

                if sonraki_video_istegi.is_set():
                    sonraki_video_istegi.clear()
                    atlandi = True
                    break

                ret, frame = cap.read()
                if not ret or (len(video_listesi) > 1 and klip_karesi >= OTOMATIK_GECIS_KARE):
                    break

                if not uyarildi and frame.shape[1] < REF_W:
                    print(f"[UYARI] Kaynak ({frame.shape[1]}x{frame.shape[0]}) referanstan küçük: "
                          "referans yapay büyütülmüş, PSNR/SSIM iyimser olabilir.")
                    uyarildi = True

                dusuk = cv2.resize(frame, (LR_W, LR_H), interpolation=cv2.INTER_AREA)
                ref = cv2.resize(frame, (REF_W, REF_H),
                                 interpolation=cv2.INTER_AREA if frame.shape[1] >= REF_W else cv2.INTER_CUBIC)
                with hr_kilit:
                    hr_havuzu[kare_id] = ref
                    for eski in [k for k in hr_havuzu if k < kare_id - HR_HAVUZU_MAX]:
                        del hr_havuzu[eski]

                _, jpg = cv2.imencode(".jpg", dusuk, [int(cv2.IMWRITE_JPEG_QUALITY), JPEG_KALITE])

                for p in paketle(kare_id, jpg.tobytes()):
                    if SIMULE_PAKET_KAYBI > 0 and rng.random() < SIMULE_PAKET_KAYBI:
                        continue
                    sock.sendto(p, (UDP_IP, UDP_PORT))

                kare_id += 1
                klip_karesi += 1
                sonraki_t += kare_suresi
                bekle = sonraki_t - time.perf_counter()
                if bekle > 0:
                    time.sleep(bekle)
                elif bekle < -1.0:
                    sonraki_t = time.perf_counter()
        else:
            print(f"[UYARI] Video açılamadı: {yol}")

        cap.release()
        if klip_karesi == 0 and not atlandi:
            bos_klip += 1
            if bos_klip >= len(video_listesi):
                print("[HATA] Hiçbir videodan kare okunamadı, yayın durduruluyor.")
                yayin_aktif = False
                break
        else:
            bos_klip = 0
        v_idx += 1

    sock.close()


# =====================================================================
# 5. ALICI VE 3 PANELLİ MİMARİ KIYASLAMA (DÜZ V1 vs ZKESPCN)
# =====================================================================
_ssim_w = None


def metrik_gpu_hizli(sr_t, hr_t):
    """PSNR + SSIM (Gauss 11x11, sigma=1.5). SR gerekirse referans boyutuna area ile küçültülür."""
    global _ssim_w
    if sr_t.shape[-2:] != hr_t.shape[-2:]:
        sr_t = F.interpolate(sr_t, size=hr_t.shape[-2:], mode="area")
    mse = F.mse_loss(sr_t, hr_t).item()
    psnr = 99.0 if mse < 1e-10 else -10.0 * math.log10(mse)

    if _ssim_w is None:
        x = torch.arange(11, dtype=torch.float32) - 5
        g = torch.exp(-x ** 2 / (2 * 1.5 ** 2))
        g = g / g.sum()
        _ssim_w = (g[:, None] * g[None, :]).expand(3, 1, 11, 11).contiguous().to(device)
    conv = lambda t: F.conv2d(t, _ssim_w, groups=3)

    c1, c2 = 0.01 ** 2, 0.03 ** 2
    mu_x, mu_y = conv(sr_t), conv(hr_t)
    mu_x2, mu_y2, mu_xy = mu_x * mu_x, mu_y * mu_y, mu_x * mu_y
    sig_x = conv(sr_t * sr_t) - mu_x2
    sig_y = conv(hr_t * hr_t) - mu_y2
    sig_xy = conv(sr_t * hr_t) - mu_xy
    ssim_val = (((2 * mu_xy + c1) * (2 * sig_xy + c2)) / ((mu_x2 + mu_y2 + c1) * (sig_x + sig_y + c2))).mean().item()
    return psnr, ssim_val


def tus_oku(cv_tus):
    if cv_tus in (ord("q"), ord("Q")):
        return "Q"
    if cv_tus in (ord("n"), ord("N")):
        return "N"
    if cv_tus in (ord("z"), ord("Z")):
        return "Z"
    if cv_tus in (ord("p"), ord("P"), 32):
        return "P"
    return None


def panel_hazirla(img_1280x960, zoom_aktif):
    if zoom_aktif:
        y0 = (960 - PANEL_H) // 2
        x0 = (1280 - PANEL_W) // 2
        return img_1280x960[y0:y0 + PANEL_H, x0:x0 + PANEL_W].copy()
    return cv2.resize(img_1280x960, (PANEL_W, PANEL_H), interpolation=cv2.INTER_AREA)


def baslik_ciz(img, ust_metin, alt_metin, renk):
    cv2.rectangle(img, (0, 0), (PANEL_W, 28), (15, 15, 15), -1)
    cv2.rectangle(img, (0, PANEL_H - 24), (PANEL_W, PANEL_H), (15, 15, 15), -1)
    cv2.putText(img, ust_metin, (8, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.43, renk, 1, cv2.LINE_AA)
    cv2.putText(img, alt_metin, (8, PANEL_H - 7), cv2.FONT_HERSHEY_SIMPLEX, 0.41, renk, 1, cv2.LINE_AA)


def alici_baslat():
    global yayin_aktif, duraklatildi
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    sock.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 8 * 1024 * 1024)
    sock.bind((UDP_IP, UDP_PORT))
    sock.settimeout(0.005)

    out = cv2.VideoWriter(CIKTI_VIDEO, cv2.VideoWriter_fourcc(*"mp4v"), 25.0, (PANEL_W * 3, PANEL_H))
    top_fec = KareToplayiciFEC()

    son_v1_1280 = np.zeros((960, 1280, 3), dtype=np.uint8)
    son_zk_1280 = np.zeros((960, 1280, 3), dtype=np.uint8)
    son_fark_1280 = np.zeros((960, 1280, 3), dtype=np.uint8)
    birlesik = np.zeros((PANEL_H, PANEL_W * 3, 3), dtype=np.uint8)

    psnr_v1 = psnr_zk = 0.0
    ssim_v1 = ssim_zk = 0.0
    ms_v1 = ms_zk = 0.1
    akis_fps = 25.0
    son_kare_zamani = time.perf_counter()
    zoom_aktif = False
    ilk_kare_geldi = False
    hr_cache = (None, None)

    win = "Duz RESPCN V1 vs ZKESPCN Mimari Kiyaslama"
    cv2.namedWindow(win, cv2.WINDOW_AUTOSIZE)
    alici_hazir.set()
    print("[CANLI AKIŞ] Düz RESPCN V1 vs ZKESPCN başladı! Sonraki vaka: [N] | Zoom: [Z] | Duraklat: [SPACE] | Çıkış: [Q]")

    with torch.inference_mode():
        while yayin_aktif:
            yeni_fec = None
            yeni_kare = False
            ekran_guncelle = False

            # Tamponu boşalt, yalnızca EN YENİ tamamlanan kareyi işle
            while True:
                try:
                    paket, _ = sock.recvfrom(65535)
                except (socket.timeout, BlockingIOError, ConnectionResetError):
                    break
                r = top_fec.ekle(paket)
                if r is not None:
                    yeni_fec = r
            if duraklatildi:
                yeni_fec = None

            if yeni_fec is not None:
                kid, jpg_fec = yeni_fec
                lr_fec = cv2.imdecode(np.frombuffer(jpg_fec, dtype=np.uint8), cv2.IMREAD_COLOR)
                if lr_fec is not None:
                    lr_t = bgr_to_tensor(lr_fec)

                    sr_v1_t, ms_v1 = olc(v1_calistir, lr_t)
                    sr_zk_t, ms_zk = olc(zk_calistir, lr_t)
                    # İki modele AYNI son işlem; metrik ve ekran aynı görüntüden
                    sr_v1_t = keskinlestir_gpu(sr_v1_t)
                    sr_zk_t = keskinlestir_gpu(sr_zk_t)

                    if hr_cache[0] != kid:
                        with hr_kilit:
                            ref_hr = hr_havuzu.get(kid)
                        hr_cache = (kid, bgr_to_tensor(ref_hr) if ref_hr is not None else None)
                    hr_t = hr_cache[1]
                    if hr_t is not None:
                        psnr_v1, ssim_v1 = metrik_gpu_hizli(sr_v1_t, hr_t)
                        psnr_zk, ssim_zk = metrik_gpu_hizli(sr_zk_t, hr_t)

                    son_v1_1280 = tensor_to_bgr(sr_v1_t)
                    son_zk_1280 = tensor_to_bgr(sr_zk_t)
                    son_fark_1280 = tensor_to_bgr((sr_zk_t - sr_v1_t).abs().mul(10.0))

                    simdi = time.perf_counter()
                    akis_fps = 0.85 * akis_fps + 0.15 * (1.0 / max(simdi - son_kare_zamani, 1e-4))
                    son_kare_zamani = simdi
                    ilk_kare_geldi = True
                    yeni_kare = True
                    ekran_guncelle = True

            komut = tus_oku(cv2.waitKey(1) & 0xFF)
            if komut == "Q":
                yayin_aktif = False
                break
            elif komut == "N":
                duraklatildi = False
                sonraki_video_istegi.set()
            elif komut == "Z":
                zoom_aktif = not zoom_aktif
                ekran_guncelle = True
            elif komut == "P":
                duraklatildi = not duraklatildi
                ekran_guncelle = True

            if ilk_kare_geldi and ekran_guncelle:
                p_v1 = panel_hazirla(son_v1_1280, zoom_aktif)
                p_zk = panel_hazirla(son_zk_1280, zoom_aktif)
                p_fark = panel_hazirla(son_fark_1280, zoom_aktif)

                fps_v1 = min(1000.0 / ms_v1, 999.0)
                fps_zk = min(1000.0 / ms_zk, 999.0)
                z_tag = " [1:1 ZOOM]" if zoom_aktif else ""
                durum = " [DURAKLATILDI]" if duraklatildi else ""

                baslik_ciz(p_v1, f"1. DUZ RESPCN V1 (Dilation=1){z_tag} | {fps_v1:.0f} FPS ({ms_v1:.1f}ms)",
                           f"PSNR: {psnr_v1:.2f} dB | SSIM: {ssim_v1:.4f} | ECA Yok", (120, 200, 255))
                baslik_ciz(p_zk, f"2. ZKESPCN (Dilation=2+ECA){z_tag} | {fps_zk:.0f} FPS ({ms_zk:.1f}ms)",
                           f"PSNR: {psnr_zk:.2f} ({psnr_zk - psnr_v1:+.2f}) | SSIM: {ssim_zk:.4f} | FEC: +{top_fec.fec_kurtarma}", (100, 255, 100))
                baslik_ciz(p_fark, f"3. MIMARI FARK (ZKESPCN - V1 x10){z_tag}{durum}",
                           f"{aktif_video_etiketi[:20]} | Akis:{akis_fps:.0f}FPS [N][Z][SPACE][Q]", (0, 255, 255))

                birlesik = np.hstack((p_v1, p_zk, p_fark))
                if yeni_kare and not duraklatildi:
                    out.write(birlesik)
                cv2.imshow(win, birlesik)

    out.release()
    sock.close()
    cv2.destroyAllWindows()
    print(f"\n[BİTTİ] Düz RESPCN V1 vs ZKESPCN kaydı tamamlandı: {CIKTI_VIDEO}")


if __name__ == "__main__":
    t = threading.Thread(target=yayinci_baslat, daemon=True)
    t.start()
    alici_baslat()