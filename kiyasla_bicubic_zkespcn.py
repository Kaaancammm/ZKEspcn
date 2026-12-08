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
VIDEO_KLASORU = "test_videolari"
CIKTI_VIDEO = "sonuc_bicubic_vs_zkespcn.mp4"

MODEL_YOLU = next((p for p in ZKESPCN_AGIRLIK_ADAYLARI if os.path.exists(p)), None)
if MODEL_YOLU is None:
    raise FileNotFoundError("ZKESPCN ağırlık dosyası ('residual_espcn_4x_v2.pth' veya 'zkespcn_4x.pth') bulunamadı!")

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
    raise FileNotFoundError("Oynatılacak test videosu bulunamadı!")

UDP_IP = "127.0.0.1"
PANEL_W, PANEL_H = 480, 360   # 3 Panel yan yana -> 1440x360
LR_W, LR_H = 320, 240
REF_W, REF_H = 640, 480       # referans (HR) çözünürlüğü; metrikler bu boyutta hesaplanır
JPEG_KALITE = 90

RESIDUAL_GAIN = 1.25
KESKINLESTIRME_GUCU = 0.25
KESKINLESTIR_BICUBIC = False  # True: bicubic'e de aynı keskinleştirme uygulanır (daha adil)

PARCA_BOYUTU = 1200
FEC_GRUP = 4
SIMULE_PAKET_KAYBI = 0.04
SEED = 0                      # tekrarlanabilir paket kaybı
HR_HAVUZU_MAX = 30
OTOMATIK_GECIS_KARE = 250


# =====================================================================
# 2. ZKESPCN MODEL MİMARİSİ
# =====================================================================
class ECA(nn.Module):
    def __init__(self, k=3):
        super().__init__()
        self.conv = nn.Conv1d(1, 1, kernel_size=k, padding=k // 2, bias=False)

    def forward(self, x):
        y = x.mean(dim=(2, 3)).unsqueeze(1)
        y = torch.sigmoid(self.conv(y)).transpose(1, 2).unsqueeze(-1)
        return x * y


class ZKESPCN(nn.Module):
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
model_zkespcn = ZKESPCN().to(device)
model_zkespcn.load_state_dict(torch.load(MODEL_YOLU, map_location=device, weights_only=True), strict=True)
model_zkespcn.eval()
print(f"[BAŞARILI] ZKESPCN yüklendi ({MODEL_YOLU}) | Donanım: {device}")


# =====================================================================
# 2b. GPU YARDIMCILARI (hepsi aynı cihazda ölçülür / işlenir)
# =====================================================================
def bicubic_gpu(x):
    return F.interpolate(x, scale_factor=4, mode="bicubic", align_corners=False).clamp(0.0, 1.0)


_SIGMA = 1.1
_R = int(3 * _SIGMA + 0.5)
_gx = torch.arange(-_R, _R + 1, dtype=torch.float32)
_gk = torch.exp(-_gx ** 2 / (2 * _SIGMA ** 2))
_gk = (_gk / _gk.sum()).to(device)


def keskinlestir_gpu(img):
    """Luma unsharp mask; hem ekranda hem metrikte aynı görüntü kullanılsın diye GPU'da."""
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
    """fn(x) çalıştırır, GPU senkronlu süreyi (ms) döndürür."""
    senkron()
    t0 = time.perf_counter()
    with torch.autocast(device_type=device.type, enabled=(device.type == "cuda")):
        y = fn(x)
    senkron()
    return y.float(), max((time.perf_counter() - t0) * 1000.0, 0.01)


def zk_calistir(x):
    return model_zkespcn(x, residual_gain=RESIDUAL_GAIN)


with torch.inference_mode():   # ısınma: ilk karedeki cudnn başlatma süresi ölçüme girmesin
    _d = torch.rand(1, 3, LR_H, LR_W, device=device)
    for _ in range(3):
        olc(bicubic_gpu, _d)
        olc(zk_calistir, _d)


# =====================================================================
# 3. UDP VE XOR FEC
# =====================================================================
yayin_aktif = True
duraklatildi = False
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


class KareToplayiciNoFEC:
    def __init__(self):
        self.kareler = {}
        self.son_tamamlanan = -1
        self.kayip_kare = 0

    def ekle(self, paket):
        if len(paket) < BASLIK.size:
            return None
        kid, no, n, tur, toplam = BASLIK.unpack(paket[:BASLIK.size])
        yuk = paket[BASLIK.size:]
        if tur == 1 or len(yuk) != PARCA_BOYUTU or kid <= self.son_tamamlanan:
            return None

        for eski in [i for i in self.kareler if i < kid - 5]:
            del self.kareler[eski]

        k = self.kareler.setdefault(kid, {"n": n, "len": toplam, "veri": {}})
        k["veri"][no] = yuk

        if len(k["veri"]) == n:
            jpeg = b"".join(k["veri"][i] for i in range(n))[:k["len"]]
            if self.son_tamamlanan != -1 and kid > self.son_tamamlanan + 1:
                self.kayip_kare += (kid - self.son_tamamlanan - 1)
            self.son_tamamlanan = kid
            del self.kareler[kid]
            return kid, jpeg
        return None


# =====================================================================
# 4. YAYINCI
# =====================================================================
def yayinci_baslat(hedef_port):
    global yayin_aktif, aktif_video_etiketi
    rng = random.Random(SEED)            # seed'li kayıp -> koşular kıyaslanabilir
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

                # LR doğrudan yerel çözünürlükten üretilir (bilinear büyütülmüş ara adım yok)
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
                    sock.sendto(p, (UDP_IP, hedef_port))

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
# 5. ALICI VE 3 PANELLİ CANLI KIYASLAMA (BICUBIC vs ZKESPCN)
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


_hr_cache = (None, None)


def hr_tensor(kid):
    """Referans karesi (havuzdan silmeden); aynı kare iki kez dönüştürülmesin diye önbellekli."""
    global _hr_cache
    if _hr_cache[0] == kid:
        return _hr_cache[1]
    with hr_kilit:
        ref = hr_havuzu.get(kid)
    if ref is None:
        return None
    t = bgr_to_tensor(ref)
    _hr_cache = (kid, t)
    return t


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


def main():
    global yayin_aktif, duraklatildi
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    sock.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 8 * 1024 * 1024)
    sock.bind((UDP_IP, 0))
    atanan_port = sock.getsockname()[1]
    sock.settimeout(0.005)

    t = threading.Thread(target=yayinci_baslat, args=(atanan_port,), daemon=True)
    t.start()

    out = cv2.VideoWriter(CIKTI_VIDEO, cv2.VideoWriter_fourcc(*"mp4v"), 25.0, (PANEL_W * 3, PANEL_H))
    top_fec = KareToplayiciFEC()
    top_nofec = KareToplayiciNoFEC()

    son_bic_1280 = np.zeros((960, 1280, 3), dtype=np.uint8)
    son_zk_1280 = np.zeros((960, 1280, 3), dtype=np.uint8)
    son_fark_1280 = np.zeros((960, 1280, 3), dtype=np.uint8)
    birlesik = np.zeros((PANEL_H, PANEL_W * 3, 3), dtype=np.uint8)

    psnr_bic = psnr_zk = 0.0
    ssim_bic = ssim_zk = 0.0
    kid_bic = kid_zk = -1
    ms_bic = ms_zk = 0.1
    akis_fps = 25.0
    son_kare_zamani = time.perf_counter()
    zoom_aktif = False
    ilk_kare_geldi = False

    cv2.namedWindow("Bicubic vs ZKESPCN Canli Analiz", cv2.WINDOW_AUTOSIZE)
    print(f"[CANLI AKIŞ] Başladı (Port: {atanan_port}) | Vaka: [N] | Zoom: [Z] | Duraklat: [SPACE] | Çıkış: [Q]")

    with torch.inference_mode():
        while yayin_aktif:
            yeni_nofec = yeni_fec = None
            yeni_kare = False
            ekran_guncelle = False

            # Tamponu boşalt, yalnızca EN YENİ tamamlanan kareyi işle (gecikme birikmesin)
            while True:
                try:
                    paket, _ = sock.recvfrom(65535)
                except (socket.timeout, BlockingIOError, ConnectionResetError):
                    break
                r = top_nofec.ekle(paket)
                if r is not None:
                    yeni_nofec = r
                r = top_fec.ekle(paket)
                if r is not None:
                    yeni_fec = r
            if duraklatildi:
                yeni_nofec = yeni_fec = None

            if yeni_nofec is not None:
                kid, jpg = yeni_nofec
                lr_b = cv2.imdecode(np.frombuffer(jpg, dtype=np.uint8), cv2.IMREAD_COLOR)
                if lr_b is not None:
                    bic_t, ms_bic = olc(bicubic_gpu, bgr_to_tensor(lr_b))
                    if KESKINLESTIR_BICUBIC:
                        bic_t = keskinlestir_gpu(bic_t)
                    hr_t = hr_tensor(kid)
                    if hr_t is not None:
                        psnr_bic, ssim_bic = metrik_gpu_hizli(bic_t, hr_t)
                    son_bic_1280 = tensor_to_bgr(bic_t)
                    kid_bic = kid
                    ekran_guncelle = True
                    ilk_kare_geldi = True

            if yeni_fec is not None:
                kid, jpg = yeni_fec
                lr_fec = cv2.imdecode(np.frombuffer(jpg, dtype=np.uint8), cv2.IMREAD_COLOR)
                if lr_fec is not None:
                    lr_t = bgr_to_tensor(lr_fec)
                    sr_t, ms_zk = olc(zk_calistir, lr_t)
                    sr_t = keskinlestir_gpu(sr_t)          # metrik ve ekran AYNI görüntü
                    hr_t = hr_tensor(kid)
                    if hr_t is not None:
                        psnr_zk, ssim_zk = metrik_gpu_hizli(sr_t, hr_t)
                    son_zk_1280 = tensor_to_bgr(sr_t)
                    fark = (sr_t - bicubic_gpu(lr_t)).abs().mul(10.0)
                    son_fark_1280 = tensor_to_bgr(fark)
                    kid_zk = kid

                    simdi = time.perf_counter()
                    akis_fps = 0.85 * akis_fps + 0.15 * (1.0 / max(simdi - son_kare_zamani, 1e-4))
                    son_kare_zamani = simdi
                    yeni_kare = True
                    ekran_guncelle = True
                    ilk_kare_geldi = True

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
                p_bic = panel_hazirla(son_bic_1280, zoom_aktif)
                p_zk = panel_hazirla(son_zk_1280, zoom_aktif)
                p_fark = panel_hazirla(son_fark_1280, zoom_aktif)

                fps_bic = min(1000.0 / ms_bic, 999.0)
                fps_zk = min(1000.0 / ms_zk, 999.0)
                z_tag = " [1:1 ZOOM]" if zoom_aktif else ""
                durum = " [DURAKLATILDI]" if duraklatildi else ""
                # Delta yalnızca iki panel AYNI kareyi gösteriyorsa anlamlı
                delta = f"{psnr_zk - psnr_bic:+.2f}" if kid_bic == kid_zk else "n/a"

                baslik_ciz(p_bic, f"1. BICUBIC (FEC Yok){z_tag} | {fps_bic:.0f} FPS ({ms_bic:.1f}ms)",
                           f"PSNR: {psnr_bic:.2f} dB | SSIM: {ssim_bic:.4f} | Kayip: {top_nofec.kayip_kare}", (120, 200, 255))
                baslik_ciz(p_zk, f"2. ZKESPCN (ECA+FEC){z_tag} | {fps_zk:.0f} FPS ({ms_zk:.1f}ms)",
                           f"PSNR: {psnr_zk:.2f} ({delta}) | SSIM: {ssim_zk:.4f} | FEC: +{top_fec.fec_kurtarma}", (100, 255, 100))
                baslik_ciz(p_fark, f"3. EKLENEN DETAY (x10 Fark){z_tag}{durum}",
                           f"{aktif_video_etiketi[:20]} | Akis:{akis_fps:.0f}FPS [N][Z][SPACE][Q]", (0, 255, 255))

                birlesik = np.hstack((p_bic, p_zk, p_fark))
                if yeni_kare and not duraklatildi:
                    out.write(birlesik)

            cv2.imshow("Bicubic vs ZKESPCN Canli Analiz", birlesik)

    out.release()
    sock.close()
    cv2.destroyAllWindows()
    print(f"\n[BİTTİ] Bicubic vs ZKESPCN kaydı tamamlandı: {CIKTI_VIDEO}")


if __name__ == "__main__":
    main()