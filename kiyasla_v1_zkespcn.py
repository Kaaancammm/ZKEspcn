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

try:
    import msvcrt
except ImportError:
    msvcrt = None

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
JPEG_KALITE = 90

RESIDUAL_GAIN = 1.25
KESKINLESTIRME_GUCU = 0.25

PARCA_BOYUTU = 1200
FEC_GRUP = 4
SIMULE_PAKET_KAYBI = 0.04
OTOMATIK_GECIS_KARE = 250


# =====================================================================
# 2. MODEL MİMARİLERİ (DÜZ RESPCN V1 vs ZKESPCN)
# =====================================================================
class ResidualESPCN4xV1(nn.Module):
    """İlk prototip: Standart padding=1, ECA yok, L1 kaybı."""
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
    """Gelişmiş sürüm: Dilation=2 + ECA kanal dikkati + Kenar/Charbonnier kaybı."""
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


def v1_hazirla(device, ornek_video):
    model_v1 = ResidualESPCN4xV1().to(device)
    bulunan_yol = next((p for p in V1_ADAY_DOSYALAR if os.path.exists(p)), None)

    if bulunan_yol:
        sd = torch.load(bulunan_yol, map_location=device)
        try:
            model_v1.load_state_dict(sd, strict=True)
        except RuntimeError:
            hedef_sd = model_v1.state_dict()
            eslesen = {k1: v2 for (k1, v1), (_, v2) in zip(hedef_sd.items(), sd.items()) if v1.shape == v2.shape}
            hedef_sd.update(eslesen)
            model_v1.load_state_dict(hedef_sd)
        model_v1.eval()
        return model_v1

    cap = cv2.VideoCapture(ornek_video)
    kareler = []
    while len(kareler) < 24:
        ret, frm = cap.read()
        if not ret:
            break
        hr = cv2.resize(frm, (640, 480), interpolation=cv2.INTER_AREA)
        lr = cv2.resize(hr, (160, 120), interpolation=cv2.INTER_AREA)
        _, enc = cv2.imencode(".jpg", lr, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
        lr_jpg = cv2.imdecode(enc, cv2.IMREAD_COLOR)
        hr_t = torch.from_numpy(cv2.cvtColor(hr, cv2.COLOR_BGR2RGB)).float().permute(2, 0, 1) / 255.0
        lr_t = torch.from_numpy(cv2.cvtColor(lr_jpg, cv2.COLOR_BGR2RGB)).float().permute(2, 0, 1) / 255.0
        kareler.append((lr_t, hr_t))
    cap.release()

    opt = torch.optim.Adam(model_v1.parameters(), lr=1e-3)
    model_v1.train()
    for _ in range(100):
        idx = random.sample(range(len(kareler)), min(4, len(kareler)))
        bx = torch.stack([kareler[i][0] for i in idx]).to(device)
        by = torch.stack([kareler[i][1] for i in idx]).to(device)
        opt.zero_grad()
        loss = F.l1_loss(model_v1(bx), by)
        loss.backward()
        opt.step()

    torch.save(model_v1.state_dict(), "residual_espcn_4x_v1.pth")
    model_v1.eval()
    return model_v1


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model_v1 = v1_hazirla(device, video_listesi[0])
model_zkespcn = ZKESPCN().to(device)
model_zkespcn.load_state_dict(torch.load(MODEL_ZKESPCN_YOLU, map_location=device))
model_zkespcn.eval()
print(f"[BAŞARILI] Düz RESPCN V1 vs ZKESPCN yüklendi | Donanım: {device}")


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
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)

    v_idx = 0
    kare_id = 0

    while yayin_aktif:
        yol = video_listesi[v_idx % len(video_listesi)]
        aktif_video_etiketi = f"[{v_idx % len(video_listesi) + 1}/{len(video_listesi)}] {os.path.basename(yol)}"

        cap = cv2.VideoCapture(yol)
        fps = min(cap.get(cv2.CAP_PROP_FPS) or 25.0, 30.0)
        kare_suresi = 1.0 / fps
        klip_karesi = 0

        while yayin_aktif:
            if duraklatildi:
                time.sleep(0.02)
                continue

            if sonraki_video_istegi.is_set():
                sonraki_video_istegi.clear()
                break

            t0 = time.perf_counter()
            ret, frame = cap.read()
            if not ret or (len(video_listesi) > 1 and klip_karesi >= OTOMATIK_GECIS_KARE):
                break

            hr_1280 = cv2.resize(frame, (1280, 960), interpolation=cv2.INTER_LINEAR)
            with hr_kilit:
                hr_havuzu[kare_id] = hr_1280
                for eski in [k for k in hr_havuzu if k < kare_id - 120]:
                    del hr_havuzu[eski]

            dusuk = cv2.resize(hr_1280, (LR_W, LR_H), interpolation=cv2.INTER_AREA)
            _, jpg = cv2.imencode(".jpg", dusuk, [int(cv2.IMWRITE_JPEG_QUALITY), JPEG_KALITE])

            for p in paketle(kare_id, jpg.tobytes()):
                if SIMULE_PAKET_KAYBI > 0 and random.random() < SIMULE_PAKET_KAYBI:
                    continue
                sock.sendto(p, (UDP_IP, UDP_PORT))

            kare_id += 1
            klip_karesi += 1
            gecen = time.perf_counter() - t0
            if gecen < kare_suresi:
                time.sleep(kare_suresi - gecen)

        cap.release()
        v_idx += 1

    sock.close()


# =====================================================================
# 5. ALICI VE 3 PANELLİ MİMARİ KIYASLAMA (DÜZ V1 vs ZKESPCN)
# =====================================================================
def metrik_gpu_hizli(sr_t, hr_t):
    sr_s = F.interpolate(sr_t, size=(480, 640), mode="area")
    hr_s = F.interpolate(hr_t, size=(480, 640), mode="area")
    mse = F.mse_loss(sr_s, hr_s).item()
    psnr = 99.0 if mse < 1e-10 else -10.0 * math.log10(mse)

    c1, c2 = 0.01 ** 2, 0.03 ** 2
    mu_x = F.avg_pool2d(sr_s, 11, 1, 5)
    mu_y = F.avg_pool2d(hr_s, 11, 1, 5)
    mu_x2, mu_y2, mu_xy = mu_x.pow(2), mu_y.pow(2), mu_x * mu_y
    sig_x = F.avg_pool2d(sr_s * sr_s, 11, 1, 5) - mu_x2
    sig_y = F.avg_pool2d(hr_s * hr_s, 11, 1, 5) - mu_y2
    sig_xy = F.avg_pool2d(sr_s * hr_s, 11, 1, 5) - mu_xy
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
    if msvcrt is not None and msvcrt.kbhit():
        ch = msvcrt.getch()
        if ch in (b"\x00", b"\xe0"):
            msvcrt.getch()
            return None
        if ch == b" ":
            return "P"
        harf = ch.decode("latin1", errors="ignore").upper()
        if harf in ("Q", "N", "Z", "P"):
            return harf
    return None


def panel_hazirla(img_1280x960, zoom_aktif):
    if zoom_aktif:
        y0 = (960 - PANEL_H) // 2
        x0 = (1280 - PANEL_W) // 2
        return img_1280x960[y0:y0 + PANEL_H, x0:x0 + PANEL_W].copy()
    return cv2.resize(img_1280x960, (PANEL_W, PANEL_H), interpolation=cv2.INTER_LINEAR)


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

    psnr_v1 = psnr_zk = 0.0
    ssim_v1 = ssim_zk = 0.0
    ms_v1 = ms_zk = 0.1
    akis_fps = 25.0
    son_kare_zamani = time.perf_counter()
    zoom_aktif = False
    ekran_guncelle = False

    cv2.namedWindow("Duz RESPCN V1 vs ZKESPCN Mimari Kiyaslalam", cv2.WINDOW_AUTOSIZE)
    alici_hazir.set()
    print("[CANLI AKIŞ] Düz RESPCN V1 vs ZKESPCN başladı! Sonraki vaka: [N] | Zoom: [Z] | Duraklat: [SPACE] | Çıkış: [Q]")

    with torch.inference_mode():
        while yayin_aktif:
            if not duraklatildi:
                while True:
                    try:
                        paket, _ = sock.recvfrom(65535)
                    except (socket.timeout, BlockingIOError):
                        break

                    res_fec = top_fec.ekle(paket)
                    if res_fec is not None:
                        kid, jpg_fec = res_fec
                        lr_fec = cv2.imdecode(np.frombuffer(jpg_fec, dtype=np.uint8), cv2.IMREAD_COLOR)
                        with hr_kilit:
                            ref_hr = hr_havuzu.pop(kid, None)

                        if lr_fec is not None:
                            lr_t = torch.from_numpy(cv2.cvtColor(lr_fec, cv2.COLOR_BGR2RGB)).float().permute(2, 0, 1).unsqueeze(0).to(device) / 255.0

                            with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                                t0 = time.perf_counter()
                                sr_v1_t = model_v1(lr_t)
                                if device.type == "cuda":
                                    torch.cuda.synchronize()
                                ms_v1 = max((time.perf_counter() - t0) * 1000.0, 0.1)

                                t1 = time.perf_counter()
                                sr_zk_t = model_zkespcn(lr_t, residual_gain=RESIDUAL_GAIN)
                                if device.type == "cuda":
                                    torch.cuda.synchronize()
                                ms_zk = max((time.perf_counter() - t1) * 1000.0, 0.1)

                            sr_v1_f = sr_v1_t.float()
                            sr_zk_f = sr_zk_t.float()

                            if ref_hr is not None:
                                hr_t = torch.from_numpy(cv2.cvtColor(ref_hr, cv2.COLOR_BGR2RGB)).float().permute(2, 0, 1).unsqueeze(0).to(device) / 255.0
                                psnr_v1, ssim_v1 = metrik_gpu_hizli(sr_v1_f, hr_t)
                                psnr_zk, ssim_zk = metrik_gpu_hizli(sr_zk_f, hr_t)

                            v1_rgb = (sr_v1_f.squeeze(0).permute(1, 2, 0).mul(255.0).byte().cpu().numpy())
                            son_v1_1280 = cv2.cvtColor(v1_rgb, cv2.COLOR_RGB2BGR)

                            zk_rgb = (sr_zk_f.squeeze(0).permute(1, 2, 0).mul(255.0).byte().cpu().numpy())
                            son_zk_1280 = cv2.cvtColor(zk_rgb, cv2.COLOR_RGB2BGR)

                            if KESKINLESTIRME_GUCU > 0:
                                ycrcb = cv2.cvtColor(son_zk_1280, cv2.COLOR_BGR2YCrCb)
                                y, cr, cb = cv2.split(ycrcb)
                                y_blur = cv2.GaussianBlur(y, (0, 0), 1.1)
                                y_sharp = cv2.addWeighted(y, 1.0 + KESKINLESTIRME_GUCU, y_blur, -KESKINLESTIRME_GUCU, 0)
                                son_zk_1280 = cv2.cvtColor(cv2.merge((y_sharp, cr, cb)), cv2.COLOR_YCrCb2BGR)

                            # İki model arasındaki mimari fark (ZKESPCN - Düz V1)
                            fark_ham = cv2.absdiff(son_zk_1280, son_v1_1280)
                            son_fark_1280 = np.clip(fark_ham.astype(np.float32) * 10.0, 0, 255).astype(np.uint8)

                            simdi = time.perf_counter()
                            akis_fps = 0.85 * akis_fps + 0.15 * (1.0 / max(simdi - son_kare_zamani, 1e-4))
                            son_kare_zamani = simdi
                            ekran_guncelle = True
                            break

            if ekran_guncelle:
                ekran_guncelle = False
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
                if not duraklatildi:
                    out.write(birlesik)
                cv2.imshow("Duz RESPCN V1 vs ZKESPCN Mimari Kiyaslalam", birlesik)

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

    out.release()
    sock.close()
    cv2.destroyAllWindows()
    print(f"\n[BİTTİ] Düz RESPCN V1 vs ZKESPCN kaydı tamamlandı: {CIKTI_VIDEO}")


if __name__ == "__main__":
    t = threading.Thread(target=yayinci_baslat, daemon=True)
    t.start()
    alici_baslat()