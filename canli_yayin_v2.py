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
# 1. VİDEO LİSTESİ VE DOSYA AYARLARI
# =====================================================================
MODEL_V2_YOLU = "residual_espcn_4x_v2.pth"
VIDEO_KLASORU = "test_videolari"
CIKTI_VIDEO = "fark_analiz_coklu_vaka.mp4"

if not os.path.exists(MODEL_V2_YOLU):
    raise FileNotFoundError(f"'{MODEL_V2_YOLU}' bulunamadı!")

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
UDP_PORT = 9999
PANEL_W, PANEL_H = 480, 360
LR_W, LR_H = 320, 240
JPEG_KALITE = 80

EMA_AKTIF = True
EMA_ALPHA = 0.35
HAREKET_ESIGI = 0.04
BASE_ONFILTRE = True

PARCA_BOYUTU = 1200
FEC_GRUP = 4
SIMULE_PAKET_KAYBI = 0.04
OTOMATIK_GECIS_KARE = 250   # 10 sn sonra otomatik geçer; 'N' ile anında atlar


# =====================================================================
# 2. V2 RESPCN MODELİ
# =====================================================================
class ECA(nn.Module):
    def __init__(self, k=3):
        super().__init__()
        self.conv = nn.Conv1d(1, 1, kernel_size=k, padding=k // 2, bias=False)

    def forward(self, x):
        y = x.mean(dim=(2, 3)).unsqueeze(1)
        y = torch.sigmoid(self.conv(y)).transpose(1, 2).unsqueeze(-1)
        return x * y


class ResidualESPCN4xV2(nn.Module):
    def __init__(self, scale=4, dilation=2):
        super().__init__()
        self.scale = scale
        self.conv1 = nn.Conv2d(3, 64, kernel_size=5, padding=2)
        self.conv2 = nn.Conv2d(64, 64, kernel_size=3, padding=dilation, dilation=dilation)
        self.conv3 = nn.Conv2d(64, 32, kernel_size=3, padding=dilation, dilation=dilation)
        self.eca = ECA(k=3)
        self.conv4 = nn.Conv2d(32, 3 * (scale ** 2), kernel_size=3, padding=dilation, dilation=dilation)
        self.pixel_shuffle = nn.PixelShuffle(scale)

    def forward(self, x, base_src=None):
        src = x if base_src is None else base_src
        base = F.interpolate(src, scale_factor=self.scale, mode="bicubic", align_corners=False)
        res = F.relu(self.conv1(x))
        res = F.relu(self.conv2(res))
        res = F.relu(self.conv3(res))
        res = self.eca(res)
        res = self.pixel_shuffle(self.conv4(res))
        return (base + res).clamp(0.0, 1.0)


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model_v2 = ResidualESPCN4xV2().to(device)
model_v2.load_state_dict(torch.load(MODEL_V2_YOLU, map_location=device))
model_v2.eval()
print(f"[BAŞARILI] {len(video_listesi)} farklı video yüklendi | Donanım: {device}")


# =====================================================================
# 3. UDP VE XOR FEC
# =====================================================================
yayin_aktif = True
alici_hazir = threading.Event()
sonraki_video_istegi = threading.Event()
sahne_degisti = threading.Event()
aktif_video_etiketi = f"[1/{len(video_listesi)}] {os.path.basename(video_listesi[0])}"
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
# 4. ÇOKLU VİDEO YAYINCISI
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
        sahne_degisti.set()
        print(f"[YAYIN] Oynatılıyor: {aktif_video_etiketi}")

        cap = cv2.VideoCapture(yol)
        fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
        kare_suresi = 1.0 / fps
        klip_karesi = 0

        while yayin_aktif:
            if sonraki_video_istegi.is_set():
                sonraki_video_istegi.clear()
                break

            t0 = time.time()
            ret, frame = cap.read()
            if not ret or (len(video_listesi) > 1 and klip_karesi >= OTOMATIK_GECIS_KARE):
                break

            dusuk = cv2.resize(frame, (LR_W, LR_H), interpolation=cv2.INTER_AREA)
            _, jpg = cv2.imencode(".jpg", dusuk, [int(cv2.IMWRITE_JPEG_QUALITY), JPEG_KALITE])

            for p in paketle(kare_id, jpg.tobytes()):
                if SIMULE_PAKET_KAYBI > 0 and random.random() < SIMULE_PAKET_KAYBI:
                    continue
                sock.sendto(p, (UDP_IP, UDP_PORT))

            kare_id += 1
            klip_karesi += 1
            gecen = time.time() - t0
            if gecen < kare_suresi:
                time.sleep(kare_suresi - gecen)

        cap.release()
        v_idx += 1

    sock.close()


# =====================================================================
# 5. ALICI VE ÇİFT ODAKLI TUŞ OKUMA
# =====================================================================
def tus_oku(cv_tus):
    # 1. OpenCV penceresinden gelen tuş
    if cv_tus in (ord("q"), ord("Q")):
        return "Q"
    if cv_tus in (ord("n"), ord("N")):
        return "N"

    # 2. VS Code / PowerShell terminalinden gelen tuş (odak terminaldeyse bile yakalar)
    if msvcrt is not None and msvcrt.kbhit():
        ch = msvcrt.getch()
        if ch in (b"\x00", b"\xe0"):
            msvcrt.getch()
            return None
        if ch in (b"q", b"Q"):
            return "Q"
        if ch in (b"n", b"N"):
            return "N"
    return None


def baslik_ciz(img, ust_metin, alt_metin, renk):
    cv2.rectangle(img, (0, 0), (PANEL_W, 32), (15, 15, 15), -1)
    cv2.rectangle(img, (0, PANEL_H - 28), (PANEL_W, PANEL_H), (15, 15, 15), -1)
    cv2.putText(img, ust_metin, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.48, renk, 1, cv2.LINE_AA)
    cv2.putText(img, alt_metin, (8, PANEL_H - 9), cv2.FONT_HERSHEY_SIMPLEX, 0.46, renk, 1, cv2.LINE_AA)


def alici_baslat():
    global yayin_aktif
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    sock.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 8 * 1024 * 1024)
    sock.bind((UDP_IP, UDP_PORT))
    sock.settimeout(0.03)

    out = cv2.VideoWriter(CIKTI_VIDEO, cv2.VideoWriter_fourcc(*"mp4v"), 25.0, (PANEL_W * 3, PANEL_H))
    top_fec = KareToplayiciFEC()
    top_nofec = KareToplayiciNoFEC()

    p1_bicubic = np.zeros((PANEL_H, PANEL_W, 3), dtype=np.uint8)
    p2_respcn = np.zeros((PANEL_H, PANEL_W, 3), dtype=np.uint8)
    p3_fark = np.zeros((PANEL_H, PANEL_W, 3), dtype=np.uint8)
    birlesik = np.zeros((PANEL_H, PANEL_W * 3, 3), dtype=np.uint8)

    onceki_lr = onceki_sr = None
    onceki_kid = None
    sure_ms = 0.0

    cv2.namedWindow("RESPCN V2 - Coklu Vaka Canli Analiz", cv2.WINDOW_AUTOSIZE)
    alici_hazir.set()
    print("[CANLI AKIŞ] Başladı! Sonraki vaka için 'N', çıkış için 'Q' tuşuna basın.")

    with torch.inference_mode():
        while yayin_aktif:
            try:
                paket, _ = sock.recvfrom(65535)
            except socket.timeout:
                cv2.imshow("RESPCN V2 - Coklu Vaka Canli Analiz", birlesik)
                komut = tus_oku(cv2.waitKey(1) & 0xFF)
                if komut == "Q":
                    yayin_aktif = False
                    break
                elif komut == "N":
                    print("[TUŞ] Sonraki vakaya geçiliyor...")
                    sonraki_video_istegi.set()
                continue

            res_nofec = top_nofec.ekle(paket)
            res_fec = top_fec.ekle(paket)

            if res_nofec is not None:
                _, jpg_nofec = res_nofec
                lr_nofec = cv2.imdecode(np.frombuffer(jpg_nofec, dtype=np.uint8), cv2.IMREAD_COLOR)
                if lr_nofec is not None:
                    p1_bicubic = cv2.resize(lr_nofec, (PANEL_W, PANEL_H), interpolation=cv2.INTER_CUBIC)

            if res_fec is not None:
                kid, jpg_fec = res_fec
                lr_fec = cv2.imdecode(np.frombuffer(jpg_fec, dtype=np.uint8), cv2.IMREAD_COLOR)
                if lr_fec is not None:
                    if sahne_degisti.is_set() or (onceki_kid is not None and kid != onceki_kid + 1):
                        onceki_lr = onceki_sr = None
                        sahne_degisti.clear()
                    onceki_kid = kid

                    lr_t = torch.from_numpy(cv2.cvtColor(lr_fec, cv2.COLOR_BGR2RGB)).float().permute(2, 0, 1).unsqueeze(0).to(device) / 255.0

                    base_src = None
                    if BASE_ONFILTRE:
                        f_bgr = cv2.bilateralFilter(lr_fec, 5, 25, 3)
                        base_src = torch.from_numpy(cv2.cvtColor(f_bgr, cv2.COLOR_BGR2RGB)).float().permute(2, 0, 1).unsqueeze(0).to(device) / 255.0

                    t0 = time.perf_counter()
                    sr_t = model_v2(lr_t, base_src)

                    if EMA_AKTIF and onceki_lr is not None and onceki_sr is not None:
                        fark = (lr_t - onceki_lr).abs().mean(1, keepdim=True)
                        fark = F.avg_pool2d(fark, 3, 1, 1)
                        w = EMA_ALPHA * (1.0 - fark / HAREKET_ESIGI).clamp(0.0, 1.0)
                        w = F.interpolate(w, size=sr_t.shape[-2:], mode="bilinear", align_corners=False)
                        sr_t = w * onceki_sr + (1.0 - w) * sr_t
                    onceki_lr, onceki_sr = lr_t, sr_t

                    if device.type == "cuda":
                        torch.cuda.synchronize()
                    sure_ms = (time.perf_counter() - t0) * 1000.0

                    sr_rgb = (sr_t.squeeze(0).permute(1, 2, 0).cpu().numpy() * 255.0).astype(np.uint8)
                    p2_respcn = cv2.resize(cv2.cvtColor(sr_rgb, cv2.COLOR_RGB2BGR), (PANEL_W, PANEL_H))

                    bic_ref = cv2.resize(lr_fec, (PANEL_W, PANEL_H), interpolation=cv2.INTER_CUBIC)
                    fark_ham = cv2.absdiff(p2_respcn, bic_ref)
                    p3_fark = np.clip(fark_ham.astype(np.float32) * 10.0, 0, 255).astype(np.uint8)

                    k1, k2, k3 = p1_bicubic.copy(), p2_respcn.copy(), p3_fark.copy()
                    fps_val = 1000.0 / max(sure_ms, 0.01)

                    baslik_ciz(k1, f"1. Bicubic (FEC Yok) | {aktif_video_etiketi[:24]}", f"Kayip Kare: {top_nofec.kayip_kare}", (120, 200, 255))
                    baslik_ciz(k2, f"2. RESPCN V2 | {sure_ms:.1f}ms ({fps_val:.0f} FPS)", f"Kayip: {top_fec.kayip_kare} | FEC Kurtarilan: {top_fec.fec_kurtarma}", (100, 255, 100))
                    baslik_ciz(k3, "3. Eklenen Detay (x10 Fark)", "Sonraki Vaka: [N] | Cikis: [Q]", (0, 255, 255))

                    birlesik = np.hstack((k1, k2, k3))
                    out.write(birlesik)

                    # Pencereyi sadece kare tamamlandığında yenile ve tuş kontrol et
                    cv2.imshow("RESPCN V2 - Coklu Vaka Canli Analiz", birlesik)
                    komut = tus_oku(cv2.waitKey(1) & 0xFF)
                    if komut == "Q":
                        yayin_aktif = False
                        break
                    elif komut == "N":
                        print("[TUŞ] Sonraki vakaya geçiliyor...")
                        sonraki_video_istegi.set()

    out.release()
    sock.close()
    cv2.destroyAllWindows()
    print(f"\n[BİTTİ] Çoklu vaka videosu kaydedildi: {CIKTI_VIDEO}")


if __name__ == "__main__":
    t = threading.Thread(target=yayinci_baslat, daemon=True)
    t.start()
    alici_baslat()