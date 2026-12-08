import os
import re
import shutil
import subprocess
import sys
from urllib.parse import urljoin

import requests
import truststore
truststore.inject_into_ssl()

try:
    from remotezip import RemoteZip
except ImportError:
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "remotezip"])
    from remotezip import RemoteZip

HEDEF_KLASOR = "test_videolari"
SAYFA = "https://datasets.simula.no/hyper-kvasir/"
YEDEK_URL = "https://datasets.simula.no/downloads/hyper-kvasir/hyper-kvasir-videos.zip"
VIDEO_SAYISI = 6


def main():
    os.makedirs(HEDEF_KLASOR, exist_ok=True)
    if os.path.exists("gercek_kolonoskopi_test.mp4"):
        shutil.copy("gercek_kolonoskopi_test.mp4", os.path.join(HEDEF_KLASOR, "vaka_0_mevcut.mp4"))

    print(f"HyperKvasir arşivinden {VIDEO_SAYISI} video çekiliyor...")
    resp = requests.get(SAYFA, timeout=25)   # SSL doğrulaması açık
    resp.raise_for_status()
    links = re.findall(r'href=["\']([^"\']*video[^"\']*\.zip)["\']', resp.text, re.IGNORECASE)
    z_url = urljoin(SAYFA, links[0]) if links else YEDEK_URL

    with RemoteZip(z_url) as rz:
        videolar = sorted(f for f in rz.namelist() if f.lower().endswith((".avi", ".mp4")))
        if not videolar:
            raise RuntimeError("Arşivde video bulunamadı!")
        adet = min(VIDEO_SAYISI, len(videolar))
        secilenler = [videolar[i * len(videolar) // adet] for i in range(adet)]

        for idx, vf in enumerate(secilenler, 1):
            uzanti = os.path.splitext(vf)[1].lower()
            kategori = os.path.basename(os.path.dirname(vf))
            cikti = os.path.join(HEDEF_KLASOR, f"vaka_{idx}_{kategori}{uzanti}")
            gecici = cikti + ".part"   # yarım dosya video sanılmasın
            with rz.open(vf) as kaynak, open(gecici, "wb") as hedef:
                shutil.copyfileobj(kaynak, hedef)
            os.replace(gecici, cikti)
            print(f"  -> [{idx}/{adet}] İndirildi: {cikti}  (arşivdeki adı: {vf})")

    print(f"\nTamamlandı! Kendi videolarınızı da '{HEDEF_KLASOR}' klasörüne atabilirsiniz.")


if __name__ == "__main__":
    main()