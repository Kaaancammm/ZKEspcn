import os
import re
import shutil
import ssl
import subprocess
import sys
import urllib3
import requests

urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)
ssl._create_default_https_context = ssl._create_unverified_context
_old_req = requests.Session.request
requests.Session.request = lambda self, *a, **kw: _old_req(self, *a, **{**kw, "verify": False})

try:
    from remotezip import RemoteZip
except ImportError:
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "remotezip"])
    from remotezip import RemoteZip

HEDEF_KLASOR = "test_videolari"
os.makedirs(HEDEF_KLASOR, exist_ok=True)

if os.path.exists("gercek_kolonoskopi_test.mp4"):
    shutil.copy("gercek_kolonoskopi_test.mp4", os.path.join(HEDEF_KLASOR, "vaka_0_mevcut.mp4"))

print("HyperKvasir arşivinden 6 farklı klinik vaka videosu çekiliyor...")
resp = requests.get("https://datasets.simula.no/hyper-kvasir/", timeout=25)
links = re.findall(r'href=["\']([^"\']*video[^"\']*\.zip)["\']', resp.text, re.IGNORECASE)
z_url = links[0] if links else "https://datasets.simula.no/downloads/hyper-kvasir/hyper-kvasir-videos.zip"
if not z_url.startswith("http"):
    z_url = "https://datasets.simula.no" + ("" if z_url.startswith("/") else "/") + z_url

with RemoteZip(z_url) as rz:
    tum_videolar = sorted([f for f in rz.namelist() if f.lower().endswith((".avi", ".mp4"))])
    adim = max(1, len(tum_videolar) // 6)
    secilenler = [tum_videolar[i * adim] for i in range(6)]

    for idx, vf in enumerate(secilenler, 1):
        uzanti = os.path.splitext(vf)[1]
        kategori = os.path.basename(os.path.dirname(vf))
        cikti_adi = os.path.join(HEDEF_KLASOR, f"vaka_{idx}_{kategori}{uzanti}")
        with rz.open(vf) as kaynak, open(cikti_adi, "wb") as hedef:
            shutil.copyfileobj(kaynak, hedef)
        print(f"  -> [{idx}/6] İndirildi: {cikti_adi}")

print("\nTamamlandı! Kendi .mp4 veya .avi videolarınızı da 'test_videolari' klasörüne atabilirsiniz.")