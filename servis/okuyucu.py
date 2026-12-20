"""FazOkuyucu arayüzü ve SeisBench tabanlı uygulaması.

Sınıf diyagramındaki (Şekil: UML sınıf diyagramı) FazOkuyucu arayüzünün çalışan karşılığıdır:
servis katmanı yalnızca bu arayüzü bilir, böylece eğitilmiş CRNN ileride aynı yere takılabilir.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

from obspy import Stream, UTCDateTime


@dataclass
class Okuma:
    istasyon: str
    faz: str            # "P" | "S"
    zaman: UTCDateTime
    olasilik: float


class FazOkuyucu(Protocol):
    mimari: str
    agirlik: str

    def oku(self, akis: Stream) -> list[Okuma]: ...


class TorchOkuyucu:
    """Kendi eğitilmiş PyTorch modeliyle (CRNN ya da ince ayarlı PhaseNet) faz okur.

    Model (B, 3, 3001) girdiden (B, 3, 3001) [Gürültü, P, S] olasılığı üretmelidir (src/crnn_model.FazCRNN
    ya da src/egitim_crnn.PhaseNetSarmal). Girdi 100 Hz'e yeniden örneklenir, 30 s'lik pencereler 15 s
    adımla kaydırılır, üst üste binen olasılıklar ortalanır; tepe seçimi faz başına ayrı eşikle yapılır
    (eşikler doğrulama kümesinde seçilmiştir, bkz. sonuclar/ci_valesik_esikler.csv).
    """

    HZ, PENCERE = 100.0, 3001

    def __init__(self, model, mimari: str, agirlik: str, esik: dict[str, float]):
        self._model, self.mimari, self.agirlik, self.esik_faz = model, mimari, agirlik, esik
        self.esik = min(esik.values())  # model_surumu tablosuna yazılan tek değer
        self._model.eval()

    @classmethod
    def kontrol_noktasindan(cls, ad: str, dosya, esik: dict[str, float]):
        import sys
        from pathlib import Path

        import torch
        src = str(Path(__file__).resolve().parents[1] / "src")
        if src not in sys.path:
            sys.path.insert(0, src)
        if ad == "crnn":
            from crnn_model import FazCRNN
            model = FazCRNN()
        else:  # "phasenet-stead"
            import seisbench.models as sbm
            from egitim_crnn import PhaseNetSarmal
            model = PhaseNetSarmal(sbm.PhaseNet.from_pretrained("stead"))
        model.load_state_dict(torch.load(dosya))
        return cls(model, ad, Path(dosya).stem, esik)

    @staticmethod
    def _norm(x):
        x = x - x.mean(axis=-1, keepdims=True)
        return x / (abs(x).max() + 1e-8)

    def oku(self, akis: Stream) -> list[Okuma]:
        import numpy as np
        import torch
        from scipy.signal import find_peaks

        akis = akis.copy()
        akis.merge(method=1, fill_value=0)
        akis.resample(self.HZ)
        bas = max(t.stats.starttime for t in akis)
        akis.trim(bas, min(t.stats.endtime for t in akis))
        bilesen = {t.stats.channel[-1]: t.data.astype("float32") for t in akis}
        z, n, e = bilesen.get("Z"), bilesen.get("N", bilesen.get("1")), bilesen.get("E", bilesen.get("2"))
        if z is None or n is None or e is None:
            return []
        L = min(len(z), len(n), len(e))
        x = np.stack([z[:L], n[:L], e[:L]])
        adim = self.PENCERE // 2
        baslar = list(range(0, max(1, L - self.PENCERE + 1), adim))
        if baslar[-1] + self.PENCERE < L:
            baslar.append(L - self.PENCERE)
        top, say = np.zeros((3, L), dtype="float32"), np.zeros(L, dtype="float32")
        with torch.no_grad():
            for b in baslar:
                w = x[:, b:b + self.PENCERE]
                if w.shape[1] < self.PENCERE:
                    w = np.pad(w, ((0, 0), (0, self.PENCERE - w.shape[1])))
                p = self._model(torch.from_numpy(self._norm(w)).unsqueeze(0))[0].numpy()
                k = min(self.PENCERE, L - b)
                top[:, b:b + k] += p[:, :k]
                say[b:b + k] += 1
        top /= np.maximum(say, 1)
        ist = akis[0].stats.station
        sonuc = []
        for kanal, faz in ((1, "P"), (2, "S")):
            pk, ozl = find_peaks(top[kanal], height=self.esik_faz[faz], distance=int(self.HZ))
            sonuc += [Okuma(ist, faz, bas + float(i) / self.HZ, float(h))
                      for i, h in zip(pk, ozl["peak_heights"])]
        return sorted(sonuc, key=lambda o: o.zaman)


class SeisBenchOkuyucu:
    """SeisBench'teki hazır bir modelle (varsayılan: PhaseNet, STEAD ağırlıkları) faz okur."""

    def __init__(self, mimari: str = "PhaseNet", agirlik: str = "stead", esik: float = 0.3):
        import seisbench.models as sbm  # ağır içe aktarım: yalnızca gerçek okuyucu kullanılırsa

        self.mimari, self.agirlik, self.esik = mimari, agirlik, esik
        self._model = getattr(sbm, mimari).from_pretrained(agirlik)
        self._model.eval()

    def oku(self, akis: Stream) -> list[Okuma]:
        cikti = self._model.classify(akis.copy(), P_threshold=self.esik, S_threshold=self.esik)
        return [Okuma(p.trace_id.split(".")[1], p.phase, p.peak_time, float(p.peak_value)) for p in cikti.picks]
