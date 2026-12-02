"""
Mengubah file teks bahasa Indonesia menjadi audio narasi dengan VoxCPM2.

Cara pakai:
    python tts_cerita.py                      # baca cerita.txt -> cerita.wav
    python tts_cerita.py -i teks.txt -o hasil.wav
    python tts_cerita.py --mp3                # sekalian jadi MP3 (butuh ffmpeg)

Cara kerja:
  1. Teks dipecah per kalimat menjadi potongan pendek (model lebih stabil
     untuk teks pendek).
  2. Potongan pertama dibuat dengan "Voice Design" (suara dari deskripsi).
  3. Potongan pertama disimpan sebagai referensi, lalu dipakai untuk semua
     potongan berikutnya supaya suara narator tetap konsisten.
  4. Semua potongan digabung dengan jeda singkat.
"""
import argparse
import re
import subprocess
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from voxcpm import VoxCPM

DESKRIPSI_SUARA = (
    "Suara narator wanita dewasa, hangat, tenang, tempo sedang, "
    "bercerita dengan lembut"
)


# Dikunci: selalu ditambahkan ke deskripsi suara supaya logat Indonesia
# (bukan Melayu/Malaysia). Ubah di sini kalau perlu.
KUNCI_BAHASA = (
    "berbicara dalam bahasa Indonesia dengan logat Indonesia, "
    "bukan logat Melayu atau Malaysia"
)


def pecah_teks(teks: str, maks_karakter: int = 250) -> list[str]:
    """Pecah teks per paragraf lalu per kalimat, digabung hingga maks_karakter."""
    hasil = []
    for paragraf in (p.strip() for p in teks.splitlines()):
        if not paragraf:
            continue
        kalimat = re.split(r"(?<=[.!?])\s+", paragraf)
        buf = ""
        for k in kalimat:
            if buf and len(buf) + len(k) + 1 > maks_karakter:
                hasil.append(buf)
                buf = k
            else:
                buf = f"{buf} {k}".strip()
        if buf:
            hasil.append(buf)
    return hasil


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("-i", "--input", default="cerita.txt")
    ap.add_argument("-o", "--output", default="cerita.wav")
    ap.add_argument("--suara", default=DESKRIPSI_SUARA,
                    help="deskripsi suara narator (bahasa Indonesia/Inggris)")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--jeda", type=float, default=0.4,
                    help="jeda antar potongan (detik)")
    ap.add_argument("--mp3", action="store_true", help="konversi ke MP3 (ffmpeg)")
    args = ap.parse_args()

    teks = Path(args.input).read_text(encoding="utf-8")
    potongan = pecah_teks(teks)
    print(f"Teks dipecah menjadi {len(potongan)} potongan.")

    print("Memuat model (pertama kali akan mengunduh sekitar beberapa GB)...")
    model = VoxCPM.from_pretrained("openbmb/VoxCPM2", load_denoiser=False)
    sr = model.tts_model.sample_rate
    jeda = np.zeros(int(sr * args.jeda), dtype=np.float32)

    referensi = Path("referensi_suara.wav")
    audio = []

    for i, kalimat in enumerate(potongan, start=1):
        print(f"[{i}/{len(potongan)}] {kalimat[:60]}...")
        torch.manual_seed(args.seed)  # seed lewat PyTorch (kompatibel semua versi)
        if i == 1:
            # Potongan pertama: Voice Design, hasilnya jadi referensi suara.
            wav = model.generate(
                text=f"({args.suara}, {KUNCI_BAHASA}){kalimat}",
                cfg_value=2.0,
                inference_timesteps=10,
            )
            sf.write(referensi, np.asarray(wav).squeeze(), sr)
        else:
            # Potongan berikutnya: tiru suara referensi agar konsisten.
            wav = model.generate(
                text=kalimat,
                reference_wav_path=str(referensi),
                cfg_value=2.0,
                inference_timesteps=10,
            )
        audio.append(np.asarray(wav, dtype=np.float32).squeeze())
        audio.append(jeda)

    hasil = np.concatenate(audio)
    sf.write(args.output, hasil, sr)
    print(f"Selesai: {args.output} (durasi sekitar {len(hasil) / sr / 60:.1f} menit)")

    if args.mp3:
        mp3 = Path(args.output).with_suffix(".mp3")
        subprocess.run(["ffmpeg", "-y", "-i", args.output, str(mp3)], check=True)
        print(f"MP3: {mp3}")


if __name__ == "__main__":
    main()