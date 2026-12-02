# Tutorial: Text to Speech Bahasa Indonesia dengan VoxCPM2

Isi folder ini:

- `cerita.txt` : cerita "Lentera di Ujung Dermaga" (sekitar 925 kata)
- `tts_cerita.py` : skrip untuk mengubah teks jadi audio
- `README.md` : tutorial ini

## 1. Syarat

- Python 3.10, 3.11, atau 3.12 (bukan 3.13)
- GPU NVIDIA dengan VRAM sekitar 8 GB, dan driver CUDA 12 atau lebih baru
- Ruang disk beberapa GB untuk bobot model (diunduh otomatis saat pertama kali jalan)
- Opsional: `ffmpeg` jika ingin keluaran MP3

Tidak punya GPU? Lihat bagian "Tanpa GPU" di bawah.

## 2. Instalasi

```bash
# 1) Buat virtual environment
python -m venv venv

# Linux / macOS
source venv/bin/activate
# Windows (PowerShell)
# venv\Scripts\Activate.ps1

# 2) Instal PyTorch versi CUDA (sesuaikan dengan panduan di pytorch.org)
pip install torch torchaudio --index-url https://download.pytorch.org/whl/cu124

# 3) Instal VoxCPM dan soundfile
pip install voxcpm soundfile numpy
```

## 3. Cek cepat (satu kalimat)

```python
from voxcpm import VoxCPM
import soundfile as sf

model = VoxCPM.from_pretrained("openbmb/VoxCPM2", load_denoiser=False)
wav = model.generate(
    text="Halo, selamat datang. Ini adalah tes suara bahasa Indonesia.",
    cfg_value=2.0,
    inference_timesteps=10,
)
sf.write("tes.wav", wav, model.tts_model.sample_rate)
```

Jalankan, lalu putar `tes.wav`. Kalau terdengar wajar, lanjut ke langkah berikut.

## 4. Mengubah cerita jadi audio

Letakkan `cerita.txt` dan `tts_cerita.py` di folder yang sama, lalu:

```bash
python tts_cerita.py
```

Hasilnya `cerita.wav`. Opsi lain:

```bash
python tts_cerita.py -i teksku.txt -o hasil.wav     # teks dan nama file sendiri
python tts_cerita.py --mp3                           # sekalian jadi MP3
python tts_cerita.py --suara "Suara pria dewasa, berat, tenang"   # ganti narator
python tts_cerita.py --jeda 0.6                      # jeda antar kalimat lebih panjang
```

Perkiraan: cerita ini (925 kata) menghasilkan audio sekitar 6 menit. Untuk 2 menit,
pakai teks sekitar 300 kata.

## 5. Cara kerja skrip (singkat)

1. Teks dipecah per kalimat menjadi potongan sekitar 250 karakter.
2. Potongan pertama dibuat lewat Voice Design: deskripsi suara ditulis di dalam
   tanda kurung di depan teks, misalnya `(Suara narator wanita, hangat)Halo...`.
3. Hasil potongan pertama disimpan sebagai `referensi_suara.wav`, lalu dipakai
   sebagai referensi (`reference_wav_path`) untuk potongan berikutnya, supaya
   suara narator tidak berubah-ubah.
4. Semua potongan digabung dengan jeda singkat jadi satu file.

## 6. Tips

- Hasil Voice Design bisa berbeda tiap dijalankan. Kalau suara pertama kurang
  cocok, ganti `--seed` (misalnya 1, 7, 123) atau ubah deskripsi suaranya.
- Tulis angka dan singkatan dalam bentuk kata jika pelafalannya salah
  (misalnya "2026" menjadi "dua ribu dua puluh enam").
- Menggunakan suara orang lain sebagai referensi (cloning) hanya dengan izin
  orang tersebut. README resmi VoxCPM melarang peniruan dan penipuan, dan
  menganjurkan memberi label pada konten buatan AI.

## 7. Masalah umum

| Masalah | Solusi |
| --- | --- |
| `CUDA out of memory` | Tutup program lain yang memakai GPU, atau pecah teks lebih pendek |
| `CUDA not available` | Instal ulang PyTorch versi CUDA, perbarui driver NVIDIA |
| Unduhan model lambat | Unduh lewat ModelScope atau Hugging Face lebih dulu (lihat README resmi) |
| Suara antar bagian berbeda | Pakai skrip ini (sudah memakai referensi), atau coba seed lain |

## 8. Tanpa GPU

- Coba dulu di playground online: https://huggingface.co/spaces/OpenBMB/VoxCPM-Demo
- Atau jalankan di Google Colab dengan GPU gratis, lalu pakai skrip yang sama.
- Ada juga versi GGUF lewat llama.cpp-omni yang bisa jalan di CPU, tetapi
  jauh lebih lambat dari waktu nyata.

Repo resmi: https://github.com/OpenBMB/VoxCPM
Dokumentasi: https://voxcpm.readthedocs.io/en/latest/
