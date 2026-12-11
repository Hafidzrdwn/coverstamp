# coverstamp

Dua tangan membentuk kotak hijau di depan webcam, lalu cover album di-stamp ke kotak itu. Isi tiap cover menampilkan kamu secara live dengan gaya cover aslinya. Delapan cover bertumpuk satu per satu, dan hasilnya direkam jadi mp4 16:9 (1280×720, 30 fps, tanpa suara).

Aplikasi ini untuk Windows 10/11 dengan webcam laptop dan berjalan di CPU. Detail lengkapnya ada di [`docs/TECH_SPEC.md`](docs/TECH_SPEC.md).

## Install

Butuh [uv](https://docs.astral.sh/uv/). Python 3.12 dipasang otomatis oleh uv. Buka PowerShell di folder ini:

```powershell
uv sync
uv run coverstamp download-models
```

Model MediaPipe akan tersimpan di `models/`.

## Siapkan cover

1. Taruh 8 gambar cover di `assets/covers/` dengan nama `c1.png`, `c2.jpg` … `c8.jpg`. Akhiran `.jpeg` juga boleh. Daftar lengkapnya ada di [`assets/covers/README.md`](assets/covers/README.md). Gambar cover tidak ikut di-commit.
2. Siapkan aset:

   ```powershell
   uv run coverstamp prepare
   ```

   Setelah itu buka `assets/cache/prepare_preview.png` dan cek apakah artis asli sudah hilang dari latar (kolom "plate").
3. **Stiker c3.** `prepare` membuat draft mask stiker di `assets/cache/c3_stickers_draft.png`. Salin draft itu jadi override, lalu jalankan `prepare` lagi. Perintah ini menimpa mask lama di `overrides/`, jadi simpan dulu kalau kamu pernah membersihkannya sendiri:

   ```powershell
   Copy-Item assets\cache\c3_stickers_draft.png assets\covers\overrides\c3_stickers_mask.png ; uv run coverstamp prepare
   ```

   Kalau masih ada kulit yang ikut terpilih, bersihkan dulu mask-nya di editor gambar (putih = stiker). File override lain (latar, elemen c4) dijelaskan di TECH_SPEC bagian 11.3.
4. Cek tampilan dari foto dirimu sendiri (misal `samples/me.jpg`), tanpa webcam:

   ```powershell
   uv run coverstamp preview --image samples/me.jpg
   uv run coverstamp preview --image samples/me.jpg --cover c3
   ```

   Hasilnya `output/preview_grid.png`.

## Jalankan

```powershell
uv run coverstamp run
uv run coverstamp run --source samples/me.mp4
```

Perintah kedua memakai file video sebagai pengganti webcam.

- **Kotak hijau:** angkat dua tangan. Sudut kotak ada di titik tengah ujung jempol dan ujung telunjuk tiap tangan.
- **Mode timer** (default): cover di-stamp tiap 4 detik. Kalau saat itu kotak belum terbentuk, stamp menunggu (`pending`) sampai kedua tangan kelihatan.
- **Mode pinch:** tempelkan ujung jempol dan telunjuk salah satu tangan sebentar, lalu lepas sebelum pinch berikutnya.
- Setelah 8 cover, stamp berhenti sampai kamu tekan `R`.
- Rekaman tersimpan di `output/coverstamp_YYYYmmdd_HHMMSS.mp4`. Lagu ditambahkan belakangan di CapCut/IG/TikTok.

## Tombol

| Tombol | Aksi |
|---|---|
| `Spasi` | Mulai/stop rekam. Saat mulai, tumpukan dan timer di-reset |
| `M` | Ganti mode timer ↔ pinch (hanya saat tidak merekam) |
| `R` | Reset tumpukan dan timer |
| `T` | Stamp manual |
| `F` | Fullscreen on/off |
| `H` | Sembunyikan/tampilkan bantuan |
| `D` | Tampilkan waktu per tahap (ms) |
| `Q` / `Esc` | Keluar. Rekaman yang sedang jalan ditutup dengan benar dulu |

## Ganti efek transisi

Buka `config.toml`, ubah `kind` di bagian `[transition]`, lalu jalankan ulang `uv run coverstamp run`:

```toml
[transition]
kind = "punch"            # "hardcut", "punch", atau "flash"
```

| Nilai | Efek saat cover baru muncul |
|---|---|
| `hardcut` | Langsung muncul |
| `punch` | Muncul sedikit lebih besar lalu mengecil ke ukuran kotak dalam 0,16 detik (default) |
| `flash` | Kilat putih di area cover yang memudar dalam 0,12 detik |

Setelan lain, seperti mode awal, interval timer, dan performa, juga ada di `config.toml`. Penjelasannya ada di TECH_SPEC bagian 15.

## Take final

1. Pakai lampu dari depan, background tidak terlalu ramai, dan laptop sejajar dada.
2. Jalankan `uv run coverstamp run` dan latihan dulu tanpa rekam. Tekan `R` untuk mengulang.
3. Tekan `Spasi` untuk mulai rekam, mainkan 8 cover (±33 detik di mode timer), lalu tekan `Spasi` lagi untuk stop.
4. Upload ke CapCut/IG/TikTok, lalu tambahkan lagu dari library aplikasinya.

## Kalau ada masalah

| Pesan / gejala | Yang dilakukan |
|---|---|
| `Kamera index 0 tidak bisa dibuka` | Cek `index` di `[camera]` pada `config.toml`, izinkan kamera untuk desktop apps (Settings → Privacy & security → Camera), lalu tutup aplikasi lain yang memakai kamera (Zoom, Discord, browser) |
| `Model '...' tidak ada di folder 'models'` | `uv run coverstamp download-models` |
| `File cover belum lengkap` | Taruh gambar di `assets/covers/` sesuai nama di atas |
| `Aset cover ... belum ada` | `uv run coverstamp prepare` |
| Preview patah-patah | Pasang charger: tanpa charger laptop bisa 2× lebih lambat. Tekan `D` untuk melihat tahap yang lambat. Durasi video tetap sama dengan waktu nyata walaupun fps turun. Setelan `[perf]` di `config.toml` bisa membantu |
| Benda di belakang (kipas, hiasan) ikut muncul di cover | Benda yang terpisah dari badanmu sudah dibuang otomatis. Kalau masih muncul, biasanya karena tanganmu tepat di depan benda itu, jadi geser sedikit, atau rekam dengan latar yang lebih polos |

## Untuk pengembang

```powershell
uv run pytest -q ; uv run ruff check . ; uv run ruff format .
```

`docs/TECH_SPEC.md` adalah sumber kebenaran, `docs/PROMPTS.md` berisi urutan fase, dan `AGENTS.md` berisi aturan untuk AI coding agent.
