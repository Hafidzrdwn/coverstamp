# AGENTS.md — coverstamp

Panduan untuk AI coding agent yang mengerjakan repo ini. Baca sampai habis sebelum menulis kode.

## Proyek

`coverstamp` adalah aplikasi desktop Python (Windows, webcam laptop). Dua tangan membentuk kotak hijau, lalu cover album di-stamp ke kotak itu dan isinya menampilkan pengguna secara live dengan gaya cover aslinya. Hasilnya direkam jadi mp4 16:9 untuk sosial media.

- **Sumber kebenaran**: `docs/TECH_SPEC.md`. Semua nama, angka, koordinat, dan perilaku ada di sana.
- **Urutan kerja**: `docs/PROMPTS.md`. Pengguna mengirim satu prompt per fase.
- **Pengguna**: Hafidz, pemula di Python/OpenCV, sedang vibe-coding. Jawab dalam **bahasa Indonesia** yang santai dan jelas. Kode, nama file, dan identifier pakai **bahasa Inggris**.

## Perintah

```powershell
uv sync                                   # install dependency
uv run pytest -q                          # semua test
uv run ruff check . ; uv run ruff format .
uv run coverstamp download-models         # unduh model MediaPipe ke models/
uv run coverstamp prepare                 # siapkan aset cover ke assets/cache/
uv run coverstamp preview --image samples/me.jpg [--cover c3]   # cek visual → output/preview_grid.png
uv run coverstamp run [--source samples/me.mp4] [--config config.toml]
```

## Peta kode

| Path | Isi |
|---|---|
| `src/coverstamp/cli.py` | subcommand `run`, `prepare`, `preview`, `download-models` |
| `config.py` | `AppConfig` + loader `config.toml` |
| `camera.py` | buka kamera Windows (DSHOW → MSMF) atau file video |
| `geometry.py` | `Rect`, `pad_box`, `cover_fit`, `overlay_rect`, `is_covered` |
| `smoothing.py` | `OneEuroFilter`, `BoxSmoother`, `PointsSmoother`, `BoxHold` |
| `gestures.py` | `Hand`, `anchor_point`, `pinch_ratio`, `box_from_hands`, `PinchDetector` |
| `triggers.py` | `TriggerMode`, `TimerTrigger`, `PinchTrigger` |
| `stack.py` | `StampedCover`, `CoverStack` |
| `tracking/` | wrapper MediaPipe Tasks: `HandTracker`, `PersonSegmenter`, `FaceTracker`, plus `models.py` (download/cek model), `clock.py` (`MonotonicMs`), `trackers.py` (`Trackers`: ketiga tracker paralel + skala frame), dan `pipeline.py` (`TrackingPipeline`: tracking frame berikutnya saat frame ini dirender) |
| `fx/` | fungsi gambar murni: warna, tekstur, komposit, fill, warp, jejak, `mask.py` (`solid_person`: mask orang utuh tanpa benda di belakang), `layout.py` (`spread_stickers`: sebar stiker c3 rata di wajah) |
| `covers/spec.py` | `Region`, `CoverSpec`, `COVERS`, `DEFAULT_ORDER` |
| `covers/prepare.py` · `assets.py` | buat cache aset · load cache jadi `CoverAssets` |
| `covers/looks.py` | `LookContext`, 8 fungsi look, `LOOKS` |
| `covers/preview.py` | render grid preview dari gambar diam |
| `render.py` · `transitions.py` | `Renderer` · `transition_params` |
| `recorder.py` · `hud.py` · `app.py` | rekaman CFR · HUD preview · main loop |

## Konvensi kode

- **Kode bersih dan self-explanatory.** Nama fungsi dan variabel harus menjelaskan dirinya sendiri. **Jangan menulis komentar** yang mengulang apa yang dilakukan kode. Komentar hanya boleh untuk "kenapa" yang tidak kelihatan dari kode (misal angka ajaib dari spec), dan itu pun jarang. Tanpa docstring panjang.
- Type hints di semua fungsi publik. Pakai `dataclass` untuk data. Fungsi kecil dan satu tanggung jawab.
- Gambar: `np.ndarray` **BGR uint8**. Mask: **float32 0..1** seukuran frame. RGBA: uint8 4 channel.
- Koordinat dalam **piksel frame** setelah mirror. Region cover dinormalisasi 0..1 terhadap gambar cover.
- Waktu dalam detik (`float`) dari `time.perf_counter()`. Timestamp MediaPipe `int(ms)` yang selalu naik.
- **Tidak boleh ada loop Python per piksel.** Pakai operasi `cv2`/`numpy` yang tervektorisasi. Loop per segitiga (warp) atau per cover boleh.
- Fungsi di `fx/`, `geometry.py`, `gestures.py`, `triggers.py`, dan `stack.py` harus **murni** (tanpa I/O, tanpa MediaPipe) supaya bisa dites.
- Path pakai `pathlib.Path`. Jangan hardcode `\` atau `/`.
- Error untuk pengguna (kamera gagal, model tidak ada, file cover tidak ada) berupa pesan satu-dua kalimat bahasa Indonesia yang menyebut langkah perbaikannya, bukan traceback mentah.
- Dependency hanya yang ada di `TECH_SPEC.md` bagian 5. Mau menambah? Tanya dulu.

## Aturan kerja

1. Kerjakan **hanya fase yang diminta** di prompt. Jangan mulai fase berikutnya.
2. Sebelum menulis kode, baca bagian spec yang disebut di prompt.
3. Jangan mengubah angka, koordinat, nama antarmuka, atau perilaku dari spec. Kalau ada yang ambigu, bertentangan, atau terasa salah, **berhenti dan tanya** dengan menjelaskan pilihannya.
4. Logika murni: **tulis test dulu**, pastikan gagal, baru implementasi, lalu pastikan lulus.
5. Sebelum bilang selesai: `uv run pytest -q` lulus dan `uv run ruff check .` bersih. Untuk hal visual, jalankan `coverstamp preview`, **buka PNG hasilnya dan lihat**, lalu laporkan apa yang terlihat.
6. Hal yang butuh webcam tidak bisa kamu tes sendiri. Tulis daftar cek manual singkat untuk Hafidz.
7. Commit sekali di akhir tiap fase dengan pesan conventional (`feat:`, `fix:`, `test:`, `chore:`). Jangan commit `models/`, `assets/covers/` (kecuali README), `assets/cache/`, `samples/`, atau `output/`.
8. Jangan menghapus atau menimpa file di `assets/covers/`.

## Definisi selesai per fase

- Semua test lulus, ruff bersih.
- Perilaku sesuai spec dan kriteria "selesai kalau" di prompt.
- Ringkasan ke Hafidz (bahasa Indonesia): apa yang berubah (maks 5 poin), cara ngetes manual langkah demi langkah, dan hal yang perlu dia putuskan (kalau ada).
