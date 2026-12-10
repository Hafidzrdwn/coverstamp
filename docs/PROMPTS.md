# coverstamp — Prompt step by step untuk Claude Code

**Tujuan:** aplikasi Python live yang men-stamp 8 cover album ke kotak dari dua tangan, dengan isi cover yang menampilkan kamu secara live, lalu merekamnya jadi mp4 16:9.
**Arsitektur:** satu main loop OpenCV + MediaPipe Tasks (tangan, segmentasi orang, wajah). Aset cover disiapkan sekali (`prepare`) ke cache, lalu `Renderer` menumpuk cover tiap frame dan `Recorder` menulis video CFR 30 fps.
**Stack:** Python 3.12, uv, mediapipe, opencv-python, numpy, imageio-ffmpeg, pytest, ruff.
**Spec:** `docs/TECH_SPEC.md`. Selalu dibaca bersama dokumen ini.

## Cara pakai

1. Kerjakan Fase 0 sendiri (manual).
2. Untuk Fase 1 dan seterusnya, salin satu blok prompt ke Claude Code, tunggu sampai selesai, lalu jalankan **Cek manual** di bawah blok itu.
3. Kalau cek manual lolos, lanjut ke fase berikutnya. Kalau tidak, pakai **Prompt perbaikan** di bagian akhir dokumen.
4. Satu fase = satu commit. Kalau sebuah fase kacau, kamu bisa balik ke commit sebelumnya dengan `git reset --hard HEAD`. Hati-hati: perintah ini membuang semua perubahan yang belum di-commit.
5. Mulai sesi Claude Code baru (`/clear`) tiap ganti fase supaya konteksnya bersih. AGENTS.md dan CLAUDE.md otomatis terbaca lagi.

## Aturan global (berlaku di semua fase)

- Windows + PowerShell, Python 3.12 lewat uv, dan hanya dependency di spec bagian 5.
- MediaPipe pakai Tasks API dengan `RunningMode.VIDEO` untuk live. Jangan pakai `mp.solutions`.
- Gambar BGR uint8, mask float32 0..1, koordinat piksel frame setelah mirror.
- Output 1280×720, 30 fps CFR, H.264 CRF 18, bisu, tanpa HUD.
- Kotak hijau `#39FF14`, tebal `max(2, round(frame_w/640))`, digambar paling atas dan ikut terekam.
- Interval timer 4,0 s, jeda pertama 1,5 s. Urutan cover c1, c2, c4, c8, c3, c5, c6, c7.
- Kode bersih tanpa komentar yang tidak perlu, dan fungsi murni untuk semua logika yang dites.

## Fokus review

Kasus yang paling mungkin bikin masalah waktu dipakai beneran. Tiap baris sudah punya test di fase yang disebut.

1. Saat timer jatuh tempo, cuma satu tangan yang kelihatan atau tangan keluar frame → stamp ditunda (pending) sampai kotak valid. Tidak crash, dan tidak memakai kotak lama. *(Fase 4)*
2. Tangan menyilang, atau kotak sangat kecil/tipis → kotak tetap benar (min/max), atau ditolak kalau < 6%. *(Fase 3)*
3. Tidak ada orang di frame, atau wajah tidak terdeteksi saat c3/c4 tampil → cover tetap tampil (plate + overlay) tanpa error. *(Fase 7, 9, 10)*
4. FPS proses di bawah 30 → durasi video tetap sama dengan waktu nyata. *(Fase 5)*
5. File model, gambar cover, atau kamera tidak ada → pesan bahasa Indonesia yang menyebut cara memperbaikinya, bukan traceback. *(Fase 1, 2, 6)*

---

## Fase 0 — Persiapan (kamu kerjakan sendiri)

1. **Install alat** (sekali saja). Buka PowerShell:
   ```powershell
   winget install --id Git.Git -e
   powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
   ```
   Tutup lalu buka lagi PowerShell, kemudian cek dengan `git --version` dan `uv --version`. Claude Code juga harus sudah terpasang.
2. **Buat folder proyek:**
   ```powershell
   mkdir coverstamp; cd coverstamp; git init
   mkdir docs, assets\covers, samples
   ```
3. **Taruh dokumen:** `AGENTS.md` dan `CLAUDE.md` di root folder, `TECH_SPEC.md` dan `PROMPTS.md` di `docs\`.
4. **Taruh cover:** salin 8 gambar ke `assets\covers\`, lalu ganti namanya:

   | File asli | Ganti jadi |
   |---|---|
   | 1000476889.png | `c1.png` |
   | 1000476890.jpg | `c2.jpg` |
   | 1000476892.jpg | `c3.jpg` |
   | 1000476893.jpg | `c4.jpg` |
   | 1000476894.jpg | `c5.jpg` |
   | 1000476898.jpg | `c6.jpg` |
   | 1000476899.jpg | `c7.jpg` |
   | 1000476900.jpg | `c8.jpg` |

5. **Bahan tes** (pakai aplikasi Camera bawaan Windows, ruangan terang, kamera sejajar wajah):
   - `samples\me.jpg`: foto badan atas, wajah menghadap kamera, dua tangan terangkat di samping wajah.
   - `samples\me.mp4`: video ±15 detik. Bentuk kotak dengan dua tangan, gerakkan pelan, sesekali pinch (jempol ketemu telunjuk), dan sempat turunkan satu tangan.
6. **Mulai:** jalankan `claude` di folder `coverstamp`, lalu kirim prompt Fase 1.

---

## Fase 1 — Fondasi proyek

```text
Fase 1 — Fondasi proyek.
Baca AGENTS.md dan docs/TECH_SPEC.md bagian 3, 5, 7, 15, 16.

Kerjakan:
1. pyproject.toml untuk uv: requires-python ">=3.12,<3.13", paket di src/coverstamp, script `coverstamp = "coverstamp.cli:main"`. Dependency runtime: mediapipe, opencv-python, numpy, imageio-ffmpeg. Dev: pytest, ruff. Ruff line-length 100. Lalu `uv sync`.
2. .gitignore sesuai spec bagian 7. File assets/covers/README.md berisi tabel nama file dari spec 10.1.
3. config.toml persis seperti spec bagian 15.
4. src/coverstamp/config.py: dataclass per section (CameraConfig, TriggerConfig, BoxConfig, CoversConfig, TransitionConfig, OutputConfig, PerfConfig) dan AppConfig. Fungsi `load_config(path: Path | None) -> AppConfig` memakai tomllib, dan `class ConfigError(Exception)`. Key yang tidak dikenal, trigger.mode di luar {"timer","pinch"}, atau transition.kind di luar {"hardcut","punch","flash"} → ConfigError yang menyebut nama key-nya.
5. src/coverstamp/cli.py: `main()` dengan argparse dan subcommand run (--source, --config), prepare, preview (--image, --cover), download-models. Untuk sekarang run/prepare/preview cukup mencetak "belum diimplementasi (fase N)".
6. src/coverstamp/tracking/models.py: daftar 4 model dari spec 16 beserta URL-nya. Verifikasi tiap URL dari dokumentasi resmi MediaPipe (ai.google.dev/edge/mediapipe) sebelum dipakai. Fungsi `download_models(models_dir: Path) -> list[Path]` (lewati file yang sudah ada, tampilkan progres sederhana) dan `require_model(models_dir, name) -> Path`, yang memunculkan error berisi "jalankan `uv run coverstamp download-models`" kalau file tidak ada.

Test dulu (tests/test_config.py), pastikan gagal, baru implementasi:
- test_defaults_from_empty_file: file toml kosong → trigger.interval_s == 4.0, trigger.first_delay_s == 1.5, box.color == "#39FF14", covers.order == ["c1","c2","c4","c8","c3","c5","c6","c7"], output.fps == 30.
- test_repo_config_matches_defaults: load config.toml di root == load file kosong.
- test_unknown_key_raises: [trigger] foo = 1 → ConfigError, pesannya mengandung "foo".
- test_invalid_mode_raises: mode = "beat" → ConfigError.
- tests/test_models.py::test_require_model_missing_message: folder kosong → error yang pesannya mengandung "download-models".

Selesai kalau: pytest lulus, ruff bersih, `uv run coverstamp --help` menampilkan 4 subcommand.
Commit: "chore: scaffold project, config, model downloader"
```

**Cek manual**
- `uv run coverstamp --help` menampilkan run, prepare, preview, dan download-models.
- `uv run coverstamp download-models` membuat 4 file di folder `models\`.

---

## Fase 2 — Kamera, jendela, dan HUD dasar

```text
Fase 2 — Kamera, jendela, HUD dasar.
Baca AGENTS.md dan docs/TECH_SPEC.md bagian 5, 6, 14.

Kerjakan:
1. src/coverstamp/camera.py:
   - `open_source(cfg: CameraConfig, source: Path | None) -> cv2.VideoCapture`. Kalau source ada, buka file video. Kalau tidak, buka webcam dengan CAP_DSHOW, MJPG, width/height/fps dari cfg. Kalau gagal, coba CAP_MSMF. Kalau masih gagal, munculkan `CameraError` dengan pesan Indonesia dari spec bagian 5.
   - `read_frame(cap, mirror: bool, loop: bool) -> np.ndarray | None`. Kalau loop=True dan sumbernya file, video diulang dari awal saat habis. Frame di-resize ke 1280×720 kalau ukurannya beda.
2. src/coverstamp/hud.py:
   - `FpsMeter` dengan `tick(t: float) -> float` (EMA, alpha 0.1).
   - `HudState` (dataclass): recording, rec_elapsed, mode, next_in, pending, done, stamped, total, fps, show_help, timings.
   - `draw_hud(img, state) -> None` sesuai layout spec bagian 14. Hanya digambar di salinan preview.
3. src/coverstamp/app.py: `run_app(cfg: AppConfig, source: Path | None) -> int`. Loop baca frame → salin → HUD → cv2.imshow("coverstamp"). Tombol Q/Esc keluar, F fullscreen, H help. Pakai file video berarti loop=True. CameraError dan error model dicetak rapi lalu exit code 1.
4. cli run → load_config → run_app.

Test dulu (tests/test_hud.py):
- test_fps_meter_converges: tick tiap 1/30 detik sebanyak 200 kali → hasil 30 ± 0.5.
- test_draw_hud_does_not_change_shape: draw_hud pada array 720×1280×3 → shape dan dtype tetap.

Selesai kalau: pytest lulus, ruff bersih, `uv run coverstamp run --source samples/me.mp4` membuka jendela berisi video yang di-mirror dan berulang.
Commit: "feat: camera source, window loop, basic HUD"
```

**Cek manual**
- `uv run coverstamp run`: jendela webcam muncul ter-mirror (angkat tangan kanan, yang bergerak tangan di sisi kanan layar) dan angka fps terlihat.
- `F` membuat jendela fullscreen, `H` menyembunyikan bantuan, `Q` menutup aplikasi.
- Tutup kamera atau isi index kamera yang salah di config → pesan error yang jelas, bukan traceback.

---

## Fase 3 — Tracking tangan dan kotak hijau

```text
Fase 3 — Hand tracking + kotak hijau.
Baca AGENTS.md dan docs/TECH_SPEC.md bagian 6, 7.1, 8.

Kerjakan:
1. geometry.py: `Rect` (frozen dataclass x, y, w, h) dengan properti x1, y1, `clip(frame_w, frame_h) -> Rect | None` (None kalau tidak beririsan), dan `sub(box_norm) -> Rect`.
2. tracking/clock.py: `MonotonicMs` dengan `next(t: float) -> int` yang selalu naik minimal 1.
3. tracking/hands.py: `HandTracker(model_path: Path)` memakai HandLandmarker mode VIDEO, num_hands=2, confidence 0.5. Method `detect(frame_bgr, ts_ms) -> list[Hand]` mengembalikan landmark dalam piksel frame, plus `close()`.
4. gestures.py: `Hand` (landmarks (21, 2) float32, score), `anchor_point(hand)`, `pinch_ratio(hand)`, `box_from_hands(hands, frame_w, frame_h, min_size_frac=0.06) -> Rect | None` sesuai spec 8.1.
5. smoothing.py: `OneEuroFilter(min_cutoff, beta, d_cutoff=1.0)` dengan `__call__(t, x)` dan `reset()`, serta `BoxSmoother(min_cutoff, beta, lost_reset_s)` dengan `update(t, rect: Rect | None) -> Rect | None` (empat filter, reset kalau hilang > lost_reset_s).
6. render.py: `draw_box(img, rect, color_hex, thickness) -> None` (LINE_AA).
7. app.py: tiap frame jalankan tangan → box_from_hands → BoxSmoother → draw_box. Kotak digambar di frame "output" (yang nanti direkam), sedangkan HUD di salinan preview. Pakai helper kecil untuk test di tests/helpers.py: `make_hand(center, size, pinch_ratio=0.6, score=0.9) -> Hand` yang membuat 21 titik sintetis (L0 pergelangan, L9 pangkal jari tengah, dan jarak L4–L8 diatur supaya `pinch_ratio(hand)` sama dengan nilai yang diminta).

Test dulu:
- tests/test_geometry.py: Rect(10, 20, 30, 40).x1 == 40 dan .y1 == 60; Rect(-10, -10, 50, 50).clip(100, 100) == Rect(0, 0, 40, 40); Rect(200, 200, 10, 10).clip(100, 100) is None; Rect(0, 0, 100, 200).sub((0.25, 0.25, 0.75, 0.75)) == Rect(25, 50, 50, 100).
- tests/test_gestures.py: anchor_point == titik tengah L4 & L8; box dari tangan di (300, 200) dan (900, 500) == box dari urutan tangan dibalik (menyilang); satu tangan → None; dua tangan berjarak 40 px di frame 1280×720 → None; tiga tangan → pakai 2 dengan score tertinggi; pinch_ratio(make_hand((640, 360), 120, pinch_ratio=0.2)) == pytest.approx(0.2, abs=1e-3).
- tests/test_smoothing.py: input konstan → output sama persis; lompatan 0→100 dengan dt 1/30 → output pertama setelah lompatan di antara 0 dan 100; BoxSmoother(None) → None; setelah hilang 0.5 s, rect baru dikembalikan apa adanya.
- tests/test_clock.py: next(1.0) dua kali → hasil kedua > hasil pertama.

Selesai kalau: pytest lulus, ruff bersih, `run --source samples/me.mp4` menampilkan kotak hijau saat dua tangan terlihat.
Commit: "feat: hand tracking and smoothed green box"
```

**Cek manual**
- Dua tangan terangkat → kotak hijau muncul, sudutnya kira-kira di antara jempol dan telunjuk.
- Tangan diam → kotak tidak getar. Turunkan satu tangan → kotak hilang. Tangan disilangkan → kotak tetap rapi.

---

## Fase 4 — Pinch, timer, dan tumpukan (cover sementara kotak abu)

```text
Fase 4 — Pinch, trigger, tumpukan.
Baca AGENTS.md dan docs/TECH_SPEC.md bagian 9 dan 14.

Kerjakan:
1. gestures.py: `PinchDetector(threshold=0.28, release=0.40, hold_s=0.15)` dengan `update(t, hands) -> bool` (menyala sekali, pakai hysteresis).
2. triggers.py: `TriggerMode`, `TimerTrigger(interval_s, first_delay_s)` dengan start/should_stamp/time_to_next/stop, dan `PinchTrigger(cooldown_s)` dengan should_stamp, sesuai spec 9.2.
3. stack.py: `StampedCover`, `CoverStack(order)` dengan stamp/reset/items/is_full/next_cover_id, sesuai spec 9.3.
4. render.py: `draw_placeholder(img, rect, label)`, kotak abu-abu (BGR 90,90,90) dengan teks id cover. Ini sementara dan diganti di Fase 7.
5. app.py: mode dari config, tombol M (ganti mode, hanya saat tidak merekam), R (reset tumpukan + timer), T (stamp manual). Saat tumpukan penuh, timer.stop(). HUD menampilkan mode, next/pending/done, dan k/8.

Test dulu:
- tests/test_gestures.py (pinch): rasio 0.2 ditahan 0.10 s → False; ditahan sampai 0.16 s → True sekali; tetap ditahan → False; naik ke 0.35 (belum lepas) lalu 0.2 lagi → False; naik ke 0.45 lalu 0.2 selama 0.16 s → True.
- tests/test_triggers.py: start(0): should_stamp(1.4, True) False, should_stamp(1.5, True) True; berikutnya should_stamp(5.4, True) False, should_stamp(5.5, True) True. Pending: start(0), should_stamp(1.6, False) False dan time_to_next(1.6) == 0.0, lalu should_stamp(2.0, True) True dan jatuh tempo berikutnya 6.0. Setelah stop(): time_to_next None dan tidak pernah True. PinchTrigger(1.0): stamp di 0.0, pinched di 0.5 → False, di 1.1 → True, pinched tapi box_valid False → False.
- tests/test_stack.py: 8 stamp menghasilkan id sesuai urutan; stamp ke-9 → None dan is_full; reset → next_cover_id == "c1"; item terbaru ada di akhir items.

Selesai kalau: pytest lulus, ruff bersih.
Commit: "feat: pinch detector, timer/pinch triggers, cover stack"
```

**Cek manual**
- Mode timer: tiap 4 detik muncul kotak abu-abu bertuliskan c1, c2, … di posisi kotak hijau. Turunkan tangan saat jatuh tempo → HUD menulis `pending`, lalu stamp terjadi begitu dua tangan naik lagi.
- Setelah 8 kotak, HUD menulis `done`. `R` mengulang dari awal.
- `M` pindah ke mode pinch, lalu pinch satu tangan memunculkan stamp.

---

## Fase 5 — Rekaman

```text
Fase 5 — Recorder CFR + tombol Spasi.
Baca AGENTS.md dan docs/TECH_SPEC.md bagian 13 dan 14.

Kerjakan:
1. recorder.py:
   - `slots_to_write(t0, t, fps, written) -> int` sesuai spec.
   - `Recorder(path: Path, size, fps, crf, preset)` dengan start(t0), push(frame, t), dan stop() -> Path. Penulisan lewat imageio_ffmpeg.write_frames di thread terpisah dengan queue maxsize 90, parameter sesuai spec 13.
2. app.py: Spasi mulai/stop. Saat mulai, reset tumpukan + timer, lalu buat file output/coverstamp_YYYYmmdd_HHMMSS.mp4. Yang di-push adalah frame output tanpa HUD. HUD menampilkan ● REC mm:ss. Q/Esc saat merekam menutup file dulu. Path hasil dicetak saat stop.

Test dulu (tests/test_recorder.py):
- slots_to_write(0, 0.0, 30, 0) == 1; slots_to_write(0, 0.1, 30, 1) == 3; slots_to_write(0, 0.1, 30, 4) == 0; slots_to_write(0, 1.0, 30, 0) == 31.
- test_recorder_writes_cfr_file (tmp_path): push frame sintetis 1280×720 di t = 0.0, 0.1, 0.2, 0.5 → stop → hitung frame dengan membaca file lewat cv2 sampai habis → 16 frame, ukuran 1280×720.

Selesai kalau: pytest lulus, ruff bersih.
Commit: "feat: CFR recorder and record toggle"
```

**Cek manual**
- Tekan Spasi, rekam ±10 detik sambil bergerak, lalu Spasi lagi. Buka mp4-nya: durasinya ±10 detik, kecepatannya normal, ada kotak hijau dan kotak abu, dan **tidak ada** tulisan HUD.

---

## Fase 6 — Spesifikasi cover dan persiapan aset (plate, overlay, statistik)

```text
Fase 6 — Cover spec + prepare bagian 1.
Baca AGENTS.md dan docs/TECH_SPEC.md bagian 7.1, 10, 11 (kecuali 11.4), 16. Tunjukkan rencana singkat dulu, tunggu "lanjut".

Kerjakan:
1. covers/spec.py: Region, CoverSpec, COVERS (c1–c8 lengkap dengan file, look, content, plate, keep, elements, photo, needs_segmentation, needs_face, face_anchors, params sesuai 10.1–10.3), DEFAULT_ORDER.
2. geometry.py: `pad_box(box, pad=0.006)` (di-clamp ke 0..1), `cover_fit(src_w, src_h, dst_w, dst_h) -> Rect` (crop tengah di sumber), dan `overlay_rect(box, cover_size, display_size) -> Rect` (aturan anchor spec 10.4; hitung semua dalam float lalu bulatkan x, y, w, h di akhir).
3. fx/fill.py: `normalized_fill(img, keep, sigmas=(8, 32, 96, 256))` sesuai 11.2.
4. fx/texture.py: `add_grain(img, sigma, rng, mask=None)`, `estimate_grain(img, mask=None) -> float` (std high-pass σ 3).
5. fx/color.py: `hex_to_bgr`, `LabStats(mean, std)`, `lab_stats(img, mask=None) -> LabStats`.
6. tracking/segmenter.py: `PersonSegmenter(model_path, mode: Literal["video", "image"], smoothing=0.4)` dengan `segment(frame, ts_ms=None) -> np.ndarray` (float32 seukuran frame). Cara baca mask sesuai spec 16 (1 confidence mask → probabilitas orang; ≥ 2 → person = 1 − mask[0]).
7. covers/prepare.py: `prepare_all(covers_dir, cache_dir, models_dir) -> None`, langkah 11.1 nomor 1–6 dan 10 (wajah, elemen, dan stiker belum). Termasuk dukungan file override 11.3 untuk erase dan plate.
8. covers/assets.py: `load_assets(cache_dir, specs) -> dict[str, CoverAssets]`. Field yang belum ada diisi None/kosong. Kalau cache belum ada, tampilkan pesan "jalankan `uv run coverstamp prepare`".
9. cli prepare → prepare_all.

Test dulu:
- tests/test_cover_spec.py: tepat 8 cover dengan id c1..c8; semua box region di 0..1 dengan x0 < x1 dan y0 < y1; c6.content == "mini_tv" dan c6.photo tidak None; himpunan look == {"passport_vintage","blur_silhouette","sticker_face","paper_collage","ghost_profile","mini_tv_warm","night_blue","red_sidelight"}; DEFAULT_ORDER adalah permutasi c1..c8.
- tests/test_geometry.py: cover_fit(1280, 720, 100, 100) == Rect(280, 0, 720, 720); overlay_rect((0.0417, 0.8417, 0.2283, 0.9608), (1200, 1200), (600, 300)) == Rect(25, 253, 56, 36); overlay_rect((0.3370, 0.0408, 0.6644, 0.1318), (736, 736), (736, 368)) == Rect(308, 15, 120, 33); pad_box((0.0, 0.5, 0.2, 1.0)) == pytest.approx((0.0, 0.494, 0.206, 1.0)).
- tests/test_fx_fill.py: gradien horizontal 0→255 lebar 256 dengan lubang persegi 40×40 di tengah → hasil di pusat lubang selisih ≤ 3 dari nilai aslinya.
- tests/test_fx_texture.py: add_grain sigma 0 → identik; estimate_grain pada abu-abu 128 + noise normal σ 8 → 8 ± 1.5.
- tests/test_prepare.py::test_missing_cover_message: prepare_all dengan folder covers kosong → error yang pesannya menyebut "c1.png" dan "assets/covers".

Selesai kalau: pytest lulus, ruff bersih, `uv run coverstamp prepare` menghasilkan assets/cache/prepare_preview.png. Buka PNG itu, lalu laporkan per cover apakah artis aslinya sudah hilang dan apakah label/judul sudah terhapus dari plate.
Commit: "feat: cover specs and asset preparation (plates, overlays, stats)"
```

**Cek manual (penting)**
- Buka `assets\cache\prepare_preview.png`. Di kolom **plate**, tidak boleh ada sisa artis, label parental advisory, atau judul.
- Kemungkinan besar c5 (jejak oranye) dan c7 (figur kecil) belum bersih. Cara memperbaikinya:
  1. Buka cover-nya di photopea.com.
  2. Buat layer baru, cat **putih** di area yang mau dihapus (artis beserta pinggiran blurnya), dan biarkan sisanya **hitam**.
  3. Export ukuran asli sebagai `assets\covers\overrides\c5_erase.png`.
  4. Jalankan `uv run coverstamp prepare` lagi.

---

## Fase 7 — Renderer dan tiga look pertama (c6, c2, c8)

```text
Fase 7 — Renderer + look mini_tv_warm, blur_silhouette, red_sidelight + preview.
Baca AGENTS.md dan docs/TECH_SPEC.md bagian 6, 7.1, 10.3 (c2, c6, c8), 10.4, 17, 18. Tunjukkan rencana singkat dulu, tunggu "lanjut".

Kerjakan:
1. fx/compose.py: `alpha_over(dst, src, alpha) -> np.ndarray`, `paste(dst, src, x, y, alpha=None) -> None` (clip ke batas dst), dan `feather(mask, sigma) -> np.ndarray`.
2. fx/color.py: `color_transfer(img, target: LabStats, strength: float, mask=None) -> np.ndarray` (Reinhard di LAB), `duotone(img, dark_hex, light_hex, gamma=1.0) -> np.ndarray`.
3. fx/texture.py: `motion_blur(img, length_px: int) -> np.ndarray` (kernel horizontal).
4. covers/looks.py: LookContext, mini_tv_warm, blur_silhouette, red_sidelight sesuai 10.3, dan `plate_only` untuk look yang belum dibuat. LOOKS memuat 8 nama look; yang belum dibuat sementara memakai plate_only.
5. render.py: `Renderer(assets, cfg)` dengan `render(...)`. Saat pertama render tiap StampedCover, isi state dengan plate yang sudah di-resize dan posisi overlay (overlay_rect + pad_box). Tiap frame: panggil look → tempel overlay → paste ke output, dari cover terbawah ke teratas. Kotak hijau digambar paling akhir. Hapus draw_placeholder.
6. app.py: load assets saat start. PersonSegmenter mode video jalan hanya kalau ada cover yang needs_segmentation di tumpukan (pakai seg_model dari config). Catat waktu tiap tahap ke HudState.timings, dan tampilkan kalau D ditekan.
7. covers/preview.py + cli preview: `render_preview(image_path, cover_ids, out_path)` sesuai spec 18 (segmentasi mode image, rect 60% di tengah, grid 2×4 dengan label id).

Test dulu:
- tests/conftest.py: fixture `fake_assets` membuat CoverAssets sintetis untuk tiap spec (plate warna rata, overlay kotak kecil, stats wajar) tanpa membaca file.
- tests/test_fx_compose.py: alpha 0 → dst; alpha 1 → src; alpha 0.5 → rata-rata ± 1; paste di posisi (-10, -10) dan di luar kanan bawah tidak error dan hanya menulis area irisan.
- tests/test_fx_color.py: color_transfer ke stats gambar itu sendiri → selisih absolut rata-rata < 2; ke stats target → mean LAB hasil selisih ≤ 2 dari target; duotone(hitam) == warna dark, duotone(putih) == warna light.
- tests/test_looks.py: tiap look di LOOKS dengan mask=None dan face=None → array uint8 shape (rect.h, rect.w, 3) tanpa error. Dengan mask nol pun sama.
- tests/test_render.py: Renderer + fake_assets, satu cover di-stamp di Rect(100, 100, 400, 300), dan box Rect(600, 200, 300, 200) → piksel tepi atas box == (20, 255, 57), dan area cover berbeda dari frame input.

Selesai kalau: pytest lulus, ruff bersih, `uv run coverstamp preview --image samples/me.jpg` menghasilkan output/preview_grid.png. Buka PNG itu dan laporkan tampilan c2, c6, c8 dibanding deskripsi di spec.
Commit: "feat: renderer, preview tool, looks c2 c6 c8"
```

**Cek manual**
- Buka `output\preview_grid.png`: c6 menampilkan "kamu kecil" di dalam bingkai blond, c2 menampilkan siluet hitam blur di langit biru dengan label PA tidak gepeng, dan c8 menampilkan wajah hitam-merah dengan cahaya dari kiri.
- Tes live dengan `T` beberapa kali sampai c2/c6/c8 muncul. Bentuk kotak lebar dan kotak tinggi: label dan judul tetap tidak gepeng.

---

## Fase 8 — Look c1, c7, c5

```text
Fase 8 — Look passport_vintage, night_blue, ghost_profile.
Baca AGENTS.md dan docs/TECH_SPEC.md bagian 10.3 (c1, c5, c7).

Kerjakan:
1. fx/trail.py: `GhostTrail(decay=0.90)` dengan `update(mask) -> np.ndarray` (ghost = max(ghost·decay, mask)) dan `reset()`.
2. covers/looks.py: passport_vintage, night_blue, ghost_profile sesuai resep. State antar-frame (lag c7, jejak c5) disimpan di ctx.state. Ganti plate_only untuk ketiganya.
3. Pastikan semua angka relatif ke lebar cover (cw) seperti di spec.

Test dulu:
- tests/test_fx_trail.py: update(mask 1) lalu 3× update(mask 0) → nilai 0.9³ ± 1e-6; update(mask 0.5) setelah ghost 0.3 → 0.5.
- tests/test_looks.py otomatis mencakup tiga look baru (shape benar, tidak error saat mask None atau nol).
- test_ghost_profile_keeps_state: dua kali render dengan state yang sama → state berisi trail, dan render kedua tidak error.

Selesai kalau: pytest lulus, ruff bersih, preview_grid.png diperbarui. Buka lalu laporkan tampilan c1, c5, c7.
Commit: "feat: looks c1 c5 c7"
```

**Cek manual**
- Preview: c1 terlihat seperti pasfoto lama yang buram-hangat di latar merah, c5 gelap kemerahan di latar oranye, dan c7 badan pucat terang di malam biru yang berbintik kasar.
- Live: di c5, gerakkan badan ke samping → muncul bayangan jejak oranye yang memudar.

---

## Fase 9 — Wajah dan look kolase c4

```text
Fase 9 — Face tracking + paper_collage.
Baca AGENTS.md dan docs/TECH_SPEC.md bagian 10.2, 10.3 (c4), 11.1 nomor 7–8. Tunjukkan rencana singkat dulu, tunggu "lanjut".

Kerjakan:
1. tracking/face.py: `FaceTracker(model_path, mode)` dengan `detect(frame, ts_ms=None) -> FaceLandmarks | None`, dan `face_anchor_points(points) -> np.ndarray` (3, 2): rata-rata titik 33 & 133, rata-rata titik 362 & 263, dan titik 152.
2. fx/warp.py: `similarity_from_points(src, dst) -> np.ndarray` (2×3, cv2.estimateAffinePartial2D) dan `paste_affine(dst, rgba, M) -> None`.
3. prepare: langkah 11.1 nomor 7 (wajah c3 & c4, fallback ke anchor cadangan + peringatan) dan nomor 8 (elemen c4, termasuk override mask). Perbarui prepare_preview dengan elemen c4.
4. assets: isi face_points (478 titik, atau 3 anchor cadangan) dan elements. Di look, kalau face_points berbentuk (3, 2), itu sudah anchor; kalau (478, 2), pakai face_anchor_points.
5. looks.paper_collage sesuai resep: pinggiran kertas, tekstur cetak, elemen lewat similarity transform. Kalau ctx.face None, elemen dilewati.
6. app.py: FaceTracker hanya jalan kalau ada cover needs_face di tumpukan, tiap `face_every` frame (frame di antaranya memakai hasil terakhir).

Test dulu:
- tests/test_fx_warp.py: titik sumber ditransformasi dengan skala 1.5, rotasi 10°, translasi (30, −20) → similarity_from_points memulihkan matriks dengan atol 1e-4; paste_affine dengan identitas sama dengan paste biasa.
- tests/test_face.py: face_anchor_points pada 478 titik sintetis → 3 titik sesuai indeks.
- tests/test_looks.py: paper_collage dengan face None → tidak error dan tidak menggambar elemen.

Selesai kalau: pytest lulus, ruff bersih, prepare sukses (sebutkan apakah wajah c4 terdeteksi atau pakai fallback), preview_grid.png diperbarui. Buka lalu laporkan posisi strip mata, pisang, dan hati.
Commit: "feat: face tracking and collage look c4"
```

**Cek manual**
- Preview c4: strip berkacamata pas menutup matamu, pisang di telinga sisi kiri gambar, hati di dada sebelah kanan gambar, judul di kanan atas, dan latar putih.
- Live: gerakkan kepala → strip ikut. Tutup wajah dengan tangan → cover tetap tampil tanpa error.

---

## Fase 10 — Stiker wajah c3

```text
Fase 10 — sticker_face.
Baca AGENTS.md dan docs/TECH_SPEC.md bagian 10.3 (c3), 11.4. Tunjukkan rencana singkat dulu, tunggu "lanjut".

Kerjakan:
1. prepare: draft mask stiker c3 sesuai 11.4 → assets/cache/c3_stickers_draft.png (hitam-putih seukuran cover) dan c3_stickers_draft_preview.png (stiker terang, sisanya digelapkan). Kalau overrides/c3_stickers_mask.png ada, pakai itu, lalu buat cache/c3_stickers.png (RGBA) dan daftar segitiga (subset ±70 landmark, Delaunay, hanya yang beririsan dengan alpha > 0).
2. fx/warp.py: `piecewise_warp(rgba, src_pts, dst_pts, triangles, out_shape) -> np.ndarray` (warpAffine per segitiga di bounding box kecil + mask segitiga).
3. looks.sticker_face sesuai resep. Kalau ctx.face None atau stickers None, stiker dilewati.
4. Setelah implementasi, beri Hafidz instruksi singkat cara membersihkan draft di Photopea (lihat Cek manual di PROMPTS.md Fase 10).

Test dulu:
- tests/test_fx_warp.py: piecewise_warp dengan src == dst → bagian dalam segitiga identik ±1; translasi (10, 5) → pola kotak uji bergeser 10, 5 (±1 px).
- tests/test_looks.py: sticker_face dengan face None → tidak error.

Selesai kalau: pytest lulus, ruff bersih, draft dan preview-nya terbuat. Kalau override sudah ada, preview_grid.png menampilkan stiker di wajah sampel.
Commit: "feat: sticker face look c3"
```

**Cek manual + kerja tangan (±20 menit)**
1. Buka `assets\cache\c3_stickers_draft.png` di photopea.com, dan buka `c3.jpg` juga untuk acuan.
2. Kuas **hitam** untuk menghapus kulit, mata, atau rambut yang ikut terpilih. Kuas **putih** untuk menambal stiker yang belum kena. Huruf di lidah biarkan hitam.
3. Export PNG ukuran asli ke `assets\covers\overrides\c3_stickers_mask.png`, lalu jalankan `uv run coverstamp prepare` dan `uv run coverstamp preview --image samples/me.jpg --cover c3`.
4. Live: stiker menempel di dahi dan pipi, dan ikut saat kepala menoleh sedikit.

---

## Fase 11 — Transisi, performa, dan poles

```text
Fase 11 — Transisi + performa.
Baca AGENTS.md dan docs/TECH_SPEC.md bagian 12, 14, 17.

Kerjakan:
1. transitions.py: `transition_params(kind, age_s) -> tuple[float, float]` sesuai spec 12, dipakai Renderer untuk cover terbaru (scale dari pusat rect, flash putih di area cover).
2. Pastikan overlay D menampilkan waktu per tahap hands, seg, face, render, dan total dalam ms.
3. Ukur dengan `run --source samples/me.mp4` sampai 8 cover tampil (pakai T). Kalau fps < 24, terapkan optimasi spec 17 sesuai urutan, satu per satu, dan ukur lagi setelah tiap langkah. Laporkan angka sebelum dan sesudah.
4. Pastikan grain tidak dibuat ulang dari nol tiap frame kalau itu yang lambat (pakai tekstur noise yang digeser).

Test dulu (tests/test_transitions.py):
- hardcut → (1.0, 0.0) di umur 0 dan 1.
- punch: umur 0 → scale 1.08; umur ≥ 0.16 → 1.0; menurun monoton di antaranya; flash selalu 0.
- flash: umur 0 → 0.8; umur 0.06 → 0.4 ± 0.01; umur ≥ 0.12 → 0.0; scale selalu 1.0.

Selesai kalau: pytest lulus, ruff bersih, laporan fps dengan 8 cover tampil.
Commit: "feat: stamp transitions and performance pass"
```

**Cek manual**
- Ganti `kind` di config ke `"punch"` lalu `"flash"`, dan coba keduanya. Kembalikan ke favoritmu.
- Tekan `D` saat 8 cover tampil di webcam: fps ≥ 24. Kalau masih di bawah itu, kirim screenshot angka per tahapnya ke Claude Code.

---

## Fase 12 — Take final dan rapikan

```text
Fase 12 — Finalisasi.
Baca AGENTS.md dan seluruh docs/TECH_SPEC.md.

Kerjakan:
1. Cek spec bagian per bagian terhadap kode. Buat daftar yang belum sesuai, lalu perbaiki (atau tanya kalau perbaikannya mengubah perilaku).
2. Pastikan kelima "Fokus review" di docs/PROMPTS.md punya test yang lulus.
3. README.md singkat (Indonesia): cara install, prepare, run, tombol, dan cara mengganti efek transisi.
4. Hapus kode mati, komentar yang tidak perlu, dan print debug. Jalankan ruff format.

Selesai kalau: pytest lulus, ruff bersih, dan ada daftar hal yang sudah dicek.
Commit: "chore: final polish and README"
```

**Take final**
1. Pakai lampu dari depan, background tidak terlalu ramai, dan laptop sejajar dada.
2. `uv run coverstamp run` → latihan dulu tanpa rekam. `R` untuk mengulang.
3. Spasi untuk mulai rekam, mainkan 8 cover (±33 detik di mode timer), lalu Spasi untuk stop.
4. Upload ke CapCut/IG/TikTok, lalu tambahkan lagu dari library aplikasinya.

---

## Prompt perbaikan (pakai kapan saja)

**Ada bug:**
```text
Ada masalah di fase [N].
Yang aku lakukan: [langkah].
Yang terjadi: [apa yang terlihat / pesan error lengkap].
Yang seharusnya: [sesuai spec bagian X].
Pakai pendekatan systematic debugging: cari akar masalahnya dulu, tulis test yang mereproduksi bug, baru perbaiki. Jangan ubah perilaku lain.
```

**Mau mengubah tampilan satu cover:**
```text
Untuk cover [cN], aku mau [perubahan, misal "siluetnya lebih tajam" atau "grain lebih halus"].
Ubah parameter di COVERS/params, bukan logika umum. Perbarui docs/TECH_SPEC.md bagian 10.3 supaya tetap sinkron, jalankan preview untuk cN, lalu laporkan sebelum/sesudah.
```

**Mau menambah cover baru (setelah v1):**
```text
Aku menambah gambar assets/covers/c9.jpg: [deskripsi + efek yang diinginkan].
Ukur region yang perlu dipertahankan (label/judul) dari gambarnya, tambahkan CoverSpec c9 dan look-nya (pakai ulang fungsi fx yang ada), update spec bagian 10, prepare, lalu preview.
```
