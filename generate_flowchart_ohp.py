"""
Generator flowchart implementasi TinyML OHP:
- 1D-CNN INT8
- CNN-LSTM INT8

Output:
  flowchart_output/flowchart_1dcnn.png
  flowchart_output/flowchart_cnn_lstm.png
  flowchart_output/flowchart_1dcnn.svg
  flowchart_output/flowchart_cnn_lstm.svg
"""

from pathlib import Path
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Polygon, Ellipse, FancyArrowPatch
from matplotlib.path import Path as MplPath


OUTPUT_DIR = Path("flowchart_output")
OUTPUT_DIR.mkdir(exist_ok=True)


def make_ortho_arrow(ax, pts, label="", label_pos=None):
    """Gambar panah siku mengikuti daftar titik [(x0, y0), (x1, y1), ...]."""
    codes = [MplPath.MOVETO] + [MplPath.LINETO] * (len(pts) - 1)
    path = MplPath(pts, codes)

    body = FancyArrowPatch(
        path=path,
        arrowstyle="-",
        linewidth=1.1,
        color="black",
        zorder=1,
    )
    ax.add_patch(body)

    head = FancyArrowPatch(
        pts[-2],
        pts[-1],
        arrowstyle="-|>",
        mutation_scale=11,
        linewidth=1.1,
        color="black",
        shrinkA=0,
        shrinkB=0,
        zorder=1,
    )
    ax.add_patch(head)

    if label:
        if label_pos is None:
            p_a, p_b = pts[0], pts[1]
            lx, ly = (p_a[0] + p_b[0]) / 2, (p_a[1] + p_b[1]) / 2
        else:
            lx, ly = label_pos
        ax.text(
            lx,
            ly,
            label,
            fontsize=7.5,
            ha="center",
            va="center",
            bbox=dict(facecolor="white", edgecolor="none", pad=1.2),
            zorder=4,
        )


def draw_flowchart(model_key, model_title, arena_kb, filename):
    nodes = {
        "start":        ("Mulai", "terminator", (0.0, 0.0)),
        "init":         ("Inisialisasi ESP32-C3,\nSerial, I2C, SPI dan GPIO", "process", (0.0, -1.35)),
        "peripherals":  ("Inisialisasi OLED,\nWiFi, Blynk dan MicroSD", "process", (0.0, -2.70)),
        "sensor":       ("Inisialisasi dan konfigurasi\nMPU6050 (50 Hz)", "process", (0.0, -4.05)),
        "sensor_ok":    ("Sensor berhasil\ndiinisialisasi?", "decision", (0.0, -5.45)),
        "model":        (f"Memuat model {model_title}\nformat INT8", "process", (0.0, -6.90)),
        "tflm":         (f"Inisialisasi TensorFlow Lite Micro\nOperator dan Tensor Arena {arena_kb} KB", "process", (0.0, -8.25)),
        "model_ok":     ("Model dan tensor berhasil\ndiinisialisasi?", "decision", (0.0, -9.70)),
        "ready":        ("Menunggu perintah START\nserta pemilihan kondisi pengujian", "process", (0.0, -11.15)),
        "sd_start":     ("Membuat ID pengujian dan\nmembuka file CSV pada MicroSD", "process", (0.0, -12.50)),
        "sd_ok":        ("File CSV berhasil\ndibuka?", "decision", (0.0, -13.90)),
        "sampling":     ("Membaca MPU6050:\nAccel X/Y/Z dan Gyro X/Y/Z", "process", (0.0, -15.35)),
        "sample_ok":    ("Pembacaan sensor\nberhasil?", "decision", (0.0, -16.75)),
        "window":       ("Menyusun window 100 sampel\n(6 fitur, stride 50)", "process", (0.0, -18.15)),
        "window_ok":    ("Window sudah\nterpenuhi?", "decision", (0.0, -19.55)),
        "preprocess":   ("Normalisasi Z-score\nberdasarkan scaler training", "process", (0.0, -20.95)),
        "quant":        ("Kuantisasi input ke format INT8\nmenggunakan scale dan zero-point", "process", (0.0, -22.35)),
        "invoke":       (f"Eksekusi inferensi\nmodel {model_title}", "process", (0.0, -23.75)),
        "output":       ("Dekuantisasi output menjadi\nprobabilitas kelas INCORRECT", "process", (0.0, -25.15)),
        "threshold":    ("Probabilitas INCORRECT\n≥ 0,5?", "decision", (0.0, -26.55)),
        "incorrect":    ("Prediksi INCORRECT", "process", (-2.65, -28.05)),
        "correct":      ("Prediksi CORRECT", "process", (2.65, -28.05)),
        "display":      ("Memperbarui hasil pada\nOLED dan Blynk", "process", (0.0, -29.55)),
        "logging":      ("Mencatat data sensor dan hasil\ninferensi ke file CSV MicroSD", "process", (0.0, -30.95)),
        "stop":         ("Perintah STOP diterima?", "decision", (0.0, -32.35)),
        "finalize":     ("Menghentikan sampling, memproses\nsisa antrean, flush dan menutup CSV", "process", (0.0, -33.85)),
        "summary":      ("Menyusun dan menampilkan\nringkasan pengujian", "process", (0.0, -35.25)),
        "end":          ("Selesai", "terminator", (0.0, -36.60)),
        "error":        ("Menampilkan status ERROR\npada Serial/OLED", "process", (-4.45, -8.25)),
        "error_end":    ("Selesai", "terminator", (-4.45, -9.70)),
        "sensor_error": ("Mencatat sensor read error,\nkemudian menunggu sampling berikutnya", "process", (-4.45, -16.75)),
    }

    fig, ax = plt.subplots(figsize=(16, 26))
    ax.set_xlim(-6.6, 6.6)
    ax.set_ylim(-37.2, 0.6)
    ax.axis("off")

    for _, (label, kind, (x, y)) in nodes.items():
        if kind == "terminator":
            patch = Ellipse(
                (x, y), width=1.95, height=0.72,
                facecolor="white", edgecolor="black", linewidth=1.35, zorder=2
            )
        elif kind == "decision":
            patch = Polygon(
                [(x, y + 0.62), (x + 1.35, y), (x, y - 0.62), (x - 1.35, y)],
                closed=True, facecolor="white", edgecolor="black", linewidth=1.35, zorder=2
            )
        else:
            patch = FancyBboxPatch(
                (x - 1.65, y - 0.42), 3.3, 0.84,
                boxstyle="round,pad=0.08,rounding_size=0.08",
                facecolor="white", edgecolor="black", linewidth=1.25, zorder=2
            )
        ax.add_patch(patch)
        ax.text(x, y, label, ha="center", va="center", fontsize=8.0, zorder=3)

    straight_edges = [
        ("start", "init", (0.0, -0.36), (0.0, -0.85), ""),
        ("init", "peripherals", (0.0, -1.85), (0.0, -2.20), ""),
        ("peripherals", "sensor", (0.0, -3.20), (0.0, -3.55), ""),
        ("sensor", "sensor_ok", (0.0, -4.55), (0.0, -4.83), ""),
        ("sensor_ok", "model", (0.0, -6.07), (0.0, -6.40), "Ya"),
        ("model", "tflm", (0.0, -7.40), (0.0, -7.75), ""),
        ("tflm", "model_ok", (0.0, -8.75), (0.0, -9.08), ""),
        ("model_ok", "ready", (0.0, -10.32), (0.0, -10.65), "Ya"),
        ("ready", "sd_start", (0.0, -11.65), (0.0, -12.00), "START"),
        ("sd_start", "sd_ok", (0.0, -13.00), (0.0, -13.28), ""),
        ("sd_ok", "sampling", (0.0, -14.52), (0.0, -14.85), "Ya"),
        ("sampling", "sample_ok", (0.0, -15.85), (0.0, -16.13), ""),
        ("sample_ok", "window", (0.0, -17.37), (0.0, -17.65), "Ya"),
        ("window", "window_ok", (0.0, -18.65), (0.0, -18.93), ""),
        ("window_ok", "preprocess", (0.0, -20.17), (0.0, -20.45), "Ya"),
        ("preprocess", "quant", (0.0, -21.45), (0.0, -21.85), ""),
        ("quant", "invoke", (0.0, -22.85), (0.0, -23.25), ""),
        ("invoke", "output", (0.0, -24.25), (0.0, -24.65), ""),
        ("output", "threshold", (0.0, -25.65), (0.0, -25.93), ""),
        ("display", "logging", (0.0, -30.05), (0.0, -30.45), ""),
        ("logging", "stop", (0.0, -31.45), (0.0, -31.73), ""),
        ("stop", "finalize", (0.0, -32.97), (0.0, -33.35), "Ya"),
        ("finalize", "summary", (0.0, -34.35), (0.0, -34.75), ""),
        ("summary", "end", (0.0, -35.75), (0.0, -36.24), ""),
        ("error", "error_end", (-4.45, -8.75), (-4.45, -9.34), ""),
    ]

    for _, _, p_start, p_end, lbl in straight_edges:
        lx = p_start[0] + (0.38 if lbl in ("Ya", "START") else 0.0)
        ly = (p_start[1] + p_end[1]) / 2
        make_ortho_arrow(ax, [p_start, p_end], label=lbl, label_pos=(lx, ly) if lbl else None)

    ortho_routes = [
        ([(-1.35, -5.45), (-4.45, -5.45), (-4.45, -7.75)], "Tidak", (-2.6, -5.25)),
        ([(-1.35, -9.70), (-2.20, -9.70), (-2.20, -8.25), (-2.72, -8.25)], "Tidak", (-1.9, -9.45)),
        ([(-1.35, -13.90), (-2.45, -13.90), (-2.45, -9.05), (-4.45, -9.05), (-4.45, -8.75)], "Tidak", (-1.95, -13.65)),
        ([(-1.35, -16.75), (-2.72, -16.75)], "Tidak", (-2.0, -16.50)),
        ([(-4.45, -16.25), (-4.45, -15.35), (-1.73, -15.35)], "Coba lagi", (-3.3, -15.10)),
        ([(1.35, -19.55), (2.15, -19.55), (2.15, -15.60), (1.73, -15.60)], "Belum", (2.15, -17.60)),
        ([(-1.35, -26.55), (-2.65, -26.55), (-2.65, -27.55)], "Ya", (-2.0, -26.30)),
        ([(1.35, -26.55), (2.65, -26.55), (2.65, -27.55)], "Tidak", (2.0, -26.30)),
        ([(-2.65, -28.55), (-2.65, -29.55), (-1.73, -29.55)], "", None),
        ([(2.65, -28.55), (2.65, -29.55), (1.73, -29.55)], "", None),
        ([(1.35, -32.35), (5.25, -32.35), (5.25, -15.10), (1.73, -15.10)], "Tidak", (5.25, -23.80)),
    ]

    for pts, lbl, lpos in ortho_routes:
        make_ortho_arrow(ax, pts, label=lbl, label_pos=lpos)

    fig.tight_layout()
    png_path = OUTPUT_DIR / f"{filename}.png"
    svg_path = OUTPUT_DIR / f"{filename}.svg"
    fig.savefig(png_path, dpi=220, bbox_inches="tight")
    fig.savefig(svg_path, bbox_inches="tight")
    plt.close(fig)
    print(f"Berhasil dibuat: {png_path.resolve()}")
    print(f"Berhasil dibuat: {svg_path.resolve()}")


if __name__ == "__main__":
    draw_flowchart(
        model_key="1dcnn",
        model_title="1D-CNN INT8",
        arena_kb=24,
        filename="flowchart_1dcnn"
    )

    draw_flowchart(
        model_key="cnn_lstm",
        model_title="CNN-LSTM INT8",
        arena_kb=96,
        filename="flowchart_cnn_lstm"
    )

    print("\nSelesai. Periksa folder 'flowchart_output'.")