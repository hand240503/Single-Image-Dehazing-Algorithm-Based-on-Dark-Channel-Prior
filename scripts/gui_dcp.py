from __future__ import annotations

import sys
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, ttk

import cv2
from PIL import Image, ImageTk

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.dcp import DCPParams, dehaze_dcp


class DCPGui:
    def __init__(self, root: tk.Tk) -> None:
        self.root = root
        self.root.title("DCP Dehazing GUI")
        self.root.geometry("1200x760")

        self.input_path: Path | None = None
        self.input_bgr = None
        self.output_bgr = None
        self.input_photo = None
        self.output_photo = None

        self._build_ui()

    def _build_ui(self) -> None:
        control = ttk.Frame(self.root, padding=12)
        control.pack(fill=tk.X)

        ttk.Button(control, text="Chọn ảnh Hazy", command=self.select_image).grid(row=0, column=0, padx=4, pady=4)
        ttk.Button(control, text="Chạy DCP", command=self.run_dcp).grid(row=0, column=1, padx=4, pady=4)
        ttk.Button(control, text="Lưu ảnh kết quả", command=self.save_result).grid(row=0, column=2, padx=4, pady=4)

        self.path_label = ttk.Label(control, text="Chưa chọn ảnh", width=100)
        self.path_label.grid(row=0, column=3, padx=8, sticky="w")

        params_frame = ttk.LabelFrame(self.root, text="Tham số DCP", padding=12)
        params_frame.pack(fill=tk.X, padx=12, pady=8)

        self.patch_var = tk.IntVar(value=15)
        self.radius_var = tk.IntVar(value=40)
        self.omega_var = tk.DoubleVar(value=0.95)
        self.t0_var = tk.DoubleVar(value=0.10)
        self.eps_var = tk.DoubleVar(value=0.001)

        ttk.Label(params_frame, text="patch_size").grid(row=0, column=0, sticky="w")
        ttk.Spinbox(params_frame, from_=3, to=99, increment=2, textvariable=self.patch_var, width=10).grid(row=0, column=1, padx=8)

        ttk.Label(params_frame, text="guide_radius").grid(row=0, column=2, sticky="w")
        ttk.Spinbox(params_frame, from_=1, to=200, increment=1, textvariable=self.radius_var, width=10).grid(row=0, column=3, padx=8)

        ttk.Label(params_frame, text="omega").grid(row=1, column=0, sticky="w")
        ttk.Spinbox(params_frame, from_=0.5, to=0.999, increment=0.01, textvariable=self.omega_var, width=10).grid(row=1, column=1, padx=8)

        ttk.Label(params_frame, text="t0").grid(row=1, column=2, sticky="w")
        ttk.Spinbox(params_frame, from_=0.01, to=0.5, increment=0.01, textvariable=self.t0_var, width=10).grid(row=1, column=3, padx=8)

        ttk.Label(params_frame, text="guide_eps").grid(row=1, column=4, sticky="w")
        ttk.Spinbox(params_frame, from_=0.0001, to=0.1, increment=0.0005, textvariable=self.eps_var, width=10).grid(row=1, column=5, padx=8)

        preview_frame = ttk.Frame(self.root, padding=12)
        preview_frame.pack(fill=tk.BOTH, expand=True)

        left_frame = ttk.LabelFrame(preview_frame, text="Ảnh Hazy", padding=8)
        left_frame.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=(0, 6))
        right_frame = ttk.LabelFrame(preview_frame, text="Kết quả DCP", padding=8)
        right_frame.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=(6, 0))

        self.input_label = ttk.Label(left_frame, text="Chưa có ảnh")
        self.input_label.pack(fill=tk.BOTH, expand=True)
        self.output_label = ttk.Label(right_frame, text="Chưa chạy DCP")
        self.output_label.pack(fill=tk.BOTH, expand=True)

        self.status_var = tk.StringVar(value="Sẵn sàng.")
        ttk.Label(self.root, textvariable=self.status_var, padding=(12, 6)).pack(fill=tk.X)

    @staticmethod
    def _bgr_to_tk_image(image_bgr, max_w: int = 560, max_h: int = 560) -> ImageTk.PhotoImage:
        rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
        h, w = rgb.shape[:2]
        scale = min(max_w / w, max_h / h, 1.0)
        new_size = (int(w * scale), int(h * scale))
        resized = cv2.resize(rgb, new_size, interpolation=cv2.INTER_AREA)
        pil_img = Image.fromarray(resized)
        return ImageTk.PhotoImage(pil_img)

    def select_image(self) -> None:
        file_path = filedialog.askopenfilename(
            title="Chọn ảnh có sương mù",
            filetypes=[
                ("Image files", "*.png *.jpg *.jpeg *.bmp *.tif *.tiff"),
                ("All files", "*.*"),
            ],
        )
        if not file_path:
            return

        image = cv2.imread(file_path)
        if image is None:
            messagebox.showerror("Lỗi", "Không thể đọc ảnh. Vui lòng chọn ảnh khác.")
            return

        self.input_path = Path(file_path)
        self.input_bgr = image
        self.output_bgr = None
        self.output_label.config(image="", text="Chưa chạy DCP")

        self.input_photo = self._bgr_to_tk_image(image)
        self.input_label.config(image=self.input_photo, text="")
        self.path_label.config(text=str(self.input_path))
        self.status_var.set("Đã chọn ảnh. Nhấn 'Chạy DCP' để xử lý.")

    def _build_params(self) -> DCPParams:
        return DCPParams(
            patch_size=int(self.patch_var.get()),
            omega=float(self.omega_var.get()),
            t0=float(self.t0_var.get()),
            guide_radius=int(self.radius_var.get()),
            guide_eps=float(self.eps_var.get()),
        )

    def run_dcp(self) -> None:
        if self.input_bgr is None:
            messagebox.showwarning("Thiếu ảnh", "Bạn cần chọn ảnh hazy trước.")
            return

        try:
            params = self._build_params()
            self.status_var.set("Đang chạy DCP...")
            self.root.update_idletasks()
            dehazed, _, _ = dehaze_dcp(self.input_bgr, params)
            self.output_bgr = dehazed
        except Exception as exc:
            messagebox.showerror("Lỗi xử lý", f"Không thể chạy DCP:\n{exc}")
            self.status_var.set("Lỗi khi chạy DCP.")
            return

        self.output_photo = self._bgr_to_tk_image(self.output_bgr)
        self.output_label.config(image=self.output_photo, text="")
        self.status_var.set("Hoàn tất. Bạn có thể lưu ảnh kết quả.")

    def save_result(self) -> None:
        if self.output_bgr is None:
            messagebox.showwarning("Chưa có kết quả", "Hãy chạy DCP trước khi lưu.")
            return

        default_name = "dehazed.png"
        if self.input_path is not None:
            default_name = f"{self.input_path.stem}_dehazed.png"

        save_path = filedialog.asksaveasfilename(
            title="Lưu ảnh kết quả",
            defaultextension=".png",
            initialfile=default_name,
            filetypes=[("PNG", "*.png"), ("JPEG", "*.jpg *.jpeg"), ("BMP", "*.bmp")],
        )
        if not save_path:
            return

        ok = cv2.imwrite(save_path, self.output_bgr)
        if not ok:
            messagebox.showerror("Lỗi", "Không thể lưu ảnh.")
            return
        self.status_var.set(f"Đã lưu: {save_path}")


def main() -> None:
    root = tk.Tk()
    style = ttk.Style()
    if "vista" in style.theme_names():
        style.theme_use("vista")
    app = DCPGui(root)
    root.mainloop()


if __name__ == "__main__":
    main()
