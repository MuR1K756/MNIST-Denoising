"""Графический интерфейс очистки изображений."""

from pathlib import Path
import tkinter as tk
from tkinter import ttk, filedialog, messagebox

import numpy as np
from PIL import Image, ImageOps, ImageTk
import torch

import denoise
from gui_common import BG, WHITE, INK, MUTED, ACCENT, configure, header, label, TrainingDialog


class DenoiseApp:
    def __init__(self, root):
        self.root = root
        configure(root, "Очистка изображений • MNIST")
        root.geometry("1070x700")
        root.minsize(890, 640)
        self.model = None
        self.original = None
        self.result = None
        self.noisy = None
        self.dataset = None
        self.filename = tk.StringVar(value="Изображение не выбрано")
        self.status = tk.StringVar(value="Выберите своё изображение или цифру MNIST.")
        self.invert = tk.BooleanVar()
        self.synthetic = tk.BooleanVar()
        self.sigma = tk.DoubleVar(value=0.4)
        self.level = tk.StringVar(value="0,40")
        header(root, "Денойзинг изображений", "Свёрточный автокодировщик  /  MNIST")

        body = tk.Frame(root, bg=BG, padx=24, pady=20)
        body.pack(fill="both", expand=True)
        controls = tk.Frame(body, bg=WHITE, padx=16, pady=12, width=260)
        controls.pack(side="left", fill="y", padx=(0, 15))
        label(controls, "Изображение", size=16, bold=True).pack(anchor="w")
        ttk.Button(controls, text="Выбрать файл…", style="Accent.TButton",
                   command=self.choose_file).pack(fill="x", pady=(9, 6))
        ttk.Button(controls, text="Случайная цифра MNIST", command=self.sample).pack(fill="x")
        label(controls, textvariable=self.filename, fg=MUTED, wraplength=220,
              justify="left").pack(anchor="w", pady=8)
        ttk.Separator(controls).pack(fill="x", pady=(2, 8))
        label(controls, "Подготовка", bold=True).pack(anchor="w", pady=(0, 5))
        ttk.Checkbutton(controls, text="Инвертировать яркость", variable=self.invert,
                        command=self.prepare).pack(anchor="w")
        ttk.Checkbutton(controls, text="Добавить гауссов шум", variable=self.synthetic,
                        command=self.prepare).pack(anchor="w", pady=(4, 5))
        scale_line = tk.Frame(controls, bg=WHITE)
        scale_line.pack(fill="x")
        label(scale_line, "Уровень шума", fg=MUTED).pack(side="left")
        label(scale_line, textvariable=self.level, bold=True).pack(side="right")
        ttk.Scale(controls, from_=0.05, to=0.8, variable=self.sigma,
                  command=self.scale_changed).pack(fill="x", pady=(4, 6))
        ttk.Button(controls, text="Очистить изображение", style="Accent.TButton",
                   command=self.clean).pack(fill="x", pady=(4, 6))
        self.save_button = ttk.Button(controls, text="Сохранить результат…",
                                      command=self.save, state="disabled")
        self.save_button.pack(fill="x", pady=(0, 6))
        self.train_button = ttk.Button(controls, text="Обучить модель", command=self.train)
        self.train_button.pack(fill="x")

        workspace = tk.Frame(body, bg=BG)
        workspace.pack(side="left", fill="both", expand=True)
        label(workspace, "Сравнение изображений", size=17, bold=True, bg=BG).pack(anchor="w")
        label(workspace, "Модель работает с цифрами 28 × 28 пикселей.", bg=BG, fg=MUTED).pack(
            anchor="w", pady=(3, 13))
        cards = tk.Frame(workspace, bg=BG)
        cards.pack(fill="x")
        self.previews = []
        self.photos = [None] * 3
        for i, (name, subtitle) in enumerate((
                ("Исходное", "Загруженное изображение"),
                ("Вход модели", "С учётом настроек"),
                ("Результат", "После удаления шума"))):
            cards.columnconfigure(i, weight=1, uniform="cards")
            card = tk.Frame(cards, bg=WHITE, padx=10, pady=13)
            card.grid(row=0, column=i, sticky="nsew", padx=(0 if i == 0 else 6, 0))
            label(card, name, size=13, bold=True).pack(anchor="w")
            preview = tk.Label(card, text="—", bg="#111c25", fg="#b9c9d2",
                               font=("Segoe UI", 26), width=7, height=4)
            preview.pack(fill="both", pady=11)
            label(card, subtitle, size=9, fg=MUTED, wraplength=155).pack(anchor="w")
            self.previews.append(preview)
        panel = tk.Frame(workspace, bg=WHITE, padx=18, pady=14)
        panel.pack(fill="x", pady=15)
        label(panel, "Как использовать", size=13, bold=True).pack(anchor="w")
        label(panel, "Выберите светлую рукописную цифру на тёмном фоне. "
              "Если фон белый, включите инверсию. Добавление искусственного шума "
              "можно использовать для экспериментов с чистыми цифрами.",
              fg=MUTED, wraplength=565, justify="left").pack(anchor="w", pady=(6, 0))
        label(workspace, textvariable=self.status, fg=ACCENT, bg=BG, wraplength=600,
              justify="left").pack(anchor="w", pady=(0, 4))

    def preview(self, index, image):
        widget = self.previews[index]
        if image is None:
            self.photos[index] = None
            widget.configure(image="", text="—", width=7, height=4)
            return
        thumb = ImageOps.contain(image.convert("L"), (154, 154), Image.Resampling.NEAREST)
        canvas = Image.new("L", (154, 154))
        canvas.paste(thumb, ((154 - thumb.width) // 2, (154 - thumb.height) // 2))
        self.photos[index] = ImageTk.PhotoImage(canvas)
        widget.configure(image=self.photos[index], text="", width=154, height=154)

    def load_image(self, path):
        with Image.open(path) as source:
            self.original = ImageOps.exif_transpose(source).convert("L")
        self.filename.set(Path(path).name)
        self.synthetic.set(False)
        pixels = np.array(self.original)
        border = np.concatenate((pixels[0], pixels[-1], pixels[:, 0], pixels[:, -1]))
        self.invert.set(float(np.median(border)) > 127)
        self.preview(0, self.original)
        self.prepare()

    def choose_file(self):
        path = filedialog.askopenfilename(parent=self.root, title="Выберите изображение",
                                          filetypes=[("Изображения", "*.png *.jpg *.jpeg *.bmp *.webp *.gif *.tif *.tiff"),
                                                     ("Все файлы", "*.*")])
        if path:
            try:
                self.load_image(path)
            except (OSError, ValueError) as error:
                messagebox.showerror("Ошибка изображения", str(error), parent=self.root)

    def sample(self):
        try:
            if self.dataset is None:
                self.dataset = denoise.mnist("t10k")
            index = torch.randint(len(self.dataset), (1,)).item()
            self.original = Image.fromarray(self.dataset[index, 0].numpy())
            self.filename.set(f"MNIST • пример {index}")
            self.invert.set(False)
            self.synthetic.set(True)
            self.preview(0, self.original)
            self.prepare()
        except (OSError, ValueError, RuntimeError) as error:
            messagebox.showerror("Ошибка MNIST", str(error), parent=self.root)

    def scale_changed(self, value):
        self.level.set(f"{float(value):.2f}".replace(".", ","))
        if self.synthetic.get():
            self.prepare()

    def prepare(self):
        if self.original is None:
            return
        image = ImageOps.invert(self.original) if self.invert.get() else self.original
        image = ImageOps.pad(image, (28, 28), Image.Resampling.LANCZOS, color=0)
        if self.synthetic.get():
            pixels = torch.from_numpy(np.array(image)).float() / 255
            image = denoise.to_image(denoise.add_noise(pixels, self.sigma.get()))
        self.noisy = image
        self.result = None
        self.preview(1, self.noisy)
        self.preview(2, None)
        self.save_button.configure(state="disabled")
        self.status.set("Вход готов. Нажмите «Очистить изображение».")

    def clean(self):
        if self.noisy is None:
            self.status.set("Сначала выберите изображение или случайную цифру.")
            return
        try:
            if self.model is None:
                self.model = denoise.load_model()
            self.result = denoise.restore_image(self.model, self.noisy)
            self.preview(2, self.result)
            self.save_button.configure(state="normal")
            self.status.set("Готово. Восстановленная цифра доступна для сохранения.")
        except (OSError, ValueError, RuntimeError) as error:
            messagebox.showerror("Ошибка модели", str(error), parent=self.root)

    def save(self):
        if self.result is None:
            return
        path = filedialog.asksaveasfilename(parent=self.root, title="Сохранить очищенную цифру",
                                            defaultextension=".png", initialfile="restored.png",
                                            filetypes=[("PNG", "*.png")])
        if path:
            try:
                self.result.save(path)
                self.status.set(f"Сохранено: {path}")
            except OSError as error:
                messagebox.showerror("Ошибка сохранения", str(error), parent=self.root)

    def train(self):
        if messagebox.askyesno("Обучение", "Обучить модель на MNIST заново (3 эпохи)?",
                               parent=self.root):
            TrainingDialog(self.root, denoise.ROOT / "denoise.py", denoise.ROOT / "denoiser.pt",
                           3, self.reload_model)

    def reload_model(self):
        self.model = None
        self.status.set("Новая модель сохранена. Можно выполнить очистку.")


def launch():
    torch.set_num_threads(min(4, torch.get_num_threads()))
    root = tk.Tk()
    DenoiseApp(root)
    root.mainloop()


if __name__ == "__main__":
    launch()
