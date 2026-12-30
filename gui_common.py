"""Общие элементы графического интерфейса и окно обучения."""

import os
from pathlib import Path
import queue
import subprocess
import sys
import tempfile
import threading
import tkinter as tk
from tkinter import ttk, messagebox

BG = "#eef2f6"
WHITE = "#ffffff"
INK = "#172b3b"
MUTED = "#536777"
ACCENT = "#176b7d"
DARK = "#123346"


def configure(root, title):
    root.title(title)
    root.configure(background=BG)
    style = ttk.Style(root)
    style.theme_use("clam")
    style.configure(".", font=("Segoe UI", 11), background=BG, foreground=INK)
    style.configure("TButton", padding=(11, 6), relief="flat", background="#e1e9ed")
    style.map("TButton", background=[("active", "#cbdce3")])
    style.configure("Accent.TButton", background=ACCENT, foreground=WHITE,
                    font=("Segoe UI", 11, "bold"), padding=(12, 8))
    style.map("Accent.TButton", background=[("disabled", "#a9bec4"), ("active", "#10576a")],
              foreground=[("disabled", WHITE), ("active", WHITE)])
    style.configure("TCheckbutton", background=WHITE)
    style.configure("TProgressbar", troughcolor="#dce6eb", background=ACCENT)


def label(parent, text="", *, size=11, bold=False, fg=INK, bg=WHITE, **kwargs):
    return tk.Label(parent, text=text, font=("Segoe UI", size, "bold" if bold else "normal"),
                    fg=fg, bg=bg, **kwargs)


def header(parent, title, subtitle):
    box = tk.Frame(parent, background=DARK, padx=30, pady=19)
    box.pack(fill="x")
    label(box, title, size=23, bold=True, fg=WHITE, bg=DARK).pack(anchor="w")
    label(box, subtitle, size=11, fg="#c2dbe3", bg=DARK).pack(anchor="w", pady=(3, 0))


class TrainingDialog:
    def __init__(self, parent, script, target, epochs, on_success):
        self.window = tk.Toplevel(parent)
        self.window.title("Обучение модели")
        self.window.geometry("690x385")
        self.window.transient(parent)
        self.window.grab_set()
        self.window.configure(bg=BG)
        self.window.protocol("WM_DELETE_WINDOW", self.cancel)
        self.target = target
        self.on_success = on_success
        self.events = queue.Queue()
        self.process = None
        self.cancelled = False
        self.done = False
        header(self.window, "Обучение модели", "Ход обучения и проверка качества")
        self.log = tk.Text(self.window, height=10, wrap="word", bg=WHITE, fg=INK,
                           font=("Consolas", 11), relief="flat", padx=12, pady=8)
        self.log.pack(fill="both", expand=True, padx=20, pady=12)
        self.log.configure(state="disabled")
        self.progress = ttk.Progressbar(self.window, mode="indeterminate")
        self.progress.pack(fill="x", padx=20)
        self.progress.start(12)
        self.button = ttk.Button(self.window, text="Отменить обучение", command=self.cancel)
        self.button.pack(anchor="e", padx=20, pady=12)
        fd, path = tempfile.mkstemp(suffix=".pt", dir=target.parent)
        os.close(fd)
        self.temp = Path(path)
        executable = Path(sys.executable).with_name("python.exe")
        command = [str(executable), "-u", str(script), "train", "--epochs", str(epochs),
                   "--model", str(self.temp)]
        threading.Thread(target=self.worker, args=(command,), daemon=True).start()
        self.window.after(100, self.poll)

    def worker(self, command):
        try:
            self.process = subprocess.Popen(
                command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                text=True, encoding="utf-8", errors="replace",
                env={**os.environ, "PYTHONIOENCODING": "utf-8"},
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
            if self.cancelled:
                self.process.terminate()
            for line in self.process.stdout:
                self.events.put(("line", line))
            code = self.process.wait()
            if code == 0 and not self.cancelled:
                self.temp.replace(self.target)
                self.events.put(("done", "Обучение завершено. Модель сохранена."))
            else:
                self.events.put(("done", "Обучение отменено." if self.cancelled
                                 else f"Ошибка обучения (код {code})."))
        except Exception as error:
            self.events.put(("done", f"Ошибка: {error}"))
        finally:
            self.temp.unlink(missing_ok=True)

    def poll(self):
        while not self.events.empty():
            kind, text = self.events.get()
            self.log.configure(state="normal")
            self.log.insert("end", text + ("\n" if kind == "done" else ""))
            self.log.see("end")
            self.log.configure(state="disabled")
            if kind == "done":
                self.done = True
                self.progress.stop()
                self.button.configure(text="Закрыть", command=self.window.destroy, state="normal")
                if text.startswith("Обучение завершено"):
                    self.on_success()
        if not self.done:
            self.window.after(100, self.poll)

    def cancel(self):
        if self.done:
            self.window.destroy()
        elif messagebox.askyesno("Отмена", "Отменить обучение?", parent=self.window):
            self.cancelled = True
            self.button.configure(state="disabled")
            if self.process is not None and self.process.poll() is None:
                self.process.terminate()
