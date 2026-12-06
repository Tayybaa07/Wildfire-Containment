"""Wildfire Containment: game window.      Run from the project root:   python ui.py

Pick a fire chief (an AI, or you), set the REAL wind and the wind the AI BELIEVES, and watch the
fire. "Compare agents" runs every agent on the same seeds with and without the wrong belief
(the Stage 5a robustness experiment, live).
"""
import sys
import threading
import tkinter as tk
from pathlib import Path
from tkinter import messagebox, ttk

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))                      # so `import wildfire` works

from wildfire.config import B, F, FOREST, GRASS, SHRUB, U, X                          # noqa: E402
from wildfire.session import (AGENT_NAMES, EXACT_MAX_CELLS, WIND_ARROWS,                # noqa: E402
                              WIND_CHOICES, GameSession)

try:
    from PIL import Image, ImageTk
except ImportError:                                # the window still works without pictures
    Image = ImageTk = None

ASSETS = ROOT / "assets"
BG, PANEL, CARD, TEXT, MUTED = "#0B0B0F", "#15151C", "#1E1E28", "#F2F0EB", "#9A9AA5"
EMBER, AMBER, CYAN = "#FF4D1F", "#F2A623", "#4CC9F0"
VEG_FILES = {GRASS: "grass.png", SHRUB: "shrub.png", FOREST: "tree.png"}      # unburnt cells
TILE_FILES = {B: "fire.png", X: "ash.png", F: "break.png"}                      # other states
FALLBACK = {B: "#FF4D1F", X: "#3A3A3F", F: "#B58B5A"}
FALLBACK_VEG = {GRASS: "#9DBB3F", SHRUB: "#3F8F5E", FOREST: "#2E7D3E"}
SIZES = ["3 x 3", "3 x 4", "4 x 4", "5 x 5", "6 x 6", "7 x 7", "8 x 8"]
CANVAS = 560

# option key -> (label, short explanation)
BASIC = [
    ("agent", "Fire chief", "Who places the firebreaks. 'You' = click green cells yourself. "
                            "'Exact' works only on 3 x 3 and 3 x 4."),
    ("size", "Grid size", "How many forest cells (rows x columns)."),
    ("veg", "Vegetation", "Grass burns fastest, forest slowest. 'mixed' = a random map of all three."),
    ("wind", "Real wind", "The true wind. Fire spreads faster downwind (the way the arrow points)."),
    ("bwind", "Wind the AI believes", "What the AI thinks the wind is. Different from the real wind "
                                      "= a wrong model (Stage 5a)."),
    ("seed", "Fire seed", "Same seed = the same fire every time. Use it to replay a game."),
]
ADVANCED = [
    ("vseed", "Map seed", "Chooses which random map you get when vegetation is 'mixed'.", 0, 99, 1),
    ("bscale", "AI believes spread x", "How fast the AI thinks fire spreads. 1.0 = correct, 0.7 = "
                                       "underestimates, 1.3 = overestimates.", 0.4, 1.6, 0.1),
    ("lam", "Firebreak cost (lambda)", "Penalty for each firebreak. Higher = firebreaks are "
                                       "less worth building.", 0.0, 2.0, 0.05),
    ("k", "Firebreaks per turn (k)", "How many firebreaks the fire chief may place each turn.", 1, 2, 1),
    ("roll", "MCTS rollouts", "Search effort of the MCTS chief. More = smarter but slower.", 10, 2000, 10),
]


class App(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("Wildfire Containment: fire chief game")
        self.configure(bg=BG)
        self.geometry("1240x800")
        self.minsize(1120, 760)
        try:
            self._icon = tk.PhotoImage(file=str(ASSETS / "helmet.png"))
            self.iconphoto(True, self._icon)
        except tk.TclError:
            pass
        self.session, self.playing, self.busy = None, False, False
        self.pending, self.geom, self._result, self._adv = [], None, None, None
        self._pil, self._tiles = {}, {}
        self._load_images()
        self._style()
        self._build()
        self.bind("<space>", lambda e: self.on_step())
        self.apply()

    # ------------------------------------------------------------------ setup
    def _load_images(self):
        if Image is None:
            return
        for name in set(VEG_FILES.values()) | set(TILE_FILES.values()):
            path = ASSETS / name
            if path.exists():
                self._pil[name] = Image.open(path).convert("RGBA")

    def _tile(self, name, size):
        """Tile picture `name` at `size` pixels (None if the picture is missing)."""
        if name not in self._pil:
            return None
        key = (name, size)
        if key not in self._tiles:
            self._tiles[key] = ImageTk.PhotoImage(self._pil[name].resize((size, size), Image.LANCZOS))
        return self._tiles[key]

    def _style(self):
        s = ttk.Style(self)
        s.theme_use("clam")
        for w in ("TCombobox", "TSpinbox"):
            s.configure(w, fieldbackground=CARD, background=CARD, foreground=TEXT, arrowcolor=TEXT,
                        bordercolor=CARD, lightcolor=CARD, darkcolor=CARD)
        s.map("TCombobox", fieldbackground=[("readonly", CARD)], foreground=[("readonly", TEXT)])
        s.configure("TButton", background=CARD, foreground=TEXT, bordercolor=CARD, padding=5)
        s.map("TButton", background=[("active", "#2A2A38"), ("disabled", PANEL)],
              foreground=[("disabled", MUTED)])
        s.configure("Accent.TButton", background=EMBER, foreground="white", padding=6)
        s.map("Accent.TButton", background=[("active", "#E03A10"), ("disabled", PANEL)])
        s.configure("TScale", background=PANEL, troughcolor=CARD)
        self.option_add("*TCombobox*Listbox.background", CARD)
        self.option_add("*TCombobox*Listbox.foreground", TEXT)
        self.option_add("*TCombobox*Listbox.selectBackground", EMBER)

    def _option(self, parent, key, label, desc, kind, values=None, lo=None, hi=None, inc=1, default=""):
        """One setting: a label with its control, and a short explanation underneath."""
        var = self.v.setdefault(key, tk.StringVar(value=str(default)))
        row = tk.Frame(parent, bg=PANEL)
        row.pack(fill="x", padx=14, pady=(5, 0))
        tk.Label(row, text=label, bg=PANEL, fg=TEXT, font=("Arial", 10, "bold"), anchor="w").pack(side="left")
        if kind == "combo":
            ttk.Combobox(row, textvariable=var, values=values, state="readonly", width=9).pack(side="right")
        else:
            ttk.Spinbox(row, from_=lo, to=hi, increment=inc, textvariable=var, width=9).pack(side="right")
        tk.Label(parent, text=desc, bg=PANEL, fg=MUTED, font=("Arial", 8), anchor="w", justify="left",
                 wraplength=262).pack(fill="x", padx=14)

    def _build(self):
        self.columnconfigure(1, weight=1)
        self.rowconfigure(0, weight=1)
        self.v = {}
        defaults = {"agent": "B2 Greedy", "size": "5 x 5", "veg": "mixed", "wind": "E", "bwind": "same", "seed": 5}
        left = tk.Frame(self, bg=PANEL, width=290)
        left.grid(row=0, column=0, sticky="ns", padx=(12, 6), pady=12)
        left.grid_propagate(False)
        tk.Label(left, text="FIRE CHIEF", bg=PANEL, fg=AMBER, font=("Arial Black", 15)).pack(anchor="w", padx=14, pady=(10, 0))
        tk.Label(left, text="Change settings, then press the red button.", bg=PANEL, fg=MUTED,
                 font=("Arial", 9)).pack(anchor="w", padx=14)
        for key, label, desc in BASIC:
            if key == "agent":
                self._option(left, key, label, desc, "combo", AGENT_NAMES, default=defaults[key])
            elif key == "size":
                self._option(left, key, label, desc, "combo", SIZES, default=defaults[key])
            elif key == "veg":
                self._option(left, key, label, desc, "combo", ["mixed", "grass", "shrub", "forest"], default=defaults[key])
            elif key == "wind":
                self._option(left, key, label, desc, "combo", WIND_CHOICES, default=defaults[key])
            elif key == "bwind":
                self._option(left, key, label, desc, "combo", ["same"] + WIND_CHOICES, default=defaults[key])
            else:
                self._option(left, key, label, desc, "spin", lo=0, hi=9999, default=defaults[key])
        for key, label, desc, lo, hi, inc in ADVANCED:                     # kept in the pop-up window
            self.v[key] = tk.StringVar(value=str({"vseed": 0, "bscale": 1.0, "lam": 0.2, "k": 1, "roll": 100}[key]))
        btns = tk.Frame(left, bg=PANEL)
        btns.pack(fill="x", padx=14, pady=(10, 2))
        ttk.Button(btns, text="Apply settings, new game", style="Accent.TButton", command=self.apply).pack(fill="x", pady=1)
        row = tk.Frame(btns, bg=PANEL)
        row.pack(fill="x", pady=1)
        ttk.Button(row, text="Step (space)", command=self.on_step).pack(side="left", expand=True, fill="x", padx=(0, 2))
        self.play_btn = ttk.Button(row, text="Play", command=self.toggle_play)
        self.play_btn.pack(side="left", expand=True, fill="x", padx=(2, 0))
        row = tk.Frame(btns, bg=PANEL)
        row.pack(fill="x", pady=1)
        ttk.Button(row, text="Skip turn", command=self.on_skip).pack(side="left", expand=True, fill="x", padx=(0, 2))
        ttk.Button(row, text="New fire", command=self.on_new_fire).pack(side="left", expand=True, fill="x", padx=(2, 0))
        ttk.Button(btns, text="More settings...", command=self.open_advanced).pack(fill="x", pady=1)
        sp = tk.Frame(left, bg=PANEL)
        sp.pack(fill="x", padx=14, pady=(4, 0))
        tk.Label(sp, text="Slower", bg=PANEL, fg=MUTED, font=("Arial", 8)).pack(side="left")
        tk.Label(sp, text="Faster", bg=PANEL, fg=MUTED, font=("Arial", 8)).pack(side="right")
        self.speed = tk.DoubleVar(value=900)
        ttk.Scale(left, from_=1500, to=100, variable=self.speed).pack(fill="x", padx=14, pady=(0, 8))

        mid = tk.Frame(self, bg=BG)
        mid.grid(row=0, column=1, sticky="nsew", pady=12)
        mid.columnconfigure(0, weight=1)
        cards = tk.Frame(mid, bg=BG)
        cards.grid(row=0, column=0, sticky="ew")
        self.stat = {}
        for i, name in enumerate(["Turn", "Return", "Burnt", "Saved", "Firebreaks"]):
            card = tk.Frame(cards, bg=CARD)
            card.grid(row=0, column=i, padx=3, sticky="ew")
            cards.columnconfigure(i, weight=1)
            tk.Label(card, text=name.upper(), bg=CARD, fg=MUTED, font=("Arial", 8)).pack(pady=(6, 0))
            self.stat[name] = tk.StringVar(value="-")
            tk.Label(card, textvariable=self.stat[name], bg=CARD, fg=TEXT, font=("Arial Black", 14)).pack(pady=(0, 6))
        self.canvas = tk.Canvas(mid, width=CANVAS, height=CANVAS, bg=PANEL, highlightthickness=0)
        self.canvas.grid(row=1, column=0, pady=8)
        self.canvas.bind("<Button-1>", self.on_click)
        self.wind_lbl = tk.Label(mid, text="", bg=BG, fg=TEXT, font=("Arial", 11, "bold"))
        self.wind_lbl.grid(row=2, column=0)
        self.status = tk.StringVar()
        tk.Label(mid, textvariable=self.status, bg=BG, fg=AMBER, font=("Arial", 11), wraplength=520,
                 height=2).grid(row=3, column=0, pady=2)
        self._legend_imgs = []
        for r, items in enumerate([
                [(VEG_FILES[GRASS], "Grass (burns fastest)", GRASS), (VEG_FILES[SHRUB], "Shrub", SHRUB),
                 (VEG_FILES[FOREST], "Forest (slowest)", FOREST)],
                [(TILE_FILES[B], "Burning", B), (TILE_FILES[X], "Burnt", X), (TILE_FILES[F], "Firebreak", F)]]):
            legend = tk.Frame(mid, bg=BG)
            legend.grid(row=4 + r, column=0, pady=2)
            for name, text, _ in items:
                img = self._tile(name, 22)
                self._legend_imgs.append(img)
                tk.Label(legend, text=" " + text, image=img, compound="left", bg=BG, fg=MUTED,
                         font=("Arial", 9), bd=0).pack(side="left", padx=8)

        right = tk.Frame(self, bg=PANEL, width=360)
        right.grid(row=0, column=2, sticky="ns", padx=(6, 12), pady=12)
        right.grid_propagate(False)
        tk.Label(right, text="COMPARE AGENTS", bg=PANEL, fg=AMBER, font=("Arial Black", 12)).pack(anchor="w", padx=12, pady=(12, 2))
        tk.Label(right, text="Runs every AI on the same fires, with and without the wrong belief.", bg=PANEL,
                 fg=MUTED, font=("Arial", 9), wraplength=330, justify="left").pack(anchor="w", padx=12)
        row = tk.Frame(right, bg=PANEL)
        row.pack(fill="x", padx=12, pady=6)
        tk.Label(row, text="Fires", bg=PANEL, fg=TEXT, font=("Arial", 9)).pack(side="left")
        self.v["neps"] = tk.StringVar(value="30")
        ttk.Spinbox(row, from_=5, to=500, increment=5, textvariable=self.v["neps"], width=6).pack(side="left", padx=6)
        self.cmp_btn = ttk.Button(row, text="Run comparison", command=self.on_compare)
        self.cmp_btn.pack(side="right")
        self.results = tk.Text(right, bg="#0F0F14", fg=TEXT, font=("Consolas", 9), wrap="none", bd=0,
                               padx=8, pady=8, height=30, width=44)
        self.results.pack(fill="both", expand=True, padx=12, pady=(0, 12))
        self._write("Press Run comparison.\n\nTip: set 'Wind the AI believes'\nto a different wind first, to see\nwhat a wrong model costs.")

    def open_advanced(self):
        if self._adv is not None and self._adv.winfo_exists():
            self._adv.lift()
            return
        win = tk.Toplevel(self)
        self._adv = win
        win.title("More settings")
        win.configure(bg=PANEL)
        win.transient(self)
        win.resizable(False, False)
        tk.Label(win, text="MORE SETTINGS", bg=PANEL, fg=AMBER, font=("Arial Black", 12)).pack(anchor="w", padx=14, pady=(12, 0))
        tk.Label(win, text="Press 'Apply settings, new game' after changing these.", bg=PANEL, fg=MUTED,
                 font=("Arial", 9)).pack(anchor="w", padx=14)
        for key, label, desc, lo, hi, inc in ADVANCED:
            self._option(win, key, label, desc, "spin", lo=lo, hi=hi, inc=inc)
        ttk.Button(win, text="Close", command=win.destroy).pack(pady=12)

    # ------------------------------------------------------------------ settings
    def _read(self):
        v = self.v
        rows, cols = (int(x) for x in v["size"].get().split("x"))
        return dict(rows=rows, cols=cols, vegetation=v["veg"].get(), veg_seed=int(v["vseed"].get()),
                    true_wind=v["wind"].get(), believed_wind=v["bwind"].get(),
                    believed_scale=float(v["bscale"].get()), lam=float(v["lam"].get()), k=int(v["k"].get()),
                    agent=v["agent"].get(), rollouts=int(v["roll"].get()), seed=int(v["seed"].get()))

    def apply(self):
        self._stop()
        try:
            self.session = GameSession(**self._read())
        except ValueError as e:
            messagebox.showerror("Settings", str(e))
            return
        self.pending = []
        self.refresh()

    def on_new_fire(self):
        if self.session is None or self.busy:
            return
        self._stop()
        seed = self.session.seed + 1
        self.v["seed"].set(str(seed))
        self.session.reset(seed)
        self.pending = []
        self.refresh()

    def _stop(self):
        self.playing = False
        self.play_btn.config(text="Play")

    # ------------------------------------------------------------------ playing
    def toggle_play(self):
        s = self.session
        if s is None or self.busy:
            return
        if s.agent is None:
            self.status.set("You are the fire chief: click a green cell to place a firebreak.")
            return
        if s.done:
            return
        self.playing = not self.playing
        self.play_btn.config(text="Pause" if self.playing else "Play")
        if self.playing:
            self._tick()

    def _tick(self):
        if not self.playing:
            return
        if self.session.done:
            self._stop()
            return
        self.do_step()
        self.after(int(self.speed.get()), self._tick)

    def on_step(self):
        s = self.session
        if s is None or self.busy or s.done:
            return
        if s.agent is None:
            self.status.set(f"Your turn: click {s.needed} unburnt cell(s), or press Skip turn.")
            return
        self.do_step()

    def on_skip(self):
        s = self.session
        if s is None or self.busy or s.done:
            return
        if s.agent is None:
            self.do_step(())
        else:
            self.status.set("Skip turn is only for you as the fire chief. Use Step for the AI.")

    def on_click(self, event):
        s = self.session
        if s is None or self.geom is None or self.busy or s.done or s.agent is not None:
            return
        ox, oy, cell = self.geom
        col, row = int((event.x - ox) // cell), int((event.y - oy) // cell)
        if not (0 <= col < s.cols and 0 <= row < s.rows):
            return
        i = row * s.cols + col
        if s.state[i] != U:
            self.status.set("Firebreaks can only go on unburnt (green) cells.")
            return
        if i in self.pending:
            self.pending.remove(i)
        else:
            self.pending.append(i)
        if len(self.pending) >= s.needed:
            self.do_step(tuple(self.pending))
        else:
            self.draw()
            self.status.set(f"{s.needed - len(self.pending)} more firebreak(s) to place.")

    def do_step(self, action=None):
        s = self.session
        if s.agent is not None and s.agent_name in ("MCTS", "Exact"):
            self.status.set(f"{s.agent_name} is thinking...")
            self.update_idletasks()
        try:
            s.step(action)
        except Exception as e:                       # show the problem instead of freezing the window
            self._stop()
            messagebox.showerror("Step failed", str(e))
            return
        self.pending = []
        self.refresh()

    # ------------------------------------------------------------------ drawing
    def refresh(self):
        s = self.session
        m_ = lambda x: f"{x:.2f}".replace("-", "\u2212")
        self.stat["Turn"].set(str(s.turn))
        self.stat["Return"].set(m_(s.total))
        self.stat["Burnt"].set(str(s.burnt))
        self.stat["Saved"].set(f"{s.saved}/{s.n}")
        self.stat["Firebreaks"].set(str(s.firebreaks))
        t, b = WIND_ARROWS[s.true_wind], WIND_ARROWS[s.believed_wind if s.believed_wind else "none"]
        scale = "" if abs(s.believed_scale - 1) < 1e-9 else f", spread x{s.believed_scale:g}"
        self.wind_lbl.config(text=f"Real wind: {t}     AI believes: {b}{scale}", fg=AMBER if s.mismatch else TEXT)
        if s.done:
            self.status.set(f"The fire is out after {s.turn} turns. {s.saved} of {s.n} cells saved. "
                            f"Return {m_(s.total)}. Press New fire to play again.")
        elif s.turn == 0:
            hint = (f"Click {s.needed} unburnt cell(s) to place firebreaks." if s.agent is None
                    else "Press Step or Play. The fire starts at the flame.")
            self.status.set(f"{s.agent_name}. Seed {s.seed}. {hint}")
        elif s.last_action:
            cells = ", ".join(f"({c // s.cols + 1},{c % s.cols + 1})" for c in s.last_action)
            self.status.set(f"Turn {s.turn}: firebreak at {cells}.")
        else:
            self.status.set(f"Turn {s.turn}: no firebreak placed.")
        self.draw()

    def draw(self):
        s, c = self.session, self.canvas
        c.delete("all")
        pad = 14
        cell = min((CANVAS - 2 * pad) / s.cols, (CANVAS - 2 * pad) / s.rows)
        ox, oy = (CANVAS - cell * s.cols) / 2, (CANVAS - cell * s.rows) / 2
        gap = max(3, int(cell * 0.06))
        size = max(8, int(cell - gap))
        self.geom = (ox, oy, cell)
        veg = s.cell_veg
        for i, status in enumerate(s.state):
            x, y = ox + (i % s.cols) * cell, oy + (i // s.cols) * cell
            name = VEG_FILES[veg[i]] if status == U else TILE_FILES[status]
            img = self._tile(name, size)
            if img is not None:
                c.create_image(x, y, image=img, anchor="nw")
            else:                                    # no pictures: coloured squares with a letter
                colour = FALLBACK_VEG[veg[i]] if status == U else FALLBACK[status]
                c.create_rectangle(x, y, x + size, y + size, fill=colour, outline="")
                c.create_text(x + size / 2, y + size / 2, text="UBXF"[status], fill="white", font=("Arial", 14, "bold"))
            if i in s.last_action:
                c.create_rectangle(x - 2, y - 2, x + size + 2, y + size + 2, outline=AMBER, width=3)
            if i in self.pending:
                c.create_rectangle(x - 2, y - 2, x + size + 2, y + size + 2, outline=CYAN, width=3)

    # ------------------------------------------------------------------ compare agents
    def on_compare(self):
        if self.busy or self.session is None:
            return
        try:
            n = int(self.v["neps"].get())
            roll = int(self.v["roll"].get())
        except ValueError:
            messagebox.showerror("Compare", "Fires and rollouts must be whole numbers.")
            return
        s = self.session
        names = [a for a in AGENT_NAMES if a != "You" and (a != "Exact" or s.n <= EXACT_MAX_CELLS)]
        self.busy, self._result = True, None
        self._stop()
        self.cmp_btn.config(state="disabled")
        self._write(f"Running {n} fires for {len(names)} AIs...\n(MCTS can take a while)\n")
        self.status.set("Comparing agents...")

        def work():
            try:
                self._result = ("ok", s.compare(n, names, roll), n)
            except Exception as e:                   # reported in the window
                self._result = ("err", str(e), n)
        threading.Thread(target=work, daemon=True).start()
        self.after(250, self._poll)

    def _poll(self):
        if self._result is None:
            self.after(250, self._poll)
            return
        kind, data, n = self._result
        self.busy = False
        self.cmp_btn.config(state="normal")
        s = self.session
        if kind == "err":
            self._write("Comparison failed:\n" + data)
            return
        head = (f"{s.rows}x{s.cols} grid, real wind {s.true_wind}\nAI believes {s.believed_wind}"
                f"{'' if abs(s.believed_scale - 1) < 1e-9 else f', spread x{s.believed_scale:g}'}\n"
                f"{n} fires, seeds 0-{n - 1}.\nHigher return = better.\n\n")
        m = lambda x: f"{x:.2f}".replace("-", "\u2212")
        sg = lambda x: ("+" if x >= 0 else "\u2212") + f"{abs(x):.2f}"
        short = lambda a: ("MCTS" if a.startswith("MCTS") else a.split("-", 1)[-1].replace("NearestFront", "Nearest"))
        if s.mismatch:
            lines = [f"{'agent':<9}{'correct':>8}{'wrong':>8}{'change':>16}"]
            for r in data:
                lines.append(f"{short(r['agent']):<9}{m(r['correct']):>8}{m(r['belief']):>8}"
                             f"{sg(r['delta']):>9}\u00b1{r['delta_ci']:<5.2f}")
            tail = ("\n\ncorrect = AI believes the real wind\nwrong = AI believes the wrong one\n"
                    "change = wrong minus correct\n(paired by seed). AIs that ignore\nthe model show no change.")
        else:
            lines = [f"{'agent':<9}{'return':>9}{'saved':>8}{'ms/turn':>9}"]
            for r in data:
                lines.append(f"{short(r['agent']):<9}{m(r['correct']):>9}{r['saved']:>8.1f}{r['ms']:>9.1f}")
            tail = "\n\nSet 'Wind the AI believes' to a\ndifferent wind to see what a\nwrong model costs."
        self._write(head + "\n".join(lines) + tail)
        self.refresh()

    def _write(self, text):
        self.results.config(state="normal")
        self.results.delete("1.0", "end")
        self.results.insert("1.0", text)
        self.results.config(state="disabled")


if __name__ == "__main__":
    App().mainloop()
