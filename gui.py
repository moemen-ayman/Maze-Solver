"""Cyber Maze Futuristic Glassmorphism GUI for the AI Maze Solver project."""

from __future__ import annotations

import tkinter as tk
from tkinter import ttk
from typing import Dict, List, Optional, Set, Tuple

from PIL import Image, ImageDraw, ImageFilter, ImageTk

from algorithms import ALGORITHMS, SearchResult, compare_all_algorithms, run_algorithm
from maze import MazeEnvironment, MazeValidationError, Position

COLORS = {
    "bg_base": "#050811",
    "glass_fill": "#0c1426",
    "glass_inner": "#080e1c",
    "glass_border": "#00d4ff",
    "panel_text": "#e2f1ff",
    "muted": "#7dd3fc",
    "accent": "#00f5d4",
    "neon_pink": "#ff2a6d",
    "empty": "#070d1a",
    "grid_line": "#112240",
    "wall_core": "#0e1a2f",
    "wall_trace": "#00b4d8",
    "wall_node": "#38bdf8",
    "start": "#00f5a0",
    "goal": "#ff2a6d",
    "explored": "#0c3554",
    "explored_dot": "#38bdf8",
    "current": "#fbbf24",
    "path_glow": "#6366f1",
    "path_core": "#00f5d4",
}

GRID_PRESETS: Dict[str, Tuple[int, int]] = {
    "Small (11 x 15)": (11, 15),
    "Medium (15 x 21)": (15, 21),
    "Large (21 x 31)": (21, 31),
    "Extra Large (25 x 35)": (25, 35),
}


def _create_cyber_backdrop(
    width: int,
    height: int,
    panel_box: Tuple[int, int, int, int],
) -> Image.Image:
    """Render a futuristic cyber-grid backdrop with blurred frosted-glass Control Panel."""
    w = max(width, 400)
    h = max(height, 300)

    base = Image.new("RGBA", (w, h), (5, 8, 17, 255))
    draw = ImageDraw.Draw(base)
    for y in range(h):
        t = y / max(1, h - 1)
        r = int(5 + 8 * t)
        g = int(8 + 12 * t)
        b = int(17 + 26 * t)
        draw.line([(0, y), (w, y)], fill=(r, g, b, 255))

    # Subtle digital background scanlines/grid
    for x in range(0, w, 36):
        draw.line([(x, 0), (x, h)], fill=(0, 212, 255, 12), width=1)
    for y in range(0, h, 36):
        draw.line([(0, y), (w, y)], fill=(0, 212, 255, 12), width=1)

    # Neon cyber orbs behind the glass panel
    orbs = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    od = ImageDraw.Draw(orbs)
    px1, py1, px2, py2 = panel_box
    od.ellipse((px1 - 80, py1 - 40, px1 + 190, py1 + 220), fill=(0, 245, 212, 110))
    od.ellipse((px2 - 210, py2 - 240, px2 + 70, py2 + 40), fill=(255, 42, 109, 105))
    od.ellipse((30, h - 220, 310, h + 40), fill=(99, 102, 241, 80))
    orbs = orbs.filter(ImageFilter.GaussianBlur(radius=65))
    base = Image.alpha_composite(base, orbs)

    # Frosted-glass Control Panel with neon cyan border
    rx1, ry1 = max(0, px1), max(0, py1)
    rx2, ry2 = min(w, px2), min(h, py2)
    if rx2 > rx1 + 10 and ry2 > ry1 + 10:
        panel_w, panel_h = rx2 - rx1, ry2 - ry1
        cropped = base.crop((rx1, ry1, rx2, ry2)).filter(ImageFilter.GaussianBlur(radius=22))

        tint = Image.new("RGBA", (panel_w, panel_h), (12, 24, 48, 110))
        frosted = Image.alpha_composite(cropped, tint)

        mask = Image.new("L", (panel_w, panel_h), 0)
        md = ImageDraw.Draw(mask)
        md.rounded_rectangle((0, 0, panel_w - 1, panel_h - 1), radius=16, fill=255)
        base.paste(frosted, (rx1, ry1), mask)

        border_layer = Image.new("RGBA", (w, h), (0, 0, 0, 0))
        bd = ImageDraw.Draw(border_layer)
        bd.rounded_rectangle(
            (rx1, ry1, rx2 - 1, ry2 - 1),
            radius=16,
            outline=(0, 212, 255, 130),
            width=1,
        )
        base = Image.alpha_composite(base, border_layer)

    return base


class MazeSolverGUI:
    """Interactive Cyber Maze GUI for editing mazes and visualizing BFS, DFS, and A*."""

    WINDOW_WIDTH = 1120
    WINDOW_HEIGHT = 680
    PANEL_WIDTH = 340

    def __init__(self, root: tk.Tk) -> None:
        self.root = root
        self.root.title("CYBER MAZE // AI Pathfinding (BFS | DFS | A*)")
        self.root.geometry(f"{self.WINDOW_WIDTH}x{self.WINDOW_HEIGHT}")
        self.root.minsize(1040, 640)
        self.root.configure(bg=COLORS["bg_base"])

        self.env = MazeEnvironment(rows=15, cols=21)
        self.explored_cells: Set[Position] = set()
        self.path_cells: List[Position] = []
        self.path_set: Set[Position] = set()
        self.current_cell: Optional[Position] = None
        self.animation_job: Optional[str] = None
        self.is_animating: bool = False
        self._bg_photo: Optional[ImageTk.PhotoImage] = None
        self._panel_photo: Optional[ImageTk.PhotoImage] = None

        self.algorithm_var = tk.StringVar(value="A*")
        self.tool_var = tk.StringVar(value="wall")
        self.size_var = tk.StringVar(value="Medium (15 x 21)")
        self.speed_var = tk.IntVar(value=25)
        self.status_var = tk.StringVar(
            value="[SYSTEM READY] Draw circuit walls or generate a maze, then initiate scan."
        )

        self._configure_ttk_styles()
        self._build_layout()
        self.env.generate_dfs_maze()
        self._refresh_cyber_backdrop()
        self._redraw_grid()

    def _configure_ttk_styles(self) -> None:
        style = ttk.Style()
        style.theme_use("clam")
        style.configure(
            "Cyber.Treeview",
            background=COLORS["glass_inner"],
            foreground=COLORS["panel_text"],
            fieldbackground=COLORS["glass_inner"],
            bordercolor=COLORS["glass_border"],
            rowheight=24,
            font=("Consolas", 9),
        )
        style.configure(
            "Cyber.Treeview.Heading",
            background="#10203d",
            foreground=COLORS["accent"],
            bordercolor=COLORS["glass_border"],
            font=("Consolas", 9, "bold"),
        )
        style.configure(
            "Cyber.TCombobox",
            fieldbackground=COLORS["glass_inner"],
            background="#10203d",
            foreground=COLORS["panel_text"],
            arrowcolor=COLORS["accent"],
            bordercolor=COLORS["glass_border"],
        )

    def _build_layout(self) -> None:
        self.bg_label = tk.Label(self.root, bg=COLORS["bg_base"], bd=0)
        self.bg_label.place(x=0, y=0, relwidth=1, relheight=1)
        self.root.bind("<Configure>", self._on_root_resize)

        # Left side: Cyber Maze Canvas + Legend
        self.left_frame = tk.Frame(self.root, bg=COLORS["bg_base"])
        self.left_frame.place(x=16, y=16, width=728, height=648)

        self.canvas = tk.Canvas(
            self.left_frame,
            bg=COLORS["empty"],
            highlightthickness=2,
            highlightbackground=COLORS["glass_border"],
        )
        self.canvas.pack(fill=tk.BOTH, expand=True)
        self.canvas.bind("<Button-1>", self._on_canvas_click)
        self.canvas.bind("<B1-Motion>", self._on_canvas_drag)
        self.canvas.bind("<Configure>", lambda _e: self._redraw_grid())

        legend = tk.Frame(self.left_frame, bg=COLORS["bg_base"], pady=8)
        legend.pack(fill=tk.X)
        legend_items = [
            ("START [S]", COLORS["start"]),
            ("GOAL [G]", COLORS["goal"]),
            ("CIRCUIT WALL", COLORS["wall_trace"]),
            ("SCANNED", COLORS["explored_dot"]),
            ("LASER PATH", COLORS["path_core"]),
        ]
        for label_text, color in legend_items:
            item = tk.Frame(legend, bg=COLORS["bg_base"])
            item.pack(side=tk.LEFT, padx=(0, 12))
            tk.Label(item, bg=color, width=2, height=1, relief="flat").pack(
                side=tk.LEFT, padx=(0, 5)
            )
            tk.Label(
                item,
                text=label_text,
                bg=COLORS["bg_base"],
                fg=COLORS["panel_text"],
                font=("Consolas", 8, "bold"),
            ).pack(side=tk.LEFT)

        # Right side: Frosted-Glass Cyber Control Panel
        self.panel_container = tk.Frame(
            self.root,
            bg=COLORS["glass_fill"],
            highlightthickness=1,
            highlightbackground=COLORS["glass_border"],
        )
        self.panel_bg_label = tk.Label(self.panel_container, bg=COLORS["glass_fill"], bd=0)
        self.panel_bg_label.place(x=0, y=0, relwidth=1, relheight=1)

        right_frame = tk.Frame(self.panel_container, bg=COLORS["glass_fill"], padx=14, pady=12)
        right_frame.place(x=8, y=8, relwidth=1, width=-16, relheight=1, height=-16)

        tk.Label(
            right_frame,
            text="CYBER MAZE // AI",
            bg=COLORS["glass_fill"],
            fg=COLORS["accent"],
            font=("Consolas", 15, "bold"),
        ).pack(anchor="w")
        tk.Label(
            right_frame,
            text="NEURAL PATHFINDING • BFS | DFS | A*",
            bg=COLORS["glass_fill"],
            fg=COLORS["muted"],
            font=("Consolas", 8),
        ).pack(anchor="w", pady=(0, 8))

        # 1. Algorithm selection
        self._section_label(right_frame, "01 // SEARCH ALGORITHM")
        algo_frame = tk.Frame(right_frame, bg=COLORS["glass_fill"])
        algo_frame.pack(fill=tk.X, pady=(2, 8))
        for algo_name in ALGORITHMS:
            tk.Radiobutton(
                algo_frame,
                text=algo_name,
                variable=self.algorithm_var,
                value=algo_name,
                bg=COLORS["glass_fill"],
                fg=COLORS["panel_text"],
                selectcolor=COLORS["glass_inner"],
                activebackground=COLORS["glass_fill"],
                activeforeground=COLORS["accent"],
                font=("Consolas", 10, "bold"),
            ).pack(side=tk.LEFT, padx=(0, 12))

        btn_style = {
            "font": ("Consolas", 9, "bold"),
            "relief": "flat",
            "cursor": "hand2",
            "pady": 6,
            "bd": 0,
        }
        solve_row = tk.Frame(right_frame, bg=COLORS["glass_fill"])
        solve_row.pack(fill=tk.X, pady=(0, 6))
        tk.Button(
            solve_row,
            text="▶ ANIMATE",
            command=lambda: self._solve_selected(animate=True),
            bg="#0284c7",
            fg="white",
            **btn_style,
        ).pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(0, 4))
        tk.Button(
            solve_row,
            text="⚡ INSTANT",
            command=lambda: self._solve_selected(animate=False),
            bg="#0d9488",
            fg="white",
            **btn_style,
        ).pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(4, 0))

        compare_row = tk.Frame(right_frame, bg=COLORS["glass_fill"])
        compare_row.pack(fill=tk.X, pady=(0, 8))
        tk.Button(
            compare_row,
            text="◈ COMPARE ALL 3",
            command=self._compare_all,
            bg="#6366f1",
            fg="white",
            **btn_style,
        ).pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(0, 4))
        tk.Button(
            compare_row,
            text="CLEAR",
            command=self._clear_search_overlay,
            bg="#1e293b",
            fg=COLORS["muted"],
            **btn_style,
        ).pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(4, 0))

        # Animation speed
        speed_row = tk.Frame(right_frame, bg=COLORS["glass_fill"])
        speed_row.pack(fill=tk.X, pady=(0, 8))
        tk.Label(
            speed_row,
            text="PULSE (ms):",
            bg=COLORS["glass_fill"],
            fg=COLORS["muted"],
            font=("Consolas", 8),
        ).pack(side=tk.LEFT)
        tk.Scale(
            speed_row,
            from_=5,
            to=120,
            orient=tk.HORIZONTAL,
            variable=self.speed_var,
            bg=COLORS["glass_fill"],
            fg=COLORS["accent"],
            highlightthickness=0,
            troughcolor=COLORS["glass_inner"],
            activebackground=COLORS["accent"],
            showvalue=True,
        ).pack(side=tk.RIGHT, fill=tk.X, expand=True, padx=(8, 0))

        # 2. Edit tools
        self._section_label(right_frame, "02 // GRID EDIT MODE")
        tools_frame = tk.Frame(right_frame, bg=COLORS["glass_fill"])
        tools_frame.pack(fill=tk.X, pady=(2, 8))
        tools = [
            ("Circuit Wall", "wall"),
            ("Erase", "erase"),
            ("Move Start", "start"),
            ("Move Goal", "goal"),
        ]
        for idx, (label, val) in enumerate(tools):
            tk.Radiobutton(
                tools_frame,
                text=label,
                variable=self.tool_var,
                value=val,
                bg=COLORS["glass_fill"],
                fg=COLORS["panel_text"],
                selectcolor=COLORS["glass_inner"],
                activebackground=COLORS["glass_fill"],
                activeforeground=COLORS["accent"],
                font=("Consolas", 9),
            ).grid(row=idx // 2, column=idx % 2, sticky="w", padx=(0, 8))

        # 3. Maze generator & size
        self._section_label(right_frame, "03 // MATRIX GENERATOR")
        size_menu = ttk.Combobox(
            right_frame,
            textvariable=self.size_var,
            values=list(GRID_PRESETS.keys()),
            state="readonly",
            style="Cyber.TCombobox",
        )
        size_menu.pack(fill=tk.X, pady=(2, 6))
        size_menu.bind("<<ComboboxSelected>>", self._on_size_changed)

        gen_row = tk.Frame(right_frame, bg=COLORS["glass_fill"])
        gen_row.pack(fill=tk.X, pady=(0, 4))
        tk.Button(
            gen_row,
            text="CIRCUIT MAZE",
            command=self._generate_corridor_maze,
            bg="#172542",
            fg=COLORS["accent"],
            **btn_style,
        ).pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(0, 4))
        tk.Button(
            gen_row,
            text="RANDOM NODES",
            command=self._generate_random_maze,
            bg="#172542",
            fg=COLORS["accent"],
            **btn_style,
        ).pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(4, 0))

        tk.Button(
            right_frame,
            text="RESET MATRIX",
            command=self._clear_all_walls,
            bg="#1e293b",
            fg=COLORS["neon_pink"],
            **btn_style,
        ).pack(fill=tk.X, pady=(2, 8))

        # 4. Status & Comparison Table
        self._section_label(right_frame, "04 // TELEMETRY & LOGS")
        tk.Label(
            right_frame,
            textvariable=self.status_var,
            bg=COLORS["glass_inner"],
            fg=COLORS["accent"],
            font=("Consolas", 8),
            justify=tk.LEFT,
            wraplength=284,
            padx=8,
            pady=8,
            anchor="nw",
            highlightthickness=1,
            highlightbackground=COLORS["glass_border"],
        ).pack(fill=tk.X, pady=(2, 8))

        columns = ("algo", "found", "len", "nodes", "ms")
        self.tree = ttk.Treeview(
            right_frame,
            columns=columns,
            show="headings",
            height=4,
            style="Cyber.Treeview",
        )
        headings = [
            ("algo", "ALGO", 46),
            ("found", "OK", 40),
            ("len", "PATH", 48),
            ("nodes", "SCAN", 58),
            ("ms", "TIME(ms)", 74),
        ]
        for col, title, width in headings:
            self.tree.heading(col, text=title)
            self.tree.column(col, width=width, anchor="center")
        self.tree.pack(fill=tk.BOTH, expand=True)

        self._layout_panels(self.WINDOW_WIDTH, self.WINDOW_HEIGHT)

    def _layout_panels(self, win_w: int, win_h: int) -> None:
        pad = 16
        panel_w = self.PANEL_WIDTH
        left_w = max(360, win_w - panel_w - pad * 3)
        panel_h = max(400, win_h - pad * 2)
        self.left_frame.place(x=pad, y=pad, width=left_w, height=panel_h)
        self.panel_container.place(
            x=pad * 2 + left_w,
            y=pad,
            width=panel_w,
            height=panel_h,
        )

    def _refresh_cyber_backdrop(self) -> None:
        win_w = max(self.root.winfo_width(), self.WINDOW_WIDTH)
        win_h = max(self.root.winfo_height(), self.WINDOW_HEIGHT)
        self._layout_panels(win_w, win_h)

        pad = 16
        px1 = win_w - self.PANEL_WIDTH - pad
        py1 = pad
        px2 = win_w - pad
        py2 = win_h - pad

        full_img = _create_cyber_backdrop(win_w, win_h, (px1, py1, px2, py2))
        self._bg_photo = ImageTk.PhotoImage(full_img)
        self.bg_label.configure(image=self._bg_photo)

        cropped_panel = full_img.crop((max(0, px1), max(0, py1), px2, py2))
        self._panel_photo = ImageTk.PhotoImage(cropped_panel)
        self.panel_bg_label.configure(image=self._panel_photo)

    def _on_root_resize(self, event: tk.Event) -> None:
        if event.widget is self.root:
            self._refresh_cyber_backdrop()

    @staticmethod
    def _section_label(parent: tk.Widget, text: str) -> None:
        tk.Label(
            parent,
            text=text,
            bg=COLORS["glass_fill"],
            fg=COLORS["accent"],
            font=("Consolas", 8, "bold"),
        ).pack(anchor="w", pady=(4, 2))

    def _cell_geometry(self) -> Tuple[float, float, float, float]:
        w = max(self.canvas.winfo_width(), 200)
        h = max(self.canvas.winfo_height(), 200)
        cell_size = min(w / self.env.cols, h / self.env.rows)
        offset_x = (w - cell_size * self.env.cols) / 2.0
        offset_y = (h - cell_size * self.env.rows) / 2.0
        return cell_size, offset_x, offset_y, w

    def _pixel_to_cell(self, x: int, y: int) -> Optional[Position]:
        cell_size, ox, oy, _ = self._cell_geometry()
        col = int((x - ox) // cell_size)
        row = int((y - oy) // cell_size)
        pos = (row, col)
        return pos if self.env.in_bounds(pos) else None

    def _draw_electronic_wall(
        self, r: int, c: int, x1: float, y1: float, x2: float, y2: float, cell_size: float
    ) -> None:
        """Render a wall cell as a glowing PCB circuit block with trace connections."""
        self.canvas.create_rectangle(
            x1, y1, x2, y2,
            fill=COLORS["wall_core"],
            outline="#102a4c",
            width=1,
        )
        cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
        pad = max(2.0, cell_size * 0.16)

        self.canvas.create_rectangle(
            x1 + pad, y1 + pad, x2 - pad, y2 - pad,
            fill="#0b1528",
            outline=COLORS["wall_trace"],
            width=1,
        )

        trace_w = max(1, int(cell_size * 0.08))
        for dr, dc, tx, ty in (
            (-1, 0, cx, y1),
            (1, 0, cx, y2),
            (0, -1, x1, cy),
            (0, 1, x2, cy),
        ):
            if (r + dr, c + dc) in self.env.walls:
                self.canvas.create_line(
                    cx, cy, tx, ty, fill=COLORS["wall_trace"], width=trace_w
                )

        node_r = max(1.5, cell_size * 0.1)
        self.canvas.create_oval(
            cx - node_r, cy - node_r, cx + node_r, cy + node_r,
            fill=COLORS["wall_node"],
            outline="",
        )

    def _redraw_grid(self) -> None:
        self.canvas.delete("all")
        cell_size, ox, oy, _ = self._cell_geometry()

        for r in range(self.env.rows):
            for c in range(self.env.cols):
                pos = (r, c)
                x1 = ox + c * cell_size
                y1 = oy + r * cell_size
                x2 = x1 + cell_size
                y2 = y1 + cell_size
                cx, cy = (x1 + x2) / 2, (y1 + y2) / 2

                if pos in self.env.walls:
                    self._draw_electronic_wall(r, c, x1, y1, x2, y2, cell_size)
                    continue

                fill = COLORS["empty"]
                if pos in self.explored_cells:
                    fill = COLORS["explored"]

                self.canvas.create_rectangle(
                    x1, y1, x2, y2,
                    fill=fill,
                    outline=COLORS["grid_line"],
                    width=1,
                )

                if pos in self.explored_cells and pos not in (self.env.start, self.env.goal):
                    dot = max(1.5, cell_size * 0.12)
                    self.canvas.create_rectangle(
                        cx - dot, cy - dot, cx + dot, cy + dot,
                        fill=COLORS["explored_dot"],
                        outline="",
                    )

                if pos == self.current_cell and pos not in (self.env.start, self.env.goal):
                    m = cell_size * 0.18
                    self.canvas.create_rectangle(
                        x1 + m, y1 + m, x2 - m, y2 - m,
                        fill=COLORS["current"],
                        outline="#fef08a",
                        width=2,
                    )

        if len(self.path_cells) >= 2:
            coords: List[float] = []
            for r, c in self.path_cells:
                coords.extend([ox + (c + 0.5) * cell_size, oy + (r + 0.5) * cell_size])
            self.canvas.create_line(
                *coords,
                fill=COLORS["path_glow"],
                width=max(4, int(cell_size * 0.34)),
                capstyle=tk.ROUND,
                joinstyle=tk.ROUND,
            )
            self.canvas.create_line(
                *coords,
                fill=COLORS["path_core"],
                width=max(2, int(cell_size * 0.15)),
                capstyle=tk.ROUND,
                joinstyle=tk.ROUND,
            )

        for pos, color, label in (
            (self.env.start, COLORS["start"], "S"),
            (self.env.goal, COLORS["goal"], "G"),
        ):
            r, c = pos
            x1 = ox + c * cell_size
            y1 = oy + r * cell_size
            x2 = x1 + cell_size
            y2 = y1 + cell_size
            pad = max(2.0, cell_size * 0.1)
            self.canvas.create_rectangle(
                x1 + pad, y1 + pad, x2 - pad, y2 - pad,
                fill=color,
                outline="white",
                width=1,
            )
            font_size = max(8, int(cell_size * 0.44))
            self.canvas.create_text(
                (x1 + x2) / 2,
                (y1 + y2) / 2,
                text=label,
                fill="#050811",
                font=("Consolas", font_size, "bold"),
            )

    def _stop_animation(self) -> None:
        if self.animation_job is not None:
            self.root.after_cancel(self.animation_job)
            self.animation_job = None
        self.is_animating = False
        self.current_cell = None

    def _clear_search_overlay(self) -> None:
        self._stop_animation()
        self.explored_cells.clear()
        self.path_cells.clear()
        self.path_set.clear()
        self._redraw_grid()

    def _apply_tool_at(self, event: tk.Event) -> None:
        if self.is_animating:
            self._stop_animation()
        pos = self._pixel_to_cell(event.x, event.y)
        if pos is None:
            return

        tool = self.tool_var.get()
        try:
            if tool == "wall":
                self.env.set_wall(pos, True)
            elif tool == "erase":
                self.env.set_wall(pos, False)
            elif tool == "start":
                self.env.set_start(pos)
            elif tool == "goal":
                self.env.set_goal(pos)
        except MazeValidationError as exc:
            self.status_var.set(f"[ERROR] {exc}")
            return

        self.explored_cells.clear()
        self.path_cells.clear()
        self.path_set.clear()
        self._redraw_grid()

    def _on_canvas_click(self, event: tk.Event) -> None:
        self._apply_tool_at(event)

    def _on_canvas_drag(self, event: tk.Event) -> None:
        if self.tool_var.get() in ("wall", "erase"):
            self._apply_tool_at(event)

    def _on_size_changed(self, _event: tk.Event) -> None:
        rows, cols = GRID_PRESETS[self.size_var.get()]
        self._stop_animation()
        self.env = MazeEnvironment(rows=rows, cols=cols)
        self.env.generate_dfs_maze()
        self.explored_cells.clear()
        self.path_cells.clear()
        self.path_set.clear()
        self._clear_table()
        self.status_var.set(f"[MATRIX] Resized to {rows}x{cols} and generated circuit maze.")
        self._redraw_grid()

    def _generate_corridor_maze(self) -> None:
        self._clear_search_overlay()
        self.env.generate_dfs_maze()
        self._clear_table()
        self.status_var.set("[MATRIX] Generated new circuit corridor maze.")
        self._redraw_grid()

    def _generate_random_maze(self) -> None:
        self._clear_search_overlay()
        self.env.generate_random_maze(wall_density=0.28)
        self._clear_table()
        self.status_var.set("[MATRIX] Generated random obstacle nodes (28%).")
        self._redraw_grid()

    def _clear_all_walls(self) -> None:
        self._clear_search_overlay()
        self.env.clear_walls()
        self._clear_table()
        self.status_var.set("[MATRIX] All circuit walls cleared.")
        self._redraw_grid()

    def _clear_table(self) -> None:
        for row_id in self.tree.get_children():
            self.tree.delete(row_id)

    def _update_table(self, results: List[SearchResult]) -> None:
        self._clear_table()
        for res in results:
            self.tree.insert(
                "",
                tk.END,
                values=(
                    res.algorithm,
                    "YES" if res.found else "NO",
                    res.path_length if res.found else "-",
                    res.nodes_explored,
                    f"{res.elapsed_ms:.2f}",
                ),
            )

    def _solve_selected(self, animate: bool) -> None:
        self._clear_search_overlay()
        algo = self.algorithm_var.get()
        result = run_algorithm(algo, self.env)
        self._update_table([result])

        if not animate:
            self.explored_cells = set(result.explored_order)
            self.path_cells = list(result.path)
            self.path_set = set(result.path)
            self._redraw_grid()
            self._report_result(result)
            return

        self.is_animating = True
        self.status_var.set(f"[SCANNING] Executing {algo} pathfinder...")
        self._animate_step(result, idx=0)

    def _animate_step(self, result: SearchResult, idx: int) -> None:
        if not self.is_animating:
            return
        if idx < len(result.explored_order):
            cell = result.explored_order[idx]
            self.current_cell = cell
            self.explored_cells.add(cell)
            self._redraw_grid()
            delay = max(1, int(self.speed_var.get()))
            self.animation_job = self.root.after(
                delay, lambda: self._animate_step(result, idx + 1)
            )
            return

        self.current_cell = None
        self.is_animating = False
        self.animation_job = None
        self.path_cells = list(result.path)
        self.path_set = set(result.path)
        self._redraw_grid()
        self._report_result(result)

    def _report_result(self, result: SearchResult) -> None:
        if result.found:
            opt_note = "OPTIMAL" if result.guaranteed_optimal else "NON-OPTIMAL"
            self.status_var.set(
                f"[{result.algorithm} LOCKED] Steps: {result.path_length} ({opt_note}) | "
                f"Scanned: {result.nodes_explored} | {result.elapsed_ms:.2f} ms"
            )
        else:
            self.status_var.set(
                f"[{result.algorithm} BLOCKED] No path to Goal! Scanned {result.nodes_explored} nodes."
            )

    def _compare_all(self) -> None:
        self._clear_search_overlay()
        results = compare_all_algorithms(self.env)
        self._update_table(list(results.values()))

        selected = results[self.algorithm_var.get()]
        self.explored_cells = set(selected.explored_order)
        self.path_cells = list(selected.path)
        self.path_set = set(selected.path)
        self._redraw_grid()

        if selected.found:
            self.status_var.set(
                f"[BENCHMARK] Compared BFS, DFS, A*. Displaying {selected.algorithm} "
                f"(path: {selected.path_length} steps)."
            )
        else:
            self.status_var.set("[BENCHMARK] No valid route exists to Goal.")


def launch_gui() -> None:
    """Create the root Tkinter window and start the main event loop."""
    root = tk.Tk()
    MazeSolverGUI(root)
    root.mainloop()
