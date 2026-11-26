"""Measure a hand-drawn bean shape and a drawing pad component for Streamlit.

The pad uses the same grid as the pixel-art pictures (bean_image.py): 64 × 42 squares,
each standing for 12 × 12 pixels of the original bean photos. A drawing is scaled up to
photo pixels and smoothed, then measured with scikit-image's ``regionprops``, which uses
the same definitions (area, perimeter, axis lengths, convex area, ...) as the dataset.
"""
import numpy as np
import streamlit as st
from scipy import ndimage
from skimage import measure

from bean_image import CANVAS, CELL

COLS, ROWS = CANVAS


def decode(cells: str) -> np.ndarray:
    """'0'/'1' string from the drawing pad -> boolean grid of ROWS × COLS."""
    arr = np.frombuffer(cells.encode(), dtype=np.uint8) == ord("1")
    return arr.reshape(ROWS, COLS)


def encode(mask: np.ndarray) -> str:
    return "".join("1" if v else "0" for v in mask.ravel())


def clean(mask: np.ndarray) -> np.ndarray:
    """Fill in outlines, trim thin bits sticking out, and keep only the biggest connected shape."""
    filled = ndimage.binary_fill_holes(mask)
    # "opening" with a round 5×5 brush removes stray strokes and nubs narrower than the brush,
    # which hand drawings have and real bean outlines don't
    disk = np.hypot(*np.mgrid[-2:3, -2:3]) <= 2.2
    opened = ndimage.binary_opening(filled, structure=disk)
    if opened.sum() >= 4:
        filled = opened
    labels, n = ndimage.label(filled)
    if n == 0:
        return filled
    sizes = ndimage.sum(filled, labels, range(1, n + 1))
    return labels == (np.argmax(sizes) + 1)


def measure_shape(mask: np.ndarray) -> dict | None:
    """The 16 dataset measurements for a drawn shape, or None if there isn't enough to measure."""
    mask = clean(mask)
    if mask.sum() < 4:
        return None

    # scale up to photo pixels and smooth away the blocky square edges
    big = np.kron(mask, np.ones((CELL, CELL))).astype(float)
    big = np.pad(big, CELL)
    smooth = ndimage.gaussian_filter(big, sigma=CELL * 1.25) >= 0.5
    regions = measure.regionprops(smooth.astype(np.uint8))
    if not regions:          # too small to survive smoothing
        return None
    props = max(regions, key=lambda p: p.area)

    A = float(props.area)
    P = float(props.perimeter)
    L = float(props.axis_major_length)
    l = max(float(props.axis_minor_length), 1.0)
    Ed = float(props.equivalent_diameter_area)
    return {
        "Area": A,
        "Perimeter": P,
        "MajorAxisLength": L,
        "MinorAxisLength": l,
        "AspectRation": L / l,
        "Eccentricity": float(props.eccentricity),
        "ConvexArea": float(props.area_convex),
        "EquivDiameter": Ed,
        "Extent": float(props.extent),
        "Solidity": float(props.solidity),
        "roundness": 4 * np.pi * A / P ** 2,
        "Compactness": Ed / L,
        "ShapeFactor1": L / A,
        "ShapeFactor2": A / L ** 3,
        "ShapeFactor3": 4 * A / (np.pi * L ** 2),
        "ShapeFactor4": A / (np.pi * (L / 2) * (l / 2)),
    }


# ----------------------------------------------------------------------------- drawing pad

_HTML = """
<div class="pad">
  <div class="tools">
    <button data-tool="draw" class="on">✏️ Draw</button>
    <button data-tool="erase">🧽 Erase</button>
    <label>Brush
      <select class="brush">
        <option value="0">1 square</option>
        <option value="1" selected>3 × 3</option>
        <option value="2">5 × 5</option>
      </select>
    </label>
    <button class="clear">🗑️ Clear</button>
  </div>
  <canvas></canvas>
</div>
"""

_CSS = """
.pad { font-family: var(--st-font, sans-serif); font-size: 14px; }
.tools { display: flex; flex-wrap: wrap; gap: 8px; align-items: center; margin-bottom: 8px; }
.tools button, .tools select {
  font: inherit; padding: 4px 10px; border-radius: 8px; cursor: pointer;
  border: 1px solid #c9c2b4; background: #fffdf8; color: #3d3226;
}
.tools button.on { background: #704e2a; color: #fff; border-color: #704e2a; }
canvas {
  display: block; width: 100%; max-width: 768px; height: auto; touch-action: none;
  border: 1px solid #d8d0c0; border-radius: 6px; cursor: crosshair; image-rendering: pixelated;
}
"""

_JS = """
export default function (component) {
  const { data, parentElement, setStateValue } = component;
  const COLS = data.cols, ROWS = data.rows, PX = 12;
  const C = {
    bg: '#f6f3ec', bgAlt: '#eeeae1', grid: 'rgba(0,0,0,0.035)',
    fill: '#ecdbba', outline: '#704e2a', guide: 'rgba(42,157,143,0.55)'
  };

  let pad = parentElement.__beanPad;
  if (!pad) {
    const canvas = parentElement.querySelector('canvas');
    canvas.width = COLS * PX; canvas.height = ROWS * PX;
    pad = parentElement.__beanPad = {
      canvas, ctx: canvas.getContext('2d'), cells: new Uint8Array(COLS * ROWS),
      tool: 'draw', brush: 1, drawing: false, loadToken: null, template: null,
    };

    const send = () => setStateValue('cells', Array.from(pad.cells).join(''));
    const cellAt = (e) => {
      const r = canvas.getBoundingClientRect();
      return [Math.floor((e.clientX - r.left) / r.width * COLS),
              Math.floor((e.clientY - r.top) / r.height * ROWS)];
    };
    const paint = (e) => {
      const [cx, cy] = cellAt(e), b = pad.brush, v = pad.tool === 'draw' ? 1 : 0;
      for (let y = cy - b; y <= cy + b; y++)
        for (let x = cx - b; x <= cx + b; x++)
          if (x >= 0 && y >= 0 && x < COLS && y < ROWS) pad.cells[y * COLS + x] = v;
      pad.redraw();
    };
    canvas.addEventListener('pointerdown', (e) => {
      pad.drawing = true; canvas.setPointerCapture(e.pointerId); paint(e);
    });
    canvas.addEventListener('pointermove', (e) => { if (pad.drawing) paint(e); });
    const stop = () => { if (pad.drawing) { pad.drawing = false; send(); } };
    canvas.addEventListener('pointerup', stop);
    canvas.addEventListener('pointercancel', stop);

    parentElement.querySelectorAll('[data-tool]').forEach((btn) => {
      btn.addEventListener('click', () => {
        pad.tool = btn.dataset.tool;
        parentElement.querySelectorAll('[data-tool]').forEach((b) => b.classList.toggle('on', b === btn));
      });
    });
    parentElement.querySelector('.brush').addEventListener('change', (e) => { pad.brush = +e.target.value; });
    parentElement.querySelector('.clear').addEventListener('click', () => { pad.cells.fill(0); pad.redraw(); send(); });

    pad.redraw = () => {
      const { ctx, cells } = pad;
      for (let y = 0; y < ROWS; y++)
        for (let x = 0; x < COLS; x++) {
          const on = cells[y * COLS + x];
          let color = (x + y) % 2 ? C.bgAlt : C.bg;
          if (on) {
            const edge = [[1,0],[-1,0],[0,1],[0,-1]].some(([dx, dy]) => {
              const nx = x + dx, ny = y + dy;
              return nx < 0 || ny < 0 || nx >= COLS || ny >= ROWS || !cells[ny * COLS + nx];
            });
            color = edge ? C.outline : C.fill;
          }
          ctx.fillStyle = color; ctx.fillRect(x * PX, y * PX, PX, PX);
          if (!on && pad.template && pad.template[y * COLS + x] === '1') {
            ctx.fillStyle = C.guide; ctx.fillRect(x * PX + 4, y * PX + 4, PX - 8, PX - 8);
          }
        }
      ctx.strokeStyle = C.grid; ctx.lineWidth = 1;
      for (let x = 0; x <= COLS; x++) { ctx.beginPath(); ctx.moveTo(x * PX + .5, 0); ctx.lineTo(x * PX + .5, ROWS * PX); ctx.stroke(); }
      for (let y = 0; y <= ROWS; y++) { ctx.beginPath(); ctx.moveTo(0, y * PX + .5); ctx.lineTo(COLS * PX, y * PX + .5); ctx.stroke(); }
    };
  }

  // a new load token from Python replaces the drawing (start from a shape, or restore after a remount)
  if (data.load && data.load.token !== pad.loadToken) {
    pad.loadToken = data.load.token;
    const s = data.load.cells || '';
    for (let i = 0; i < pad.cells.length; i++) pad.cells[i] = s[i] === '1' ? 1 : 0;
    if (data.load.send) setStateValue('cells', Array.from(pad.cells).join(''));
  }
  pad.template = data.template || null;
  pad.redraw();
}
"""

_pad = st.components.v2.component("bean_drawing_pad", html=_HTML, css=_CSS, js=_JS)


def drawing_pad(key, template=None, load=None):
    """Show the drawing pad and return the drawn grid as a '0'/'1' string ('' before any drawing).

    template: optional '0'/'1' string drawn as faint guide dots.
    load: optional {"token": ..., "cells": str, "send": bool} that replaces the drawing
          whenever its token changes.
    """
    result = _pad(
        key=key,
        data={"cols": COLS, "rows": ROWS, "template": template, "load": load},
        default={"cells": ""},
        on_cells_change=lambda: None,
    )
    return result.cells or ""
