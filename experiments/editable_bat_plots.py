"""Map the quantitative figure SVGs to native editable PowerPoint elements."""
import argparse
from math import atan2, degrees
from pathlib import Path

import numpy as np
from pptx.dml.color import RGBColor
from pptx.enum.dml import MSO_LINE_DASH_STYLE
from pptx.enum.text import PP_ALIGN
from pptx.util import Pt
from reportlab.graphics.shapes import Group, Path as DrawingPath, String
from svglib.svglib import svg2rlg

from draw_bat_framework import OUT, label, template_slide


def matrix(transform):
    a, b, c, d, e, f = transform
    return np.array([[a, c, e], [b, d, f], [0, 0, 1]])


def points(shape, project):
    coords = iter(np.array(shape.points).reshape(-1, 2))
    steps = []
    current = None
    for op in shape.operators:
        if op in (0, 1):
            current = next(coords)
            steps.append((op, project(*current)))
        elif op == 2:
            a, b, c, end = current, next(coords), next(coords), next(coords)
            for t in np.linspace(0, 1, 9)[1:]:
                u = 1 - t
                steps.append((1, project(*(a * u**3 + 3*b*u*u*t + 3*c*u*t*t + end*t**3))))
            current = end
        elif op == 3:
            steps.append((op, None))
    return steps


def rgb(color, opacity):
    base = np.array([color.red, color.green, color.blue])
    alpha = opacity * color.alpha
    return RGBColor(*map(int, np.rint(255 * (1 - alpha + alpha * base))))


def add_path(slide, shape, project):
    if shape.isClipPath or not shape.operators:
        return
    steps = points(shape, project)
    segments = []
    for op, xy in steps:
        if op == 0:
            segments.append([False, [xy]])
        elif op == 1:
            segments[-1][1].append(xy)
        else:
            segments[-1][0] = True
    first = segments[0][1][0]
    freeform = slide.shapes.build_freeform(*map(Pt, first))
    for i, (closed, chain) in enumerate(segments):
        if i:
            freeform.move_to(*map(Pt, chain[0]))
        if len(chain) > 1:
            freeform.add_line_segments([tuple(map(Pt, xy)) for xy in chain[1:]], close=closed)
    native = freeform.convert_to_shape()
    if shape.fillColor is None:
        native.fill.background()
    else:
        native.fill.solid()
        native.fill.fore_color.rgb = rgb(shape.fillColor, shape.fillOpacity or 1)
    if shape.strokeColor is None:
        native.line.fill.background()
    else:
        native.line.color.rgb = rgb(shape.strokeColor, shape.strokeOpacity or 1)
        native.line.width = Pt(shape.strokeWidth)
        if shape.strokeDashArray:
            native.line.dash_style = MSO_LINE_DASH_STYLE.DASH


def add_text(slide, shape, project):
    x, y = project(shape.x, shape.y)
    end_x, end_y = project(shape.x + 1, shape.y)
    angle = degrees(atan2(end_y - y, end_x - x))
    size = shape.fontSize
    width = max(60, len(shape.text) * size)
    height = 1.3 * size
    anchor = shape.textAnchor
    offset = {"start": width/2, "middle": 0, "end": -width/2}[anchor]
    theta = np.radians(angle)
    cx = x + offset*np.cos(theta) + .30*size*np.sin(theta)
    cy = y + offset*np.sin(theta) - .30*size*np.cos(theta)
    box = slide.shapes.add_textbox(Pt(cx-width/2), Pt(cy-height/2), Pt(width), Pt(height))
    box.rotation = angle % 360
    label(box.text_frame, shape.text, size)
    p = box.text_frame.paragraphs[0]
    p.alignment = {"start": PP_ALIGN.LEFT, "middle": PP_ALIGN.CENTER, "end": PP_ALIGN.RIGHT}[anchor]
    p.font.color.rgb = rgb(shape.fillColor, 1)


def add_elements(slide, height, element, transform):
    if isinstance(element, Group):
        transform = transform @ matrix(element.transform)
        for child in element.contents:
            add_elements(slide, height, child, transform)
        return

    def project(x, y):
        xx, yy, _ = transform @ [x, y, 1]
        return xx, height - yy

    if isinstance(element, DrawingPath):
        add_path(slide, element, project)
    elif isinstance(element, String):
        add_text(slide, element, project)
    else:
        raise TypeError(type(element))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("names", nargs="*", default=["fig1_floors_vs_prevalence", "fig3_positive_control", "fig_joint_power"])
    parser.add_argument("--directory", type=Path, default=OUT)
    args = parser.parse_args()
    for name in args.names:
        drawing = svg2rlg(str(args.directory / f"{name}.svg"))
        deck, slide = template_slide(13, drawing.width, drawing.height)
        add_elements(slide, drawing.height, drawing, np.eye(3))
        deck.save(args.directory / f"{name}.pptx")



if __name__ == "__main__":
    main()
