"""Draw the BAT workflow with editable shapes on the supplied PowerPoint layout."""
from pathlib import Path

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.dml import MSO_LINE_DASH_STYLE
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Pt

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "manuscripts/is/figures"


def template_slide(index, width, height):
    template = next((Path.home() / "Desktop").rglob("*20260627.pptx"))
    deck = Presentation(template)
    slide = deck.slides[index - 1]
    for i, slide_id in reversed(list(enumerate(deck.slides._sldIdLst))):
        if i != index - 1:
            deck.part.drop_rel(slide_id.rId)
            deck.slides._sldIdLst.remove(slide_id)
    for shape in list(slide.shapes):
        shape._element.getparent().remove(shape._element)
    slide._element.set("showMasterSp", "0")
    slide.background.fill.solid()
    slide.background.fill.fore_color.rgb = RGBColor(255, 255, 255)
    deck.slide_width, deck.slide_height = Pt(width), Pt(height)
    deck.core_properties.title = "Benchmark adequacy test"
    deck.core_properties.author = ""
    return deck, slide


def box(slide, x, y, w, h, fill, border, text="", size=19, bold=False, dashed=False):
    shape = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Pt(x), Pt(y), Pt(w), Pt(h))
    shape.adjustments[0] = .11
    shape.fill.solid()
    shape.fill.fore_color.rgb = RGBColor.from_string(fill)
    shape.line.color.rgb = RGBColor.from_string(border)
    shape.line.width = Pt(1.2)
    if dashed:
        shape.line.dash_style = MSO_LINE_DASH_STYLE.DASH
    if text:
        label(shape.text_frame, text, size, bold)
    return shape


def label(frame, text, size, bold=False):
    frame.clear()
    frame.word_wrap = False
    frame.margin_left = frame.margin_right = frame.margin_top = frame.margin_bottom = Pt(0)
    frame.vertical_anchor = MSO_ANCHOR.MIDDLE
    for j, line in enumerate(text.split("\n")):
        p = frame.add_paragraph() if j else frame.paragraphs[0]
        if "πplan" in line:
            before, after = line.split("πplan", 1)
            p.add_run().text = before + "π"
            subscript = p.add_run()
            subscript.text = "plan"
            subscript._r.get_or_add_rPr().set("baseline", "-25000")
            if after:
                p.add_run().text = after
        else:
            p.text = line
        p.alignment = PP_ALIGN.CENTER
        p.font.name = "Times New Roman"
        p.font.size = Pt(size)
        p.font.bold = bold
        p.font.color.rgb = RGBColor.from_string("182530")
        p.space_after = p.space_before = Pt(0)


def phase(slide, x, w, title, colors, cards):
    fill, border = colors
    box(slide, x, 5, w, 209, fill, border, dashed=True)
    title_box = slide.shapes.add_textbox(Pt(x), Pt(12), Pt(w), Pt(27))
    label(title_box.text_frame, title, 20, True)
    card_h = 72 if len(cards) == 2 else 48
    gap = 10 if len(cards) == 2 else 5
    for i, card in enumerate(cards):
        box(slide, x + 7, 45 + i * (card_h + gap), w - 14, card_h,
            "FFFFFF", border, card, size=16)


def main():
    deck, slide = template_slide(5, 760, 220)
    phase(slide, 5, 183, "Calibrate detectors", ("9DC3E6", "006CBE"),
          ["Structure-aware A\nMarginal reference M", "Common budget ρ\nCheck realised rates"])
    phase(slide, 213, 179, "Match windows", ("F8CBAD", "C25205"),
          ["m labelled segments\nn benign windows", "Match length\nGuard band G ≥ W"])
    phase(slide, 417, 120, "Count hits", ("FFE699", "BE8E00"),
          ["A alarms\nM misses", "X in labelled\nK in benign"])
    phase(slide, 562, 193, "Report evidence", ("C5E0B4", "638F46"),
          ["Fisher exact test\n(X, m − X; K, n − K)",
           "Gain Δ and its interval\nThree-way verdict",
           "Power at πplan\nPower at observed (m, n)"])
    for x in (192, 396, 541):
        arrow = slide.shapes.add_shape(MSO_SHAPE.RIGHT_ARROW, Pt(x), Pt(102), Pt(18), Pt(13))
        arrow.fill.solid()
        arrow.fill.fore_color.rgb = RGBColor.from_string("666666")
        arrow.line.fill.background()
    deck.save(OUT / "fig_bat_framework.pptx")


if __name__ == "__main__":
    main()
