#!/usr/bin/env python3
"""ED compiler vs other packages: a short white deck with native charts (python-pptx).  Numbers from
research/ed-compiler-benchmarks/BENCHMARK.md and the source files cited in the speaker notes."""
import sys, os
from pptx import Presentation
from pptx.util import Inches, Pt, Emu
from pptx.dml.color import RGBColor
from pptx.chart.data import CategoryChartData
from pptx.enum.chart import XL_CHART_TYPE, XL_LEGEND_POSITION, XL_LABEL_POSITION, XL_MARKER_STYLE, XL_TICK_LABEL_POSITION
from pptx.enum.chart import XL_AXIS_CROSSES
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.enum.dml import MSO_LINE
from pptx.oxml.ns import qn
from lxml import etree

OUT = sys.argv[1] if len(sys.argv) > 1 else 'deck.pptx'
HERE = os.path.dirname(os.path.abspath(__file__))
OURS = RGBColor(0x1F, 0x6F, 0x8B); OTHER = RGBColor(0xA0, 0xA7, 0xB4); ACC = RGBColor(0xE0, 0x7A, 0x2F)
DARK = RGBColor(0x1F, 0x29, 0x37); MUTED = RGBColor(0x4B, 0x55, 0x63); GRID = RGBColor(0xE5, 0xE7, 0xEB); LIGHT = RGBColor(0x9C, 0xC3, 0xD3)
ACC_LIGHT = RGBColor(0xF2, 0xC2, 0x9B)
FONT = 'Calibri'

prs = Presentation(); prs.slide_width = Inches(13.333); prs.slide_height = Inches(7.5)
BLANK = prs.slide_layouts[6]


def text(slide, x, y, w, h, runs, size=18, color=DARK, bold=False, align=PP_ALIGN.LEFT, anchor=MSO_ANCHOR.TOP):
    tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h)); tf = tb.text_frame; tf.word_wrap = True
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0; tf.vertical_anchor = anchor
    lines = runs if isinstance(runs, list) else [runs]
    for i, line in enumerate(lines):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph(); p.alignment = align
        parts = line if isinstance(line, tuple) else ((line, {}),)
        for t, o in parts:
            r = p.add_run(); r.text = t; f = r.font; f.name = FONT; f.size = Pt(o.get('size', size)); f.bold = o.get('bold', bold)
            f.color.rgb = o.get('color', color); f.italic = o.get('italic', False)
        if i: p.space_before = Pt(6)
    return tb


def slide(title, note, explain=None):
    s = prs.slides.add_slide(BLANK)
    text(s, 0.6, 0.42, 12.1, 0.7, title, size=30, bold=True)
    if explain:
        text(s, 0.6, 1.12, 12.1, 0.5, explain, size=17, color=MUTED)
    s.notes_slide.notes_text_frame.text = note
    return s


def style_axis_text(axis, size=13):
    axis.tick_labels.font.size = Pt(size); axis.tick_labels.font.name = FONT; axis.tick_labels.font.color.rgb = MUTED
    axis.format.line.color.rgb = GRID


def log_axis(axis, lo=None, hi=None):
    sc = axis._element.find(qn('c:scaling'))
    lb = etree.SubElement(sc, qn('c:logBase')); lb.set('val', '10'); sc.remove(lb); sc.insert(0, lb)
    if lo is not None: axis.minimum_scale = lo
    if hi is not None: axis.maximum_scale = hi


def value_axis_at_max_category(ch):
    """With reversed categories the value axis would sit at the top; c:crosses=max on c:valAx puts it back at the bottom.
    (python-pptx has no setter for this: CategoryAxis.crosses does not exist.)"""
    va = ch.value_axis._element
    for t in ('c:crosses', 'c:crossesAt'):
        for e in va.findall(qn(t)): va.remove(e)
    e = etree.SubElement(va, qn('c:crosses')); e.set('val', 'max'); va.remove(e)
    va.insert(list(va).index(va.find(qn('c:crossAx'))) + 1, e)


def bars(s, x, y, w, h, cats, series, fmt, horizontal=True, log=True, lo=None, hi=None, legend=True, point_colors=None,
         label_size=13, gap=55, overlap=-8, stacked=False, axis_title=None, axis=True):
    cd = CategoryChartData(); cd.categories = cats
    for name, vals, _ in series:
        cd.add_series(name, vals)
    kind = (XL_CHART_TYPE.BAR_STACKED if stacked else XL_CHART_TYPE.BAR_CLUSTERED) if horizontal else \
           (XL_CHART_TYPE.COLUMN_STACKED if stacked else XL_CHART_TYPE.COLUMN_CLUSTERED)
    gf = s.shapes.add_chart(kind, Inches(x), Inches(y), Inches(w), Inches(h), cd); ch = gf.chart
    ch.font.name = FONT; ch.font.size = Pt(13); ch.font.color.rgb = MUTED
    plot = ch.plots[0]; plot.gap_width = gap
    if not stacked: plot.overlap = overlap
    for (name, vals, col), ser in zip(series, plot.series):
        ser.format.fill.solid(); ser.format.fill.fore_color.rgb = col; ser.format.line.fill.background()
        ser.invert_if_negative = False
        dl = ser.data_labels; dl.show_value = True; dl.number_format = fmt; dl.number_format_is_linked = False
        dl.font.size = Pt(label_size); dl.font.name = FONT
        dl.font.color.rgb = RGBColor(0xFF, 0xFF, 0xFF) if stacked else DARK
        dl.position = XL_LABEL_POSITION.CENTER if stacked else XL_LABEL_POSITION.OUTSIDE_END
    if point_colors:
        ser = plot.series[0]
        for i, col in enumerate(point_colors):
            pt = ser.points[i]; pt.format.fill.solid(); pt.format.fill.fore_color.rgb = col
    ch.has_title = False                                   # PowerPoint titles a one-series chart with the series name otherwise
    va = ch.value_axis; ca = ch.category_axis
    style_axis_text(va); style_axis_text(ca, 15)
    va.has_major_gridlines = axis
    if axis: va.major_gridlines.format.line.color.rgb = GRID
    else: va.visible = False                                # small multiples: the data labels carry the numbers
    va.tick_labels.number_format = 'General'; va.tick_labels.number_format_is_linked = False
    if log: log_axis(va, lo, hi)
    else:
        if lo is not None: va.minimum_scale = lo
        if hi is not None: va.maximum_scale = hi
    va.crosses = XL_AXIS_CROSSES.MINIMUM                   # bars start at the axis minimum (on a log axis the default base is 1)
    if horizontal:
        ca.reverse_order = True
        value_axis_at_max_category(ch)                     # keeps the value axis at the bottom with reversed categories
    if axis_title:
        va.has_title = True; va.axis_title.text_frame.text = axis_title
        r = va.axis_title.text_frame.paragraphs[0].runs[0]; r.font.size = Pt(13); r.font.name = FONT; r.font.color.rgb = MUTED; r.font.bold = False
    ch.has_legend = legend and len(series) > 1
    if ch.has_legend:
        ch.legend.position = XL_LEGEND_POSITION.TOP; ch.legend.include_in_layout = False
        ch.legend.font.size = Pt(14); ch.legend.font.name = FONT; ch.legend.font.color.rgb = DARK
    return ch


def lines(s, x, y, w, h, cats, series, log=True, lo=None, hi=None, axis_title=None, cat_title=None, legend=True, fmt=None):
    cd = CategoryChartData(); cd.categories = cats
    for name, vals, *_ in series:
        cd.add_series(name, vals)
    gf = s.shapes.add_chart(XL_CHART_TYPE.LINE_MARKERS, Inches(x), Inches(y), Inches(w), Inches(h), cd); ch = gf.chart
    ch.font.name = FONT; ch.font.size = Pt(13); ch.font.color.rgb = MUTED
    ch.has_title = False
    for spec, ser in zip(series, ch.plots[0].series):
        name, vals, col = spec[:3]; dash = spec[3] if len(spec) > 3 else False
        ser.format.line.color.rgb = col; ser.format.line.width = Pt(3); ser.smooth = False
        if dash:
            ser.format.line.dash_style = MSO_LINE.DASH; ser.marker.style = XL_MARKER_STYLE.NONE
        else:
            ser.marker.style = XL_MARKER_STYLE.CIRCLE; ser.marker.size = 9
            ser.marker.format.fill.solid(); ser.marker.format.fill.fore_color.rgb = col; ser.marker.format.line.color.rgb = col
        if fmt and not dash:
            dl = ser.data_labels; dl.show_value = True; dl.number_format = fmt; dl.number_format_is_linked = False
            dl.font.size = Pt(13); dl.font.name = FONT; dl.font.color.rgb = DARK; dl.position = XL_LABEL_POSITION.ABOVE
    va = ch.value_axis; ca = ch.category_axis
    style_axis_text(va); style_axis_text(ca, 14)
    va.has_major_gridlines = True; va.major_gridlines.format.line.color.rgb = GRID
    va.tick_labels.number_format = 'General'; va.tick_labels.number_format_is_linked = False
    if log: log_axis(va, lo, hi)
    else:
        if lo is not None: va.minimum_scale = lo
        if hi is not None: va.maximum_scale = hi
    for ax, t in ((va, axis_title), (ca, cat_title)):
        if t:
            ax.has_title = True; ax.axis_title.text_frame.text = t
            r = ax.axis_title.text_frame.paragraphs[0].runs[0]; r.font.size = Pt(14); r.font.name = FONT; r.font.color.rgb = MUTED; r.font.bold = False
    ch.has_legend = legend and len(series) > 1
    if ch.has_legend:
        ch.legend.position = XL_LEGEND_POSITION.TOP; ch.legend.include_in_layout = False
        ch.legend.font.size = Pt(14); ch.legend.font.name = FONT; ch.legend.font.color.rgb = DARK
    return ch


def range_bars(s, x, y, w, h, cats, lows, highs, labels, col, light, head, axis_title, lo=1, hi=10000, log=True):
    """Horizontal log bars from 1: solid up to the low value, light up to the high value (two series, overlap 100),
    one custom label per row at the outer end."""
    text(s, x, y, w, 0.45, head, size=20, bold=True, color=col)
    cd = CategoryChartData(); cd.categories = cats
    cd.add_series('high', highs); cd.add_series('low', lows)
    gf = s.shapes.add_chart(XL_CHART_TYPE.BAR_CLUSTERED, Inches(x), Inches(y + 0.5), Inches(w), Inches(h - 0.5), cd); ch = gf.chart
    ch.font.name = FONT; ch.font.size = Pt(13); ch.font.color.rgb = MUTED
    ch.has_title = False; ch.has_legend = False
    plot = ch.plots[0]; plot.gap_width = 70; plot.overlap = 100
    for ser, c in zip(plot.series, (light, col)):
        ser.format.fill.solid(); ser.format.fill.fore_color.rgb = c; ser.format.line.fill.background(); ser.invert_if_negative = False
    for i, lab in enumerate(labels):
        dl = plot.series[0].points[i].data_label
        dl.position = XL_LABEL_POSITION.OUTSIDE_END
        tf = dl.text_frame; tf.text = lab
        r = tf.paragraphs[0].runs[0]; r.font.size = Pt(17); r.font.bold = True; r.font.name = FONT; r.font.color.rgb = DARK
    va = ch.value_axis; ca = ch.category_axis
    style_axis_text(va); style_axis_text(ca, 15)
    va.has_major_gridlines = True; va.major_gridlines.format.line.color.rgb = GRID
    va.tick_labels.number_format = 'General'; va.tick_labels.number_format_is_linked = False
    if log: log_axis(va, lo, hi)
    else: va.minimum_scale = lo; va.maximum_scale = hi
    va.crosses = XL_AXIS_CROSSES.MINIMUM
    ca.reverse_order = True; value_axis_at_max_category(ch)
    va.has_title = True; va.axis_title.text_frame.text = axis_title
    r = va.axis_title.text_frame.paragraphs[0].runs[0]; r.font.size = Pt(13); r.font.name = FONT; r.font.color.rgb = MUTED; r.font.bold = False
    return ch


def stat(s, x, y, w, big, small, color=OURS):
    text(s, x, y, w, 0.9, big, size=44, bold=True, color=color)
    text(s, x, y + 0.85, w, 0.6, small, size=15, color=MUTED)


def caption(s, t):
    text(s, 0.6, 6.85, 12.1, 0.35, t, size=12, color=MUTED)


