"""把 report/实验报告.md 渲染为 Word 文档，并把评估结果填入占位符。

占位符形如 {{FID_FINAL}}，数值来自 outputs/eval/metrics.json、训练日志与 run_config.json。
支持 Markdown 子集：标题、段落、粗体/行内代码、表格、图片、代码块、列表、FORMULA 行。
"""

from __future__ import annotations

import csv
import json
import re
import sys
from pathlib import Path

from docx import Document
from docx.enum.section import WD_SECTION
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_BREAK
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor

ROOT = Path(__file__).resolve().parents[1]
REPORT_MD = ROOT / "report" / "实验报告.md"
OUT_DOCX = ROOT / "report" / "实验报告.docx"
EVAL = ROOT / "outputs" / "eval"
RUN = ROOT / "runs" / "cifar10_cond"

BODY_CN = "宋体"
HEAD_CN = "黑体"
BODY_EN = "Times New Roman"
MONO = "Consolas"


# --------------------------------------------------------------------------- #
# 占位符数据
# --------------------------------------------------------------------------- #
def load_metrics():
    p = EVAL / "metrics.json"
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}


def load_run_config():
    p = RUN / "run_config.json"
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}


def load_log():
    p = RUN / "log.csv"
    if not p.exists():
        return []
    return list(csv.DictReader(open(p, encoding="utf-8")))


def markdown_table(headers, rows):
    out = ["| " + " | ".join(headers) + " |", "| " + " | ".join(["---"] * len(headers)) + " |"]
    for r in rows:
        out.append("| " + " | ".join(str(x) for x in r) + " |")
    return "\n".join(out)


def fmt(x, nd=2):
    """数值格式化；缺失/NaN 统一返回占位符「—」，避免报告里出现 None/nan。"""
    if x is None:
        return "—"
    try:
        v = float(x)
    except (TypeError, ValueError):
        return "—"
    if v != v or v in (float("inf"), float("-inf")):
        return "—"
    return f"{v:.{nd}f}"


def pct(x, nd=2):
    if x is None:
        return "—"
    try:
        return f"{float(x) * 100:.{nd}f}%"
    except (TypeError, ValueError):
        return "—"


def build_values():
    m = load_metrics()
    cfg = load_run_config()
    log = load_log()
    args = cfg.get("args", {})

    steps = 0
    if log:
        steps = int(log[-1]["step"])
    if not steps and m.get("ckpt_step"):
        steps = int(m["ckpt_step"])
    final_loss = sum(float(r["loss"]) for r in log[-60:]) / max(1, len(log[-60:])) if log else float("nan")
    train_min = float(log[-1]["elapsed"]) / 60 if log else float("nan")

    fin = m.get("final", {})
    speed = m.get("speed", {})
    ms_per_img = speed.get("ddim_50", {}).get("ms_per_image", float("nan"))
    ddpm_sec = speed.get("ddpm_1000", {}).get("sec", float("nan"))
    ddim_sec = speed.get("ddim_50", {}).get("sec", float("nan"))
    speedup = ddpm_sec / ddim_sec if ddim_sec else float("nan")

    values = {
        "TRAIN_STEPS": f"{steps:,}",
        "TRAIN_EPOCHS": f"{steps * args.get('batch_size', 128) / 50000:.1f}",
        "TRAIN_TIME_MIN": fmt(train_min, 1),
        "FINAL_LOSS": fmt(final_loss, 4),
        "PARAMS_M": fmt(cfg.get("num_params", 0) / 1e6, 2),
        "N_FID": f"{fin['n']:,}" if fin.get("n") else "—",
        "FID_FINAL": fmt(fin.get("fid"), 2),
        "ACC_FINAL": pct(fin.get("cond_acc")),
        "CONF_FINAL": fmt(fin.get("mean_confidence"), 3),
        "MS_PER_IMG": fmt(ms_per_img, 1),
        "CLF_ACC": fmt(m.get("clf_test_acc") * 100 if m.get("clf_test_acc") is not None else None, 2),
        "FID_UNCOND": fmt(m.get("uncond", {}).get("fid"), 2),
        "KL_UNCOND": fmt(m.get("uncond", {}).get("kl_to_uniform"), 3),
        "SPEEDUP": fmt(speedup, 1),
        "GPU": cfg.get("device", "NVIDIA GeForce RTX 4070 Ti SUPER"),
        "TORCH": cfg.get("torch", "2.9.1+cu126"),
        "TORCHVISION": "0.24.1+cu126",
        "CUDNN": "9.10.2",
        "LOG_TAIL": "\n".join(
            f"step {r['step']:>6}  loss {float(r['loss']):.4f}  lr {float(r['lr']):.2e}  "
            f"elapsed {float(r['elapsed'])/60:.1f} min" for r in log[-8:]
        ),
    }

    # ---- 表格 ----
    if fin:
        rows = []
        dv = m.get("ddpm_vs_ddim", {})
        if "ddpm" in dv:
            rows.append(["DDPM 1000 步, w=2", dv["ddpm"]["n"], fmt(dv["ddpm"]["fid"]),
                         f"{dv['ddpm']['cond_acc']*100:.2f}%", f"{dv['ddpm']['time_sec']:.1f} s"])
        if "ddim" in dv:
            rows.append(["DDIM 50 步, w=2", dv["ddim"]["n"], fmt(dv["ddim"]["fid"]),
                         f"{dv['ddim']['cond_acc']*100:.2f}%", f"{dv['ddim']['time_sec']:.1f} s"])
        rows.append([f"DDIM 50 步, w=2（最终，{fin['n']} 张）", fin["n"], fmt(fin["fid"]),
                     f"{fin['cond_acc']*100:.2f}%", f"{fin['gen_time_sec']:.0f} s"])
        values["TAB_MAIN"] = markdown_table(["配置", "样本数", "FID ↓", "条件准确率 ↑", "生成耗时"], rows)

    if m.get("guidance_sweep"):
        rows = [[fmt(r["guidance"], 1), fmt(r["fid"]), f"{r['cond_acc']*100:.2f}%",
                 fmt(r["mean_confidence"], 3), f"{r['time_sec']:.0f} s"] for r in m["guidance_sweep"]]
        values["TAB_GUIDANCE"] = markdown_table(
            ["CFG 强度 w", "FID ↓", "条件准确率 ↑", "平均置信度", "4000 张耗时"], rows)

    if m.get("ddim_sweep"):
        rows = [[r["steps"], fmt(r["fid"]), f"{r['cond_acc']*100:.2f}%", f"{r['time_sec']:.0f} s"]
                for r in m["ddim_sweep"]]
        values["TAB_DDIM"] = markdown_table(["采样步数", "FID ↓", "条件准确率 ↑", "4000 张耗时"], rows)

    if m.get("ddpm_vs_ddim"):
        dv = m["ddpm_vs_ddim"]
        rows = [[k.upper(), v["steps"], fmt(v["fid"]), f"{v['cond_acc']*100:.2f}%",
                 f"{v['n']} 张：{v['time_sec']:.1f} s", fmt(v["sec_per_image"] * 1000, 1)]
                for k, v in dv.items()]
        values["TAB_DDPM"] = markdown_table(
            ["采样器", "步数", "FID ↓", "条件准确率 ↑", "耗时", "ms/张"], rows)

    if m.get("ckpt_sweep"):
        rows = [[r["step"], fmt(r["fid"]), f"{r['cond_acc']*100:.2f}%", fmt(r["mean_confidence"], 3)]
                for r in m["ckpt_sweep"]]
        values["TAB_CKPT"] = markdown_table(["训练步数", "FID ↓", "条件准确率 ↑", "平均置信度"], rows)

    if speed:
        rows = []
        for k, v in speed.items():
            name = k.replace("ddim_", "DDIM ").replace("ddpm_", "DDPM ").replace("_", " ")
            rel = speed.get("ddpm_1000", {}).get("sec", 0) / v["sec"] if v["sec"] else 0
            rows.append([name, f"{v['sec']:.2f} s", fmt(v["ms_per_image"], 1), f"{rel:.1f}×"])
        values["TAB_SPEED"] = markdown_table(["配置", "256 张耗时", "ms/张", "相对 DDPM 1000 步加速"], rows)

    if fin.get("per_class_acc"):
        CLASSES_ZH = ["飞机", "汽车", "鸟", "猫", "鹿", "狗", "蛙", "马", "船", "卡车"]
        rows = [[f"{i} {CLASSES_ZH[i]}", f"{v*100:.1f}%"] for i, v in enumerate(fin["per_class_acc"].values())]
        values["TAB_PERCLASS"] = markdown_table(["类别", "条件准确率"], rows)

    # 文献对比表
    ours = fin.get("fid")
    rows = [
        ["DDPM (Ho et al., 2020)", "800k", "1000", "3.17", "无条件"],
        ["DDIM (Song et al., 2021)", "800k", "50", "4.16", "无条件，η=0"],
        ["Improved DDPM (Nichol & Dhariwal, 2021)", "800k", "1000", "2.94", "无条件"],
        ["本实验（条件生成，CFG w=2）", f"{steps//1000}k", "50", fmt(ours), "单卡 16GB，条件 FID"],
    ]
    values["TAB_LIT"] = markdown_table(["方法", "训练步数", "采样步数", "FID ↓", "备注"], rows)
    return values


# --------------------------------------------------------------------------- #
# docx 辅助
# --------------------------------------------------------------------------- #
def set_run_font(run, cn=BODY_CN, en=BODY_EN, size=None, bold=None, italic=None, color=None):
    rPr = run._element.get_or_add_rPr()
    rFonts = rPr.find(qn("w:rFonts"))
    if rFonts is None:
        rFonts = OxmlElement("w:rFonts")
        rPr.append(rFonts)
    rFonts.set(qn("w:ascii"), en)
    rFonts.set(qn("w:hAnsi"), en)
    rFonts.set(qn("w:eastAsia"), cn)
    if size is not None:
        run.font.size = Pt(size)
    if bold is not None:
        run.font.bold = bold
    if italic is not None:
        run.font.italic = italic
    if color is not None:
        run.font.color.rgb = RGBColor(*color)


def shade_paragraph(paragraph, hex_color="F2F2F2"):
    pPr = paragraph._p.get_or_add_pPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:val"), "clear")
    shd.set(qn("w:color"), "auto")
    shd.set(qn("w:fill"), hex_color)
    pPr.append(shd)


def shade_cell(cell, hex_color="DCE6F1"):
    tcPr = cell._tc.get_or_add_tcPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:val"), "clear")
    shd.set(qn("w:color"), "auto")
    shd.set(qn("w:fill"), hex_color)
    tcPr.append(shd)


def add_inline(paragraph, text, size=12, base_bold=False):
    """解析 **粗体** 与 `代码`。"""
    tokens = re.split(r"(\*\*.+?\*\*|\*[^*`]+\*|`[^`]+`)", text)
    for tok in tokens:
        if not tok:
            continue
        if tok.startswith("**") and tok.endswith("**"):
            run = paragraph.add_run(tok[2:-2])
            set_run_font(run, size=size, bold=True)
        elif tok.startswith("*") and tok.endswith("*") and len(tok) > 2:
            run = paragraph.add_run(tok[1:-1])
            set_run_font(run, size=size, italic=True)
        elif tok.startswith("`") and tok.endswith("`"):
            run = paragraph.add_run(tok[1:-1])
            set_run_font(run, cn=MONO, en=MONO, size=size - 1.5)
        else:
            run = paragraph.add_run(tok)
            set_run_font(run, size=size, bold=base_bold)


def add_heading(doc, text, level, page_break=False):
    sizes = {1: 18, 2: 15, 3: 13}
    p = doc.add_paragraph(style=f"Heading {min(level, 3)}")
    if page_break:
        # 用段落属性分页，而不是插入「只含分页符的空段落」；
        # 后者在上一页正好排满时会额外顶出一张空白页（v1 报告中第 15/42 页即因此产生）。
        p.paragraph_format.page_break_before = True
    p.paragraph_format.space_before = Pt(16 if level == 1 else 12)
    p.paragraph_format.space_after = Pt(8)
    run = p.add_run(text)
    set_run_font(run, cn=HEAD_CN, en=BODY_EN, size=sizes.get(level, 12), bold=True, color=(0, 0, 0))
    return p


def _text_width(text: str) -> int:
    """粗略估计显示宽度：中文算 2，西文算 1。"""
    return sum(2 if ord(ch) > 127 else 1 for ch in str(text))


def _set_repeat_header(row):
    trPr = row._tr.get_or_add_trPr()
    tblHeader = OxmlElement("w:tblHeader")
    tblHeader.set(qn("w:val"), "true")
    trPr.append(tblHeader)


def _set_cant_split(row):
    trPr = row._tr.get_or_add_trPr()
    cant = OxmlElement("w:cantSplit")
    cant.set(qn("w:val"), "true")
    trPr.append(cant)


def add_table(doc, rows, font_size=9, total_width_cm=15.4):
    n_cols = max(len(r) for r in rows)
    table = doc.add_table(rows=len(rows), cols=n_cols)
    table.style = "Table Grid"
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    table.autofit = False

    # 按内容长度分配列宽（限制每列占比，避免短列过宽/长列被挤成竖排）
    weights = []
    for j in range(n_cols):
        longest = max(_text_width(r[j]) if j < len(r) else 0 for r in rows)
        weights.append(min(max(longest, 4), 46))
    wsum = sum(weights)
    widths = [max(1.2, total_width_cm * w / wsum) for w in weights]

    for j in range(n_cols):
        table.columns[j].width = Cm(widths[j])

    for i, row in enumerate(rows):
        _set_cant_split(table.rows[i])
        for j in range(n_cols):
            cell = table.cell(i, j)
            cell.width = Cm(widths[j])
            text = row[j] if j < len(row) else ""
            cell.text = ""
            p = cell.paragraphs[0]
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            p.paragraph_format.space_before = Pt(1)
            p.paragraph_format.space_after = Pt(1)
            p.paragraph_format.line_spacing = 1.05
            if i == 0:
                run = p.add_run(text)
                set_run_font(run, size=font_size, bold=True)
            else:
                add_inline(p, text, size=font_size)
            if i == 0:
                shade_cell(cell)
    _set_repeat_header(table.rows[0])
    # 表格后留白
    doc.add_paragraph().paragraph_format.space_after = Pt(2)


def add_picture(doc, path: Path, caption: str):
    """插入图片：宽高比过大的图适当缩窄，避免把页面撑出大片空白；
    同时设置「与下段同页」，保证图与图注不会被分页拆开。"""
    try:
        from PIL import Image

        w, h = Image.open(path).size
        aspect = w / h
    except Exception:  # noqa: BLE001
        aspect = 1.5
    width_cm = 11.0 if aspect > 2.6 else (13.0 if aspect > 1.9 else 15.2)
    doc.add_picture(str(path), width=Cm(width_cm))
    pic_para = doc.paragraphs[-1]
    pic_para.alignment = WD_ALIGN_PARAGRAPH.CENTER
    pic_para.paragraph_format.keep_with_next = True
    pic_para.paragraph_format.space_after = Pt(2)
    if caption:
        p = doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.space_after = Pt(10)
        run = p.add_run(caption)
        set_run_font(run, size=10, bold=True)


def add_code_block(doc, code: str):
    max_len = max((len(x) for x in code.split("\n")), default=0)
    fsize = 9 if max_len <= 88 else (8 if max_len <= 100 else 7)
    for line in code.rstrip("\n").split("\n"):
        p = doc.add_paragraph()
        p.paragraph_format.space_before = Pt(0)
        p.paragraph_format.space_after = Pt(0)
        p.paragraph_format.left_indent = Cm(0.4)
        p.paragraph_format.line_spacing = 1.0
        shade_paragraph(p)
        run = p.add_run(line if line else " ")
        set_run_font(run, cn=MONO, en=MONO, size=fsize)
    doc.add_paragraph().paragraph_format.space_after = Pt(2)


FORMULA_TOKEN = re.compile(
    r"(_\{[^}]*\}|\^\{[^}]*\}|_[A-Za-z0-9\u0370-\u03ff]+|\^[A-Za-z0-9\u0370-\u03ff]+)"
)


def add_formula(doc, text):
    """把 _xxx / _{xxx} 渲染为真正的下标，^xxx 渲染为上标，其余保持斜体数学字体。"""
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(6)
    p.paragraph_format.space_after = Pt(6)

    def emit(txt, sub=False, sup=False):
        run = p.add_run(txt)
        set_run_font(run, cn="Cambria Math", en="Cambria Math", size=11.5, italic=True)
        if sub:
            run.font.subscript = True
        if sup:
            run.font.superscript = True

    pos = 0
    for m in FORMULA_TOKEN.finditer(text):
        if m.start() > pos:
            emit(text[pos:m.start()])
        tok = m.group(0)
        if tok.startswith("_"):
            body = tok[2:-1] if tok.startswith("_{") else tok[1:]
            emit(body, sub=True)
        else:
            body = tok[2:-1] if tok.startswith("^{") else tok[1:]
            emit(body, sup=True)
        pos = m.end()
    if pos < len(text):
        emit(text[pos:])


def add_page_number_footer(section):
    footer = section.footer
    p = footer.paragraphs[0]
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = p.add_run()
    for el in ("begin", "instr", "separate", "text", "end"):
        pass
    fld_begin = OxmlElement("w:fldChar")
    fld_begin.set(qn("w:fldCharType"), "begin")
    instr = OxmlElement("w:instrText")
    instr.set(qn("xml:space"), "preserve")
    instr.text = " PAGE "
    fld_sep = OxmlElement("w:fldChar")
    fld_sep.set(qn("w:fldCharType"), "separate")
    t = OxmlElement("w:t")
    t.text = "1"
    fld_end = OxmlElement("w:fldChar")
    fld_end.set(qn("w:fldCharType"), "end")
    run._r.append(fld_begin)
    run._r.append(instr)
    run._r.append(fld_sep)
    run._r.append(t)
    run._r.append(fld_end)
    set_run_font(run, size=9)


def add_toc(doc):
    p = doc.add_paragraph()
    run = p.add_run()
    fld_begin = OxmlElement("w:fldChar")
    fld_begin.set(qn("w:fldCharType"), "begin")
    instr = OxmlElement("w:instrText")
    instr.set(qn("xml:space"), "preserve")
    instr.text = 'TOC \\o "1-2" \\h \\z \\u'
    fld_sep = OxmlElement("w:fldChar")
    fld_sep.set(qn("w:fldCharType"), "separate")
    t = OxmlElement("w:t")
    t.text = "（在 Word 中按 F9 或右键“更新域”生成带页码的目录）"
    fld_end = OxmlElement("w:fldChar")
    fld_end.set(qn("w:fldCharType"), "end")
    run._r.append(fld_begin)
    run._r.append(instr)
    run._r.append(fld_sep)
    run._r.append(t)
    run._r.append(fld_end)
    set_run_font(run, size=10.5)


# --------------------------------------------------------------------------- #
# Markdown 解析主循环
# --------------------------------------------------------------------------- #
CJK_RE = re.compile(r"[\u3400-\u9fff\u3000-\u303f\uff00-\uffef]")


def _join_text(prev: str, nxt: str) -> str:
    """合并 markdown 软换行：中文之间直接相连，英文/数字之间补空格。"""
    if not prev:
        return nxt
    if not nxt:
        return prev
    if CJK_RE.match(prev[-1]) or CJK_RE.match(nxt[0]):
        return prev + nxt
    return prev + " " + nxt


def normalize_markdown(md: str) -> str:
    """把被硬换行打断的段落/列表项合并回一行，避免 docx 中出现大量碎段落。"""
    lines = md.split("\n")
    out = []
    in_code = False
    i = 0
    while i < len(lines):
        line = lines[i]
        stripped = line.strip()
        if stripped.startswith("```"):
            in_code = not in_code
            out.append(line)
            i += 1
            continue
        if in_code:
            out.append(line)
            i += 1
            continue
        if not stripped:
            out.append("")
            i += 1
            continue
        # 收集一个块（直到空行）
        block = []
        while i < len(lines) and lines[i].strip():
            block.append(lines[i].rstrip())
            i += 1
        first = block[0].strip()
        is_special = (
            first.startswith("#")
            or first.startswith("|")
            or first.startswith("![")
            or first.startswith("FORMULA:")
            or first.startswith(">")
            or first.startswith("---")
        )
        if first.startswith(">"):
            parts = [x.strip().lstrip(">").strip() for x in block]
            parts = [x for x in parts if x]
            joined_q = parts[0] if parts else ""
            for q in parts[1:]:
                joined_q = _join_text(joined_q, q)
            if joined_q:
                out.append("> " + joined_q)
            continue
        if is_special:
            out.extend(block)
            continue
        # 合并：以列表/普通段落的第一行为基准，后续非标记行接到上一行
        merged = []
        for ln in block:
            st = ln.strip()
            if merged and not re.match(r"^([-*]|\d+\.)\s+", st):
                merged[-1] = _join_text(merged[-1], st)
            else:
                merged.append(st)
        out.extend(merged)
    return "\n".join(out)


def parse_table_block(lines):
    rows = []
    for line in lines:
        line = line.strip()
        if not line.startswith("|"):
            continue
        cells = [c.strip() for c in line.strip("|").split("|")]
        if all(re.fullmatch(r":?-{2,}:?", c) for c in cells):
            continue
        rows.append(cells)
    return rows


def build_docx(values):
    md = REPORT_MD.read_text(encoding="utf-8")
    md = md.replace("{% raw %}", "").replace("{% endraw %}", "")
    for k, v in values.items():
        md = md.replace("{{" + k + "}}", str(v))
    md = re.sub(r"\{\{[A-Z_]+\}\}", "—", md)  # 未提供的占位符
    md = normalize_markdown(md)

    lines = md.split("\n")
    doc = Document()

    # 页面设置
    sec = doc.sections[0]
    sec.page_width, sec.page_height = Cm(21.0), Cm(29.7)
    sec.top_margin = sec.bottom_margin = Cm(2.5)
    sec.left_margin = sec.right_margin = Cm(2.4)
    add_page_number_footer(sec)

    # 正文样式
    normal = doc.styles["Normal"]
    normal.font.name = BODY_EN
    normal.font.size = Pt(12)
    normal._element.rPr.rFonts.set(qn("w:eastAsia"), BODY_CN)
    normal.paragraph_format.line_spacing = 1.45
    normal.paragraph_format.space_after = Pt(4)
    for name in ("Heading 1", "Heading 2", "Heading 3"):
        st = doc.styles[name]
        st.font.color.rgb = RGBColor(0, 0, 0)
        st.font.name = BODY_EN

    # ---------------- 封面 ----------------
    for _ in range(5):
        doc.add_paragraph()
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = p.add_run("深度学习技术课程实验报告")
    set_run_font(run, cn=HEAD_CN, size=26, bold=True)
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = p.add_run("条件式扩散生成")
    set_run_font(run, cn=HEAD_CN, size=22, bold=True)
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = p.add_run("—— 从零实现 DDPM / DDIM / CFG 的类别条件图像生成 ——")
    set_run_font(run, size=14)
    for _ in range(4):
        doc.add_paragraph()

    info = [
        ("项目代号", "nano-diffusion"),
        ("课程名称", "深度学习技术"),
        ("题目类型", "困难（8 选 1）"),
        ("所选题目", "条件式扩散生成：自行实现扩散模型，依据指定条件生成图片"),
        ("数据集", "CIFAR-10（32×32，10 类，50000 训练 / 10000 测试）"),
        ("模型", "条件 U-Net（22.84M 参数）+ DDPM/DDIM + CFG"),
        ("实验环境", "Windows 11 / RTX 4070 Ti SUPER 16GB / PyTorch 2.9.1+cu126"),
        ("完成日期", "2026 年 12 月"),
    ]
    table = doc.add_table(rows=len(info), cols=2)
    table.style = "Table Grid"
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    for i, (k, v) in enumerate(info):
        for j, text in enumerate((k, v)):
            cell = table.cell(i, j)
            cell.text = ""
            para = cell.paragraphs[0]
            para.alignment = WD_ALIGN_PARAGRAPH.CENTER
            run = para.add_run(text)
            set_run_font(run, cn=HEAD_CN if j == 0 else BODY_CN, size=11, bold=(j == 0))
            if j == 0:
                shade_cell(cell, "DCE6F1")
    # ---------------- 目录 ----------------
    p = doc.add_paragraph()
    p.paragraph_format.page_break_before = True
    run = p.add_run("目  录")
    set_run_font(run, cn=HEAD_CN, size=18, bold=True)
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    add_toc(doc)

    # ---------------- 正文 ----------------
    i = 0
    n = len(lines)
    first_heading = True
    compact = False  # 参考文献等需要紧凑排版的区间
    while i < n:
        line = lines[i].rstrip()
        stripped = line.strip()

        # 代码块
        if stripped.startswith("```"):
            code_lines = []
            i += 1
            while i < n and not lines[i].strip().startswith("```"):
                code_lines.append(lines[i])
                i += 1
            add_code_block(doc, "\n".join(code_lines))
            i += 1
            continue

        # 表格
        if stripped.startswith("|") and i + 1 < n and lines[i + 1].strip().startswith("|"):
            block = []
            while i < n and lines[i].strip().startswith("|"):
                block.append(lines[i])
                i += 1
            rows = parse_table_block(block)
            if rows:
                add_table(doc, rows)
            continue

        # 图片
        img_match = re.match(r"!\[(.*?)\]\((.+?)\)", stripped)
        if img_match:
            alt, path = img_match.group(1), img_match.group(2)
            img_path = Path(path)
            if not img_path.is_absolute():
                img_path = ROOT / path
            if img_path.exists():
                add_picture(doc, img_path, "")
                i += 1
            else:
                print(f"[warn] 图片不存在: {img_path}")
                i += 1
                # 跳过紧随其后的图注，避免出现没有图片的孤立图注
                while i < n and not lines[i].strip():
                    i += 1
                if i < n and lines[i].strip().startswith("**图"):
                    i += 1
            continue

        if stripped.startswith("CENTER_BIG:") or stripped.startswith("CENTER:"):
            big = stripped.startswith("CENTER_BIG:")
            text_c = stripped.split(":", 1)[1].strip()
            p = doc.add_paragraph()
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            p.paragraph_format.space_before = Pt(12 if big else 4)
            p.paragraph_format.space_after = Pt(8 if big else 4)
            if big:
                p.paragraph_format.page_break_before = True  # 目录之后另起一页
            run = p.add_run(text_c)
            set_run_font(run, cn=HEAD_CN if big else BODY_CN, size=22 if big else 13, bold=big)
            i += 1
            continue

        # 图注（以 **图 开头）
        if stripped.startswith("**图"):
            p = doc.add_paragraph()
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            p.paragraph_format.space_after = Pt(10)
            add_inline(p, stripped, size=10)
            for run in p.runs:
                run.font.bold = True
            i += 1
            continue

        # 公式
        if stripped.startswith("FORMULA:"):
            add_formula(doc, stripped[len("FORMULA:"):].strip())
            i += 1
            continue

        # 标题
        if stripped.startswith("#"):
            m = re.match(r"^(#{1,6})\s+(.*)", stripped)
            level = len(m.group(1))
            text = m.group(2).strip()
            need_break = False
            if level == 1:
                compact = text.strip().startswith("参考文献")
                if first_heading or text.strip().startswith("摘要"):
                    first_heading = False
                else:
                    need_break = True
            add_heading(doc, text, level, page_break=need_break)
            i += 1
            continue

        # 分隔线
        if stripped in ("---", "***"):
            i += 1
            continue

        # 引用
        if stripped.startswith(">"):
            p = doc.add_paragraph()
            p.paragraph_format.left_indent = Cm(0.8)
            add_inline(p, stripped.lstrip("> ").strip(), size=10.5)
            for run in p.runs:
                run.font.color.rgb = RGBColor(0x44, 0x44, 0x44)
            i += 1
            continue

        # 列表
        if re.match(r"^[-*]\s+", stripped):
            p = doc.add_paragraph(style="List Bullet")
            p.paragraph_format.left_indent = Cm(0.85)
            p.paragraph_format.line_spacing = 1.45
            p.paragraph_format.space_after = Pt(2)
            add_inline(p, re.sub(r"^[-*]\s+", "", stripped), size=12)
            i += 1
            continue
        m_num = re.match(r"^(\d+)\.\s+(.*)", stripped)
        if m_num:
            # 手动编号，避免 Word 的 List Number 样式跨小节连续编号
            p = doc.add_paragraph()
            p.paragraph_format.left_indent = Cm(0.95 if not compact else 0.8)
            p.paragraph_format.first_line_indent = Cm(-0.55 if not compact else -0.45)
            p.paragraph_format.line_spacing = 1.45 if not compact else 1.18
            p.paragraph_format.space_after = Pt(2 if not compact else 1)
            add_inline(p, m_num.group(1) + ". " + m_num.group(2), size=12 if not compact else 10.5)
            i += 1
            continue

        # 空行
        if not stripped:
            i += 1
            continue

        # 普通段落（首行缩进两字符；参考文献区间不缩进并压缩行距）
        p = doc.add_paragraph()
        if compact:
            p.paragraph_format.line_spacing = 1.18
            p.paragraph_format.space_after = Pt(1)
            add_inline(p, stripped, size=10.5)
        else:
            p.paragraph_format.first_line_indent = Pt(24)
            p.paragraph_format.line_spacing = 1.45
            add_inline(p, stripped, size=12)
        i += 1

    # 让 Word 打开时提示更新域（目录）
    settings = doc.settings.element
    update = OxmlElement("w:updateFields")
    update.set(qn("w:val"), "true")
    settings.append(update)

    OUT_DOCX.parent.mkdir(parents=True, exist_ok=True)
    doc.save(str(OUT_DOCX))
    print(f"[report] 已生成 {OUT_DOCX}")
    print(f"[report] 段落数 {len(doc.paragraphs)}, 表格数 {len(doc.tables)}")


if __name__ == "__main__":
    sys.path.insert(0, str(ROOT))
    build_docx(build_values())
