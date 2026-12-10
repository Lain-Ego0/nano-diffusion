"""一键渲染最终报告：Markdown -> docx -> Word 更新目录域 -> PDF。

依赖：python-docx（项目 venv）+ Microsoft Word（COM）。
用法: powershell -ExecutionPolicy Bypass -File scripts/finalize_report.ps1
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DOCX = ROOT / "report" / "实验报告.docx"
PDF = ROOT / "report" / "实验报告.pdf"
PS1 = ROOT / "scripts" / "_word_update_toc.ps1"

WORD_SCRIPT = r"""
param([string]$Docx, [string]$Pdf)
$ErrorActionPreference = 'Stop'
$word = New-Object -ComObject Word.Application
$word.Visible = $false
$word.DisplayAlerts = 0
try {
    $doc = $word.Documents.Open($Docx, $false, $false)
    Start-Sleep -Seconds 1
    $doc.Fields.Update() | Out-Null
    if ($doc.TablesOfContents.Count -gt 0) { $doc.TablesOfContents.Item(1).Update() | Out-Null }
    $doc.Repaginate()
    $doc.Save()
    $pages = $doc.ComputeStatistics(2)
    $doc.ExportAsFixedFormat($Pdf, 17)   # 17 = wdExportFormatPDF
    $doc.Close($false)
    Write-Output "OK pages=$pages"
} finally {
    $word.Quit()
    [System.Runtime.InteropServices.Marshal]::ReleaseComObject($word) | Out-Null
}
"""


def main():
    print("[finalize] 1/3 由 Markdown 生成 docx ...")
    subprocess.run([sys.executable, str(ROOT / "scripts" / "build_report.py")], check=True, cwd=ROOT)

    print("[finalize] 2/3 用 Word 更新目录域并导出 PDF ...")
    PS1.write_text(WORD_SCRIPT, encoding="utf-8")
    cmd = [
        "powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", str(PS1),
        "-Docx", str(DOCX), "-Pdf", str(PDF),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    print(proc.stdout.strip())
    if proc.returncode != 0:
        print(proc.stderr[-2000:])
        print("[finalize] Word 更新失败（docx 仍可用，可在 Word 中手动更新目录）")
    if DOCX.exists():
        print(f"[finalize] docx: {DOCX}  {DOCX.stat().st_size/1e6:.2f} MB")
    if PDF.exists():
        print(f"[finalize] pdf : {PDF}  {PDF.stat().st_size/1e6:.2f} MB")
    PS1.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
