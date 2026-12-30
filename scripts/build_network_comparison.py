"""Render the comparison Markdown subset as a standalone responsive HTML report."""
from html import escape
from html.parser import HTMLParser
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parents[1]


def inline(value):
    parts = re.split(r'(\*\*.*?\*\*|`[^`]+`|\[[^\]]+\]\([^)]+\))', value)
    output = []
    for part in parts:
        if part.startswith('**') and part.endswith('**'):
            output.append('<strong>' + escape(part[2:-2]) + '</strong>')
        elif part.startswith('`') and part.endswith('`'):
            output.append('<code>' + escape(part[1:-1]) + '</code>')
        elif re.fullmatch(r'\[[^\]]+\]\([^)]+\)', part):
            label, target = re.fullmatch(r'\[([^\]]+)\]\(([^)]+)\)', part).groups()
            output.append(f'<a href="{escape(target, quote=True)}">{escape(label)}</a>')
        else:
            output.append(escape(part))
    return ''.join(output)


def render(source):
    lines = source.splitlines()
    content, sections = [], []
    i = 0
    while i < len(lines):
        line = lines[i].strip()
        if not line:
            i += 1
            continue
        if line.startswith('## '):
            label = line[3:]
            anchor = f's{len(sections) + 1}'
            sections.append((anchor, label))
            content.append(f'<h2 id="{anchor}">{inline(label)}</h2>')
        elif line.startswith('# '):
            content.append('<h1>' + inline(line[2:]) + '</h1>')
        elif line.startswith('|'):
            rows = []
            while i < len(lines) and lines[i].strip().startswith('|'):
                rows.append([c.strip() for c in lines[i].strip().strip('|').split('|')])
                i += 1
            headers = rows[0]
            assert all(re.fullmatch(r':?-+:?', c) for c in rows[1])
            assert all(len(row) == len(headers) for row in rows)
            content.append(f'<div class="table-wrap"><table class="cols{len(headers)}"><thead><tr>')
            content.extend(f'<th scope="col">{inline(c)}</th>' for c in headers)
            content.append('</tr></thead><tbody>')
            for row in rows[2:]:
                content.append('<tr>')
                for j, cell in enumerate(row):
                    label = escape(headers[j], quote=True)
                    tag = 'th' if j == 0 else 'td'
                    scope = ' scope="row"' if j == 0 else ''
                    content.append(f'<{tag}{scope} data-label="{label}">{inline(cell)}</{tag}>')
                content.append('</tr>')
            content.append('</tbody></table></div>')
            continue
        elif line.startswith('- '):
            content.append('<ul>')
            while i < len(lines) and lines[i].startswith('- '):
                content.append('<li>' + inline(lines[i][2:]) + '</li>')
                i += 1
            content.append('</ul>')
            continue
        else:
            paragraph = [line]
            i += 1
            while i < len(lines) and lines[i].strip() and not lines[i].startswith(('#', '|', '- ')):
                paragraph.append(lines[i].strip())
                i += 1
            cls = ' class="verdict"' if line.startswith('**현재 요구사항') else ''
            content.append(f'<p{cls}>' + inline(' '.join(paragraph)) + '</p>')
            continue
        i += 1
    nav = '<nav aria-label="목차">' + ''.join(f'<a href="#{a}">{escape(t)}</a>' for a, t in sections) + '</nav>'
    return nav + '\n'.join(content)


CSS = '''
:root{color-scheme:light;--ink:#202a38;--muted:#566274;--line:#dce3ea;--accent:#185679;--soft:#edf4f8}
*{box-sizing:border-box}body{margin:0;background:#f4f6f8;color:var(--ink);font:15px/1.75 "Noto Sans KR","Malgun Gothic",system-ui,sans-serif}
main{max-width:1220px;min-width:0;margin:auto;padding:40px 28px 72px;overflow-wrap:anywhere}
h1{font-size:30px;line-height:1.4;letter-spacing:-.03em;margin:22px 0 12px}
h2{font-size:22px;border-top:1px solid var(--line);padding-top:24px;margin:44px 0 18px;scroll-margin-top:20px}
p{margin:14px 0}a{color:var(--accent);text-underline-offset:3px}strong{font-weight:700}
nav,.tools{display:flex;gap:10px 20px;flex-wrap:wrap;font-size:13px}nav{margin:20px 0}
.tools{align-items:center;color:var(--muted)}button{font:inherit;color:var(--accent);background:white;border:1px solid var(--line);border-radius:7px;padding:7px 12px;cursor:pointer}
.verdict{background:white;border:1px solid var(--line);border-left:5px solid var(--accent);padding:20px 24px;border-radius:8px;margin:24px 0}
.table-wrap{width:100%;min-width:0;margin:18px 0 24px}
table{width:100%;border-collapse:collapse;table-layout:fixed;background:white;font-size:14px}
th,td{padding:12px 14px;text-align:left;vertical-align:top;border:1px solid var(--line);overflow-wrap:anywhere}
thead th{background:#e3eef5;color:#173f59;font-size:13px}tbody th{font-weight:650;background:#f5f8fa}
tbody tr:nth-child(even) td{background:#fafcfd}
.cols4 th:first-child{width:16%}.cols4 thead th:nth-child(2),.cols4 thead th:nth-child(3){width:25%}
.cols3 th:first-child{width:29%}.cols3 thead th:nth-child(2){width:25%}
li{margin:9px 0}ul{padding-left:22px}code{font-family:monospace;font-size:.92em;background:var(--soft);padding:2px 4px}
footer{margin-top:36px;padding-top:16px;border-top:1px solid var(--line);font-size:12px;color:var(--muted)}
@media screen and (max-width:720px){
 main{padding:22px 14px 44px}h1{font-size:25px}h2{font-size:20px}.verdict{padding:16px}
 table,tbody,tr,th,td{display:block;width:100%!important}thead{position:absolute;width:1px;height:1px;padding:0;overflow:hidden;clip-path:inset(50%)}
 table{border:0;background:none}tbody tr{border:1px solid var(--line);border-radius:8px;margin:14px 0;overflow:hidden;background:white}
 tbody th,tbody td{border:0;padding:12px 14px}tbody td{border-top:1px solid var(--line)}
 tbody td::before{content:attr(data-label);display:block;color:var(--accent);font-size:12px;font-weight:700;margin-bottom:4px}
 tbody th{background:#e3eef5}tbody tr:nth-child(even) td{background:white}
}
@media print{
 @page{size:A4 landscape;margin:12mm}body{background:white;font-size:11px}main{max-width:none;padding:0}
 .tools,nav{display:none}h1{font-size:22px}h2{font-size:17px;break-after:avoid}table{font-size:10px}
 th,td{padding:6px 8px}thead{display:table-header-group}tr{break-inside:avoid}.verdict{padding:12px}
 a{color:inherit}footer{font-size:10px}
}
'''


def main():
    source = ROOT / 'report/NETWORK_COMPARISON.md'
    output = source.with_suffix('.html')
    body = render(source.read_text())
    page = ('<!doctype html>\n<html lang="ko"><head><meta charset="utf-8">'
            '<meta name="viewport" content="width=device-width,initial-scale=1">'
            '<title>p80 · Student KD 네트워크 비교</title><style>' + CSS + '</style></head><body><main>'
            '<div class="tools"><button type="button" onclick="window.print()">인쇄 / PDF 저장</button>'
            '<a href="NETWORK_COMPARISON.md">Markdown 원본</a></div>' + body +
            '<footer>참고 자료 보고값과 현재 프로젝트 측정값을 구분했습니다. '
            '모바일에서는 표의 각 행을 카드로 표시하며, 인쇄 시 가로 표로 출력합니다.</footer>'
            '</main></body></html>\n')
    # Catch mismatched tags before writing the standalone file.
    class Check(HTMLParser):
        def __init__(self):
            super().__init__()
            self.stack = []
        def handle_starttag(self, tag, attrs):
            if tag not in ('meta', 'br', 'img', 'link', 'hr'):
                self.stack.append(tag)
        def handle_endtag(self, tag):
            assert self.stack.pop() == tag
    check = Check()
    check.feed(page)
    assert not check.stack
    output.write_text(page)
    print(f'Created {output.relative_to(ROOT)} ({output.stat().st_size:,} bytes)')


if __name__ == '__main__':
    main()
