"""SVG 도형을 차례로 쌓아 그림 하나를 만듭니다. 화면 너비는 1280입니다."""
from html import escape

NAVY = '#142c45'
MUTED = '#536b80'
TEAL = '#087f72'
BLUE = '#245fba'
PURPLE = '#7050b2'
ORANGE = '#b96c1d'
LINE = '#7a8da2'
ARROW = ('<defs><marker id="arrow" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="9" markerHeight="9" '
         f'orient="auto-start-reverse"><path d="M 0 0 L 10 5 L 0 10 z" fill="{LINE}"/></marker></defs>')
COLUMNS = (62, 471, 880)
CARD_WIDTH = 338


class Diagram:
    """제목 세 줄이 있는 그림입니다. finish가 완성된 SVG 글을 돌려줍니다."""

    def __init__(self, height, tag, title, subtitle):
        self.height = height
        self.parts = [
            f'<svg xmlns="http://www.w3.org/2000/svg" width="1280" height="{height}" viewBox="0 0 1280 {height}" '
            'role="img" aria-labelledby="title desc">',
            f'<title id="title">{escape(title)}</title><desc id="desc">{escape(subtitle)}</desc>',
            ARROW,
            '<rect width="1280" height="100%" fill="#f4f7fb"/>',
            '<g font-family="Malgun Gothic, Noto Sans KR, Arial, sans-serif">']
        self.text(48, 37, tag, 15, BLUE, 700, spacing='2')
        self.text(48, 85, title, 33, NAVY, 700)
        self.text(48, 118, subtitle, 18, MUTED)

    def rect(self, x, y, width, height, fill='white', stroke='#dce5ee'):
        self.parts.append(f'<rect x="{x}" y="{y}" width="{width}" height="{height}" rx="18" fill="{fill}" '
                          f'stroke="{stroke}" stroke-width="1.5"/>')

    def text(self, x, y, words, size=20, color=NAVY, weight=400, anchor='start', spacing=None):
        extra = f' letter-spacing="{spacing}"' if spacing else ''
        self.parts.append(f'<text x="{x}" y="{y}" font-size="{size}" fill="{color}" font-weight="{weight}" '
                          f'text-anchor="{anchor}"{extra}>{escape(words)}</text>')

    def path(self, shape, dashed=False):
        """화살표로 끝나는 선입니다."""
        dash = ' stroke-dasharray="7 6"' if dashed else ''
        self.parts.append(f'<path d="{shape}" fill="none" stroke="{LINE}" stroke-width="2.4"{dash} '
                          'marker-end="url(#arrow)"/>')

    def line(self, x1, y1, x2, y2):
        self.path(f'M{x1} {y1} L{x2} {y2}')

    def section(self, y, height, title_y, title, color, tint):
        """옅은 바탕색 상자와 구역 제목입니다."""
        self.rect(40, y, 1200, height, tint, tint)
        self.text(62, title_y, title, 21, color, 700)

    def card(self, x, y, height, title, lines, color):
        self.rect(x, y, CARD_WIDTH, height)
        self.parts.append(f'<rect x="{x}" y="{y + 20}" width="5" height="{height - 40}" rx="2" fill="{color}"/>')
        self.text(x + 22, y + 35, title, 22, color, 700)
        for number, words in enumerate(lines):
            self.text(x + 22, y + 69 + number * 27, words, 18, MUTED)

    def cards(self, y, height, contents, color):
        """카드 세 개를 가로로 놓습니다."""
        for x, (title, lines) in zip(COLUMNS, contents):
            self.card(x, y, height, title, lines, color)

    def arrows(self, y):
        """가로로 놓인 카드 세 개를 화살표로 잇습니다."""
        self.line(410, y, 459, y)
        self.line(819, y, 868, y)

    def finish(self, note):
        self.text(48, self.height - 25, note, 16, MUTED)
        return '\n'.join([*self.parts, '</g>', '</svg>'])
