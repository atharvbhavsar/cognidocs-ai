from html.parser import HTMLParser
class MyParser(HTMLParser):
    def __init__(self):
        super().__init__()
        self.depth = 0
    def handle_starttag(self, tag, attrs):
        if tag in ['area', 'base', 'br', 'col', 'embed', 'hr', 'img', 'input', 'link', 'meta', 'param', 'source', 'track', 'wbr']: return
        cls = dict(attrs).get('class', '')
        id_ = dict(attrs).get('id', '')
        if tag in ['aside', 'main', 'div'] and (cls or id_):
            if cls.startswith('app-container') or tag in ['aside', 'main'] or 'view' in cls or 'recent' in cls:
                print('  ' * self.depth + f'<{tag} class="{cls}" id="{id_}"> (Line {self.getpos()[0]})')
        self.depth += 1
    def handle_endtag(self, tag):
        if tag in ['area', 'base', 'br', 'col', 'embed', 'hr', 'img', 'input', 'link', 'meta', 'param', 'source', 'track', 'wbr']: return
        self.depth -= 1
        if tag in ['aside', 'main'] or (tag == 'div' and self.depth < 5):
            print('  ' * self.depth + f'</{tag}> (Line {self.getpos()[0]})')

parser = MyParser()
parser.feed(open('d:/edi2_final/document-edi2/frontend/index.html', 'r', encoding='utf-8').read())
