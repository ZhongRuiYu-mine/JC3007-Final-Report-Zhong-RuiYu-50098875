"""Pointer discipline for report.tex: does every pointer survive a check?

Two failures a careful reader can find in a report whose sentences all end with a
pointer:

  P1  a number in the prose that is not in the table or figure it is cited to, so
      the reader has to trust the sentence rather than verify it;
  P2  a section pointer that points at the section it stands in, which is vacuous.

The script reads the prose region, tracks the enclosing section of every sentence,
collects the numbers of the sentence, and looks for them in the float the sentence
cites. Numbers are compared as tokens, so 117.01 does not satisfy a claim of 117.

Usage:
    python check_pointers.py [report.tex]

Exit code 0 means every pointer is verifiable and none is self-referential.
"""
import re
import sys

COMMENT = re.compile(r'(?<!\\)%.*$', re.M)
ENV = r'\\begin\{(table|figure|algorithm)\}(.*?)\\end\{\1\}'
EQ = r'\\begin\{equation\}(.*?)\\end\{equation\}'
NUMBER = re.compile(r'\d+(?:\.\d+)?')
SOURCE = re.compile(r'\\(?:cite[a-z]*|ref|eqref)\*?(?:\[[^\]]*\])*\{([^}]*)\}')
CMD = re.compile(
    r'\\[a-zA-Z@]+\*?(?:\[[^\]]*\])?(?:\{[^{}]*(?:\{[^{}]*\}[^{}]*)*\})?')
SENT_SPLIT = re.compile(r'(?<=[.!?])\s+(?=[A-Z\\"(])')
DECIMALS = [(re.compile(r'(\d)\.(\d)'), r'\1<DOT>\2'),
            (re.compile(r'\b(e\.g|i\.et al|e\.g\.|etc|vs)\.'), r'\1<DOT>')]


def strip_prose_region(tex):
    start = tex.find(r'\begin{abstract}')
    if start < 0:
        start = tex.find(r'\section')
    end = tex.find(r'\bibliographystyle')
    return tex[start:end if end > 0 else len(tex)]


def segments(tex):
    """(section_label, prose text) for every section, floats and equations removed."""
    body = tex
    body = COMMENT.sub('', body)
    floats = re.findall(ENV, body, re.S)
    equations = re.findall(EQ, body, re.S)
    body = re.sub(ENV, '\n\n', body, flags=re.S)
    body = re.sub(EQ, '\n\n', body, flags=re.S)
    # split on section commands, carrying the label that follows the heading
    parts = re.split(r'\\section\*?\{[^}]*\}', body)
    labels = re.findall(r'\\section\*?\{[^}]*\}\s*\\label\{(sec:[^}]*)\}', body)
    out = []
    for i, part in enumerate(parts[1:], 1):
        label = labels[i - 1] if i - 1 < len(labels) else f'sec:anon{i}'
        out.append((label, part))
    return out, floats, equations


def floats_by_label(body):
    """label -> text of the float that carries the label."""
    found = {}
    for m in re.finditer(r'\\label\{(tab:[^}]*|fig:[^}]*)\}', body):
        label = m.group(1)
        start = body.rfind(r'\begin{table}', 0, m.start())
        s2 = body.rfind(r'\begin{figure}', 0, m.start())
        start = max(start, s2)
        end_candidates = [p for p in (body.find(r'\end{table}', m.end()),
                                      body.find(r'\end{figure}', m.end())) if p > 0]
        end = min(end_candidates) if end_candidates else m.end()
        if start >= 0:
            found[label] = body[start:end]
    return found


def sentences(para):
    flat = para
    for pat, rep in [(re.compile(r'(\d)\.(\d)'), r'\1<DOT>\2')]:
        flat = pat.sub(rep, flat)
    return [s.replace('<DOT>', '.').strip()
            for s in SENT_SPLIT.split(flat) if s.strip()]


def item_markup(text):
    """Drop list markup, whose option block would otherwise read as numbers."""
    text = re.sub(r'\\begin\{itemize\}(\[[^\]]*\])?', ' ', text)
    text = re.sub(r'\\end\{itemize\}', ' ', text)
    return text.replace('\\item', ' ')


def plain(sentence):
    s = SOURCE.sub(' ', sentence)
    s = CMD.sub(' ', s)
    s = re.sub(r'\bH[1-9]\b', ' ', s)      # a hypothesis tag is not a measurement
    return ' '.join(s.replace('{', ' ').replace('}', ' ').split())


def main():
    path = sys.argv[1] if len(sys.argv) > 1 else 'report.tex'
    tex = open(path, encoding='utf-8').read()
    body = strip_prose_region(tex)
    segs, _, _ = segments(body)
    floats = floats_by_label(body)

    fails, checked = [], 0
    for label, text in segs:
        for sent in sentences(item_markup(text)):
            refs = re.findall(r'\\ref\{((?:tab|fig|sec):[^}]*)\}', sent)
            if not refs:
                continue
            checked += 1
            nums = NUMBER.findall(plain(sent))
            for ref in refs:
                if ref.startswith('sec:'):
                    if ref == label:
                        fails.append(f'P2 self-pointer {ref}: {plain(sent)[:80]}')
                    continue
                target = floats.get(ref)
                if target is None:
                    fails.append(f'P1 unknown float {ref}: {plain(sent)[:80]}')
                    continue
                have = set(NUMBER.findall(target))
                missing = [n for n in nums if n not in have]
                if missing:
                    fails.append(
                        f'P1 {ref} lacks {missing}: {plain(sent)[:80]}')

    print('=' * 96)
    print(f'POINTER DISCIPLINE for {path}: {checked} sentences carry a pointer')
    print('=' * 96)
    for f in fails:
        print('  FAILED ', f)
    print()
    print(f'RESULT: {len(fails)} failures')
    return 1 if fails else 0


if __name__ == '__main__':
    sys.exit(main())
