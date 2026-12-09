"""Style contract for report.tex: the paragraph register, checked mechanically.

The report is written in a third-person academic register. This script is the
specification of that register, so a later edit cannot quietly undo it. It reads the
same prose region that count_words.py counts (abstract to bibliography, floats
excluded) and checks, paragraph by paragraph:

  R1  no first person (I, we, our, us, my, me)
  R2  every paragraph carries a source: a \\cite*, a \\ref or an \\eqref
  R3  a sentence is a sentence: 6 to 45 words, no clause-joining semicolon, no dash
  R4  no additive filler may open a sentence (Moreover, Additionally, Furthermore,
      Notably, Specifically, Likewise, Meanwhile, Similarly, Also, In addition,
      Overall), and at most BANNED_MAX of them may appear at all
  R5  at most one connective opens a sentence in a paragraph, and connectives open at
      most OPENER_SHARE of the sentences of the document
  R6  no math in prose: every symbol lives in a table or a numbered equation
  R7  no bare pronoun opening ("It ...", "This is ..."), whose referent would be
      ambiguous; a demonstrative with a noun ("This report ...") is allowed
  R8  2 to 8 sentences per paragraph, so an argument is a paragraph and not a line

R9 (brief compliance: word count, required sections) is checked by
count_words.py and verify_report.py.

Usage:
    python style_check.py [report.tex]

Exit code 0 means the register held on every paragraph.
"""
import re
import sys

MIN_WORDS = 6
MAX_WORDS = 45
BANNED_MAX = 6
OPENER_SHARE = 0.25
PARA_MIN, PARA_MAX = 2, 8

FIRST_PERSON = re.compile(r"\b(I|we|We|our|Our|us|my|My|me|ours|ourselves)\b")

# R4: additive fillers. They mark "here is another item" and carry no logic, so they
# may not open a sentence and may not be used as padding.
BANNED = ['Moreover', 'Additionally', 'Furthermore', 'Notably', 'Specifically',
          'Likewise', 'Meanwhile', 'Similarly', 'Also', 'In addition', 'Overall',
          'In particular', 'Apart from', 'Besides']

# R5: an opener is allowed only where it carries an inference or a contrast.
OPENERS = ['Therefore', 'Hence', 'Thus', 'Consequently', 'However', 'In contrast',
           'By contrast', 'Instead', 'Conversely', 'As a result', 'Finally',
           'First', 'Second', 'Third', 'Fourth']

DEMONSTRATIVES = ['This', 'These', 'Those', 'That', 'Such']
BARE_PRONOUNS = ['It', 'They', 'Its', 'Theirs']
FINITE = [
    'is', 'are', 'was', 'were', 'has', 'have', 'had', 'does', 'do', 'did',
    'can', 'cannot', 'could', 'would', 'will', 'may', 'might', 'must',
    'gives', 'give', 'shows', 'show', 'implies', 'applies', 'follows',
    'means', 'holds', 'remains', 'differs', 'equals', 'carries', 'supports',
    'attains', 'reduces', 'grows', 'falls', 'rises', 'needs', 'makes',
]

COMMENT = re.compile(r'(?<!\\)%.*$', re.M)
FLOAT = re.compile(
    r'\\begin\{(?:table|figure|algorithm)\}.*?\\end\{(?:table|figure|algorithm)\}', re.S)
MATH_ENV = re.compile(
    r'\\begin\{(?:equation|align)\}(.*?)\\end\{(?:equation|align)\}', re.S)
SECTION = re.compile(r'\\(?:sub)*section\*?\{[^}]*\}')
SOURCE = re.compile(r'\\(?:cite[a-z]*|ref|eqref)\*?(?:\[[^\]]*\])*\{[^}]*\}')
CMD = re.compile(
    r'\\[a-zA-Z@]+\*?(?:\[[^\]]*\])?(?:\{[^{}]*(?:\{[^{}]*\}[^{}]*)*\})?')
SENT_SPLIT = re.compile(r'(?<=[.!?])\s+(?=[A-Z\\"(])')
DECIMALS = [(re.compile(r'(\d)\.(\d)'), r'\1<DOT>\2'),
            (re.compile(r'\b(e\.g|i\.e|et al|etc|cf|vs|approx)\.'),
             r'\1<DOT>')]


def prose_region(tex):
    start = tex.find(r'\begin{abstract}')
    if start < 0:
        start = tex.find(r'\section')
    end = tex.find(r'\bibliographystyle')
    if end < 0:
        end = tex.find(r'\bibliography')
    return tex[start:end if end > 0 else len(tex)]


def paragraphs(body):
    """(opens_a_section, text) for every paragraph of the prose region."""
    body = COMMENT.sub('', body)
    body = FLOAT.sub('\n\n', body)
    body = MATH_ENV.sub('\n\n', body)
    body = re.sub(r'\\(?:label|noindent|vspace|clearpage|newpage|centering)'
                  r'\*?(\[[^\]]*\])?(\{[^}]*\})?', ' ', body)
    body = body.replace(r'\begin{abstract}', ' ')
    body = body.replace(r'\end{abstract}', ' ')
    blocks, opener = [], True
    for block in re.split(r'\n\s*\n', body):
        if SECTION.search(block):
            opener = True
            block = SECTION.sub('\n\n', block)
            for sub in re.split(r'\n\s*\n', block):
                text = ' '.join(sub.split())
                if text.strip():
                    blocks.append((opener, text))
                    opener = False
            continue
        text = ' '.join(block.split())
        bare = CMD.sub(' ', re.sub(r'\\(?:label|index)\*?(\[[^\]]*\])?(\{[^}]*\})?',
                                   ' ', text))
        if not bare.strip():
            continue
        blocks.append((opener, text))
        opener = False
    return blocks


def sentences(para):
    flat = para
    for pat, rep in DECIMALS:
        flat = pat.sub(rep, flat)
    parts = [s.replace('<DOT>', '.') for s in SENT_SPLIT.split(flat)]
    return [s.strip() for s in parts if s.strip()]


def plain(sentence):
    s = SOURCE.sub(' [S] ', sentence)
    s = CMD.sub(' ', s)
    s = s.replace('{', ' ').replace('}', ' ').replace('$', ' ').replace('~', ' ')
    return ' '.join(s.split())


def words(sentence):
    return re.findall(r"[A-Za-z][A-Za-z'\-]*", plain(sentence))


def opens_with(text):
    head = text.lstrip('\u201c"\'')
    return next((c for c in OPENERS + BANNED if head.startswith(c)), None)


def check():
    path = sys.argv[1] if len(sys.argv) > 1 else 'report.tex'
    tex = open(path, encoding='utf-8').read()
    fails, warns, n, opened = [], [], 0, 0
    banned_hits = []

    for pi, (is_opener, para) in enumerate(paragraphs(prose_region(tex)), 1):
        sents = sentences(para)
        sents = [s for s in sents if words(s)]      # an empty fragment is not a sentence
        n_para = len(sents)
        if not PARA_MIN <= n_para <= PARA_MAX:
            fails.append(f'R8 {n_para} sentences in a paragraph  p{pi}: '
                         f'{plain(sents[0])[:80]}')
        if not any(SOURCE.search(s) for s in sents):
            fails.append(f'R2 no source in the paragraph  p{pi}: '
                         f'{plain(sents[0])[:80]}')
        n_openers = 0
        for si, sent in enumerate(sents):
            n += 1
            text = plain(sent)
            low = ' ' + text.lower() + ' '
            tag = f'p{pi}s{si + 1}: {text[:90]}'

            if FIRST_PERSON.search(text):
                fails.append(f'R1 first person   {tag}')
            if ';' in text or '---' in text or '--' in text or '\u2014' in text:
                fails.append(f'R3 clause joiner   {tag}')
            nw = len(words(sent))
            if nw < MIN_WORDS or nw > MAX_WORDS:
                fails.append(f'R3 {nw} words      {tag}')
            head = opens_with(text)
            if head in BANNED:
                fails.append(f'R4 additive opener "{head}"  {tag}')
            if head in OPENERS:
                n_openers += 1
                opened += 1
            if re.search(r'(?<!\\)\$', sent):
                fails.append(f'R6 math in prose   {tag}')
            first, _, rest = text.partition(' ')
            second = rest.split(' ')[0].lower() if rest else ''
            if first in BARE_PRONOUNS:
                fails.append(f'R7 bare pronoun "{first}"  {tag}')
            elif first in DEMONSTRATIVES and second in FINITE:
                fails.append(f'R7 bare pronoun "{first}"  {tag}')
        if n_openers > 1:
            fails.append(f'R5 {n_openers} connective openers in a paragraph  '
                         f'p{pi}: {plain(sents[0])[:80]}')
        for c in BANNED:
            banned_hits.extend([c] * len(re.findall(rf'\b{c}\b',
                                                   ' '.join(sents))))

    if len(banned_hits) > BANNED_MAX:
        fails.append(f'R4 {len(banned_hits)} additive fillers in the document '
                     f'(max {BANNED_MAX})')
    share = opened / n if n else 0.0

    print('=' * 96)
    print(f'STYLE CONTRACT for {path}: {n} sentences checked')
    print('=' * 96)
    for w in warns:
        print('  warn   ', w)
    for f in fails:
        print('  FAILED ', f)
    print()
    print(f'connective openers: {opened} of {n} sentences ({100 * share:.1f} percent, '
          f'limit {100 * OPENER_SHARE:.0f}); additive fillers: {len(banned_hits)} '
          f'(limit {BANNED_MAX})')
    print(f'RESULT: {len(fails)} failures, {len(warns)} warnings, {n} sentences')
    if share > OPENER_SHARE:
        print(f'  FAILED  R5 {100 * share:.1f} percent of sentences open with a '
              'connective')
        return 1
    return 1 if fails else 0


if __name__ == '__main__':
    sys.exit(check())
