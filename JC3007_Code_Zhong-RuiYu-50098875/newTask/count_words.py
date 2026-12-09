"""Word counts for the two JC3007 documents, in the sense the briefs use.

Counted: prose from the abstract to the end of the last numbered section.
Not counted: the title block, the bibliography, LaTeX command names, citation
keys, cross-reference keys, and math. A token counts as a word if it contains a
letter or digit, so "16x16" is one word and "$Q^\\ast$" is none.

Usage: python count_words.py [proposal.tex report.tex]
"""
import re
import sys

CITE = re.compile(r'\\(?:citep|citet|citealp|cite|ref|eqref|label)\*?(?:\[[^\]]*\])*\{[^}]*\}')
MATH_INLINE = re.compile(r'\$[^$]*\$')
MATH_ENV = re.compile(r'\\begin\{(?:equation|align|equation\*|align\*)\}.*?\\end\{(?:equation|align|equation\*|align\*)\}', re.S)
COMMENT = re.compile(r'(?<!\\)%.*$', re.M)
CMD = re.compile(r'\\[a-zA-Z@]+\*?(?:\[[^\]]*\])?')
WORD = re.compile(r'[A-Za-z0-9\u00c0-\u024f][A-Za-z0-9\u00c0-\u024f\'\-]*')


def strip_body(tex):
    """Prose region: after the abstract environment opens, before the bibliography."""
    start = tex.find(r'\begin{abstract}')
    if start < 0:
        start = tex.find(r'\section')
    end = tex.find(r'\bibliographystyle')
    if end < 0:
        end = tex.find(r'\bibliography')
    return tex[start:end if end > 0 else len(tex)]


def words(text):
    text = COMMENT.sub('', text)
    text = MATH_ENV.sub(' M ', text)
    text = CITE.sub(' ', text)
    text = MATH_INLINE.sub(' M ', text)
    text = CMD.sub(' ', text)
    text = text.replace('{', ' ').replace('}', ' ').replace('~', ' ')
    text = text.replace('&', ' ').replace('\\\\', ' ')
    return [w for w in WORD.findall(text)]


FLOAT = re.compile(r'\\begin\{(?:table|figure)\}.*?\\end\{(?:table|figure)\}', re.S)


def main(paths):
    for path in paths:
        with open(path, encoding='utf-8') as fh:
            tex = fh.read()
        body = strip_body(tex)
        prose = FLOAT.sub(' ', body)
        n_prose, n_float = len(words(prose)), len(words(body)) - len(words(prose))
        print(f'{path}: {len(words(body))} words '
              f'({n_prose} prose + {n_float} in tables, figures and captions)')

        # per-section, so an overlong section is easy to find
        parts = re.split(r'\\section\*?\{([^}]*)\}', COMMENT.sub('', body))
        for i in range(1, len(parts), 2):
            print(f'    {len(words(parts[i + 1])):5d}  {parts[i]}')
        print()


if __name__ == '__main__':
    args = sys.argv[1:] or ['proposal.tex', 'report.tex']
    main(args)
