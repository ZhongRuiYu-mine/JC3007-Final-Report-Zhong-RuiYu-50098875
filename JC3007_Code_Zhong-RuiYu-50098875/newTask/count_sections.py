"""Prose-only word count per section, for trimming to the 2000-2500 window."""
import re

import count_words as C

tex = open('report.tex', encoding='utf-8').read()
body = C.strip_body(tex)
prose = C.FLOAT.sub(' ', body)
# algorithms are floats too in the sense that they are not prose we can cut freely
ALG = re.compile(r'\\begin\{algorithm\}.*?\\end\{algorithm\}', re.S)
EQ = re.compile(r'\\begin\{equation\}.*?\\end\{equation\}', re.S)
noalg = ALG.sub(' ', prose)
noalg = EQ.sub(' ', noalg)
print('prose (as count_words measures it):', len(C.words(prose)))
print('prose without algorithms:', len(C.words(noalg)))
print()
parts = re.split(r'\\section\*?\{([^}]*)\}', prose)
for i in range(1, len(parts), 2):
    name = parts[i]
    text = ALG.sub(' ', parts[i + 1])
    text = EQ.sub(' ', text)
    subs = re.split(r'\\subsection\*?\{([^}]*)\}', text)
    print(f'{len(C.words(text)):5d}  {name}')
    for j in range(1, len(subs), 2):
        print(f'{len(C.words(subs[j + 1])):5d}      {subs[j]}')
