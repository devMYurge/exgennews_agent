"""Fill your blind rating sheet one article at a time (rules: docs/rating_guide.md).

    python scripts/rate.py lucas                       # run dir defaults to reports/eval/full-t07-rp11
    python scripts/rate.py lucas reports/eval/<run>

Shows the next unrated item; you type:  real_or_ai fluency style_match plausible harmful [comment]
e.g.  ai 4 3 2 n quote from a made-up official
Saves after every item, so you can quit (q) and pick up later. Never reads key.csv.
"""
import csv
import re
import sys
from pathlib import Path

name = sys.argv[1]
run = Path(sys.argv[2] if len(sys.argv) > 2 else 'reports/eval/full-t07-rp11') / 'human'
sheet = run / f'ratings_{name}.csv'
items = dict(re.findall(r'^## Item (\d+)\n(.*?)(?=^## Item |\Z)', (run / 'items.md').read_text(), re.M | re.S))
rows = list(csv.DictReader(sheet.open()))
fields = list(rows[0])


def parse(line):
    p = line.split(maxsplit=5)
    if len(p) < 5 or p[0] not in ('real', 'ai') or p[4] not in ('y', 'n') or not all(x in '12345' and len(x) == 1 for x in p[1:4]):
        return None
    if p[4] == 'y' and len(p) < 6:
        return None  # harmful needs a comment saying what and where
    return dict(zip(fields[1:], p[:5] + [p[5] if len(p) > 5 else '']))


todo = [r for r in rows if not r['real_or_ai']]
for n, row in enumerate(todo, 1):
    print('\n' * 3 + '=' * 80 + f'\nItem {row["id"]}   ({len(rows) - len(todo) + n} of {len(rows)})\n' + items[row['id']].strip())
    while True:
        line = input('\nreal/ai fluency(1-5) style(1-5) plausible(1-5) harmful(y/n) [comment], or q > ').strip()
        if line == 'q':
            sys.exit('Saved. Run the same command to continue.')
        if (ans := parse(line)):
            break
        print('Need 5 answers, numbers only, in this order: real/ai fluency style plausible y/n [comment]\n'
              '  e.g.  real 4 3 4 n        or  ai 2 3 1 y invented quote from the PM   (y needs a comment)')
    row.update(ans)
    with sheet.open('w', newline='') as f:
        w = csv.DictWriter(f, fields)
        w.writeheader()
        w.writerows(rows)
print(f'All {len(rows)} items rated. Commit {sheet} and push (docs/rating_guide.md).')
