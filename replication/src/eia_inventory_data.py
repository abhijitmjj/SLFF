"""Build the public, realized U.S. commercial crude inventory series used as outcomes."""
import csv
import re
from html.parser import HTMLParser
from urllib.request import Request, urlopen
from pathlib import Path

URL = 'https://www.eia.gov/dnav/pet/hist/LeafHandler.ashx?f=W&n=PET&s=WCESTUS1'
OUT = Path(__file__).resolve().parents[1] / 'data' / 'eia_inventory.csv'

class Table(HTMLParser):
    def __init__(self):
        super().__init__()
        self.rows, self.cells, self.cell = [], [], None

    def handle_starttag(self, tag, attrs):
        if tag == 'tr': self.cells = []
        if tag in ('td','th'): self.cell = []

    def handle_data(self, data):
        if self.cell is not None: self.cell.append(data)

    def handle_endtag(self, tag):
        if tag in ('td','th') and self.cell is not None:
            self.cells.append(' '.join(self.cell).strip())
            self.cell = None
        if tag == 'tr' and self.cells: self.rows.append(self.cells)

def extract(html):
    table = Table()
    table.feed(html)
    out = {}
    for cells in table.rows:
        if not cells: continue
        year = re.search(r'(20\d\d)-[A-Za-z]{3}',cells[0])
        if year is None or not 2004 <= int(year[1]) <= 2025: continue
        for i, item in enumerate(cells[:-1]):
            match = re.fullmatch(r'(\d\d)/(\d\d)',item)
            count = cells[i+1].replace(',','')
            if match and count.isdigit():
                out[f'{year[1]}-{match[1]}-{match[2]}'] = int(count)
    if len(out) < 1100: raise ValueError('Incomplete EIA table')
    return sorted(out.items())

if __name__ == '__main__':
    html = urlopen(Request(URL,headers={'User-Agent':'public-study/1.0'})).read().decode('utf-8','replace')
    with OUT.open('w',newline='') as f:
        w=csv.writer(f,lineterminator='\n');w.writerow(['week_ending','stock_thousand_bbl']);w.writerows(extract(html))
