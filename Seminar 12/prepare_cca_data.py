import requests
import pandas as pd
from pathlib import Path

INDICATORS = {
    'education_expenditure': 'SE.XPD.TOTL.GD.ZS',
    'secondary_enrollment': 'SE.SEC.ENRR',
    'tertiary_enrollment': 'SE.TER.ENRR',
    'unemployment_rate': 'SL.UEM.TOTL.ZS',
    'labor_force_participation': 'SL.TLF.CACT.ZS',
    'youth_unemployment': 'SL.UEM.1524.ZS',
}
BASE = 'https://api.worldbank.org/v2'

def fetch(path, **params):
    records, page = [], 1
    while True:
        response = requests.get(BASE + path, params={'format':'json','per_page':1000,'page':page, **params}, timeout=90)
        response.raise_for_status()
        payload = response.json()
        if not isinstance(payload, list) or len(payload) < 2:
            raise RuntimeError(f'Unexpected World Bank response: {payload}')
        records.extend(payload[1] or [])
        if page >= int(payload[0]['pages']): return records
        page += 1

countries = {r['id']:r['name'] for r in fetch('/country') if r['region']['id'] != 'NA'}
frames = []
for name, code in INDICATORS.items():
    print('Downloading', name)
    rows = fetch('/country/all/indicator/' + code, date='2022:2024', source=2)
    frames.append(pd.DataFrame([(r['countryiso3code'], int(r['date']), r['value']) for r in rows if r['countryiso3code'] in countries], columns=['iso3','year',name]).set_index(['iso3','year']))
data = pd.concat(frames, axis=1, join='outer').reset_index().dropna(subset=list(INDICATORS))
counts = data.groupby('year').size().reindex([2022,2023,2024], fill_value=0)
if not counts.max(): raise RuntimeError('No complete observations found.')
eligible = counts[counts >= 100]
year = int(eligible.index.max() if len(eligible) else counts[counts == counts.max()].index.max())
result = data.loc[data.year == year].copy()
result.insert(0,'country',result.iso3.map(countries))
result = result[['country', *INDICATORS]].sort_values('country')
metadata = pd.DataFrame([{'variable':n,'group':'Education' if i<3 else 'Employment','indicator_code':c,'source':'https://data.worldbank.org/indicator/'+c} for i,(n,c) in enumerate(INDICATORS.items())])
out = Path(__file__).with_name('Education_Employment_CCA.xlsx')
with pd.ExcelWriter(out, engine='openpyxl') as writer:
    result.to_excel(writer, sheet_name='CCA_Data', index=False)
    metadata.to_excel(writer, sheet_name='Variables', index=False)
    pd.DataFrame({'year':counts.index,'complete_countries':counts.values,'selected':counts.index==year}).to_excel(writer,sheet_name='Coverage',index=False)
    for sheet in writer.book.worksheets:
        sheet.freeze_panes='B2'; sheet.auto_filter.ref=sheet.dimensions
        for column in sheet.columns:
            sheet.column_dimensions[column[0].column_letter].width=min(85,max(16,max(len(str(c.value or '')) for c in column)+2))
print(f'Saved {out}: {len(result)} countries, year {year}')
