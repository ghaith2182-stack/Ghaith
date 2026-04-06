import yfinance as yf

data = yf.download(['GC=F', 'SI=F', 'CL=F', 'DX-Y.NYB'], period='5d', auto_adjust=True, progress=False)
print(data.tail())
print('---')
print(data.columns.tolist())
