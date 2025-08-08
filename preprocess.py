import pandas as pd

def add_labels(data):
    labels = []
    next_close = float(data.loc[0, 'Close/Last'])
    data = data.drop(0)
    closes = data['Close/Last']
    for close in closes:
        if close < next_close:
            labels.append('+')
        else:
            labels.append('-')
        next_close = close
    data['Label'] = labels
    return data

def add_next_day(data):
    labels = []
    next_close = float(data.loc[0, 'Close/Last'])
    data = data.drop(0)
    closes = data['Close/Last']
    for close in closes:
        labels.append(next_close)
        next_close = close
    data['Next'] = labels
    return data

def add_prev_days(data):
    for j in range(1,20):
        highs = []
        lows = []
        opens = []
        closes = []

        hcol = data["High"]
        lcol = data["Low"]
        ocol = data["Open"]
        ccol = data["Close/Last"]

        for i in range(len(data)-20):
            highs.append(hcol[i+j+1])
            lows.append(lcol[i+j+1])
            opens.append(ocol[i+j+1])
            closes.append(ccol[i+j+1])
        
        for i in range(20):
            highs.append(0)
            lows.append(0)
            opens.append(0)
            closes.append(0)

        data["close" + str(20-j)] = closes
        data["open" + str(20-j)] = opens
        data["high" + str(20-j)] = highs
        data["low" + str(20-j)] = lows
         
    return data

def clean_data(data):
    """given the dataframe, drops the cols we don't want, and returns the dataframe"""
    return data

def prepare_data(data):
    """given a dataframe, adapts the values in columns to be usable by models, 
        takes care of missing values, and returns the dataframe"""
    return data

def main():
    data = pd.read_csv("five_yr.csv")
    data = add_labels(data)
    #data.to_csv("five_yr_w_next.csv")
    data = add_prev_days(data)
    data = data.drop(data.index[1237:1257])
    data.to_csv("five_yr_20_day_w_labels.csv")

if __name__ == "__main__":
    main()
