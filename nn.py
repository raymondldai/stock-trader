import torch
from torch import nn
import pandas as pd
import numpy as np
from sklearn.preprocessing import MinMaxScaler
import decision_tree
import datetime
from matplotlib import pyplot as plt

class StockDataset(torch.utils.data.Dataset):
    def __init__(self, file, scaler):
        self.df = file
        self.sc = scaler
    
    def __len__(self):
        return len(self.df)
    
    def __getitem__(self, idx):
        raw = self.df[idx]
        if type(idx) == int:
            raw = raw.reshape(1, -1)
        raw = self.sc.transform(raw)
        data = torch.tensor(raw[:, :-1], dtype=torch.float32)
        label = torch.tensor(raw[:, -1], dtype=torch.float32)
        return data, label

class FeedForward(nn.Module):
    def __init__(self):
        super(FeedForward, self).__init__()
        self.linear1 = nn.Linear(4, 64) # input = # features
        self.relu = torch.nn.ReLU()
        self.linear2 = nn.Linear(64, 32)
        self.linear3 = nn.Linear(32, 1)
        self.sigmoid = torch.nn.Sigmoid()
        self.dropout = nn.Dropout(0.2)

    def forward(self, x):
        x = self.linear1(x)
        x = self.relu(x)
        x = self.dropout(x)
        x = self.linear2(x)
        x = self.relu(x)
        x = self.dropout(x)
        x = self.linear3(x)
        x = self.sigmoid(x)
        return x

def make_set(features, targets):
    res = []
    for i in range(len(features)):
        label = 1 if targets.iloc[i] == '+' else 0
        entry = features.iloc[i].to_numpy()
        entry = np.append(entry, label)
        res.append(entry)
    return res

def train(data, model, loss_func, optimizer):
    model.train()
    train_loss = []
    correct = 0

    now = datetime.datetime.now()
    for batch, (X, y) in enumerate(data):
        pred = model(X)
        loss = loss_func(pred, y.unsqueeze(1))
        actual_pred = 1 if pred.item() >= 0.5 else 0
        if actual_pred == y.unsqueeze(1).item():
            correct += 1

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        if batch % 10 == 0:
            loss, current = loss.item(), batch * len(X)
            iters = 10 * len(X)
            then = datetime.datetime.now()
            iters /= (then - now).total_seconds()
            print(f"loss: {loss:>6f} [{current:>5d}/{len(data)}] ({iters:.1f} its/sec)")
            now = then
            train_loss.append(loss)

    print("Accuracy: " + str(correct / len(data)))

    return train_loss

def test(data, model, loss_func):
    size = len(data)
    model.eval()
    test_loss = 0
    correct = 0

    with torch.no_grad():
        for X, y in data:
            pred = model(X)
            test_loss += loss_func(pred, y.unsqueeze(1)).item()
            actual_pred = 1 if pred.item() >= 0.5 else 0
            if actual_pred == y.unsqueeze(1).item():
                correct += 1

    test_loss /= size # might need to change
    print(f"Avg Loss: {test_loss:>8f}\n")
    print("Accuracy: " + str(correct / len(data)))
    return test_loss

def main():
    # Part 1: Preparing Data
    data = pd.read_csv("five_yr_w_labels.csv")
    data = data.drop('Date', axis=1)
    [ftrs_train, ftrs_valid, ftrs_test, trgt_train, trgt_valid, trgt_test] = decision_tree.split_data(data)

    train_set = make_set(ftrs_train, trgt_train)
    valid_set = make_set(ftrs_valid, trgt_valid)
    test_set = make_set(ftrs_test, trgt_test)

    sc = MinMaxScaler()
    train_data = StockDataset(train_set, sc.fit(train_set))
    valid_data = StockDataset(valid_set, sc.fit(train_set))
    test_data = StockDataset(test_set, sc.fit(train_set))
    
    print(type(train_data))

    # Part 2: Constructing an Training the Neural Network
    ff = FeedForward()
    loss = nn.BCELoss()
    optimizer = torch.optim.Adam(ff.parameters(), lr=0.001)
    epochs = 5
    train_loss = []
    test_loss = []

    for i in range(epochs):
        print(f"\nTraining Epoch {i+1}\n----------------")
        losses = train(train_data, ff, loss, optimizer)
        train_loss.append(losses)
        print(f"\nValidation Epoch {i+1}\n----------------")
        test_loss.append(test(valid_data, ff, loss))

    test(test_data, ff, loss)
    # Errors: plt.plot([i for i in range(len(valid_data))], torch.tensor(test_loss).mean(axis=1))


if __name__ == "__main__":
    main()