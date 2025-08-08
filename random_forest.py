from sklearn.ensemble import RandomForestClassifier
from sklearn import metrics
import pandas as pd
import random

def check_accuracy(ftrs, trgt, model):
    predictions = model.predict(ftrs)
    print("Accuracy: ", metrics.accuracy_score(trgt, predictions))

def split_data(data):
    ftrs = data[["close1", "open1", "high1", "low1", \
                 "close2", "open2", "high2", "low2", \
                 "close3", "open3", "high3", "low3", \
                 "close4", "open4", "high4", "low4", \
                 "close5", "open5", "high5", "low5", \
                 "close6", "open6", "high6", "low6", \
                 "close7", "open7", "high7", "low7", \
                 "close8", "open8", "high8", "low8", \
                 "close9", "open9", "high9", "low9", \
                 "close10", "open10", "high10", "low10", \
                 "close11", "open11", "high11", "low11", \
                 "close12", "open12", "high12", "low12", \
                 "close13", "open13", "high13", "low13", \
                 "close14", "open14", "high14", "low14", \
                 "close15", "open15", "high15", "low15", \
                 "close16", "open16", "high16", "low16", \
                 "close17", "open17", "high17", "low17", \
                 "close18", "open18", "high18", "low18", \
                 "close19", "open19", "high19", "low19", \
                 "Close/Last", "Open", "High", "Low"]]
    trgt = data[["Label"]]
    ftrs_test, ftrs_valid, ftrs_train = ftrs[:int(0.2 * len(ftrs))], \
                                        ftrs[int(0.2 * len(ftrs)): int(0.4 * len(ftrs))], \
                                        ftrs[int(0.4 * len(ftrs)):]
    trgt_test, trgt_valid, trgt_train = trgt[:int(0.2 * len(trgt))], \
                                        trgt[int(0.2 * len(trgt)): int(0.4 * len(trgt))], \
                                        trgt[int(0.4 * len(trgt)):]  
    return [ftrs_train, ftrs_valid, ftrs_test, trgt_train, trgt_valid, trgt_test]

def main():
    # set random seed
    random.seed(42)
    data = pd.read_csv("five_yr_20_day_w_labels.csv")
    data = data.drop('Date', axis=1)

    [ftrs_train, ftrs_valid, ftrs_test, trgt_train, trgt_valid, trgt_test] = split_data(data)
    #random_state = 42

    # do a grid search to find best parameters
    model = RandomForestClassifier(n_estimators = 10, max_depth=6, random_state=42)

    # model = grid_search.best_estimator_
    model.fit(ftrs_train, trgt_train)
    # get accuracies
    check_accuracy(ftrs_train, trgt_train, model)
    check_accuracy(ftrs_valid, trgt_valid, model)
    check_accuracy(ftrs_test, trgt_test, model)

    # Get baseline predictions
    print("Baseline Guessing:")

    # training data
    count = 0
    for val in trgt_train['Label'].values:
        if val == '+':
            count += 1
    prob = int(count/len(trgt_train['Label'].values))

    guesses = []
    for val in trgt_train['Label'].values:
        number = random.randint(1,100)
        if number > prob: # guess down
            guesses.append('-')
        else:             # guess up
            guesses.append('+')
    print("Train Accuracy: ", metrics.accuracy_score(trgt_train, guesses))

    # validation data
    count = 0
    for val in trgt_valid['Label'].values:
        if val == '+':
            count += 1
    prob = int(count/len(trgt_valid['Label'].values))

    guesses = []
    for val in trgt_valid['Label'].values:
        number = random.randint(1,100)
        if number > prob: # guess down
            guesses.append('-')
        else:
            guesses.append('+')
    print("valid Accuracy: ", metrics.accuracy_score(trgt_valid, guesses))

    # test data
    count = 0
    for val in trgt_test['Label'].values:
        if val == '+':
            count += 1
    prob = int(count/len(trgt_test['Label'].values))

    guesses = []
    for val in trgt_test['Label'].values:
        number = random.randint(1,100)
        if number > prob: # guess down
            guesses.append('-')
        else:
            guesses.append('+')
    print("Test Accuracy: ", metrics.accuracy_score(trgt_test, guesses))

if __name__ == "__main__":
    main()