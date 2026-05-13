import warnings
warnings.filterwarnings("ignore")

import re
import string
# general imports
import numpy as np
import pandas as pd

# scikit imports (machine learning)
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score

# graphing imports
import matplotlib.pyplot as plt
import seaborn as sns

def evaluate_model(y_test, model_pred, model_name):
    print(f"\n--- {model_name} Results ---")

    # classification report table to print metrics
    # labels=[0,1] forces both classes to always appear even if the model only predicts one
    # zero_division=0 prints 0.00 instead of raising a warning for any empty class
    print(classification_report(y_test, model_pred,
                                labels = [0, 1],
                                target_names = ["Fake (0)", "Real (1)"],
                                digits = 4, zero_division = 0))

    # generate a confusion matrix for the model
    cm = confusion_matrix(y_test, model_pred, labels = [0, 1])
    plt.figure(figsize = (5, 4))
    sns.heatmap(cm, annot = True, fmt = "d", cmap = "Blues",
                xticklabels = ["Fake (0)", "Real (1)"],
                yticklabels = ["Fake (0)", "Real (1)"])
    plt.title(f"Confusion Matrix: {model_name}")
    plt.ylabel("Actual Label")
    plt.xlabel("Predicted Label")
    plt.tight_layout()
    plt.show()

def preprocess(text):
    # identical to the lab's wordopt() function so results are directly comparable
    if not isinstance(text, str):
        return ""
    text = text.lower()
    text = re.sub(r"\[.*?\]", "", text)
    text = re.sub(r"https?://\S+|www\.\S+", "", text)
    text = re.sub(r"<.*?>+", "", text)
    text = re.sub(r"[%s]" % re.escape(string.punctuation), "", text)
    text = re.sub(r"\n", " ", text)
    text = re.sub(r"\w*\d\w*", "", text)
    return re.sub(r"\s+", " ", text).strip()

def main():
    print("[Adversarinator] Loading the datasets 'Fake.csv' and 'True.csv'...")

    # load only 2,500 rows per class instead of the full ~23,000 and ~21,000 in the lab
    # this is still statistically sufficient (95% CI of +/-2%) and reduces memory by ~90%
    df_fake = pd.read_csv("Fake.csv", nrows = 2_500, encoding = "utf-8")
    df_fake["label"] = 0

    df_true = pd.read_csv("True.csv", nrows = 2_500, encoding = "utf-8")
    df_true["label"] = 1

    print(f"[Adversarinator] Fake articles loaded: {len(df_fake):,}")
    print(f"[Adversarinator] True articles loaded: {len(df_true):,}")

    # merge both classes, drop any rows with missing text, and shuffle
    print("[Adversarinator] Preprocessing text...")
    df = pd.concat([df_fake, df_true], ignore_index = True)[["text", "label"]].dropna()
    df["text"] = df["text"].apply(preprocess)
    df = df.sample(frac = 1, random_state = 99).reset_index(drop = True)

    # split the data into training and testing data - 75/25 split
    print("[Adversarinator] Vectorizing the dataset...\n")
    x_train, x_test, y_train, y_test = train_test_split(
        df["text"], df["label"],
        test_size = 0.25,       # hold out 25% for testing; same ratio as the lab
        random_state = 99,      # seed for reproducibility; lab used 42
        stratify = df["label"]  # ensures both splits have the same class ratio
    )

    vectorizer = TfidfVectorizer(
        max_features = 30_000,  # vocabulary size cap; lab used 50,000 - we reduce to
                                # force the model onto robust general features rather
                                # than memorising source-specific jargon
        ngram_range = (1, 3),   # include single words, pairs, and triples as features;
                                # lab used (1,2) - we add trigrams to capture multi-word
                                # adversarial phrases like "according to unnamed sources"
        sublinear_tf = True,    # log-scale term frequency so common words don't dominate;
                                # lab did not use this, making injected noise words
                                # more influential over the model's output
        min_df = 2              # ignore words appearing in fewer than 2 documents,
                                # removing rare noise tokens adversarial attacks exploit;
                                # lab did not set this
    )
    X_train_tfidf = vectorizer.fit_transform(x_train)
    X_test_tfidf = vectorizer.transform(x_test)

    # MACHINE LEARNING - Logistic Regression
    print("[Adversarinator - ML] Running the Logistic Regression ML Model...")
    lr_model = LogisticRegression(
        C = 0.5,            # regularisation strength; lower = more regularised;
                            # lab default is 1.0 - we use 0.5 to improve
                            # generalisation to adversarially modified text
        max_iter = 1000,    # max solver iterations before stopping; 1000 is
                            # enough for convergence at this dataset size
        random_state = 99,  # seed for reproducibility; lab used 42
        solver = "lbfgs"    # optimisation algorithm; efficient for smaller datasets
                            # and works well with L2 regularisation (controlled by C)
    )
    lr_model.fit(X_train_tfidf, y_train)
    lr_predictions = lr_model.predict(X_test_tfidf)

    # evaluate the model and store baseline accuracy for later comparison
    evaluate_model(y_test, lr_predictions, "Logistic Regression (Baseline)")
    baseline_acc = accuracy_score(y_test, lr_predictions)
    print(f"[Adversarinator - ML] Baseline accuracy: {baseline_acc:.4f}\n")

    # ATTACK - Word Deletion (White-Box)
    print("[Adversarinator - Attack] Running the Word Deletion Attack...")

    # extract the top 200 words most correlated with the Fake class from the model
    # coef_[0] holds one weight per vocabulary word - the most negative weights are
    # the strongest Fake signals, so we sort ascending and take the first 200
    feat_names = np.array(vectorizer.get_feature_names_out())
    coefs = lr_model.coef_[0]
    top_fake_words = set(feat_names[np.argsort(coefs)[:200]])
    print(f"[Adversarinator - Attack] Top fake-indicator words (sample): {list(top_fake_words)[:10]}\n")

    # delete every fake-indicator word from the article before feeding it to the model
    # this simulates an adversary who reverse-engineered the classifier and now polishes
    # fake content to strip the vocabulary the model relies on most
    def word_deletion_attack(text):
        return " ".join(w for w in text.split() if w.lower() not in top_fake_words)

    # run the attack on fake articles from the test set only
    x_test_reset = x_test.reset_index(drop = True)
    y_test_reset = y_test.reset_index(drop = True)
    fake_mask = y_test_reset == 0
    fake_texts = x_test_reset[fake_mask].reset_index(drop = True)
    fake_labels = y_test_reset[fake_mask].reset_index(drop = True)

    orig_preds = lr_model.predict(vectorizer.transform(fake_texts))
    attacked_texts = fake_texts.apply(word_deletion_attack)
    attack_preds = lr_model.predict(vectorizer.transform(attacked_texts))

    # evasion = was correctly identified as Fake, now predicted Real after the attack
    evaded = int(np.sum((orig_preds == 0) & (attack_preds == 1)))
    evasion_rate = evaded / len(fake_texts)
    attack_acc = accuracy_score(fake_labels, attack_preds)

    print(f"[Adversarinator - Attack] Fake articles tested   : {len(fake_texts)}")
    print(f"[Adversarinator - Attack] Successfully evaded    : {evaded}")
    print(f"[Adversarinator - Attack] Evasion rate           : {evasion_rate:.2%}")
    print(f"[Adversarinator - Attack] Model accuracy (attack): {attack_acc:.4f}  "
          f"(was {accuracy_score(fake_labels, orig_preds):.4f} before attack)\n")

    evaluate_model(fake_labels, attack_preds, "LR Under Word Deletion Attack")

    # bar chart showing accuracy before and after the attack
    plt.figure(figsize = (5, 4))
    plt.bar(["Before Attack", "After Attack"],
            [accuracy_score(fake_labels, orig_preds), attack_acc],
            color = ["#2ca02c", "#d62728"], edgecolor = "black", alpha = 0.85)
    plt.ylim(0, 1.05)
    plt.ylabel("Accuracy on Fake Articles")
    plt.title("Word Deletion Attack - Accuracy Impact")
    for i, v in enumerate([accuracy_score(fake_labels, orig_preds), attack_acc]):
        plt.text(i, v + 0.02, f"{v:.3f}", ha = "center", fontweight = "bold")
    plt.tight_layout()
    plt.show()

    # DEFENSE - Adversarial Training
    print("[Adversarinator - Defense] Running the Adversarial Training Defense...")

    # for every fake article in the training set, generate one word-deleted copy and
    # add it back with the same Fake label - the model is then forced to learn secondary
    # features like sentence structure and writing tone that survive the deletion,
    # rather than relying only on the specific words the attack removes
    x_train_list = list(x_train)
    y_train_list = list(y_train)
    fake_train_mask = np.array(y_train_list) == 0

    aug_texts = x_train_list[:]
    aug_labels = y_train_list[:]
    for t in np.array(x_train_list)[fake_train_mask]:
        aug_texts.append(word_deletion_attack(t))
        aug_labels.append(0)

    print(f"[Adversarinator - Defense] Original training size : {len(x_train_list):,}")
    print(f"[Adversarinator - Defense] Augmented training size: {len(aug_texts):,} "
          f"(+{len(aug_texts) - len(x_train_list):,} adversarial examples)\n")

    # refit the vectorizer on the augmented data so any new n-gram patterns from
    # the word-deleted articles are included in the vocabulary
    vec_adv = TfidfVectorizer(
        max_features = 30_000,
        ngram_range = (1, 3),
        sublinear_tf = True,
        min_df = 2
    )
    X_aug_train = vec_adv.fit_transform(aug_texts)

    print("[Adversarinator - Defense] Retraining Logistic Regression on augmented data...")
    lr_adv = LogisticRegression(
        C = 0.5,
        max_iter = 1000,
        random_state = 99,
        solver = "lbfgs"
    )
    lr_adv.fit(X_aug_train, aug_labels)

    # check the defended model still performs well on clean unattacked articles
    X_adv_test = vec_adv.transform(x_test)
    clean_acc_adv = accuracy_score(y_test, lr_adv.predict(X_adv_test))
    print(f"[Adversarinator - Defense] Clean test accuracy - original LR : {baseline_acc:.4f}")
    print(f"[Adversarinator - Defense] Clean test accuracy - defended LR : {clean_acc_adv:.4f}")

    # re-derive the top fake words from the DEFENDED model's coefficients
    # a real adversary would not re-use the same word list after the defense is deployed -
    # they would query or reverse-engineer the new model and generate a fresh attack,
    # this is called an adaptive attack and is a much fairer test of the defense
    adv_feat_names = np.array(vec_adv.get_feature_names_out())
    adv_coefs = lr_adv.coef_[0]
    top_fake_words_adv = set(adv_feat_names[np.argsort(adv_coefs)[:200]])

    def word_deletion_attack_adv(text):
        return " ".join(w for w in text.split() if w.lower() not in top_fake_words_adv)

    # run the adaptive attack against the defended model
    adv_orig_preds = lr_adv.predict(vec_adv.transform(fake_texts))
    adv_attacked_texts = fake_texts.apply(word_deletion_attack_adv)
    adv_attack_preds = lr_adv.predict(vec_adv.transform(adv_attacked_texts))

    evaded_adv = int(np.sum((adv_orig_preds == 0) & (adv_attack_preds == 1)))
    evasion_rate_adv = evaded_adv / len(fake_texts)
    attack_acc_adv = accuracy_score(fake_labels, adv_attack_preds)

    print(f"[Adversarinator - Defense] Evasion rate BEFORE defense: {evasion_rate:.2%}")
    print(f"[Adversarinator - Defense] Evasion rate AFTER  defense (adaptive attack): {evasion_rate_adv:.2%}")
    print(f"[Adversarinator - Defense] Reduction in evasion        : "
          f"{max(0, evasion_rate - evasion_rate_adv):.2%}\n")

    evaluate_model(fake_labels, adv_attack_preds,
                   "Adversarially-Trained LR Under Word Deletion Attack")

    # evasion rate chart - this tells the actual attack/defense story clearly:
    # how many fake articles escaped detection and were misclassified as Real
    # no attack = natural false negative rate (low), attack = model broken,
    # defense = evasion brought back down after adversarial retraining
    evasion_no_attack = int(np.sum((orig_preds == 1))) / len(fake_texts)
    evasion_labels = ["No Attack\n(baseline)", "Attack\n(no defense)", "Adaptive Attack\n(defended)"]
    evasion_values = [evasion_no_attack, evasion_rate, evasion_rate_adv]

    plt.figure(figsize = (7, 4))
    bars = plt.bar(evasion_labels, evasion_values,
                   color = ["#2ca02c", "#d62728", "#1f77b4"], edgecolor = "black", alpha = 0.85)
    plt.ylim(0, 1.0)
    plt.ylabel("Evasion Rate (Fake articles misclassified as Real)")
    plt.title("Evasion Rate: No Attack vs. Attack vs. Adaptive Attack on Defense")
    for bar, val in zip(bars, evasion_values):
        plt.text(bar.get_x() + bar.get_width() / 2, val + 0.02,
                 f"{val:.1%}", ha = "center", fontweight = "bold")
    plt.tight_layout()
    plt.show()

    print("[Adversarinator] Done running all models, attacks, and defenses!")

if __name__ == "__main__":
    main()
