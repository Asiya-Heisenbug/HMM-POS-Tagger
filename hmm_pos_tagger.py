"""A self-contained Hidden Markov Model POS tagger."""

import argparse
import json
import math
from collections import Counter
from pathlib import Path


DATASET = Path(__file__).with_name("dataset.json")


def load_dataset(path=DATASET):
    with path.open(encoding="utf-8") as file:
        return json.load(file)


class HMMPOSTagger:
    def __init__(self, smoothing=1.0):
        self.smoothing = smoothing
        self.tags = []
        self.vocabulary = set()
        self.tag_counts = Counter()
        self.start_counts = Counter()
        self.transition_counts = Counter()
        self.emission_counts = Counter()

    def fit(self, sentences):
        for sentence in sentences:
            words, tags = sentence["words"], sentence["tags"]
            self.start_counts[tags[0]] += 1
            previous = "<START>"
            for word, tag in zip(words, tags):
                word = word.lower()
                self.vocabulary.add(word)
                self.tag_counts[tag] += 1
                self.emission_counts[(tag, word)] += 1
                self.transition_counts[(previous, tag)] += 1
                previous = tag
            self.transition_counts[(previous, "<END>")] += 1
        self.tags = sorted(self.tag_counts)

    def transition_log_probability(self, previous, current):
        if previous == "<START>":
            numerator = self.start_counts[current] + self.smoothing
            denominator = sum(self.start_counts.values()) + self.smoothing * len(self.tags)
        elif current == "<END>":
            numerator = self.transition_counts[(previous, current)] + self.smoothing
            denominator = sum(self.transition_counts[(previous, tag)] for tag in self.tags) + self.smoothing
        else:
            numerator = self.transition_counts[(previous, current)] + self.smoothing
            denominator = self.tag_counts[previous] + self.smoothing * len(self.tags)
        return math.log(numerator / denominator)

    def emission_log_probability(self, tag, word):
        vocabulary_size = len(self.vocabulary) + 1
        numerator = self.emission_counts[(tag, word.lower())] + self.smoothing
        denominator = self.tag_counts[tag] + self.smoothing * vocabulary_size
        return math.log(numerator / denominator)

    def tag(self, words):
        if not words:
            return []
        scores, backpointers = [], []
        for index, word in enumerate(words):
            current_scores, current_backpointers = {}, {}
            for current in self.tags:
                emission = self.emission_log_probability(current, word)
                if index == 0:
                    current_scores[current] = self.transition_log_probability("<START>", current) + emission
                else:
                    previous = max(
                        self.tags,
                        key=lambda candidate: scores[index - 1][candidate]
                        + self.transition_log_probability(candidate, current),
                    )
                    current_scores[current] = (
                        scores[index - 1][previous]
                        + self.transition_log_probability(previous, current)
                        + emission
                    )
                    current_backpointers[current] = previous
            scores.append(current_scores)
            backpointers.append(current_backpointers)

        last = max(
            self.tags,
            key=lambda tag: scores[-1][tag] + self.transition_log_probability(tag, "<END>"),
        )
        result = [last]
        for index in range(len(words) - 1, 0, -1):
            result.append(backpointers[index][result[-1]])
        return list(reversed(result))


def evaluation_report(actual, predicted):
    labels = sorted(set(actual) | set(predicted))
    lines = ["tag           precision  recall  f1-score  support"]
    for label in labels:
        tp = sum(a == label and p == label for a, p in zip(actual, predicted))
        fp = sum(a != label and p == label for a, p in zip(actual, predicted))
        fn = sum(a == label and p != label for a, p in zip(actual, predicted))
        support = sum(a == label for a in actual)
        precision = tp / (tp + fp) if tp + fp else 0
        recall = tp / (tp + fn) if tp + fn else 0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0
        lines.append(f"{label:<13} {precision:9.3f} {recall:7.3f} {f1:9.3f} {support:9}")
    accuracy = sum(a == p for a, p in zip(actual, predicted)) / len(actual)
    lines.append(f"\naccuracy: {accuracy:.3f} ({sum(a == p for a, p in zip(actual, predicted))}/{len(actual)})")
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description="Train and run the local HMM POS tagger.")
    parser.add_argument("sentence", nargs="*", help="Words to tag; omit to evaluate the test set.")
    parser.add_argument("--gold-tags", nargs="+", help="Actual tags for the supplied sentence.")
    args = parser.parse_args()
    dataset = load_dataset()
    model = HMMPOSTagger()
    model.fit(dataset["train"])

    if args.sentence:
        predicted = model.tag(args.sentence)
        for word, tag in zip(args.sentence, predicted):
            print(f"{word}\t{tag}")
        if args.gold_tags:
            if len(args.gold_tags) != len(predicted):
                parser.error("--gold-tags must contain one tag per word")
            correct = sum(actual == guess for actual, guess in zip(args.gold_tags, predicted))
            print(f"\nSentence accuracy: {correct / len(predicted):.3f}")
    else:
        actual, predicted = [], []
        for sentence in dataset["test"]:
            actual.extend(sentence["tags"])
            predicted.extend(model.tag(sentence["words"]))
        print(f"Training sentences: {len(dataset['train'])}")
        print(f"Test tokens: {len(actual)}")
        print(evaluation_report(actual, predicted))


if __name__ == "__main__":
    main()