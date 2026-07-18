from pathlib import Path


dataset_path = Path("../datasets/aclImdb/train")

positive_path = dataset_path / "pos"
negative_path = dataset_path / "neg"


positive_reviews = list(positive_path.glob("*.txt"))
negative_reviews = list(negative_path.glob("*.txt"))

print(f"Positive Reviews : {len(positive_reviews)}")
print(f"Negative Reviews : {len(negative_reviews)}")
print(f"Total Reviews    : {len(positive_reviews) + len(negative_reviews)}")