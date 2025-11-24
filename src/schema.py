# Minimal schema based on your brief: title/author/rating/reviews/price/description/genre
REQUIRED_COLS = [
    "Book Name", "Author", "Rating", "Number of Reviews",
    "Price", "Description", "Listening Time", "Ranks and Genre"
]

MERGE_KEYS = ["title", "Author"]

CANONICAL_RENAMES = {
    "Book Name": "title",
    "Author": "author",
    "Rating": "rating",
    "Number of Reviews": "num_reviews",
    "Price": "price",
    "Description": "description",
    "Listening Time": "listening_time",
    "Ranks and Genre": "genre"  # treat as genre-ish text
}
