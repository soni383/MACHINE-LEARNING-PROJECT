from flask import Flask, render_template, request
import pandas as pd
import difflib
import os
import random

app = Flask(__name__, template_folder='templates')

# Path to the pickle file (assumes it's next to this script)
MOVIE_PICKLE = os.path.join(os.path.dirname(__file__), 'movie_list.pkl')

# Try to load movie data at startup
try:
    df = pd.read_pickle(MOVIE_PICKLE)
    if 'title' in df.columns:
        titles = df['title'].astype(str).tolist()
    else:
        titles = df.index.astype(str).tolist()
    load_error = None
except Exception as e:
    df = None
    titles = []
    load_error = str(e)


def get_recommendations(name: str, n: int = 6):
    """Return up to n recommendations based on string similarity of movie titles.
    Uses SequenceMatcher to rank all titles by similarity to the query.
    Falls back to a random sample if no close matches are found."""
    if not titles:
        return []

    name_lower = name.lower()
    scored = []
    seen = set()
    for t in titles:
        tl = t.lower()
        if tl in seen:
            continue
        seen.add(tl)
        ratio = difflib.SequenceMatcher(None, name_lower, tl).ratio()
        scored.append((t, ratio))

    scored.sort(key=lambda x: x[1], reverse=True)

    # If top match is not similar enough, return random recommendations
    if scored and scored[0][1] < 0.35:
        return random.sample(list(seen), min(n, len(seen)))

    # Return the top n titles that are not exact match (or include them if few exist)
    recommendations = [t for t, r in scored if t.lower() != name_lower]
    return recommendations[:n]


@app.route('/', methods=['GET'])
def home():
    return render_template('index.html')


@app.route('/predict', methods=['POST'])
def predict():
    movie_name = request.form.get('movie_name', '').strip()
    if not movie_name:
        return render_template('index.html', error='Please enter a movie name.')

    if load_error:
        return render_template('index.html', error=f'Could not load movie data: {load_error}')

    recommendations = get_recommendations(movie_name, n=6)
    if not recommendations:
        return render_template('index.html', searched_movie=movie_name, error='No recommendations found.')

    return render_template('index.html', searched_movie=movie_name, recommendations=recommendations)


if __name__ == '__main__':
    app.run(debug=True, port=5000)

