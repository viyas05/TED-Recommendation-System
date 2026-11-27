import ast
import base64
import hashlib
import html
import secrets
import sqlite3
from pathlib import Path
from urllib.parse import quote, urlparse
import pandas as pd
import streamlit as st


# =========================================================
# 1. PATHS AND PAGE CONFIGURATION
# =========================================================
ROOT = Path(__file__).resolve().parents[1]

DATA_PATH = ROOT / "dataset" / "ted_talks_merged.csv"
RECOMMENDATION_PATH = ROOT / "module6_all_talk_recommendations.csv"
THUMBNAIL_PATH = ROOT / "ted_talk_thumbnails.csv"
DATABASE_DIR = ROOT / "user_data"
DATABASE_PATH = DATABASE_DIR / "ted_app.db"

# TED Hero Background Image
HERO_IMAGE_PATH = Path(__file__).resolve().parent / "ted_hero.png"

hero_image_base64 = (
    base64.b64encode(HERO_IMAGE_PATH.read_bytes()).decode("utf-8")
    if HERO_IMAGE_PATH.exists()
    else ""
)

st.set_page_config(
    page_title="TED Talks | Discover",
    page_icon="🎤",
    layout="wide",
    initial_sidebar_state="expanded",
)

chrome_voice_component = st.components.v2.component(
    name="ted_chrome_voice_search",
    html="""
        <button id="mic" aria-label="Search with your voice">
            <svg viewBox="0 0 24 24" width="23" height="23"
                 fill="currentColor">
                <path d="M12 14a3 3 0 0 0 3-3V5a3 3 0 0 0-6 0v6a3 3 0 0 0 3 3z"/>
                <path d="M19 11a1 1 0 0 0-2 0 5 5 0 0 1-10 0
                         1 1 0 0 0-2 0 7 7 0 0 0 6 6.93V21h2v-3.07
                         A7 7 0 0 0 19 11z"/>
            </svg>
        </button>
        <p id="status">Ready for voice search</p>
    """,
    css="""
        #mic {
            width: 44px;
            height: 44px;
            border: none;
            border-radius: 50%;
            background: #272727;
            color: #ffffff;
            display: flex;
            align-items: center;
            justify-content: center;
            cursor: pointer;
            padding: 0;
            transition: background 0.2s ease;
        }

        #mic:hover {
            background: #414141;
        }

        #mic.listening {
            background: #b3261e;
        }

        #mic:disabled {
            opacity: 0.5;
            cursor: not-allowed;
        }

        #status {
            color: var(--st-text-color);
            font-size: 11px;
            margin-top: 6px;
            text-align: center;
        }
    """,
    js="""
        export default function({ parentElement, setStateValue }) {
            const button = parentElement.querySelector("#mic");
            const status = parentElement.querySelector("#status");

            const SpeechRecognition =
                window.SpeechRecognition ||
                window.webkitSpeechRecognition;

            if (!SpeechRecognition) {
                status.textContent = "Speech recognition not supported.";
                button.disabled = true;
                return;
            }

            const recognition = new SpeechRecognition();
            recognition.lang = "en-IN";
            recognition.continuous = false;
            recognition.interimResults = false;
            recognition.maxAlternatives = 1;

            let listening = false;

            button.onclick = () => {
                if (listening) {
                    recognition.stop();
                    return;
                }

                try {
                    recognition.start();
                    listening = true;
                    button.classList.add("listening");
                    status.textContent = "Listening...";
                } catch (error) {
                    status.textContent = "Could not start: " + error.message;
                }
            };

            recognition.onresult = (event) => {
                const transcript = event.results[0][0].transcript;

                setStateValue("transcript", transcript);
                setStateValue("recognition_id", Date.now());

                status.textContent = "Recognized: " + transcript;
            };

            recognition.onerror = (event) => {
                setStateValue("error", event.error);
                status.textContent = "Recognition error: " + event.error;
            };

            recognition.onend = () => {
                listening = false;
                button.classList.remove("listening");
            };
        }
    """,
)




# =========================================================
# 2. DATABASE: LOCAL DEMO LOGIN AND PERSISTENT WATCHLIST
# =========================================================
def get_connection():
    DATABASE_DIR.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(DATABASE_PATH)
    connection.row_factory = sqlite3.Row
    return connection

def initialize_database():
    with get_connection() as connection:
        connection.execute(
            """
            CREATE TABLE IF NOT EXISTS app_feedback (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id INTEGER NOT NULL UNIQUE,
                overall_rating INTEGER NOT NULL,
                recommendation_rating INTEGER NOT NULL,
                suggestions TEXT,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                FOREIGN KEY(user_id) REFERENCES users(id)
            )
            """
        )

        connection.execute(
            """
            CREATE TABLE IF NOT EXISTS user_preferences (
                user_id INTEGER PRIMARY KEY,
                theme TEXT NOT NULL DEFAULT 'Dark',
                FOREIGN KEY(user_id) REFERENCES users(id)
            )
            """
        )

        connection.execute(
            """
            CREATE TABLE IF NOT EXISTS watch_history (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id INTEGER NOT NULL,
                talk_title TEXT NOT NULL,
                watched_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                UNIQUE(user_id, talk_title),
                FOREIGN KEY(user_id) REFERENCES users(id)
            )
            """
        )
        connection.execute(
            """
            CREATE TABLE IF NOT EXISTS watchlist (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id INTEGER NOT NULL,
                talk_title TEXT NOT NULL,
                UNIQUE(user_id, talk_title),
                FOREIGN KEY(user_id) REFERENCES users(id)
            )
            """
        )


        connection.execute(
            """
            CREATE TABLE IF NOT EXISTS talk_likes (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id INTEGER NOT NULL,
                talk_title TEXT NOT NULL,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                UNIQUE(user_id, talk_title),
                FOREIGN KEY(user_id) REFERENCES users(id)
            )
            """
        )
        connection.execute(
    """
    CREATE TABLE IF NOT EXISTS user_feedback (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        user_id INTEGER NOT NULL,
        talk_title TEXT NOT NULL,
        feedback TEXT NOT NULL,
        reason TEXT,
        created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
        UNIQUE(user_id, talk_title),
        FOREIGN KEY(user_id) REFERENCES users(id)
    )
    """
)

        connection.execute(
            """
            CREATE TABLE IF NOT EXISTS talk_comments (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id INTEGER NOT NULL,
                talk_title TEXT NOT NULL,
                comment TEXT NOT NULL,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                FOREIGN KEY(user_id) REFERENCES users(id)
            )
            """
        )
        connection.execute(
            """
            CREATE TABLE IF NOT EXISTS oauth_accounts (
                provider TEXT NOT NULL,
                provider_subject TEXT NOT NULL,
                user_id INTEGER NOT NULL,
                PRIMARY KEY (provider, provider_subject),
                FOREIGN KEY(user_id) REFERENCES users(id)
            )
            """
        )

        # Personalization: record every talk viewing event
        connection.execute(
            """
            CREATE TABLE IF NOT EXISTS watch_events (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id INTEGER NOT NULL,
                talk_title TEXT NOT NULL,
                event_type TEXT NOT NULL DEFAULT 'watch_click',
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                FOREIGN KEY(user_id) REFERENCES users(id)
            )
            """
        )

        # Personalization: manually selected profile interests
        connection.execute(
            """
            CREATE TABLE IF NOT EXISTS user_interests (
                user_id INTEGER NOT NULL,
                topic TEXT NOT NULL COLLATE NOCASE,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                PRIMARY KEY (user_id, topic),
                FOREIGN KEY(user_id) REFERENCES users(id)
            )
            """
        )

        # Personalization: interests learned from user activity
        connection.execute(
            """
            CREATE TABLE IF NOT EXISTS user_topic_preferences (
                user_id INTEGER NOT NULL,
                topic TEXT NOT NULL COLLATE NOCASE,
                score REAL NOT NULL DEFAULT 0.0,
                updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                PRIMARY KEY (user_id, topic),
                FOREIGN KEY(user_id) REFERENCES users(id)
            )
            """
        )



def hash_password(password, salt):
    return hashlib.pbkdf2_hmac(
        "sha256",
        password.encode("utf-8"),
        salt,
        200_000,
    ).hex()


def create_user(username, password):
    username = username.strip()
    salt = secrets.token_bytes(16)
    password_hash = hash_password(password, salt)

    try:
        with get_connection() as connection:
            connection.execute(
                """
                INSERT INTO users (username, password_hash, password_salt)
                VALUES (?, ?, ?)
                """,
                (username, password_hash, salt.hex()),
            )
        return True, "Account created. Please log in."
    except sqlite3.IntegrityError:
        return False, "That username already exists. Please choose another."


def verify_user(username, password):
    with get_connection() as connection:
        user = connection.execute(
            "SELECT * FROM users WHERE username = ?",
            (username.strip(),),
        ).fetchone()

    if user is None:
        return None

    salt = bytes.fromhex(user["password_salt"])
    submitted_hash = hash_password(password, salt)

    if secrets.compare_digest(submitted_hash, user["password_hash"]):
        return {"id": user["id"], "username": user["username"]}

    return None

def get_or_create_google_user(google_sub, email):
    """Find or create a TED user linked to a Google account."""

    if not google_sub or not email:
        raise ValueError("Google account ID and email are required.")

    with get_connection() as connection:
        # Check whether this Google account already exists
        user = connection.execute(
            """
            SELECT users.id, users.username
            FROM oauth_accounts
            JOIN users ON users.id = oauth_accounts.user_id
            WHERE oauth_accounts.provider = ?
              AND oauth_accounts.provider_subject = ?
            """,
            ("google", google_sub),
        ).fetchone()

        if user:
            return {
                "id": user["id"],
                "username": user["username"],
            }

        # Generate a unique TED username
        email_prefix = email.split("@")[0].lower()
        safe_prefix = "".join(
            char for char in email_prefix
            if char.isalnum() or char in "._-"
        )[:20]

        username = f"google_{safe_prefix}_{secrets.token_hex(4)}"

        # Generate an inaccessible random password for this account
        random_password = secrets.token_urlsafe(32)
        salt = secrets.token_bytes(16)
        password_hash = hash_password(random_password, salt)

        cursor = connection.execute(
            """
            INSERT INTO users (username, password_hash, password_salt)
            VALUES (?, ?, ?)
            """,
            (username, password_hash, salt.hex()),
        )

        user_id = cursor.lastrowid

        # Link the Google identity to the TED user
        connection.execute(
            """
            INSERT INTO oauth_accounts
            (provider, provider_subject, user_id)
            VALUES (?, ?, ?)
            """,
            ("google", google_sub, user_id),
        )

    return {
        "id": user_id,
        "username": username,
    }



def get_saved_titles(user_id):
    with get_connection() as connection:
        rows = connection.execute(
            """
            SELECT talk_title
            FROM watchlist
            WHERE user_id = ?
            ORDER BY id DESC
            """,
            (user_id,),
        ).fetchall()

    return [row["talk_title"] for row in rows]


def save_title(user_id, title):
    with get_connection() as connection:
        connection.execute(
            """
            INSERT OR IGNORE INTO watchlist (user_id, talk_title)
            VALUES (?, ?)
            """,
            (user_id, title),
        )


def delete_title(user_id, title):
    with get_connection() as connection:
        connection.execute(
            "DELETE FROM watchlist WHERE user_id = ? AND talk_title = ?",
            (user_id, title),
        )

# =========================================================
# WATCH HISTORY FUNCTIONALITY
# =========================================================

def record_watch_event(user_id, title):
    with get_connection() as connection:
        connection.execute(
            """
            INSERT INTO watch_events (user_id, talk_title, event_type)
            VALUES (?, ?, 'watch_click')
            """,
            (user_id, title),
        )


def add_to_history(user_id, title):
    with get_connection() as connection:
        connection.execute(
            """
            INSERT INTO watch_history (user_id, talk_title)
            VALUES (?, ?)
            ON CONFLICT(user_id, talk_title)
            DO UPDATE SET watched_at = CURRENT_TIMESTAMP
            """,
            (user_id, title),
        )


def get_watch_history(user_id):
    with get_connection() as connection:
        rows = connection.execute(
            """
            SELECT talk_title, watched_at
            FROM watch_history
            WHERE user_id = ?
            ORDER BY watched_at DESC
            """,
            (user_id,),
        ).fetchall()

    return rows


def remove_from_history(user_id, title):
    with get_connection() as connection:
        connection.execute(
            """
            DELETE FROM watch_history
            WHERE user_id = ? AND talk_title = ?
            """,
            (user_id, title),
        )


def get_like_count(title):
    with get_connection() as connection:
        row = connection.execute(
            "SELECT COUNT(*) AS total FROM talk_likes WHERE talk_title = ?",
            (title,),
        ).fetchone()

    return row["total"]


def has_user_liked(user_id, title):
    with get_connection() as connection:
        row = connection.execute(
            """
            SELECT 1 FROM talk_likes
            WHERE user_id = ? AND talk_title = ?
            """,
            (user_id, title),
        ).fetchone()

    return row is not None


def toggle_like(user_id, title):
    with get_connection() as connection:
        existing = connection.execute(
            """
            SELECT id FROM talk_likes
            WHERE user_id = ? AND talk_title = ?
            """,
            (user_id, title),
        ).fetchone()

        if existing:
            connection.execute(
                """
                DELETE FROM talk_likes
                WHERE user_id = ? AND talk_title = ?
                """,
                (user_id, title),
            )
            return False

        connection.execute(
            """
            INSERT INTO talk_likes (user_id, talk_title)
            VALUES (?, ?)
            """,
            (user_id, title),
        )
        return True
    # =========================================================
# COMMENT FUNCTIONALITY
# =========================================================

def add_comment(user_id, title, comment):
    comment = comment.strip()

    if not comment or len(comment) > 1000:
        return False

    with get_connection() as connection:
        connection.execute(
            """
            INSERT INTO talk_comments
            (user_id, talk_title, comment)
            VALUES (?, ?, ?)
            """,
            (user_id, title, comment),
        )

    return True


def get_comments(title):
    with get_connection() as connection:
        return connection.execute(
            """
            SELECT
                talk_comments.id,
                talk_comments.user_id,
                users.username,
                talk_comments.comment,
                talk_comments.created_at
            FROM talk_comments
            JOIN users ON users.id = talk_comments.user_id
            WHERE talk_comments.talk_title = ?
            ORDER BY talk_comments.id DESC
            """,
            (title,),
        ).fetchall()


def delete_comment(comment_id, user_id):
    with get_connection() as connection:
        connection.execute(
            """
            DELETE FROM talk_comments
            WHERE id = ? AND user_id = ?
            """,
            (comment_id, user_id),
        )


def save_app_feedback(user_id, overall_rating, recommendation_rating, suggestions=""):
    with get_connection() as connection:
        connection.execute(
            """
            INSERT INTO app_feedback
            (user_id, overall_rating, recommendation_rating, suggestions)
            VALUES (?, ?, ?, ?)
            ON CONFLICT(user_id)
            DO UPDATE SET
                overall_rating = excluded.overall_rating,
                recommendation_rating = excluded.recommendation_rating,
                suggestions = excluded.suggestions,
                created_at = CURRENT_TIMESTAMP
            """,
            (user_id, overall_rating, recommendation_rating, suggestions.strip()),
        )


def get_app_feedback(user_id):
    with get_connection() as connection:
        return connection.execute(
            """
            SELECT overall_rating, recommendation_rating, suggestions
            FROM app_feedback
            WHERE user_id = ?
            """,
            (user_id,),
        ).fetchone()


    # =========================================================
# USER FEEDBACK FUNCTIONALITY
# =========================================================

def save_feedback(user_id, title, feedback, reason=""):
    with get_connection() as connection:
        connection.execute(
            """
            INSERT INTO user_feedback
            (user_id, talk_title, feedback, reason)
            VALUES (?, ?, ?, ?)
            ON CONFLICT(user_id, talk_title)
            DO UPDATE SET
                feedback = excluded.feedback,
                reason = excluded.reason,
                created_at = CURRENT_TIMESTAMP
            """,
            (user_id, title, feedback, reason.strip()),
        )


def get_user_feedback(user_id, title):
    with get_connection() as connection:
        return connection.execute(
            """
            SELECT feedback, reason
            FROM user_feedback
            WHERE user_id = ? AND talk_title = ?
            """,
            (user_id, title),
        ).fetchone()


def get_feedback_count(title):
    with get_connection() as connection:
        return connection.execute(
            """
            SELECT
                COUNT(*) AS total,
                SUM(CASE WHEN feedback = 'Relevant' THEN 1 ELSE 0 END)
                    AS relevant,
                SUM(CASE WHEN feedback = 'Not Relevant' THEN 1 ELSE 0 END)
                    AS not_relevant
            FROM user_feedback
            WHERE talk_title = ?
            """,
            (title,),
        ).fetchone()



# USER THEME PREFERENCES
def get_user_theme(user_id):
    with get_connection() as connection:
        row = connection.execute(
            "SELECT theme FROM user_preferences WHERE user_id = ?",
            (user_id,),
        ).fetchone()

    return row["theme"] if row else "Dark"


def save_user_theme(user_id, theme):
    if theme not in ("Dark", "Light"):
        return

    with get_connection() as connection:
        connection.execute(
            """
            INSERT INTO user_preferences (user_id, theme)
            VALUES (?, ?)
            ON CONFLICT(user_id)
            DO UPDATE SET theme = excluded.theme
            """,
            (user_id, theme),
        )


initialize_database()

# =========================================================
# 3. LOAD AND VALIDATE PROJECT DATA
# =========================================================
@st.cache_data
def load_data():
    if not DATA_PATH.exists():
        raise FileNotFoundError(f"Dataset not found: {DATA_PATH}")

    if not RECOMMENDATION_PATH.exists():
        raise FileNotFoundError(
            f"Recommendation file not found: {RECOMMENDATION_PATH}"
        )

    talks = pd.read_csv(DATA_PATH)
    recommendations = pd.read_csv(RECOMMENDATION_PATH)

    # Load TED thumbnail information when the thumbnail file exists.
    if THUMBNAIL_PATH.exists():
        thumbnails = pd.read_csv(THUMBNAIL_PATH)

        required_thumbnail_columns = {
            "url",
            "thumbnail_url",
            "status",
        }
        missing_thumbnail_columns = (
            required_thumbnail_columns - set(thumbnails.columns)
        )

        if missing_thumbnail_columns:
            raise ValueError(
                "Thumbnail file is missing columns: "
                f"{sorted(missing_thumbnail_columns)}"
            )

        thumbnails = thumbnails[
            thumbnails["status"].eq("success")
            & thumbnails["thumbnail_url"].notna()
            & thumbnails["thumbnail_url"].astype(str).str.strip().ne("")
        ][["url", "thumbnail_url"]].drop_duplicates(
            subset=["url"]
        )

        talks = talks.merge(
            thumbnails,
            on="url",
            how="left",
            validate="one_to_one",
        )
    else:
        talks["thumbnail_url"] = None

    required_talk_columns = {
        "url",
        "title",
        "main_speaker",
        "description",
        "duration",
        "tags",
    }
    required_recommendation_columns = {
        "test_talk",
        "rank",
        "recommended_talk",
    }

    missing_talk_columns = required_talk_columns - set(talks.columns)
    missing_recommendation_columns = (
        required_recommendation_columns - set(recommendations.columns)
    )

    if missing_talk_columns:
        raise ValueError(
            f"Dataset is missing columns: {sorted(missing_talk_columns)}"
        )

    if missing_recommendation_columns:
        raise ValueError(
            "Recommendation file is missing columns: "
            f"{sorted(missing_recommendation_columns)}"
        )

    return talks, recommendations

def normalize_title(title):
    return " ".join(
        str(title).replace("\xa0", " ").split()
    ).casefold()


@st.cache_data
def load_bert_artifacts():
    import numpy as np

    embeddings_path = ROOT / "bert_embeddings.npy"
    titles_path = ROOT / "bert_titles.npy"

    if not embeddings_path.exists() or not titles_path.exists():
        raise FileNotFoundError(
            "BERT embedding files are missing from the project root."
        )

    embeddings = np.load(embeddings_path, allow_pickle=False)
    bert_titles = np.load(titles_path, allow_pickle=True)
    if embeddings.shape != (len(bert_titles), 384):
        raise ValueError("BERT embeddings and titles are misaligned.")

    if not np.isfinite(embeddings).all():
        raise ValueError("BERT embeddings contain invalid values.")

    normalized_titles = [
        normalize_title(title) for title in bert_titles
    ]

    if len(set(normalized_titles)) != len(normalized_titles):
        raise ValueError("Duplicate normalized titles in BERT artifacts.")

    return embeddings, normalized_titles


@st.cache_resource
def load_semantic_model():
    from importlib import import_module

    try:
        sentence_transformers = import_module("sentence_transformers")
    except ModuleNotFoundError:
        return None

    return sentence_transformers.SentenceTransformer("all-MiniLM-L6-v2")



try:
    talks, recommendations = load_data()
except Exception as error:
    st.error(f"Unable to load project data: {error}")
    st.stop()


# =========================================================
# 4. CLEAN DATA FOR DISPLAY
# =========================================================
def parse_tags(value):
    try:
        parsed = ast.literal_eval(str(value))
        if isinstance(parsed, list):
            return [
                str(tag).strip()
                for tag in parsed
                if str(tag).strip()
            ]
    except (ValueError, SyntaxError, TypeError):
        pass

    # Some datasets may store tags as comma-separated text.
    if pd.notna(value):
        return [
            tag.strip().strip("'\"")
            for tag in str(value).split(",")
            if tag.strip()
        ]

    return []


talks = talks.copy()
recommendations = recommendations.copy()

talks["title"] = (
    talks["title"]
    .fillna("Untitled Talk")
    .astype(str)
    .str.strip()
)
recommendations["test_talk"] = (
    recommendations["test_talk"].astype(str).str.strip()
)
recommendations["recommended_talk"] = (
    recommendations["recommended_talk"].astype(str).str.strip()
)
talks["main_speaker"] = (
    talks["main_speaker"].fillna("Unknown Speaker").astype(str)
)
talks["description"] = talks["description"].fillna("").astype(str)
talks["tags"] = talks["tags"].fillna("").astype(str)
talks["topic_list"] = talks["tags"].apply(parse_tags)
def personalize_recommendations(results, user_id):
    """Rerank existing Hybrid RRF candidates using user preferences."""

    if results.empty:
        return results

    with get_connection() as connection:

        explicit_rows = connection.execute(
            """
            SELECT topic FROM user_interests
            WHERE user_id = ?
            """,
            (user_id,),
        ).fetchall()

        learned_rows = connection.execute(
            """
            SELECT topic, score FROM user_topic_preferences
            WHERE user_id = ?
            """,
            (user_id,),
        ).fetchall()

    explicit_interests = {
        row["topic"].strip().casefold()
        for row in explicit_rows
    }

    learned_preferences = {
        row["topic"].strip().casefold(): float(row["score"])
        for row in learned_rows
    }

    title_topic_lookup = {
        normalize_title(row["title"]): row["topic_list"]
        for _, row in talks.iterrows()
    }

    personalized = results.copy()

    personal_scores = []

    for _, recommendation in personalized.iterrows():

        title = normalize_title(recommendation["recommended_talk"])

        candidate_topics = title_topic_lookup.get(title, [])

        score = 0.0

        for topic in candidate_topics:

            topic_key = str(topic).strip().casefold()

            if topic_key in explicit_interests:
                score += 5.0

            score += learned_preferences.get(topic_key, 0.0)

        personal_scores.append(score)

    personalized["_personal_score"] = personal_scores

    # Normalize original Hybrid RRF scores
    base = personalized["rrf_score"].astype(float)

    base_range = base.max() - base.min()

    if base_range > 0:
        base_normalized = (base - base.min()) / base_range
    else:
        base_normalized = pd.Series(0.5, index=personalized.index)

    # Normalize personalization scores while retaining negative feedback
    personal = personalized["_personal_score"]

    personal_scale = personal.abs().max()

    if personal_scale > 0:
        personal_normalized = personal / personal_scale
    else:
        personal_normalized = pd.Series(0.0, index=personalized.index)

    # 75% original recommendation + 25% personalization
    personalized["_final_score"] = (
        0.75 * base_normalized
        + 0.25 * personal_normalized
    )

    return (
        personalized.sort_values(
            ["_final_score", "rank"],
            ascending=[False, True],
            kind="stable",
        )
        .drop(columns=["_personal_score", "_final_score"])
    )

def refresh_user_topic_preferences(user_id):
    """Recalculate learned topic preferences from real user activity."""

    title_topics = {}

    for _, talk in talks.iterrows():
        title_key = normalize_title(talk["title"])
        title_topics[title_key] = talk["topic_list"]

    activity_weights = []

    with get_connection() as connection:

        likes = connection.execute(
            "SELECT talk_title FROM talk_likes WHERE user_id = ?",
            (user_id,),
        ).fetchall()

        watchlist_items = connection.execute(
            "SELECT talk_title FROM watchlist WHERE user_id = ?",
            (user_id,),
        ).fetchall()

        watch_events = connection.execute(
            """
            SELECT talk_title, COUNT(*) AS event_count
            FROM watch_events
            WHERE user_id = ? AND event_type = 'watch_click'
            GROUP BY talk_title
            """,
            (user_id,),
        ).fetchall()

        feedback_items = connection.execute(
            """
            SELECT talk_title, feedback
            FROM user_feedback
            WHERE user_id = ?
            """,
            (user_id,),
        ).fetchall()

        # Explicit likes
        for row in likes:
            activity_weights.append((row["talk_title"], 3))

        # Watchlist
        for row in watchlist_items:
            activity_weights.append((row["talk_title"], 2))

        # Repeated watch clicks, capped at 3 points per talk
        for row in watch_events:
            weight = min(row["event_count"], 3)
            activity_weights.append((row["talk_title"], weight))

        # Feedback, when available
        positive_words = (
            "like", "helpful", "relevant", "positive", "thumbs_up"
        )
        negative_words = (
            "dislike", "not interested", "not relevant",
            "negative", "thumbs_down"
        )

        for row in feedback_items:
            feedback = str(row["feedback"]).strip().casefold()

            if any(word in feedback for word in negative_words):
                activity_weights.append((row["talk_title"], -3))

            elif any(word in feedback for word in positive_words):
                activity_weights.append((row["talk_title"], 3))

    # Convert activity into topic scores
    topic_scores = {}

    for title, weight in activity_weights:
        matched_topics = title_topics.get(normalize_title(title), [])

        for topic in matched_topics:
            topic_key = str(topic).strip().casefold()

            if topic_key:
                topic_scores[topic_key] = (
                    topic_scores.get(topic_key, 0) + weight
                )

    # Replace old scores instead of incrementing them.
    # This makes repeated app reruns safe.
    with get_connection() as connection:

        connection.execute(
            "DELETE FROM user_topic_preferences WHERE user_id = ?",
            (user_id,),
        )

        if topic_scores:
            connection.executemany(
                """
                INSERT INTO user_topic_preferences
                    (user_id, topic, score)
                VALUES (?, ?, ?)
                """,
                [
                    (user_id, topic, score)
                    for topic, score in topic_scores.items()
                ],
            )

    return topic_scores
talks["duration"] = pd.to_numeric(talks["duration"], errors="coerce")

if "views" in talks.columns:
    talks["views"] = pd.to_numeric(
        talks["views"], errors="coerce"
    ).fillna(0)
else:
    talks["views"] = 0

recommendations["rank"] = pd.to_numeric(
    recommendations["rank"], errors="coerce"
)
recommendations = recommendations.dropna(
    subset=["test_talk", "recommended_talk", "rank"]
)
recommendations["rank"] = recommendations["rank"].astype(int)


# =========================================================
# 5. SESSION STATE
# =========================================================
if "authenticated_user" not in st.session_state:
    st.session_state.authenticated_user = None

if "auth_provider" not in st.session_state:
    st.session_state.auth_provider = None

if "auth_message" not in st.session_state:
    st.session_state.auth_message = None

if "auth_message_type" not in st.session_state:
    st.session_state.auth_message_type = "info"

# GOOGLE LOGIN SESSION
if (
    st.session_state.authenticated_user is None
    and st.user.is_logged_in
):
    google_sub = st.user.get("sub")
    google_email = st.user.get("email")
    email_verified = st.user.get("email_verified", False)

    if google_sub and google_email and email_verified:
        google_user = get_or_create_google_user(
            google_sub,
            google_email,
        )

        st.session_state.authenticated_user = google_user
        st.session_state.auth_provider = "google"
    else:
        st.error(
            "Google account information is incomplete "
            "or the email is not verified."
        )



# =========================================================
# 6. DARK TED-STYLE DESIGN
# =========================================================
st.markdown(
    """
    <style>
    :root {
        color-scheme: dark;
    }

    .stApp,
    [data-testid="stAppViewContainer"],
    [data-testid="stMain"],
    [data-testid="stMainBlockContainer"] {
        background: #090909 !important;
        color: #f5f5f5 !important;
    }

    [data-testid="stHeader"] {
        background: rgba(9, 9, 9, 0.96) !important;
    }

    [data-testid="stSidebar"] {
        background: #15151c !important;
    }
footer, #MainMenu {
    visibility: hidden;
}

    .block-container {
        max-width: 1450px;
        padding-top: 1.5rem;
        padding-bottom: 3rem;
    }

    h1, h2, h3, h4, p, label, [data-testid="stMarkdownContainer"] {
        color: #f5f5f5;
    }

.hero {
    position: relative;
    min-height: 300px;
    display: flex;
    flex-direction: column;
    justify-content: center;
    overflow: hidden;

    background:
        linear-gradient(
            90deg,
            rgba(0, 0, 0, 0.90),
            rgba(0, 0, 0, 0.25)
        ),
        url("data:image/png;base64,IMAGE_WILL_BE_LOADED_BY_PYTHON");

    background-size: cover;
    background-position: center;
    background-repeat: no-repeat;

    border: 1px solid #351010;
    border-radius: 14px;
    padding: 42px 48px;
    margin: 18px 0 24px;

    animation: fadeIn 0.8s ease;
}

.hero-content {
    position: relative;
    z-index: 2;
    max-width: 750px;
}

.hero-label {
    color: #ff4545;
    font-size: 12px;
    font-weight: 800;
    letter-spacing: 3px;
    margin-bottom: 14px;
    text-transform: uppercase;
}

.hero h1 {
    color: #ffffff;
    font-size: clamp(32px, 4vw, 48px);
    font-weight: 800;
    line-height: 1.15;
    margin-bottom: 16px;
}

.hero h1 .accent {
    color: #ff3030;
}

.hero p {
    color: #e0e0e0;
    font-size: 18px;
    line-height: 1.6;
    margin-bottom: 0;
}

.accent {
    color: #ff3030;
}
.talk-card {
    animation: cardReveal 0.65s ease both;
    transition: transform 0.3s ease,
                box-shadow 0.3s ease,
                border-color 0.3s ease;
    background: linear-gradient(145deg, #202020, #151515);
    border: 1px solid #383838;
    border-radius: 14px;
    padding: 20px;
    margin: 8px 0 18px;
    box-shadow: 0 4px 14px rgba(0, 0, 0, 0.18);
}

.talk-card-unified {
    display: flex;
    flex-direction: column;
    height: 430px;
    padding: 0;
    overflow: hidden;
    box-sizing: border-box;
}

..talk-card-unified-image {
    display: block;
    width: 100% !important;
    max-width: none !important;
    height: 180px;
    min-height: 180px;
    object-fit: contain;
object-position: center center;
background: #111111;
    align-self: stretch;
    flex-shrink: 0;
    box-sizing: border-box;
}

.talk-card-unified .talk-card-content {
    display: flex;
    flex: 1;
    flex-direction: column;
    min-height: 0;
    padding: 16px 18px 18px;
    overflow: hidden;
}
.talk-card-unified .talk-card-content .talk-description {
    display: -webkit-box;
    -webkit-box-orient: vertical;
    -webkit-line-clamp: 5;
    overflow: hidden;
    margin-bottom: 0;
}

.talk-card:hover {
    border-color: #ed2525;
    transform: translateY(-5px);
    box-shadow: 0 10px 28px rgba(230, 30, 30, 0.22);
}

/* TED THUMBNAIL ANIMATION */

div[data-testid="stImage"] img {
    transition: transform 0.4s ease,
                filter 0.4s ease;
    border-radius: 10px;
}

div[data-testid="stImage"]:hover img {
    transform: scale(1.035);
    filter: brightness(1.08);
}

    .talk-card-duration {
        color: #ff4545;
        font-size: 12px;
        font-weight: 700;
        margin-bottom: 9px;
    }

    .talk-card h3 {
        color: #ffffff;
        font-size: 17px;
        font-weight: 750;
        line-height: 1.4;
        min-height: 48px;
        margin: 0 0 10px;
    }

    .talk-card .talk-speaker {
        color: #ff5555;
        font-size: 13px;
        font-weight: 600;
    }

    .talk-card .talk-description {
        color: #bdbdbd;
        font-size: 13px;
        line-height: 1.5;
    }

/* Horizontal recommendation carousel */
.st-key-recommendation_carousel [data-testid="stHorizontalBlock"],
.st-key-trending_carousel [data-testid="stHorizontalBlock"] {
    display: flex !important;
    flex-wrap: nowrap !important;
    gap: 16px;
    overflow-x: auto !important;
    overflow-y: hidden !important;
    padding: 12px 4px 22px;
    scroll-behavior: smooth;
    scroll-snap-type: x mandatory;
}

.st-key-recommendation_carousel [data-testid="column"],
.st-key-trending_carousel [data-testid="column"] {
    flex: 0 0 320px !important;
    min-width: 320px !important;
    width: 320px !important;
    scroll-snap-align: start;
}

.st-key-recommendation_carousel [data-testid="stHorizontalBlock"]::-webkit-scrollbar,
.st-key-trending_carousel [data-testid="stHorizontalBlock"]::-webkit-scrollbar {
    height: 8px;
}

.st-key-recommendation_carousel [data-testid="stHorizontalBlock"]::-webkit-scrollbar-thumb,
.st-key-trending_carousel [data-testid="stHorizontalBlock"]::-webkit-scrollbar-thumb {
    background: #ed2525;
    border-radius: 10px;
}

   .section-title {
    border-left: 4px solid #ed2525;
    padding-left: 12px;
    margin-top: 24px;
    margin-bottom: 14px;
    font-size: 23px !important;
    font-weight: 750;
    line-height: 1.3;
}

/* TED STYLE TOPIC BUTTONS */

.st-key-home_topic_0 button,
.st-key-home_topic_1 button,
.st-key-home_topic_2 button,
.st-key-home_topic_3 button,
.st-key-home_topic_4 button,
.st-key-home_topic_5 button {
    background: #202027 !important;
    color: #ffffff !important;
    border: 1px solid #38383f !important;
    border-radius: 25px !important;
    min-height: 42px;
    font-size: 13px;
    font-weight: 600;
    transition: all 0.2s ease;
}

.st-key-home_topic_0 button:hover,
.st-key-home_topic_1 button:hover,
.st-key-home_topic_2 button:hover,
.st-key-home_topic_3 button:hover,
.st-key-home_topic_4 button:hover,
.st-key-home_topic_5 button:hover {
    background: #351313 !important;
    border-color: #ed2525 !important;
    color: #ffffff !important;
}
    [data-testid="stMetric"] {
        background: #17171d;
        border: 1px solid #33333a;
        border-radius: 13px;
        padding: 15px;
    }

    [data-testid="stMetricLabel"],
    [data-testid="stMetricValue"] {
        color: #ffffff !important;
    }

    [data-baseweb="input"] > div,
    [data-baseweb="textarea"] > div,
    [data-baseweb="select"] > div {
        background: #202027 !important;
        border: 1px solid #4a4a54 !important;
        color: #ffffff !important;
    }

    [data-baseweb="input"] input,
    [data-baseweb="textarea"] textarea {
        color: #ffffff !important;
        background: transparent !important;
    }

    [data-baseweb="select"] * {
        color: #ffffff !important;
    }

    [data-testid="stWidgetLabel"] p {
        color: #eeeeee !important;
    }

    [data-baseweb="popover"],
    [role="listbox"] {
        background: #202027 !important;
        color: #ffffff !important;
    }

    div.stButton > button,
    div.stFormSubmitButton > button {
        background: #ed2525;
        color: #ffffff;
        border: 1px solid #ed2525;
        border-radius: 24px;
        font-weight: 650;
        transition: all 0.2s ease;
    }

    div.stButton > button:hover,
    div.stFormSubmitButton > button:hover {
        background: #ff4545;
        border-color: #ff4545;
        color: #ffffff;
    }

    [data-testid="stRadio"] label {
        color: #ffffff !important;
    }

    hr {
        border-color: #33333a;
    }

@keyframes fadeIn {
    from {
        opacity: 0;
        transform: translateY(12px);
    }
    to {
        opacity: 1;
        transform: translateY(0);
    }
}

@keyframes cardReveal {
    from {
        opacity: 0;
        transform: translateY(20px);
    }
    to {
        opacity: 1;
        transform: translateY(0);
    }
}

@media (prefers-reduced-motion: reduce) {
    *,
    *::before,
    *::after {
        animation-duration: 0.01ms !important;
        transition-duration: 0.01ms !important;
    }
}
    </style>
    """,
    unsafe_allow_html=True,
)

# =========================================================
# TED HERO IMAGE BACKGROUND
# =========================================================
if hero_image_base64:
    st.markdown(
        f"""
        <style>
        .hero {{
            background-image:
                linear-gradient(
                    90deg,
                    rgba(0, 0, 0, 0.90),
                    rgba(0, 0, 0, 0.25)
                ),
                url("data:image/png;base64,{hero_image_base64}") !important;
            background-size: cover !important;
            background-position: center !important;
            background-repeat: no-repeat !important;
        }}
        </style>
        """,
        unsafe_allow_html=True,
    )



# =========================================================
# 7. REUSABLE UI FUNCTIONS
# =========================================================
def safe_text(value):
    return html.escape(str(value))


def format_duration(seconds):
    if pd.isna(seconds):
        return "Duration unavailable"

    total_minutes = max(0, int(seconds) // 60)
    hours, minutes = divmod(total_minutes, 60)

    if hours:
        return f"{hours} hr {minutes} min"

    return f"{minutes} min"

def clean_transcript(transcript):
    if pd.isna(transcript) or not str(transcript).strip():
        return ""

    # Replace corrupted transcript markers with line breaks
    cleaned = str(transcript).replace("_é\x89", "\n")

    # Remove empty lines and preserve readable formatting
    lines = [
        line.strip()
        for line in cleaned.splitlines()
        if line.strip()
    ]

    return "\n".join(lines)



def render_talk_card(
    talk,
    user_id,
    show_save_button=True,
    key_prefix="card",
    unified=False,
):
    title = str(talk["title"])
    speaker = str(talk["main_speaker"])
    description = str(talk["description"])

    safe_title = safe_text(title)
    safe_speaker = safe_text(speaker)
    safe_description = safe_text(description[:160])

    duration = format_duration(talk["duration"])

    # TED thumbnail and talk information
    thumbnail_url = talk.get("thumbnail_url")

    if unified:
        image_markup = ""

        if pd.notna(thumbnail_url) and str(thumbnail_url).strip():
            raw_thumbnail_url = str(thumbnail_url).strip()
            parsed_thumbnail_url = urlparse(raw_thumbnail_url)
            thumbnail_host = (
                parsed_thumbnail_url.hostname or ""
            ).lower()

            trusted_thumbnail_host = (
                thumbnail_host == "tedcdn.com"
                or thumbnail_host.endswith(".tedcdn.com")
                or thumbnail_host == "amazonaws.com"
                or thumbnail_host.endswith(".amazonaws.com")
            )

            if (
                parsed_thumbnail_url.scheme == "https"
                and trusted_thumbnail_host
            ):
                safe_thumbnail_url = html.escape(
                    raw_thumbnail_url,
                    quote=True,
                )
                image_markup = (
                    f'<img class="talk-card-unified-image" '
                    f'src="{safe_thumbnail_url}" '
                    f'alt="{safe_title}" '
                    f'style="display:block; width:100% !important; '
                    f'max-width:none !important; height:180px; '
                    f'object-fit:contain; object-position:center center; '
                    f'background:#111111; flex-shrink:0;">'
                )
        st.markdown(
            f"""
<div class="talk-card talk-card-unified">
    {image_markup}
    <div class="talk-card-content">
        <div class="talk-card-duration">{duration}</div>
        <h3>{safe_title}</h3>
        <p class="talk-speaker">{safe_speaker}</p>
        <p class="talk-description">{safe_description}</p>
    </div>
</div>
            """,
            unsafe_allow_html=True,
        )

    else:
        if pd.notna(thumbnail_url) and str(thumbnail_url).strip():
            st.image(
                str(thumbnail_url).strip(),
                use_container_width=True,
            )

        st.markdown(
            f"""
<div class="talk-card">
    <div class="talk-card-duration">{duration}</div>
    <h3>{safe_title}</h3>
    <p class="talk-speaker">{safe_speaker}</p>
    <p class="talk-description">{safe_description}</p>
</div>
            """,
            unsafe_allow_html=True,
        )

    # TED video playback using the official TED embed player
    talk_url = str(talk.get("url", "")).strip()
    parsed_url = urlparse(talk_url)

    if (
        parsed_url.hostname in {"ted.com", "www.ted.com"}
        and parsed_url.path.startswith("/talks/")
    ):
        talk_slug = parsed_url.path.rstrip("/").split("/")[-1]
        embed_url = f"https://embed.ted.com/talks/{talk_slug}"

        player_key = f"{key_prefix}_{title}"

        if st.button(
            "▶ Watch TED Talk",
            key=f"watch_{player_key}",
            use_container_width=True,
        ):
            st.session_state["active_ted_player"] = player_key
            add_to_history(user_id, title)
            record_watch_event(user_id, title)
            st.rerun()

        if st.session_state.get("active_ted_player") == player_key:
            st.components.v1.html(
                f"""
                <iframe
                    src="{embed_url}"
                    width="100%"
                    height="315"
                    style="border:0;"
                    allow="accelerometer; autoplay; encrypted-media;
                           gyroscope; picture-in-picture; fullscreen"
                    allowfullscreen
                ></iframe>
                """,
                height=330,
                scrolling=False,
            )

    st.markdown(f"[Open original talk on TED]({talk_url})")

    # Full TED Talk transcript
    transcript = clean_transcript(talk.get("transcript", ""))

    with st.expander("📖 Read Full Transcript"):
        if transcript:
            st.text(transcript)
        else:
            st.info("Transcript is not available for this talk.")

    # Like functionality
    like_count = get_like_count(title)
    user_liked = has_user_liked(user_id, title)

    like_label = "❤️ Liked" if user_liked else "🤍 Like"

    if st.button(
        f"{like_label} ({like_count})",
        key=f"like_{key_prefix}_{title}",
        use_container_width=True,
    ):
        toggle_like(user_id, title)
        st.rerun()
    # Comment functionality
    comments = get_comments(title)

    with st.expander(f"💬 Comments ({len(comments)})"):

        with st.form(key=f"comment_form_{key_prefix}_{title}"):

            comment_text = st.text_area(
                "Write your comment",
                max_chars=1000,
                key=f"comment_input_{key_prefix}_{title}",
            )

            submitted = st.form_submit_button("Post Comment")

            if submitted:
                if add_comment(user_id, title, comment_text):
                    st.success("Comment posted successfully!")
                    st.rerun()
                else:
                    st.warning("Please enter a valid comment.")

        # Display existing comments
        if comments:
            for comment in comments:

                username = safe_text(comment["username"] or "User")

                st.markdown(f"**{username}**")
                st.write(comment["comment"])
                st.caption(comment["created_at"])

                # Allow users to delete their own comments
                if comment["user_id"] == user_id:
                    if st.button(
                        "🗑️ Delete",
                        key=f"delete_comment_{key_prefix}_{comment['id']}",
                    ):
                        delete_comment(comment["id"], user_id)
                        st.rerun()

                st.divider()

        else:
            st.info("No comments yet. Be the first to comment!")





    # Watchlist functionality
        # Share functionality
    if talk_url:
        share_text = f"Check out this TED Talk: {title} - {talk_url}"
        whatsapp_url = f"https://wa.me/?text={quote(share_text)}"

        st.link_button(
            "📤 Share on WhatsApp",
            whatsapp_url,
            use_container_width=True,
        )
    if show_save_button:

        saved_titles = get_saved_titles(user_id)

        if title in saved_titles:

            st.caption("⭐ Saved to your watchlist")

        else:

            if st.button(
                "＋ Add to Watchlist",
                key=f"save_{key_prefix}_{title}",
                use_container_width=True,
            ):
                save_title(user_id, title)
                st.success("Talk saved to your watchlist.")
                st.rerun()


def render_auth_page():
    st.markdown(
        """
        <div class="hero">
            <h1>🎤 TED Talks <span class="accent">Discovery</span></h1>
            <p>Discover ideas. Explore perspectives. Keep learning.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    left, center, right = st.columns([1, 1.2, 1])


    with center:
        st.subheader("Welcome")

        mode = st.radio(
            "Choose an option",
            ["Login", "Sign Up"],
            horizontal=True,
            label_visibility="collapsed",
        )

        st.divider()

        if st.button(
            "🌐 Continue with Google",
            use_container_width=True,
        ):
            st.login("google")

        st.divider()

        if mode == "Login":

            with st.form("login_form"):
                username = st.text_input("Username")
                password = st.text_input("Password", type="password")
                submitted = st.form_submit_button(
                    "Login",
                    width="stretch",
                )

            if submitted:
                if not username.strip() or not password:
                    st.warning("Enter both username and password.")
                else:
                    user = verify_user(username, password)
                    if user:
                        st.session_state.authenticated_user = user
                        st.session_state.auth_provider = "local"
                        st.rerun()
                    else:
                        st.error("Incorrect username or password.")

        else:
            with st.form("signup_form"):
                username = st.text_input("Choose a username")
                password = st.text_input(
                    "Create password",
                    type="password",
                )
                confirm_password = st.text_input(
                    "Confirm password",
                    type="password",
                )
                submitted = st.form_submit_button(
                    "Create Account",
                    width="stretch",
                )

            if submitted:
                clean_username = username.strip()

                if len(clean_username) < 3:
                    st.warning(
                        "Username must contain at least 3 characters."
                    )
                elif len(password) < 8:
                    st.warning("Use a password with at least 8 characters.")
                elif password != confirm_password:
                    st.error("The passwords do not match.")
                else:
                    success, message = create_user(
                        clean_username,
                        password,
                    )

                    if success:
                        st.success(message)
                    else:
                        st.error(message)

        st.caption(
            "This is a local project demonstration. Do not use a real or "
            "reused password."
        )


# =========================================================
# 8. LOGIN GATE
# =========================================================
if st.session_state.authenticated_user is None:
    render_auth_page()
    st.stop()


current_user = st.session_state.authenticated_user
user_id = current_user["id"]
username = current_user["username"]

# Load the theme preference for the logged-in user
if st.session_state.get("theme_user_id") != user_id:
    saved_theme = get_user_theme(user_id)
    st.session_state.theme_selector = saved_theme
    st.session_state.active_theme = saved_theme
    st.session_state.theme_user_id = user_id
    # Apply Light Mode styling when selected
if st.session_state.active_theme == "Light":
    st.markdown(
        """
        <style>
        :root {
            color-scheme: light;
        }

        .stApp,
        [data-testid="stAppViewContainer"],
        [data-testid="stMain"],
        [data-testid="stMainBlockContainer"] {
            background: #f5f6fa !important;
            color: #202124 !important;
        }

        [data-testid="stHeader"] {
            background: #ffffff !important;
        }

        [data-testid="stSidebar"] {
            background: #ffffff !important;
        }
.talk-card {
    background: linear-gradient(145deg, #ffffff, #f0f1f5) !important;
    border: 1px solid #dedfe5 !important;
    box-shadow: 0 4px 14px rgba(0, 0, 0, 0.06);
}


        h1, h2, h3, h4, p, label,
        [data-testid="stMarkdownContainer"] {
            color: #202124;
        }

        .talk-card h3 {
            color: #202124 !important;
        }

        .talk-card .talk-description {
            color: #555555 !important;
        }

        .st-key-home_topic_0 button,
        .st-key-home_topic_1 button,
        .st-key-home_topic_2 button,
        .st-key-home_topic_3 button,
        .st-key-home_topic_4 button,
        .st-key-home_topic_5 button {
            background: #ffffff !important;
            color: #202124 !important;
            border-color: #dddddd !important;
        }

        [data-testid="stMetric"] {
            background: #ffffff !important;
            border-color: #dddddd !important;
        }

        [data-testid="stMetricLabel"],
        [data-testid="stMetricValue"] {
            color: #202124 !important;
        }

        [data-baseweb="input"] > div,
        [data-baseweb="textarea"] > div,
        [data-baseweb="select"] > div {
            background: #ffffff !important;
            border-color: #cccccc !important;
            color: #202124 !important;
        }

        [data-baseweb="input"] input,
        [data-baseweb="textarea"] textarea,
        [data-baseweb="select"] * {
            color: #202124 !important;
        }

        [data-testid="stWidgetLabel"] p,
        [data-testid="stRadio"] label {
            color: #202124 !important;
        }

        /* Profile dropdown - Light Mode */
[data-testid="stPopoverBody"],
[data-baseweb="popover"] {
    background: #ffffff !important;
    color: #202124 !important;
    border: 1px solid #dddddd !important;
}

[data-testid="stPopoverBody"] p,
[data-testid="stPopoverBody"] span,
[data-testid="stPopoverBody"] label,
[data-testid="stPopoverBody"] h1,
[data-testid="stPopoverBody"] h2,
[data-testid="stPopoverBody"] h3,
[data-testid="stPopoverBody"] [data-testid="stMarkdownContainer"] {
    color: #202124 !important;
}

[data-testid="stPopoverBody"] button {
    color: #202124 !important;
}

[role="listbox"] {
    background: #ffffff !important;
    color: #202124 !important;
}

        hr {
            border-color: #dddddd;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


# =========================================================
# 9. LEFT SIDEBAR AND NAVIGATION
# =========================================================

with st.sidebar:

    # TED LOGO
    st.markdown(
        "<h2><span style='color:#ff3030'>TED</span> Talks</h2>",
        unsafe_allow_html=True,
    )

    st.divider()

    # GOOGLE PROFILE
    if st.session_state.auth_provider == "google":
        profile_email = st.user.get("email")
        profile_picture = st.user.get("picture")

        if profile_picture:
            st.image(profile_picture, width=85)
        else:
            st.markdown("### 👤")

        st.markdown(f"**{username}**")

        if profile_email:
            st.caption(profile_email)

        st.caption("Google Account")

    else:
        st.markdown("### 👤")
        st.markdown(f"**{username}**")
        st.caption("Local Account")

    st.divider()

    # MAIN NAVIGATION
    st.markdown("### Navigation")
    selected_page = st.radio(
        "Go to",
        ["Home", "Explore", "My Watchlist", "My History", "User Profile", "Feedback", "Models", "About"],
        key="main_navigation",
        label_visibility="collapsed",
    )

    st.divider()


    # LOGOUT
    if st.button(
        "🚪 Logout",
        key="logout_button",
        use_container_width=True,
    ):
        st.session_state.authenticated_user = None
        st.session_state.auth_provider = None

        if st.user.is_logged_in:
            st.logout()
        else:
            st.rerun()


# =========================================================
# 10. HOME PAGE
# =========================================================

if selected_page == "Home":

    # HERO BANNER
    st.markdown(
        """
<div class="hero">
    <div class="hero-content">
        <p class="hero-label">IDEAS WORTH SPREADING</p>
        <h1>
            Discover. Learn. Be
            <span class="accent">Inspired.</span>
        </h1>
        <p>
            Get personalized TED Talk recommendations
            with the power of Machine Learning.
        </p>
    </div>
</div>
        """,
        unsafe_allow_html=True,
    )

    # HERO BUTTONS
    hero_col1, hero_col2, hero_space = st.columns([1, 1, 4])

    with hero_col1:
        st.button(
            "▶ Explore Now",
            key="hero_explore",
            type="primary",
            use_container_width=True,
            on_click=lambda: st.session_state.update(
                {"main_navigation": "Explore"}
            ),
        )

    with hero_col2:
        st.button(
            "\u2605 My Watchlist",
            key="hero_watchlist",
            use_container_width=True,
            on_click=lambda: st.session_state.update(
                {"main_navigation": "My Watchlist"}
            ),
        )


    # HOME PAGE SEARCH
    st.session_state.setdefault("home_search", "")

    search_col, mic_col, button_col = st.columns([5, 1, 1])

    # Chrome voice recognition
    with mic_col:
        voice_result = chrome_voice_component(
            key="home_voice_search",
            on_transcript_change=lambda: None,
            on_error_change=lambda: None,
        )

    # Update search box with newly recognized speech
    if (
        voice_result.transcript
        and voice_result.recognition_id
        != st.session_state.get("last_home_voice_recognition_id")
    ):
        st.session_state["home_search"] = voice_result.transcript
        st.session_state["last_home_voice_recognition_id"] = (
            voice_result.recognition_id
        )

    with search_col:
        st.text_input(
            "Search TED Talks",
            placeholder="Search for talks, topics or speakers...",
            key="home_search",
            label_visibility="collapsed",
        )

    with button_col:
        st.button(
            "Search",
            key="home_search_button",
            type="primary",
            use_container_width=True,
            on_click=lambda: st.session_state.update({
                "explore_search_query": st.session_state["home_search"],
                "main_navigation": "Explore",
            }),
        )

    # EXPLORE TOPICS
    st.markdown(
        "<h2 class='section-title'>Explore Topics</h2>",
        unsafe_allow_html=True,
    )

    home_topics = [
        "technology",
        "science",
        "design",
        "culture",
        "health",
        "innovation",
    ]

    topic_columns = st.columns(6)

    for index, topic in enumerate(home_topics):

        with topic_columns[index]:

            st.button(
                topic.title(),
                key=f"home_topic_{index}",
                use_container_width=True,
                on_click=lambda t=topic: st.session_state.update({
                    "explore_selected_topic": t,
                    "main_navigation": "Explore",
                }),
            )

    # RECOMMENDED FOR YOU
    st.markdown(
        "<h2 class='section-title'>Recommended for You</h2>",
        unsafe_allow_html=True,
    )

    st.caption(
        "Discover more talks using your Hybrid RRF recommendation model."
    )

    talk_titles = sorted(talks["title"].unique().tolist())

    # NATURAL LANGUAGE SEARCH FOR RECOMMENDATIONS
    search_query = st.text_input(
        "What would you like to learn?",
        placeholder="Example: How to become a topper...",
        key="home_recommendation_query",
    )

    if search_query.strip():

        import numpy as np

        with st.spinner("Finding relevant TED Talks..."):

            embeddings, normalized_titles = load_bert_artifacts()
            model = load_semantic_model()

            query_embedding = model.encode(
                search_query,
                convert_to_numpy=True,
                normalize_embeddings=True,
            )

            similarities = embeddings @ query_embedding
            top_indices = np.argsort(similarities)[::-1][:10]

            title_lookup = {
                normalize_title(title): title
                for title in talk_titles
            }

            candidate_talks = [
                title_lookup[normalized_titles[i]]
                for i in top_indices
                if normalized_titles[i] in title_lookup
            ]

        st.caption(
            "Select a relevant TED Talk to receive five recommendations."
        )

    else:
        candidate_talks = talk_titles

        st.caption(
            "Search by a question or select an existing TED Talk."
        )

    selected_talk = st.selectbox(
        "Choose a TED Talk",
        candidate_talks,
        key="home_recommendation",
    )

    if selected_talk:

        results = recommendations[
            recommendations["test_talk"] == selected_talk
        ].sort_values("rank").head(5).copy()

        refresh_user_topic_preferences(user_id)

        results = personalize_recommendations(
            results,
            user_id,
        )
        if results.empty:

            st.info(
                "No recommendations are available for this talk."
            )

        else:

            with st.container(key="recommendation_carousel"):

                recommendation_columns = st.columns(5)

                for index, (_, recommendation) in enumerate(
                    results.iterrows()
                ):

                    recommended_title = str(
                        recommendation["recommended_talk"]
                    )

                    details = talks[
                        talks["title"] == recommended_title
                    ]

                    if not details.empty:

                        with recommendation_columns[index]:

                            render_talk_card(
                                details.iloc[0],
                                user_id,
                                key_prefix=f"recommendation_{index}",
                                unified=True,
                            )


    # PERSONALIZED RECOMMENDATIONS FEED
    st.markdown(
        "<h2 class='section-title'>Recommended for You</h2>",
        unsafe_allow_html=True,
    )

    st.caption(
        "Talks selected based on your interests and viewing activity."
    )

    refresh_user_topic_preferences(user_id)


    # Build the feed from genuine Hybrid RRF recommendations
    feed_candidates = (
        recommendations
        .sort_values(
            ["rrf_score", "rank"],
            ascending=[False, True],
            kind="stable",
        )
        .drop_duplicates(
            subset=["recommended_talk"],
            keep="first",
        )
        .copy()
    )

    # Exclude the currently selected talk
    feed_candidates = feed_candidates[
        feed_candidates["recommended_talk"] != selected_talk
    ].copy()

    # Apply saved interests and learned user preferences
    personalized_feed = personalize_recommendations(
        feed_candidates,
        user_id,
    ).head(10)

    if personalized_feed.empty:
        st.info("Explore more TED talks to build your recommendations.")

    else:
        with st.container(key="trending_carousel"):

            for row_start in range(0, len(personalized_feed), 5):

                feed_columns = st.columns(5)

                batch = personalized_feed.iloc[
                    row_start:row_start + 5
                ]

                for index, (_, recommendation) in enumerate(
                    batch.iterrows()
                ):

                    recommended_title = str(
                        recommendation["recommended_talk"]
                    )

                    details = talks[
                        talks["title"] == recommended_title
                    ]

                    if not details.empty:
                        with feed_columns[index]:
                            render_talk_card(
                                details.iloc[0],
                                user_id,
                                key_prefix=f"personal_feed_{row_start}_{index}",
                                unified=True,
                            )


# =========================================================
# 11. EXPLORE PAGE
# =========================================================

elif selected_page == "Explore":
    st.title("🔎 Explore TED Talks")
    st.write("Search talks by title, speaker or topic.")


    search_query = st.text_input(
        "Search",
        placeholder="Search by title, speaker or topic...",
        key="explore_search_query",
    )

    all_topics = sorted({
        tag
        for tag_list in talks["topic_list"]
        for tag in tag_list
    })
    all_speakers = sorted(talks["main_speaker"].unique().tolist())

    filter1, filter2, filter3 = st.columns(3)


    with filter1:
        selected_topic = st.selectbox(
            "Topic",
            ["All Topics"] + all_topics,
            key="explore_selected_topic",
        )


    with filter2:
        selected_speaker = st.selectbox(
            "Speaker",
            ["All Speakers"] + all_speakers,
        )

    with filter3:
        duration_filter = st.selectbox(
            "Duration",
            [
                "Any Duration",
                "Under 10 minutes",
                "10–20 minutes",
                "20–30 minutes",
                "Over 30 minutes",
            ],
        )

    filtered = talks.copy()
    # USER-FRIENDLY SEARCH
    if search_query.strip():

        import difflib

        query = " ".join(search_query.casefold().split())
        query_words = query.split()

        def matches_search(row):

            searchable_text = " ".join([
                str(row["title"]),
                str(row["main_speaker"]),
                str(row["tags"]),
            ]).casefold()

            searchable_words = searchable_text.split()

            for word in query_words:

                # Exact and partial matching
                if word in searchable_text:
                    continue

                # Typo-tolerant matching
                if len(word) >= 5:
                    close_match = any(
                        difflib.SequenceMatcher(
                            None, word, text_word
                        ).ratio() >= 0.82
                        for text_word in searchable_words
                    )

                    if close_match:
                        continue

                return False

            return True

        mask = filtered.apply(matches_search, axis=1)
        filtered = filtered[mask]

    semantic_search_used = False

    if search_query.strip() and filtered.empty:

        embeddings, normalized_titles = load_bert_artifacts()
        model = load_semantic_model()

        if model is None:
            st.warning(
                "Semantic search is unavailable because "
                "sentence-transformers is not installed."
            )
        else:
            query_embedding = model.encode(
                search_query,
                convert_to_numpy=True,
                normalize_embeddings=True,
            )

            similarities = embeddings @ query_embedding

            similarity_by_title = dict(
                zip(normalized_titles, similarities)
            )

            semantic_filtered = talks.copy()

            semantic_filtered["_semantic_score"] = (
                semantic_filtered["title"].map(
                    lambda title: similarity_by_title.get(
                        normalize_title(title), -1.0
                    )
                )
            )

            semantic_filtered = semantic_filtered[
                semantic_filtered["_semantic_score"] >= 0.22
            ]

            semantic_filtered = semantic_filtered.sort_values(
                "_semantic_score",
                ascending=False,
            )

            filtered = semantic_filtered.drop(
                columns=["_semantic_score"]
            )

            semantic_search_used = True


    if selected_topic != "All Topics":
        filtered = filtered[
            filtered["topic_list"].apply(
                lambda tag_list: selected_topic in tag_list
            )
        ]

    if selected_speaker != "All Speakers":
        filtered = filtered[
            filtered["main_speaker"] == selected_speaker
        ]

    duration_minutes = filtered["duration"] / 60

    if duration_filter == "Under 10 minutes":
        filtered = filtered[duration_minutes < 10]
    elif duration_filter == "10–20 minutes":
        filtered = filtered[
            (duration_minutes >= 10)
            & (duration_minutes <= 20)
        ]
    elif duration_filter == "20–30 minutes":
        filtered = filtered[
            (duration_minutes > 20)
            & (duration_minutes <= 30)
        ]
    elif duration_filter == "Over 30 minutes":
        filtered = filtered[duration_minutes > 30]

    if semantic_search_used and not filtered.empty:
        st.info(
            "No exact keyword matches — showing semantically related TED Talks."
        )

    st.markdown(f"### {len(filtered):,} talks found")

    if filtered.empty:
        st.warning("No talks match your filters.")
    else:
        for index, (_, talk) in enumerate(
            filtered.head(30).iterrows()
        ):
                       render_talk_card(
                talk,
                user_id,
                key_prefix=f"explore_{index}",
                unified=True,
            )


# =========================================================
# 12. WATCHLIST PAGE
# =========================================================
elif selected_page == "My Watchlist":
    st.title("\u2B50 My Watchlist")
    st.write("Your saved talks are stored locally for your account.")

    saved_titles = get_saved_titles(user_id)

    if not saved_titles:
        st.info(
            "Your watchlist is empty. Explore talks and save favourites."
        )
    else:
        for index, title in enumerate(saved_titles):
            details = talks[talks["title"] == title]

            if not details.empty:
                render_talk_card(
    details.iloc[0],
    user_id,
    show_save_button=False,
    key_prefix=f"watchlist_{index}",
    unified=True,
)

            if st.button(
                "Remove from Watchlist",
                key=f"remove_{index}_{title}",
            ):
                delete_title(user_id, title)
                st.rerun()


# =========================================================
# 13. MODELS PAGE
# =========================================================

elif selected_page == "My History":
    st.title("🕘 My Watch History")

    history = get_watch_history(user_id)

    if not history:
        st.info(
            "Your watch history is empty. "
            "Watch a TED Talk to see it here."
        )
    else:
        for index, item in enumerate(history):
            title = item["talk_title"]

            st.caption(f"🕒 Last watched: {item['watched_at']}")

            talk_match = talks[
                talks["title"].astype(str).str.strip()
                == str(title).strip()
            ]

            if not talk_match.empty:
                render_talk_card(
                    talk_match.iloc[0],
                    user_id,
                    show_save_button=False,
                    key_prefix=f"history_{index}",
                    unified=True,
                )
            else:
                st.subheader(title)
                st.caption("Talk details are unavailable in the dataset.")

            if st.button(
                "Remove from History",
                key=f"remove_history_{index}_{title}",
                use_container_width=True,
            ):
                remove_from_history(user_id, title)
                st.rerun()

elif selected_page == "User Profile":
    profile_col1, profile_col2 = st.columns([1, 5])

    with profile_col1:
        if st.session_state.get("auth_provider") == "google":
            google_picture = st.user.get("picture", "")
            if google_picture:
                st.image(google_picture, width=100)

    with profile_col2:
        st.title("My User Profile")
        # APPEARANCE SETTINGS
    st.divider()
    st.subheader("🎨 Appearance Settings")

    selected_theme = st.selectbox(
        "Choose application theme",
        ["Dark", "Light"],
        key="theme_selector",
    )

    if selected_theme != st.session_state.active_theme:
        save_user_theme(user_id, selected_theme)
        st.session_state.active_theme = selected_theme
        st.rerun()

    # PRIVACY & DATA
    st.divider()
    st.subheader("🔒 Privacy & Data")

    history = get_watch_history(user_id)
    saved_titles = get_saved_titles(user_id)

    col1, col2 = st.columns(2)

    with col1:
        st.metric("Watch History", len(history))

    with col2:
        st.metric("Watchlist", len(saved_titles))

    with st.expander("Manage Watch History"):
        confirm_history = st.checkbox(
            "I confirm that I want to clear my watch history.",
            key="confirm_clear_history",
        )

        if st.button(
            "🗑️ Clear Watch History",
            key="clear_profile_history",
            disabled=not confirm_history,
        ):
            with get_connection() as connection:
                connection.execute(
                    "DELETE FROM watch_history WHERE user_id = ?",
                    (user_id,),
                )
            st.success("Watch history cleared!")
            st.rerun()

    with st.expander("Manage Watchlist"):
        confirm_watchlist = st.checkbox(
            "I confirm that I want to clear my watchlist.",
            key="confirm_clear_watchlist",
        )

        if st.button(
            "🗑️ Clear Watchlist",
            key="clear_profile_watchlist",
            disabled=not confirm_watchlist,
        ):
            with get_connection() as connection:
                connection.execute(
                    "DELETE FROM watchlist WHERE user_id = ?",
                    (user_id,),
                )
            st.success("Watchlist cleared!")
            st.rerun()
    st.write("Choose topics you're interested in to personalize your TED recommendations.")


    # Topics collected from the actual TED dataset
    profile_topics = [
        "technology", "science", "global issues",
        "culture", "design", "business",
        "entertainment", "health", "innovation",
        "society", "art", "social change",
        "future", "communication", "creativity",
        "biology", "humanity", "collaboration",
        "environment", "economics", "medicine",
        "brain", "activism", "education", "tedx",
    ]

    # Load this user's saved interests
    with get_connection() as connection:
        rows = connection.execute(
            """
            SELECT topic
            FROM user_interests
            WHERE user_id = ?
            """,
            (user_id,),
        ).fetchall()

    saved_interests = {
        row["topic"].strip().lower() for row in rows
    }

    # Initialize checkbox state from database once per user
    profile_state_key = f"profile_interests_initialized_{user_id}"

    if not st.session_state.get(profile_state_key, False):
        for topic in profile_topics:
            st.session_state[f"profile_interest_{topic}"] = (
                topic in saved_interests
            )

        st.session_state[profile_state_key] = True

    st.subheader("🎯 Select Your Interests")
    st.caption("Select as many topics as you like.")

    columns = st.columns(3)

    for index, topic in enumerate(profile_topics):
        with columns[index % 3]:
            st.checkbox(
                topic.title(),
                key=f"profile_interest_{topic}",
            )

    if st.button("💾 Save My Interests", use_container_width=True):
        selected_interests = [
            topic for topic in profile_topics
            if st.session_state.get(
                f"profile_interest_{topic}", False
            )
        ]

        with get_connection() as connection:
            connection.execute(
                "DELETE FROM user_interests WHERE user_id = ?",
                (user_id,),
            )

            connection.executemany(
                """
                INSERT INTO user_interests (user_id, topic)
                VALUES (?, ?)
                """,
                [(user_id, topic) for topic in selected_interests],
            )

        st.success(
            f"Saved {len(selected_interests)} interests successfully!"
        )

elif selected_page == "Feedback":

    # ==========================================
    # ACCOUNT INFORMATION
    # ==========================================
    st.divider()
    st.subheader("👤 Account Information")

    st.write(f"**Username:** {username}")

    if st.session_state.auth_provider == "google":
        profile_email = st.user.get("email", "")
        profile_picture = st.user.get("picture", "")

        if profile_picture:
            st.image(profile_picture, width=85)

        if profile_email:
            st.write(f"**Email:** {profile_email}")

        st.caption("Signed in with Google")
    else:
        st.caption("Signed in with Local Account")

    # ==========================================
    # APPEARANCE SETTINGS
    # ==========================================
    st.divider()
    st.subheader("🎨 Appearance Settings")

    selected_theme = st.selectbox(
        "Choose application theme",
        ["Dark", "Light"],
        key="theme_selector",
    )

    if selected_theme != st.session_state.active_theme:
        save_user_theme(user_id, selected_theme)
        st.session_state.active_theme = selected_theme
        st.rerun()

    # ==========================================
    # PRIVACY AND DATA SETTINGS
    # ==========================================
    st.divider()
    st.subheader("🔒 Privacy & Data")

    history = get_watch_history(user_id)
    saved_titles = get_saved_titles(user_id)

    col1, col2 = st.columns(2)

    with col1:
        st.metric("Watch History", len(history))

    with col2:
        st.metric("Watchlist", len(saved_titles))

    st.caption("Manage your personal TED activity data.")

    with st.expander("Manage Watch History"):
        st.write(f"Saved history entries: {len(history)}")

        confirm_history = st.checkbox(
            "I confirm that I want to clear my watch history.",
            key="confirm_clear_history",
        )

        if st.button(
            "🗑️ Clear Watch History",
            key="clear_profile_history",
            disabled=not confirm_history,
        ):
            with get_connection() as connection:
                connection.execute(
                    "DELETE FROM watch_history WHERE user_id = ?",
                    (user_id,),
                )

            st.success("Watch history cleared successfully!")
            st.rerun()

    with st.expander("Manage Watchlist"):
        st.write(f"Saved watchlist entries: {len(saved_titles)}")

        confirm_watchlist = st.checkbox(
            "I confirm that I want to clear my watchlist.",
            key="confirm_clear_watchlist",
        )

        if st.button(
            "🗑️ Clear Watchlist",
            key="clear_profile_watchlist",
            disabled=not confirm_watchlist,
        ):
            with get_connection() as connection:
                connection.execute(
                    "DELETE FROM watchlist WHERE user_id = ?",
                    (user_id,),
                )

            st.success("Watchlist cleared successfully!")
            st.rerun()


    st.title("📝 Application Feedback")
    st.write(
        "Share your experience and help us improve "
        "the TED Talks Recommendation System."
    )

    existing_feedback = get_app_feedback(user_id)

    if existing_feedback:
        default_overall = existing_feedback[0]
        default_recommendation = existing_feedback[1]
        default_suggestions = existing_feedback[2] or ""
    else:
        default_overall = 5
        default_recommendation = 5
        default_suggestions = ""


    # Initialize rating values
    st.session_state.setdefault(
        "feedback_overall_rating",
        default_overall,
    )
    st.session_state.setdefault(
        "feedback_recommendation_rating",
        default_recommendation,
    )

    # Overall application rating
    st.subheader("⭐ Overall Experience")
    st.caption("How would you rate the overall application?")

    overall_cols = st.columns(5)

    for star, col in enumerate(overall_cols, start=1):
        symbol = (
            "★"
            if star <= st.session_state["feedback_overall_rating"]
            else "☆"
        )

        if col.button(
            symbol,
            key=f"feedback_overall_star_{star}",
            use_container_width=True,
        ):
            st.session_state["feedback_overall_rating"] = star

    overall_rating = st.session_state["feedback_overall_rating"]
    st.caption(f"Selected rating: {overall_rating}/5")

    st.divider()

    # Recommendation quality rating
    st.subheader("🎯 Recommendation Quality")
    st.caption("How satisfied are you with the TED recommendations?")

    recommendation_cols = st.columns(5)

    for star, col in enumerate(recommendation_cols, start=1):
        symbol = (
            "★"
            if star <= st.session_state["feedback_recommendation_rating"]
            else "☆"
        )

        if col.button(
            symbol,
            key=f"feedback_recommendation_star_{star}",
            use_container_width=True,
        ):
            st.session_state["feedback_recommendation_rating"] = star

    recommendation_rating = st.session_state[
        "feedback_recommendation_rating"
    ]
    st.caption(f"Selected rating: {recommendation_rating}/5")

    st.divider()

    # Suggestions and submission
    with st.form("app_feedback_form"):
        st.subheader("💡 Suggestions for Improvement")

        suggestions = st.text_area(
            "Share your suggestions",
            value=default_suggestions,
            max_chars=1000,
            placeholder="Tell us what you liked or what we can improve...",
        )

        submitted = st.form_submit_button(
            "Submit Feedback",
            use_container_width=True,
        )

        if submitted:
            save_app_feedback(
                user_id,
                overall_rating,
                recommendation_rating,
                suggestions,
            )
            st.success("Thank you! Your feedback has been saved.")

elif selected_page == "Models":
    st.title("🤖 Machine Learning Models")
    st.write(
        "The project compares text-based recommendation approaches "
        "and combines their rankings using Reciprocal Rank Fusion."
    )

    model_data = [
        ("TF-IDF", "Represents text using word importance."),
        (
            "Word2Vec",
            "Creates vector representations of words and talks.",
        ),
        (
            "BERT",
            "Creates context-aware sentence embeddings.",
        ),
        (
            "Hybrid RRF",
            "Combines recommendation rankings using Reciprocal Rank Fusion.",
        ),
    ]

    for name, description in model_data:
        with st.container(border=True):
            st.subheader(name)
            st.write(description)

    st.subheader("Model Evaluation Results")

    metrics = pd.DataFrame(
        {
            "Model": ["TF-IDF", "Word2Vec", "BERT", "Hybrid RRF"],
            "Precision@5": [0.8682, 0.8282, 0.8894, 0.9149],
            "NDCG": [0.4407, 0.3789, 0.4682, 0.4923],
            "Jaccard": [0.1717, 0.1471, 0.1819, 0.1900],
            "Diversity": [0.8561, 0.8749, 0.8531, 0.8437],
        }
    )

    st.dataframe(
        metrics.style.format(
            {
                "Precision@5": "{:.4f}",
                "NDCG": "{:.4f}",
                "Jaccard": "{:.4f}",
                "Diversity": "{:.4f}",
            }
        ),
        width="stretch",
        hide_index=True,
    )

    st.success(
        "Hybrid RRF achieved the highest Precision@5 and NDCG "
        "among the four evaluated models."
    )
    st.caption(
        "These are the evaluation values recorded in the completed project."
    )


# =========================================================
# 14. ABOUT PAGE
# =========================================================
elif selected_page == "About":
    st.title("About This Project")

    st.markdown(
        """
        ### Personalized TED Talks Recommendation System

        This project helps users discover relevant TED Talks using
        content-based machine learning recommendations.

        **Technologies used**
        - Python
        - Pandas and NumPy
        - Scikit-learn
        - TF-IDF
        - Word2Vec
        - BERT
        - Reciprocal Rank Fusion (RRF)
        - Streamlit
        - SQLite for local account and watchlist storage

        **Project goal**

        Help users explore TED Talks by searching topics, speakers and
        talk titles, and by discovering similar talks through the
        Hybrid RRF recommendation model.
        """
    )


# =========================================================
# 15. FOOTER
# =========================================================
st.divider()
st.caption("TED Talks Recommendation System | Powered by Machine Learning | Module 6")
