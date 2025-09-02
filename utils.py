import os
import sqlite3
import pandas as pd
import re
import json
from typing import Dict, Optional, List, Any


def inspect_sqlite_db(db_path: str, n: int = 5) -> Dict[str, pd.DataFrame]:
    """Connect to a SQLite database at db_path, print table names and the first
    n rows for each table, and return a dict mapping table name -> DataFrame.

    Parameters
    - db_path: path to the .sqlite/.db file
    - n: number of rows to show from each table (default 5)
    """
    if not isinstance(db_path, str):
        raise TypeError("db_path must be a string path to the SQLite file.")
    if not os.path.exists(db_path):
        raise FileNotFoundError(f"Database file not found: {db_path}")

    conn = sqlite3.connect(db_path)
    try:
        cursor = conn.cursor()
        cursor.execute("SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%';")
        tables = [row[0] for row in cursor.fetchall()]

        result: Dict[str, pd.DataFrame] = {}
        if not tables:
            print(f"No tables found in database: {db_path}")
            return result

        for tbl in tables:
            # use pandas to read a small sample
            df = pd.read_sql_query(f'SELECT * FROM "{tbl}" LIMIT {int(n)}', conn)
            print(f"\nTable: {tbl} (showing {min(len(df), n)} rows)")
            print(df.head(n))
            result[tbl] = df

        return result
    finally:
        conn.close()


def load_soul_emotions(db_path: str, columns: Optional[List[str]] = None, n_rows: Optional[int] = None) -> pd.DataFrame:
    """Load the 'soul_emotions' table and return only the requested columns.

    Parameters
    - db_path: path to the sqlite database file
    - columns: list of columns to return (defaults to ['id','text','source_emotion'])
    - n_rows: optional limit on number of rows to read

    Returns a pandas DataFrame containing only the requested columns.
    """
    if columns is None:
        columns = ["id", "text", "source_emotion"]

    if not isinstance(db_path, str):
        raise TypeError("db_path must be a string path to the SQLite file.")
    if not os.path.exists(db_path):
        raise FileNotFoundError(f"Database file not found: {db_path}")

    conn = sqlite3.connect(db_path)
    try:
        cursor = conn.cursor()
        # ensure table exists
        cursor.execute("SELECT name FROM sqlite_master WHERE type='table' AND name='soul_emotions';")
        if cursor.fetchone() is None:
            raise ValueError("Table 'soul_emotions' not found in the database.")

        cols_sql = ", ".join(f'"{c}"' for c in columns)
        limit_clause = f"LIMIT {int(n_rows)}" if n_rows is not None else ""
        query = f'SELECT {cols_sql} FROM "soul_emotions" {limit_clause}'

        df = pd.read_sql_query(query, conn)

        missing = [c for c in columns if c not in df.columns]
        if missing:
            raise ValueError(f"Missing columns in soul_emotions table: {missing}")

        return df
    finally:
        conn.close()


def get_emotion_stats(db_path: str, table: str = "soul_emotions", column: str = "source_emotion") -> pd.DataFrame:
    """Compute counts of each emotion in the specified column of the table.

    Returns a DataFrame with columns ['emotion', 'count'] sorted by count desc.
    """
    if not isinstance(db_path, str):
        raise TypeError("db_path must be a string path to the SQLite file.")
    if not os.path.exists(db_path):
        raise FileNotFoundError(f"Database file not found: {db_path}")

    conn = sqlite3.connect(db_path)
    try:
        cursor = conn.cursor()
        # ensure table exists
        cursor.execute("SELECT name FROM sqlite_master WHERE type='table' AND name=?;", (table,))
        if cursor.fetchone() is None:
            raise ValueError(f"Table '{table}' not found in the database.")

        # verify column exists
        cursor.execute(f'PRAGMA table_info("{table}")')
        cols = [row[1] for row in cursor.fetchall()]
        if column not in cols:
            raise ValueError(f"Column '{column}' not found in table '{table}'.")

        query = f'SELECT "{column}" AS emotion, COUNT(*) AS count FROM "{table}" GROUP BY "{column}" ORDER BY count DESC'
        df = pd.read_sql_query(query, conn)

        return df
    finally:
        conn.close()


# remove NLTK helpers and use spaCy instead
_downloaded_nltk_resources: List[str] = []  # kept for backward compatibility (unused)

try:
    import spacy
    _SPACY_AVAILABLE = True
except Exception:
    spacy = None
    _SPACY_AVAILABLE = False

_nlp = None

def get_spacy_nlp():
    """Lazily load and return a spaCy NLP pipeline for English.

    Attempts to download the small English model if not present.
    """
    global _nlp
    if _nlp is not None:
        return _nlp
    if not _SPACY_AVAILABLE:
        return None
    try:
        _nlp = spacy.load("en_core_web_sm")
        return _nlp
    except Exception:
        # try to download the model and load again (best-effort)
        try:
            import subprocess
            import sys
            subprocess.run([sys.executable, "-m", "spacy", "download", "en_core_web_sm"], check=False)
            _nlp = spacy.load("en_core_web_sm")
            return _nlp
        except Exception:
            return None


def delete_nltk_data() -> None:
    """Compatibility stub. NLTK is no longer used; this is a no-op."""
    return


def _replace_emoticons(text: str) -> str:
    """Replace common emoticons with descriptive words (e.g., :) -> smile)."""
    emoticon_map = {
        r":-\)": "smile",
        r":\)": "smile",
        r":-D": "smile",
        r":D": "smile",
        r":-\(" : "sad",
        r":\(" : "sad",
        r":'\(" : "cry",
        r":-/": "skeptical",
        r":\\": "annoyed",
        r";\)": "wink",
        r":-P": "playful",
        r":P": "playful",
        r":\|": "neutral",
    }
    # compile alternative pattern, longest first
    patterns = sorted(emoticon_map.keys(), key=lambda x: -len(x))
    combined = "(" + ")|(".join(patterns) + ")"
    try:
        regex = re.compile(combined)
    except Exception:
        # fallback: replace simple strings
        for k, v in emoticon_map.items():
            text = re.sub(k, " " + v + " ", text)
        return text

    return regex.sub(lambda m: " " + emoticon_map.get(m.group(0), "") + " ", text)


def normalize(text: str) -> str:
    """Normalize text using spaCy where available; fallback to simpler pipeline.

    Steps:
      - lowercasing
      - emoji demojize to words (convert ":smile:" -> "smile") if emoji package present
      - emoticon -> words
      - remove URLs, mentions; keep hashtag words
      - remove punctuation except ! and ?
      - remove numbers
      - tokenize, remove stopwords, lemmatize (spaCy) or basic token filter
      - collapse whitespace
    """
    if text is None:
        return ""

    import string
    s = str(text).lower()

    # emoji handling
    try:
        import emoji as _emoji
        s = _emoji.demojize(s)
        s = s.replace(":", " ")
        s = s.replace("_", " ")
    except Exception:
        # if emoji not available, continue without demojize
        pass

    # emoticons
    s = _replace_emoticons(s)

    # remove URLs and mentions
    s = re.sub(r"http\S+|www\S+|https\S+", "", s, flags=re.MULTILINE)
    s = re.sub(r"@\w+", "", s)

    # keep hashtag words
    s = s.replace("#", "")

    # remove punctuation except ! and ?
    punct_to_remove = string.punctuation.replace("!", "").replace("?", "")
    s = s.translate(str.maketrans("", "", punct_to_remove))

    # remove numbers
    s = re.sub(r"\d+", "", s)

    # try spaCy pipeline
    nlp = get_spacy_nlp()
    if nlp is not None:
        try:
            doc = nlp(s)
            tokens = []
            for t in doc:
                if t.is_space:
                    continue
                # preserve explicit punctuation ! and ? as tokens
                if t.text in {"!", "?"}:
                    tokens.append(t.text)
                    continue
                if t.is_stop or t.is_punct:
                    continue
                lemma = t.lemma_.strip()
                if lemma:
                    tokens.append(lemma)
            s = " ".join(tokens)
            s = re.sub(r"\s+", " ", s).strip()
            return s
        except Exception:
            pass

    # fallback simple pipeline: split, small stop list, no lemmatization
    small_stop = {
        "the", "a", "an", "and", "or", "but", "if", "in", "on", "with", "at", "by", "for", "to",
        "of", "is", "it", "this", "that", "i", "you", "he", "she", "they", "we"
    }
    words = [w for w in s.split() if w not in small_stop]
    s = " ".join(words)
    s = re.sub(r"\s+", " ", s).strip()
    return s


def create_normalized_table(db_path: str,
                            normalize_fn,
                            source_table: str = "soul_emotions",
                            dest_table: str = "normalized_data",
                            columns: Optional[List[str]] = None,
                            overwrite: bool = True,
                            batch_size: int = 1000) -> int:
    """Create (or replace) a table with normalized text and removal ratio.

    The destination table will have columns:
      id INTEGER PRIMARY KEY,
      text TEXT,
      normalized_text TEXT,
      removal_ratio REAL,
      source_emotion TEXT

    Returns the number of rows inserted.
    """
    if columns is None:
        columns = ["id", "text", "source_emotion"]

    if not callable(normalize_fn):
        raise TypeError("normalize_fn must be a callable that accepts a text string and returns a string")

    if not os.path.exists(db_path):
        raise FileNotFoundError(f"Database file not found: {db_path}")

    conn = sqlite3.connect(db_path)
    try:
        cur = conn.cursor()
        # ensure source table exists
        cur.execute("SELECT name FROM sqlite_master WHERE type='table' AND name=?;", (source_table,))
        if cur.fetchone() is None:
            raise ValueError(f"Source table '{source_table}' not found in the database.")

        if overwrite:
            cur.execute(f'DROP TABLE IF EXISTS "{dest_table}"')

        # create destination table
        cur.execute(f'''
            CREATE TABLE IF NOT EXISTS "{dest_table}" (
                id INTEGER PRIMARY KEY,
                text TEXT,
                normalized_text TEXT,
                removal_ratio REAL,
                source_emotion TEXT
            )
        ''')
        conn.commit()

        select_query = f'SELECT "id", "text", "source_emotion" FROM "{source_table}"'
        cur.execute(select_query)

        insert_query = f'INSERT OR REPLACE INTO "{dest_table}" (id, text, normalized_text, removal_ratio, source_emotion) VALUES (?, ?, ?, ?, ?)'

        batch = []
        count = 0
        while True:
            rows = cur.fetchmany(batch_size)
            if not rows:
                break
            for rid, text, src_em in rows:
                orig_text = "" if text is None else str(text)
                norm_text = normalize_fn(orig_text)
                if norm_text is None:
                    norm_text = ""
                try:
                    orig_len = len(orig_text)
                except Exception:
                    orig_len = 0
                try:
                    norm_len = len(norm_text)
                except Exception:
                    norm_len = 0
                removal_ratio = (orig_len / norm_len) if norm_len > 0 else 0

                batch.append((rid, orig_text, norm_text, float(removal_ratio), src_em))

            # write batch
            conn.executemany(insert_query, batch)
            conn.commit()
            count += len(batch)
            batch = []

        return count
    finally:
        conn.close()


def add_vectors_to_normalized_table(db_path: str,
                                    model_name: str = 'sentence-transformers/all-MiniLM-L6-v2',
                                    batch_size: int = 64,
                                    text_column: str = 'normalized_text',
                                    vector_column: str = 'vector',
                                    id_column: str = 'id',
                                    device: Optional[str] = None) -> int:
    """Compute contextual embeddings using HuggingFace transformers and store JSON vectors.

    Uses mean pooling over the last hidden state. Requires `transformers` and `torch`.
    """
    if not os.path.exists(db_path):
        raise FileNotFoundError(f"Database file not found: {db_path}")

    try:
        from transformers import AutoTokenizer, AutoModel
    except Exception:
        raise ImportError("transformers is required. Install with: pip install transformers")
    try:
        import torch
    except Exception:
        raise ImportError("PyTorch is required. Install with: pip install torch")

    try:
        from tqdm import tqdm
        _has_tqdm = True
    except Exception:
        _has_tqdm = False

    if device is None:
        device = 'cuda' if torch.cuda.is_available() else 'cpu'

    conn = sqlite3.connect(db_path)
    try:
        cur = conn.cursor()
        cur.execute("SELECT name FROM sqlite_master WHERE type='table' AND name='normalized_data';")
        if cur.fetchone() is None:
            raise ValueError("Table 'normalized_data' not found in the database. Create it first.")

        cur.execute('PRAGMA table_info("normalized_data")')
        cols = [r[1] for r in cur.fetchall()]
        if vector_column not in cols:
            cur.execute(f'ALTER TABLE "normalized_data" ADD COLUMN "{vector_column}" TEXT')
            conn.commit()

        cur.execute('SELECT COUNT(*) FROM "normalized_data"')
        total = cur.fetchone()[0]

        update_sql = f'UPDATE "normalized_data" SET "{vector_column}" = ? WHERE "{id_column}" = ?'

        tokenizer = AutoTokenizer.from_pretrained(model_name)
        model = AutoModel.from_pretrained(model_name)
        model.to(device)
        model.eval()

        cur2 = conn.cursor()
        cur2.execute(f'SELECT "{id_column}", "{text_column}" FROM "normalized_data"')

        updated = 0
        pbar = tqdm(total=total, desc='Embedding texts') if _has_tqdm else None

        import math
        with torch.no_grad():
            while True:
                rows = cur2.fetchmany(batch_size)
                if not rows:
                    break
                ids = [r[0] for r in rows]
                texts = [r[1] if r[1] is not None else '' for r in rows]

                encoded = tokenizer(texts, padding=True, truncation=True, return_tensors='pt', max_length=512)
                input_ids = encoded['input_ids'].to(device)
                attention_mask = encoded['attention_mask'].to(device)

                outputs = model(input_ids=input_ids, attention_mask=attention_mask)
                # last_hidden_state: (batch_size, seq_len, hidden)
                last_hidden = outputs.last_hidden_state

                mask = attention_mask.unsqueeze(-1).expand(last_hidden.size()).float()
                summed = (last_hidden * mask).sum(1)
                counts = mask.sum(1).clamp(min=1e-9)
                embeddings = summed / counts

                emb_np = embeddings.cpu().numpy()

                to_update = []
                for rid, vec in zip(ids, emb_np):
                    vec_list = [float(x) for x in vec.tolist()]
                    vec_json = json.dumps(vec_list)
                    to_update.append((vec_json, rid))

                conn.executemany(update_sql, to_update)
                conn.commit()

                updated += len(to_update)
                if pbar is not None:
                    pbar.update(len(to_update))
                else:
                    print(f'Processed {updated}/{total}')

        if pbar is not None:
            pbar.close()

        return updated
    finally:
        conn.close()


def transfer_sqlite_to_mysql(sqlite_path: str,
                             mysql_host: str = '127.0.0.1',
                             mysql_port: int = 3306,
                             mysql_user: str = 'root',
                             mysql_password: str = 'root',
                             mysql_db: str = 'souls',
                             tables: Optional[List[str]] = None,
                             overwrite: bool = True,
                             batch_size: int = 500) -> Dict[str, int]:
    """Transfer tables from a SQLite database into a MySQL database.

    Parameters
    - sqlite_path: path to the sqlite .db file
    - mysql_*: MySQL connection parameters (host, port, user, password, database)
    - tables: list of table names to transfer; if None, transfer all non-sqlite_ tables
    - overwrite: if True, DROP existing MySQL table before creating
    - batch_size: how many rows to insert per executemany call

    Returns a dict mapping table name -> number of rows inserted.
    """
    if not os.path.exists(sqlite_path):
        raise FileNotFoundError(f"SQLite file not found: {sqlite_path}")

    try:
        import pymysql
    except Exception:
        raise ImportError("pymysql is required to transfer data to MySQL. Install with: pip install pymysql")

    # Connect to SQLite
    s_conn = sqlite3.connect(sqlite_path)
    s_conn.row_factory = None
    s_cur = s_conn.cursor()

    # discover tables if not provided
    if tables is None:
        s_cur.execute("SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%';")
        tables = [r[0] for r in s_cur.fetchall()]

    # Connect to MySQL
    m_conn = pymysql.connect(host=mysql_host, port=mysql_port, user=mysql_user, password=mysql_password, database=mysql_db, charset='utf8mb4', autocommit=False)
    m_cur = m_conn.cursor()

    results: Dict[str, int] = {}
    try:
        for tbl in tables:
            # get sqlite table schema
            s_cur.execute(f'PRAGMA table_info("{tbl}")')
            cols_info = s_cur.fetchall()  # (cid, name, type, notnull, dflt_value, pk)
            if not cols_info:
                results[tbl] = 0
                continue

            col_names = [c[1] for c in cols_info]
            # build create statement - simple mapping
            col_defs = []
            pk_cols = [c[1] for c in cols_info if int(c[5]) > 0]
            for cid, name, ctype, notnull, dflt, pk in cols_info:
                colname = name
                # use JSON type for vector column
                if colname.lower() == 'vector':
                    sql_type = 'JSON'
                else:
                    sql_type = 'TEXT'
                    if pk and (ctype is not None) and ('INT' in str(ctype).upper()):
                        sql_type = 'BIGINT'
                    elif ctype is not None and ('CHAR' in str(ctype).upper() or 'CLOB' in str(ctype).upper()):
                        sql_type = 'TEXT'
                    elif ctype is not None and ('REAL' in str(ctype).upper() or 'FLOA' in str(ctype).upper() or 'DOUB' in str(ctype).upper()):
                        sql_type = 'DOUBLE'
                    else:
                        # default to TEXT for safety
                        sql_type = 'TEXT'
                col_defs.append(f'`{colname}` {sql_type}')

            if overwrite:
                m_cur.execute(f'DROP TABLE IF EXISTS `{tbl}`')
            create_sql = f'CREATE TABLE IF NOT EXISTS `{tbl}` ({", ".join(col_defs)}'
            if pk_cols:
                pk_fragment = ', '.join(f'`{c}`' for c in pk_cols)
                create_sql += f', PRIMARY KEY ({pk_fragment})'
            create_sql += ') CHARACTER SET utf8mb4 COLLATE utf8mb4_unicode_ci'
            m_cur.execute(create_sql)
            m_conn.commit()

            # prepare insert
            placeholders = ','.join(['%s'] * len(col_names))
            col_list = ','.join(f'`{c}`' for c in col_names)
            insert_sql = f'INSERT INTO `{tbl}` ({col_list}) VALUES ({placeholders})'

            # fetch and insert rows in batches
            cols_quoted = ', '.join(f'"{c}"' for c in col_names)
            s_cur.execute(f'SELECT {cols_quoted} FROM "{tbl}"')
            inserted = 0
            while True:
                rows = s_cur.fetchmany(batch_size)
                if not rows:
                    break
                # convert sqlite row->tuple (ensure types compatible)
                formatted = []
                for r in rows:
                    # r may be a sqlite Row; convert to plain tuple
                    vals = tuple((None if v is None else v) for v in r)
                    formatted.append(vals)

                m_cur.executemany(insert_sql, formatted)
                m_conn.commit()
                inserted += len(formatted)

            results[tbl] = inserted

        return results
    finally:
        try:
            s_cur.close()
            s_conn.close()
        except Exception:
            pass
        try:
            m_cur.close()
            m_conn.close()
        except Exception:
            pass