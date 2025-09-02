import json
from typing import Dict, Any, List, Optional, Tuple

import pandas as pd
from tqdm.auto import tqdm
# enable pandas progress_apply
tqdm.pandas()


def get_mysql_normalized_stats(host: str = '127.0.0.1',
                               port: int = 3306,
                               user: str = 'root',
                               password: str = 'root',
                               database: str = 'souls',
                               table: str = 'normalized_data',
                               limit: Optional[int] = None) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Read normalized_data from MySQL and compute basic statistics.

    Returns (df, stats) where df is a pandas DataFrame with columns
    ['id','normalized_text','vector','source_emotion'] and stats is a dict with
    summary values.
    """
    try:
        import pymysql
    except Exception:
        raise ImportError("pymysql is required. Install with: pip install pymysql")

    conn = pymysql.connect(host=host, port=port, user=user, password=password, database=database, charset='utf8mb4')
    try:
        cur = conn.cursor()
        cols = ['id', 'normalized_text', 'vector', 'source_emotion']
        select_cols = ', '.join(f'`{c}`' for c in cols)
        q = f'SELECT {select_cols} FROM `{table}`'
        if limit is not None:
            q += f' LIMIT {int(limit)}'
        cur.execute(q)
        rows = cur.fetchall()

        # show progress while constructing DataFrame from fetched rows
        df = pd.DataFrame([r for r in tqdm(rows, desc='Loading rows into DataFrame')], columns=cols)

        # parse vector JSON where present
        def _parse_vec(v):
            if v is None:
                return None
            try:
                if isinstance(v, (bytes, bytearray)):
                    v = v.decode('utf-8')
                return json.loads(v)
            except Exception:
                # if it's already a Python list
                try:
                    return list(v)
                except Exception:
                    return None

        # use progress_apply to show progress for large tables
        df['vector_parsed'] = df['vector'].progress_apply(_parse_vec)
        df['vector_len'] = df['vector_parsed'].progress_apply(lambda x: len(x) if isinstance(x, list) else 0)
        df['normalized_text_len'] = df['normalized_text'].progress_apply(lambda x: len(x) if isinstance(x, str) else 0)

        total = len(df)
        with_vector = int((df['vector_parsed'].notnull()).sum())
        without_vector = total - with_vector
        avg_vector_len = float(df['vector_len'].where(df['vector_len']>0).mean()) if with_vector>0 else 0.0
        max_vector_len = int(df['vector_len'].max()) if with_vector>0 else 0

        emotion_counts = df['source_emotion'].fillna('UNKNOWN').value_counts().to_dict()

        stats: Dict[str, Any] = {
            'table': table,
            'total_rows': total,
            'with_vector': with_vector,
            'without_vector': without_vector,
            'avg_vector_len': avg_vector_len,
            'max_vector_len': max_vector_len,
            'emotion_counts': emotion_counts,
        }

        # print concise summary
        print(f"Loaded table '{table}' from MySQL ({database}@{host}:{port}) - {total} rows")
        print(f"Vectors: {with_vector} present, {without_vector} missing; avg length: {avg_vector_len}, max length: {max_vector_len}")
        print(f"Top emotions: {dict(list(emotion_counts.items())[:10])}")

        return df, stats
    finally:
        try:
            cur.close()
        except Exception:
            pass
        try:
            conn.close()
        except Exception:
            pass

UMAP_NUM_ROWS = 100000
UMAP_ROWS_STRATIFIED = True
UMAP_MIN_SAMPLES_PER_CLASS = 100
UMAP_PCA = 50
UMAP_N_NEIGHBORS = 15
UMAP_MIN_DIST = 0.1
UMAP_METRIC = 'cosine'
UMAP_RANDOM_STATE = 42
UMAP_N_JOBS = 4
UMAP_REDUCED_2D = 'UMAP_REDUCED_2D.csv'
UMAP_REDUCED_3D = 'UMAP_REDUCED_3D.csv'

# default plotting jitter fraction (fraction of coordinate stddev)
jitter_frac = 0.02

# manual emotion groupings (can be adjusted)
VERY_NEGATIVE = [
    'grief', 'hate'
]
NEGATIVE = [
    'sadness','sad','disappointment','remorse','guilt','shame','anger','annoyance','disapproval','disgust','embarrassment','nervousness','worry','boredom','empty'
]
NEUTRAL = [
    'neutral','realization','confusion','curiosity','desire'
]
POSITIVE = [
    'admiration','approval','amusement','optimism','gratitude','relief','fun','caring'
]
VERY_POSITIVE = [
    'joy','happiness','happy','love','excitement','enthusiasm','pride'
]


# helper: stratified sampling with minimum per-class guarantees
def _stratified_sample_df(df: pd.DataFrame, n: int, label_col: str = 'source_emotion', min_per_class: int = UMAP_MIN_SAMPLES_PER_CLASS, random_state: int = UMAP_RANDOM_STATE) -> pd.DataFrame:
    """Return a stratified sample of df with at most n rows.

    Ensures up to `min_per_class` per class when available; if the sum of
    minima exceeds n, falls back to proportional allocation without exceeding
    available counts.
    """
    if n is None or n <= 0 or len(df) <= n:
        return df.sample(frac=1, random_state=random_state).reset_index(drop=True)

    grp = df.groupby(label_col)
    counts = grp.size().to_dict()
    total = len(df)

    # initial proportional allocation
    alloc = {}
    for label, cnt in counts.items():
        prop = cnt / total
        k = int(prop * n)
        # ensure at least min_per_class if available
        if cnt >= min_per_class and k < min_per_class:
            k = min_per_class
        # never allocate more than available
        k = min(k, cnt)
        alloc[label] = k

    allocated = sum(alloc.values())

    # If we allocated too few, distribute remainder to classes with spare capacity
    if allocated < n:
        remaining = n - allocated
        # list of labels with spare capacity
        labels_with_spare = [l for l, cnt in counts.items() if alloc.get(l, 0) < cnt]
        idx = 0
        while remaining > 0 and labels_with_spare:
            label = labels_with_spare[idx % len(labels_with_spare)]
            if alloc[label] < counts[label]:
                alloc[label] += 1
                remaining -= 1
            else:
                labels_with_spare.remove(label)
            idx += 1
    # If we allocated too many (can happen if sum(min_per_class) > n), scale down
    elif allocated > n:
        # convert to list of (label, alloc) sorted by alloc desc
        # reduce allocations but keep at least 1 where possible
        labels_sorted = sorted(alloc.items(), key=lambda x: x[1], reverse=True)
        i = 0
        while allocated > n and i < len(labels_sorted):
            label, cur = labels_sorted[i]
            if cur > 1:
                reduce_by = min(cur - 1, allocated - n)
                alloc[label] = cur - reduce_by
                allocated -= reduce_by
            i += 1
        # final check: if still allocated > n, perform global downsample
        if allocated > n:
            return df.sample(n=n, random_state=random_state).reset_index(drop=True)

    # now sample per group
    parts = []
    for label, k in alloc.items():
        if k <= 0:
            continue
        part = grp.get_group(label)
        if len(part) <= k:
            parts.append(part)
        else:
            parts.append(part.sample(n=k, random_state=random_state))
    res = pd.concat(parts).sample(frac=1, random_state=random_state).reset_index(drop=True)
    return res


def _prepare_umap_matrix(df: pd.DataFrame, n_rows: Optional[int] = None, stratified: Optional[bool] = None, normalize_vectors: bool = True) -> Tuple[pd.DataFrame, 'np.ndarray']:
    """Filter rows with parsed vectors, optionally sample, normalize vectors, and build numpy matrix.

    Returns (df_sampled, X) where X is float32 numpy array shape (n_samples, dim).
    """
    import numpy as np

    if stratified is None:
        stratified = UMAP_ROWS_STRATIFIED
    if n_rows is None:
        n_rows = UMAP_NUM_ROWS

    # require vector_parsed column
    if 'vector_parsed' not in df.columns:
        raise ValueError("DataFrame must contain 'vector_parsed' column (call get_mysql_normalized_stats first)")

    df_valid = df[df['vector_parsed'].apply(lambda x: isinstance(x, list) and len(x) > 0)].copy()
    if len(df_valid) == 0:
        raise ValueError('No valid parsed vectors available')

    if n_rows and len(df_valid) > n_rows:
        if stratified:
            df_sample = _stratified_sample_df(df_valid, n_rows, label_col='source_emotion', min_per_class=UMAP_MIN_SAMPLES_PER_CLASS, random_state=UMAP_RANDOM_STATE)
        else:
            df_sample = df_valid.sample(n=n_rows, random_state=UMAP_RANDOM_STATE)
    else:
        df_sample = df_valid

    # build matrix
    X = np.array(df_sample['vector_parsed'].tolist(), dtype=np.float32)

    # L2-normalize rows when requested (recommended for cosine metric)
    if normalize_vectors:
        try:
            from sklearn.preprocessing import normalize
            X = normalize(X, norm='l2', axis=1, copy=False)
        except Exception:
            # fallback to numpy implementation
            norms = np.linalg.norm(X, axis=1, keepdims=True)
            norms[norms == 0] = 1.0
            X = X / norms

    return df_sample.reset_index(drop=True), X


def transform_2d(df: Optional[pd.DataFrame] = None,
                 host: str = '127.0.0.1', port: int = 3306, user: str = 'root', password: str = 'root', database: str = 'souls', table: str = 'normalized_data',
                 n_rows: Optional[int] = None, stratified: Optional[bool] = None,
                 pca_dim: Optional[int] = None,
                 out_csv: Optional[str] = None,
                 fit_on_subset: bool = False, fit_subset_size: int = 50000, chunk_size: int = 50000) -> pd.DataFrame:
    """Reduce embeddings to 2D using PCA (optional) + UMAP and save CSV.

    If df is None the function calls get_mysql_normalized_stats(limit=n_rows or UMAP_NUM_ROWS)
    Returns the DataFrame with added columns 'umap_2d_1' and 'umap_2d_2'.
    """
    import numpy as np
    try:
        from sklearn.decomposition import PCA
    except Exception:
        raise ImportError('scikit-learn is required: pip install scikit-learn')
    try:
        from umap import UMAP
    except Exception:
        raise ImportError('umap-learn is required: pip install umap-learn')

    if df is None:
        df, _ = get_mysql_normalized_stats(host=host, port=port, user=user, password=password, database=database, table=table, limit=n_rows or UMAP_NUM_ROWS)

    n_rows = n_rows or UMAP_NUM_ROWS
    stratified = UMAP_ROWS_STRATIFIED if stratified is None else stratified
    pca_dim = UMAP_PCA if pca_dim is None else pca_dim

    # prepare matrix with L2-normalization (default)
    df_sample, X = _prepare_umap_matrix(df, n_rows=n_rows, stratified=stratified, normalize_vectors=True)

    orig_dim = X.shape[1]
    if pca_dim and pca_dim > 0 and pca_dim < orig_dim:
        pca = PCA(n_components=min(pca_dim, orig_dim), random_state=UMAP_RANDOM_STATE)
        X = pca.fit_transform(X)

    reducer = UMAP(n_components=2, n_neighbors=UMAP_N_NEIGHBORS, min_dist=UMAP_MIN_DIST, metric=UMAP_METRIC, random_state=None, n_jobs=UMAP_N_JOBS, verbose=True)
    emb = reducer.fit_transform(X)

    df_sample['umap_2d_1'] = emb[:, 0]
    df_sample['umap_2d_2'] = emb[:, 1]

    out_csv = out_csv or UMAP_REDUCED_2D
    # drop large original vector and text columns when saving
    df_to_save = df_sample.drop(columns=['vector','vector_parsed','normalized_text'], errors='ignore')
    df_to_save.to_csv(out_csv, index=False)
    print(f"Saved 2D UMAP results to {out_csv} (n={len(df_sample)})")
    return df_sample

    # optimized path: fit on a subset then transform remaining in chunks
    if fit_on_subset and n_rows and n_rows > fit_subset_size:
        # build full list of valid rows up to n_rows but avoid creating full matrix at once
        if df is None:
            df, _ = get_mysql_normalized_stats(host=host, port=port, user=user, password=password, database=database, table=table, limit=n_rows or UMAP_NUM_ROWS)
        # valid vectors
        df_valid = df[df['vector_parsed'].apply(lambda x: isinstance(x, list) and len(x) > 0)].copy()
        if n_rows and len(df_valid) > n_rows:
            df_valid = _stratified_sample_df(df_valid, n_rows, label_col='source_emotion', min_per_class=UMAP_MIN_SAMPLES_PER_CLASS, random_state=UMAP_RANDOM_STATE)

        # choose fit subset
        fit_size = min(fit_subset_size, len(df_valid))
        if fit_size <= 0:
            raise ValueError('No valid vectors for UMAP fit')
        fit_df = df_valid.sample(n=fit_size, random_state=UMAP_RANDOM_STATE)
        # build X for fit
        X_fit = np.array(fit_df['vector_parsed'].tolist(), dtype=np.float32)
        # normalize
        try:
            from sklearn.preprocessing import normalize
            X_fit = normalize(X_fit, norm='l2', axis=1, copy=False)
        except Exception:
            norms = np.linalg.norm(X_fit, axis=1, keepdims=True)
            norms[norms == 0] = 1.0
            X_fit = X_fit / norms

        orig_dim = X_fit.shape[1]
        pca = None
        if pca_dim and pca_dim > 0 and pca_dim < orig_dim:
            pca = PCA(n_components=min(pca_dim, orig_dim), random_state=UMAP_RANDOM_STATE)
            X_fit = pca.fit_transform(X_fit)

        reducer = UMAP(n_components=2, n_neighbors=UMAP_N_NEIGHBORS, min_dist=UMAP_MIN_DIST, metric=UMAP_METRIC, random_state=None, n_jobs=UMAP_N_JOBS, verbose=True)
        # fit on subset
        try:
            emb_fit = reducer.fit_transform(X_fit)
        except Exception:
            # fallback to fit on full sample (less memory efficient)
            df_sample, X = _prepare_umap_matrix(df, n_rows=n_rows, stratified=stratified, normalize_vectors=True)
            orig_dim = X.shape[1]
            if pca_dim and pca_dim > 0 and pca_dim < orig_dim:
                pca = PCA(n_components=min(pca_dim, orig_dim), random_state=UMAP_RANDOM_STATE)
                X = pca.fit_transform(X)
            reducer = UMAP(n_components=2, n_neighbors=UMAP_N_NEIGHBORS, min_dist=UMAP_MIN_DIST, metric=UMAP_METRIC, random_state=None, n_jobs=UMAP_N_JOBS, verbose=True)
            emb = reducer.fit_transform(X)
            df_sample['umap_2d_1'] = emb[:, 0]
            df_sample['umap_2d_2'] = emb[:, 1]
            out_csv = out_csv or UMAP_REDUCED_2D
            df_to_save = df_sample.drop(columns=['vector','vector_parsed','normalized_text'], errors='ignore')
            df_to_save.to_csv(out_csv, index=False)
            print(f"Saved 2D UMAP results to {out_csv} (n={len(df_sample)})")
            return df_sample

        # collect results for fit subset
        fit_df = fit_df.reset_index(drop=True)
        fit_df['umap_2d_1'] = emb_fit[:, 0]
        fit_df['umap_2d_2'] = emb_fit[:, 1]

        # prepare rest indices
        rest_df = df_valid.drop(fit_df.index, errors='ignore')
        rest_parts = []
        # iterate in chunks
        for start in range(0, len(rest_df), chunk_size):
            chunk = rest_df.iloc[start:start+chunk_size]
            X_chunk = np.array(chunk['vector_parsed'].tolist(), dtype=np.float32)
            try:
                X_chunk = normalize(X_chunk, norm='l2', axis=1, copy=False)
            except Exception:
                norms = np.linalg.norm(X_chunk, axis=1, keepdims=True)
                norms[norms == 0] = 1.0
                X_chunk = X_chunk / norms
            if pca is not None:
                X_chunk = pca.transform(X_chunk)
            # transform
            try:
                emb_chunk = reducer.transform(X_chunk)
            except Exception:
                # if transform not available, fall back to fitting on combined data (rare)
                df_sample, X = _prepare_umap_matrix(df, n_rows=n_rows, stratified=stratified, normalize_vectors=True)
                if pca is not None:
                    X = pca.fit_transform(X)
                emb = reducer.fit_transform(X)
                df_sample['umap_2d_1'] = emb[:, 0]
                df_sample['umap_2d_2'] = emb[:, 1]
                out_csv = out_csv or UMAP_REDUCED_2D
                df_to_save = df_sample.drop(columns=['vector','vector_parsed','normalized_text'], errors='ignore')
                df_to_save.to_csv(out_csv, index=False)
                print(f"Saved 2D UMAP results to {out_csv} (n={len(df_sample)})")
                return df_sample
            chunk = chunk.reset_index(drop=True)
            chunk['umap_2d_1'] = emb_chunk[:, 0]
            chunk['umap_2d_2'] = emb_chunk[:, 1]
            rest_parts.append(chunk)

        # combine fit + rest
        df_result = pd.concat([fit_df] + rest_parts).reset_index(drop=True)
        out_csv = out_csv or UMAP_REDUCED_2D
        df_to_save = df_result.drop(columns=['vector','vector_parsed','normalized_text'], errors='ignore')
        df_to_save.to_csv(out_csv, index=False)
        print(f"Saved 2D UMAP results to {out_csv} (n={len(df_result)})")
        return df_result

    # default (small) path
    df_sample, X = _prepare_umap_matrix(df, n_rows=n_rows, stratified=stratified, normalize_vectors=True)

    orig_dim = X.shape[1]
    if pca_dim and pca_dim > 0 and pca_dim < orig_dim:
        pca = PCA(n_components=min(pca_dim, orig_dim), random_state=UMAP_RANDOM_STATE)
        X = pca.fit_transform(X)

    reducer = UMAP(n_components=2, n_neighbors=UMAP_N_NEIGHBORS, min_dist=UMAP_MIN_DIST, metric=UMAP_METRIC, random_state=None, n_jobs=UMAP_N_JOBS, verbose=True)
    emb = reducer.fit_transform(X)

    df_sample['umap_2d_1'] = emb[:, 0]
    df_sample['umap_2d_2'] = emb[:, 1]

    out_csv = out_csv or UMAP_REDUCED_2D
    # drop large original vector and text columns when saving
    df_to_save = df_sample.drop(columns=['vector','vector_parsed','normalized_text'], errors='ignore')
    df_to_save.to_csv(out_csv, index=False)
    print(f"Saved 2D UMAP results to {out_csv} (n={len(df_sample)})")
    return df_sample


def transform_3d(df: Optional[pd.DataFrame] = None,
                 host: str = '127.0.0.1', port: int = 3306, user: str = 'root', password: str = 'root', database: str = 'souls', table: str = 'normalized_data',
                 n_rows: Optional[int] = None, stratified: Optional[bool] = None,
                 pca_dim: Optional[int] = None,
                 out_csv: Optional[str] = None,
                 fit_on_subset: bool = False, fit_subset_size: int = 50000, chunk_size: int = 50000) -> pd.DataFrame:
    """Reduce embeddings to 3D using PCA (optional) + UMAP and save CSV.

    Returns the DataFrame with added columns 'umap_3d_1','umap_3d_2','umap_3d_3'.
    """
    import numpy as np
    try:
        from sklearn.decomposition import PCA
    except Exception:
        raise ImportError('scikit-learn is required: pip install scikit-learn')
    try:
        from umap import UMAP
    except Exception:
        raise ImportError('umap-learn is required: pip install umap-learn')

    if df is None:
        df, _ = get_mysql_normalized_stats(host=host, port=port, user=user, password=password, database=database, table=table, limit=n_rows or UMAP_NUM_ROWS)

    n_rows = n_rows or UMAP_NUM_ROWS
    stratified = UMAP_ROWS_STRATIFIED if stratified is None else stratified
    pca_dim = UMAP_PCA if pca_dim is None else pca_dim

    # prepare matrix with L2-normalization (default)
    df_sample, X = _prepare_umap_matrix(df, n_rows=n_rows, stratified=stratified, normalize_vectors=True)

    orig_dim = X.shape[1]
    if pca_dim and pca_dim > 0 and pca_dim < orig_dim:
        pca = PCA(n_components=min(pca_dim, orig_dim), random_state=UMAP_RANDOM_STATE)
        X = pca.fit_transform(X)

    reducer = UMAP(n_components=3, n_neighbors=UMAP_N_NEIGHBORS, min_dist=UMAP_MIN_DIST, metric=UMAP_METRIC, random_state=None, n_jobs=UMAP_N_JOBS, verbose=True)
    emb = reducer.fit_transform(X)

    df_sample['umap_3d_1'] = emb[:, 0]
    df_sample['umap_3d_2'] = emb[:, 1]
    df_sample['umap_3d_3'] = emb[:, 2]

    out_csv = out_csv or UMAP_REDUCED_3D
    # drop large original vector and text columns when saving
    df_to_save = df_sample.drop(columns=['vector','vector_parsed','normalized_text'], errors='ignore')
    df_to_save.to_csv(out_csv, index=False)
    print(f"Saved 3D UMAP results to {out_csv} (n={len(df_sample)})")
    return df_sample

    # optimized path: fit on a subset then transform remaining in chunks
    if fit_on_subset and n_rows and n_rows > fit_subset_size:
        if df is None:
            df, _ = get_mysql_normalized_stats(host=host, port=port, user=user, password=password, database=database, table=table, limit=n_rows or UMAP_NUM_ROWS)
        df_valid = df[df['vector_parsed'].apply(lambda x: isinstance(x, list) and len(x) > 0)].copy()
        if n_rows and len(df_valid) > n_rows:
            df_valid = _stratified_sample_df(df_valid, n_rows, label_col='source_emotion', min_per_class=UMAP_MIN_SAMPLES_PER_CLASS, random_state=UMAP_RANDOM_STATE)

        fit_size = min(fit_subset_size, len(df_valid))
        if fit_size <= 0:
            raise ValueError('No valid vectors for UMAP fit')
        fit_df = df_valid.sample(n=fit_size, random_state=UMAP_RANDOM_STATE)
        X_fit = np.array(fit_df['vector_parsed'].tolist(), dtype=np.float32)
        try:
            from sklearn.preprocessing import normalize
            X_fit = normalize(X_fit, norm='l2', axis=1, copy=False)
        except Exception:
            norms = np.linalg.norm(X_fit, axis=1, keepdims=True)
            norms[norms == 0] = 1.0
            X_fit = X_fit / norms

        orig_dim = X_fit.shape[1]
        pca = None
        if pca_dim and pca_dim > 0 and pca_dim < orig_dim:
            pca = PCA(n_components=min(pca_dim, orig_dim), random_state=UMAP_RANDOM_STATE)
            X_fit = pca.fit_transform(X_fit)

        reducer = UMAP(n_components=3, n_neighbors=UMAP_N_NEIGHBORS, min_dist=UMAP_MIN_DIST, metric=UMAP_METRIC, random_state=None, n_jobs=UMAP_N_JOBS, verbose=True)
        # fit on subset
        try:
            emb_fit = reducer.fit_transform(X_fit)
        except Exception:
            # fallback to fit on full sample (less memory efficient)
            df_sample, X = _prepare_umap_matrix(df, n_rows=n_rows, stratified=stratified, normalize_vectors=True)
            orig_dim = X.shape[1]
            if pca_dim and pca_dim > 0 and pca_dim < orig_dim:
                pca = PCA(n_components=min(pca_dim, orig_dim), random_state=UMAP_RANDOM_STATE)
                X = pca.fit_transform(X)
            reducer = UMAP(n_components=3, n_neighbors=UMAP_N_NEIGHBORS, min_dist=UMAP_MIN_DIST, metric=UMAP_METRIC, random_state=None, n_jobs=UMAP_N_JOBS, verbose=True)
            emb = reducer.fit_transform(X)
            df_sample['umap_3d_1'] = emb[:, 0]
            df_sample['umap_3d_2'] = emb[:, 1]
            df_sample['umap_3d_3'] = emb[:, 2]
            out_csv = out_csv or UMAP_REDUCED_3D
            df_to_save = df_sample.drop(columns=['vector','vector_parsed','normalized_text'], errors='ignore')
            df_to_save.to_csv(out_csv, index=False)
            print(f"Saved 3D UMAP results to {out_csv} (n={len(df_sample)})")
            return df_sample

        # collect results for fit subset
        fit_df = fit_df.reset_index(drop=True)
        fit_df['umap_3d_1'] = emb_fit[:, 0]
        fit_df['umap_3d_2'] = emb_fit[:, 1]
        fit_df['umap_3d_3'] = emb_fit[:, 2]

        # prepare rest indices
        rest_df = df_valid.drop(fit_df.index, errors='ignore')
        rest_parts = []
        # iterate in chunks
        for start in range(0, len(rest_df), chunk_size):
            chunk = rest_df.iloc[start:start+chunk_size]
            X_chunk = np.array(chunk['vector_parsed'].tolist(), dtype=np.float32)
            try:
                X_chunk = normalize(X_chunk, norm='l2', axis=1, copy=False)
            except Exception:
                norms = np.linalg.norm(X_chunk, axis=1, keepdims=True)
                norms[norms == 0] = 1.0
                X_chunk = X_chunk / norms
            if pca is not None:
                X_chunk = pca.transform(X_chunk)
            # transform
            try:
                emb_chunk = reducer.transform(X_chunk)
            except Exception:
                # if transform not available, fall back to fitting on combined data (rare)
                df_sample, X = _prepare_umap_matrix(df, n_rows=n_rows, stratified=stratified, normalize_vectors=True)
                if pca is not None:
                    X = pca.fit_transform(X)
                emb = reducer.fit_transform(X)
                df_sample['umap_3d_1'] = emb[:, 0]
                df_sample['umap_3d_2'] = emb[:, 1]
                df_sample['umap_3d_3'] = emb[:, 2]
                out_csv = out_csv or UMAP_REDUCED_3D
                df_to_save = df_sample.drop(columns=['vector','vector_parsed','normalized_text'], errors='ignore')
                df_to_save.to_csv(out_csv, index=False)
                print(f"Saved 3D UMAP results to {out_csv} (n={len(df_sample)})")
                return df_sample
            chunk = chunk.reset_index(drop=True)
            chunk['umap_3d_1'] = emb_chunk[:, 0]
            chunk['umap_3d_2'] = emb_chunk[:, 1]
            chunk['umap_3d_3'] = emb_chunk[:, 2]
            rest_parts.append(chunk)

        # combine fit + rest
        df_result = pd.concat([fit_df] + rest_parts).reset_index(drop=True)
        out_csv = out_csv or UMAP_REDUCED_3D
        df_to_save = df_result.drop(columns=['vector','vector_parsed','normalized_text'], errors='ignore')
        df_to_save.to_csv(out_csv, index=False)
        print(f"Saved 3D UMAP results to {out_csv} (n={len(df_result)})")
        return df_result

    # default (small) path
    df_sample, X = _prepare_umap_matrix(df, n_rows=n_rows, stratified=stratified, normalize_vectors=True)

    orig_dim = X.shape[1]
    if pca_dim and pca_dim > 0 and pca_dim < orig_dim:
        pca = PCA(n_components=min(pca_dim, orig_dim), random_state=UMAP_RANDOM_STATE)
        X = pca.fit_transform(X)

    reducer = UMAP(n_components=3, n_neighbors=UMAP_N_NEIGHBORS, min_dist=UMAP_MIN_DIST, metric=UMAP_METRIC, random_state=None, n_jobs=UMAP_N_JOBS, verbose=True)
    emb = reducer.fit_transform(X)

    df_sample['umap_3d_1'] = emb[:, 0]
    df_sample['umap_3d_2'] = emb[:, 1]
    df_sample['umap_3d_3'] = emb[:, 2]

    out_csv = out_csv or UMAP_REDUCED_3D
    # drop large original vector and text columns when saving
    df_to_save = df_sample.drop(columns=['vector','vector_parsed','normalized_text'], errors='ignore')
    df_to_save.to_csv(out_csv, index=False)
    print(f"Saved 3D UMAP results to {out_csv} (n={len(df_sample)})")
    return df_sample


def chart_2d_emotions(df: pd.DataFrame, out_path: str = 'umap_2d_emotions.png', sample_per_class: Optional[int] = 2000, point_size: int = 6, alpha: float = 0.6, figsize: Tuple[int, int] = (12, 9), scale_coords: Optional[str] = 'zscore', jitter_frac: float = 0.15) -> str:
    """Plot 2D UMAP points colored by grouped emotions and save a PNG.

    Groups: Positive, Negative, Neutral, Surprise, Other (default mapping provided).
    df must contain columns ['umap_2d_1','umap_2d_2','source_emotion'].
    scale_coords: None | 'minmax' | 'zscore' -> optional scaling of coordinates for plotting
    """
    import matplotlib.pyplot as plt
    import numpy as np
    import pandas as pd
    from matplotlib.patches import Patch

    required = ['umap_2d_1', 'umap_2d_2', 'source_emotion']
    for c in required:
        if c not in df.columns:
            raise ValueError(f"DataFrame must contain column: {c}")

    plot_df = df.copy()

    # Apply coordinate scaling by default for better spread
    if scale_coords is None:
        scale_coords = 'zscore'
    
    if scale_coords is not None:
        if scale_coords == 'minmax':
            for col in ['umap_2d_1', 'umap_2d_2']:
                v = plot_df[col].values
                vmin, vmax = np.nanmin(v), np.nanmax(v)
                if vmax > vmin:
                    # Scale to larger range for better separation
                    plot_df[col] = ((v - vmin) / (vmax - vmin) - 0.5) * 10
        elif scale_coords == 'zscore':
            for col in ['umap_2d_1', 'umap_2d_2']:
                v = plot_df[col].values
                mu, sd = np.nanmean(v), np.nanstd(v)
                if sd > 0:
                    # Apply z-score normalization with amplification for better spread
                    plot_df[col] = ((v - mu) / sd) * 2.5
        else:
            raise ValueError("scale_coords must be one of: None, 'minmax', 'zscore'")

    # downsample per original emotion label if requested
    if sample_per_class is not None and sample_per_class > 0:
        parts = []
        grp = plot_df.groupby('source_emotion')
        for label, part in grp:
            if len(part) > sample_per_class:
                parts.append(part.sample(n=sample_per_class, random_state=UMAP_RANDOM_STATE))
            else:
                parts.append(part)
        plot_df = pd.concat(parts).reset_index(drop=True)
    
    # apply larger jitter to increase point separation
    if jitter_frac and jitter_frac > 0:
        rng = np.random.RandomState(UMAP_RANDOM_STATE)
        xstd = float(plot_df['umap_2d_1'].std()) if 'umap_2d_1' in plot_df.columns else 0.0
        ystd = float(plot_df['umap_2d_2'].std()) if 'umap_2d_2' in plot_df.columns else 0.0
        if xstd > 0 or ystd > 0:
            plot_df['umap_2d_1_plot'] = plot_df['umap_2d_1'] + rng.normal(0, xstd * jitter_frac, size=len(plot_df))
            plot_df['umap_2d_2_plot'] = plot_df['umap_2d_2'] + rng.normal(0, ystd * jitter_frac, size=len(plot_df))
        else:
            plot_df['umap_2d_1_plot'] = plot_df['umap_2d_1']
            plot_df['umap_2d_2_plot'] = plot_df['umap_2d_2']

    # default manual mapping of labels -> groups
    # build mapping from the top-level lists
    label_to_group: Dict[str, str] = {}
    for lbl in VERY_NEGATIVE:
        label_to_group[lbl] = 'VERY_NEGATIVE'
    for lbl in NEGATIVE:
        label_to_group[lbl] = 'NEGATIVE'
    for lbl in NEUTRAL:
        label_to_group[lbl] = 'NEUTRAL'
    for lbl in POSITIVE:
        label_to_group[lbl] = 'POSITIVE'
    for lbl in VERY_POSITIVE:
        label_to_group[lbl] = 'VERY_POSITIVE'
    # treat 'surprise' as NEUTRAL by default (can be moved)
    label_to_group['surprise'] = 'NEUTRAL'

    # assign groups, unseen labels -> Other
    plot_df['emotion_group'] = plot_df['source_emotion'].map(label_to_group).fillna('NEUTRAL')

    # group colors
    group_colors = {
        'VERY_NEGATIVE': '#8b0000',  # dark red
        'NEGATIVE': '#d62728',       # red
        'NEUTRAL': '#7f7f7f',        # gray
        'POSITIVE': '#2ca02c',       # green
        'VERY_POSITIVE': '#006400'   # dark green
    }

    plt.figure(figsize=figsize)
    ax = plt.gca()

    # plot points colored by group (no per-emotion legend)
    for grp, color in group_colors.items():
        subset = plot_df[plot_df['emotion_group'] == grp]
        if subset.empty:
            continue
        xcol = 'umap_2d_1_plot' if 'umap_2d_1_plot' in subset.columns else 'umap_2d_1'
        ycol = 'umap_2d_2_plot' if 'umap_2d_2_plot' in subset.columns else 'umap_2d_2'
        ax.scatter(subset[xcol].values, subset[ycol].values,
                   s=point_size, c=color, label=None, alpha=alpha, linewidths=0)

    # build explicit group legend entries that list member emotions
    group_members: Dict[str, List[str]] = {g: [] for g in group_colors.keys()}
    for lbl in sorted(plot_df['source_emotion'].fillna('UNKNOWN').unique()):
        grp = label_to_group.get(lbl, 'NEUTRAL')
        if lbl not in group_members.get(grp, []):
            group_members.setdefault(grp, []).append(lbl)

    group_handles = []
    for g, color in group_colors.items():
        members = group_members.get(g, [])
        label_text = f"{g}: " + (', '.join(members) if members else '')
        # create patch with long label showing members
        group_handles.append(Patch(color=color, label=label_text))

    legend = ax.legend(handles=group_handles, loc='upper right', fontsize='small')
    if hasattr(legend, 'get_frame'):
        legend.get_frame().set_edgecolor('black')
        legend.get_frame().set_alpha(1.0)

    ax.set_xlabel('umap_2d_1')
    ax.set_ylabel('umap_2d_2')
    ax.set_title('UMAP 2D colored by emotion group (colors indicate group)')

    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Saved grouped 2D emotion chart to {out_path} (n_points={len(plot_df)})")
    return out_path


def chart_3d_emotions(df: pd.DataFrame, out_path: str = 'umap_3d_emotions.png', sample_per_class: Optional[int] = 2000, point_size: int = 6, alpha: float = 0.6, figsize: Tuple[int, int] = (12, 9), scale_coords: Optional[str] = 'zscore', jitter_frac: float = 0.15) -> str:
    """Plot 3D UMAP points colored by grouped emotions and save a PNG.

    Groups: Positive, Negative, Neutral, Surprise, Other (default mapping provided).
    df must contain columns ['umap_3d_1','umap_3d_2','umap_3d_3','source_emotion'].
    scale_coords: None | 'minmax' | 'zscore' -> optional scaling of coordinates for plotting
    """
    import matplotlib.pyplot as plt
    import numpy as np
    import pandas as pd
    from matplotlib.patches import Patch
    from mpl_toolkits.mplot3d import Axes3D  # noqa: F401

    required = ['umap_3d_1', 'umap_3d_2', 'umap_3d_3', 'source_emotion']
    for c in required:
        if c not in df.columns:
            raise ValueError(f"DataFrame must contain column: {c}")

    plot_df = df.copy()

    # Apply coordinate scaling by default for better spread
    if scale_coords is None:
        scale_coords = 'zscore'

    if scale_coords is not None:
        if scale_coords == 'minmax':
            for col in ['umap_3d_1', 'umap_3d_2', 'umap_3d_3']:
                v = plot_df[col].values
                vmin, vmax = np.nanmin(v), np.nanmax(v)
                if vmax > vmin:
                    # Scale to larger range for better separation
                    plot_df[col] = ((v - vmin) / (vmax - vmin) - 0.5) * 10
        elif scale_coords == 'zscore':
            for col in ['umap_3d_1', 'umap_3d_2', 'umap_3d_3']:
                v = plot_df[col].values
                mu, sd = np.nanmean(v), np.nanstd(v)
                if sd > 0:
                    # Apply z-score normalization with amplification for better spread
                    plot_df[col] = ((v - mu) / sd) * 2.5
        else:
            raise ValueError("scale_coords must be one of: None, 'minmax', 'zscore'")

    # downsample per original emotion label if requested
    if sample_per_class is not None and sample_per_class > 0:
        parts = []
        grp = plot_df.groupby('source_emotion')
        for label, part in grp:
            if len(part) > sample_per_class:
                parts.append(part.sample(n=sample_per_class, random_state=UMAP_RANDOM_STATE))
            else:
                parts.append(part)
        plot_df = pd.concat(parts).reset_index(drop=True)
    
    # apply larger jitter to increase point separation
    if jitter_frac and jitter_frac > 0:
        rng = np.random.RandomState(UMAP_RANDOM_STATE)
        xstd = float(plot_df['umap_3d_1'].std()) if 'umap_3d_1' in plot_df.columns else 0.0
        ystd = float(plot_df['umap_3d_2'].std()) if 'umap_3d_2' in plot_df.columns else 0.0
        zstd = float(plot_df['umap_3d_3'].std()) if 'umap_3d_3' in plot_df.columns else 0.0
        if xstd > 0 or ystd > 0 or zstd > 0:
            plot_df['umap_3d_1_plot'] = plot_df['umap_3d_1'] + rng.normal(0, xstd * jitter_frac, size=len(plot_df))
            plot_df['umap_3d_2_plot'] = plot_df['umap_3d_2'] + rng.normal(0, ystd * jitter_frac, size=len(plot_df))
            plot_df['umap_3d_3_plot'] = plot_df['umap_3d_3'] + rng.normal(0, zstd * jitter_frac, size=len(plot_df))
        else:
            plot_df['umap_3d_1_plot'] = plot_df['umap_3d_1']
            plot_df['umap_3d_2_plot'] = plot_df['umap_3d_2']
            plot_df['umap_3d_3_plot'] = plot_df['umap_3d_3']

    # default manual mapping of labels -> groups
    # build mapping from the top-level lists
    label_to_group: Dict[str, str] = {}
    for lbl in VERY_NEGATIVE:
        label_to_group[lbl] = 'VERY_NEGATIVE'
    for lbl in NEGATIVE:
        label_to_group[lbl] = 'NEGATIVE'
    for lbl in NEUTRAL:
        label_to_group[lbl] = 'NEUTRAL'
    for lbl in POSITIVE:
        label_to_group[lbl] = 'POSITIVE'
    for lbl in VERY_POSITIVE:
        label_to_group[lbl] = 'VERY_POSITIVE'
    # treat 'surprise' as NEUTRAL by default (can be moved)
    label_to_group['surprise'] = 'NEUTRAL'

    # assign groups, unseen labels -> Other
    plot_df['emotion_group'] = plot_df['source_emotion'].map(label_to_group).fillna('NEUTRAL')

    # group colors
    group_colors = {
        'VERY_NEGATIVE': '#8b0000',  # dark red
        'NEGATIVE': '#d62728',       # red
        'NEUTRAL': '#7f7f7f',        # gray
        'POSITIVE': '#2ca02c',       # green
        'VERY_POSITIVE': '#006400'   # dark green
    }

    fig = plt.figure(figsize=figsize)
    ax = fig.add_subplot(111, projection='3d')

    # plot points colored by group (no per-emotion legend)
    for grp, color in group_colors.items():
        subset = plot_df[plot_df['emotion_group'] == grp]
        if subset.empty:
            continue
        xcol = 'umap_3d_1_plot' if 'umap_3d_1_plot' in subset.columns else 'umap_3d_1'
        ycol = 'umap_3d_2_plot' if 'umap_3d_2_plot' in subset.columns else 'umap_3d_2'
        zcol = 'umap_3d_3_plot' if 'umap_3d_3_plot' in subset.columns else 'umap_3d_3'
        ax.scatter(subset[xcol].values, subset[ycol].values, subset[zcol].values,
                   s=point_size, c=color, label=None, alpha=alpha, linewidths=0)

    # build explicit group legend entries that list member emotions
    group_members: Dict[str, List[str]] = {g: [] for g in group_colors.keys()}
    for lbl in sorted(plot_df['source_emotion'].fillna('UNKNOWN').unique()):
        grp = label_to_group.get(lbl, 'NEUTRAL')
        if lbl not in group_members.get(grp, []):
            group_members.setdefault(grp, []).append(lbl)

    group_handles = []
    for g, color in group_colors.items():
        members = group_members.get(g, [])
        label_text = f"{g}: " + (', '.join(members) if members else '')
        # create patch with long label showing members
        group_handles.append(Patch(color=color, label=label_text))

    legend = ax.legend(handles=group_handles, loc='upper right', fontsize='small')
    if hasattr(legend, 'get_frame'):
        legend.get_frame().set_edgecolor('black')
        legend.get_frame().set_alpha(1.0)

    ax.set_xlabel('umap_3d_1')
    ax.set_ylabel('umap_3d_2')
    ax.set_zlabel('umap_3d_3')
    ax.set_title('UMAP 3D colored by emotion group (colors indicate group)')

    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Saved grouped 3D emotion chart to {out_path} (n_points={len(plot_df)})")
    return out_path


def chart_2d_found_emotions(df: pd.DataFrame, out_path: str = 'found_umap_2d_emotions.png', dist_csv: str = 'found_emotion_distribution_2d.csv', cluster_csv: str = 'found_emotion_clusters_2d.csv', k_clusters: int = 5, scale_coords: Optional[str] = None, jitter_frac: float = 0.02) -> str:
    """Find emotion groupings based on distribution across 4 quadrants (median split).

    - Computes median thresholds on umap_2d_1 and umap_2d_2.
    - For each emotion, computes percentage of points falling in each quadrant (Q1..Q4).
    - Runs agglomerative clustering on these 4-d distributions (k=k_clusters) to find suggested groups.
    - Saves distribution CSV and cluster assignment CSV, and writes a scatter PNG with points colored by discovered group.
    Returns out_path.
    """
    import numpy as np
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch
    try:
        from sklearn.cluster import AgglomerativeClustering
    except Exception:
        raise ImportError('scikit-learn is required for clustering: pip install scikit-learn')

    required = ['umap_2d_1', 'umap_2d_2', 'source_emotion']
    for c in required:
        if c not in df.columns:
            raise ValueError(f"DataFrame must contain column: {c}")

    plot_df = df.copy()
    plot_df['source_emotion'] = plot_df['source_emotion'].fillna('UNKNOWN')

    # optional coordinate scaling (affects quadrant thresholds if used)
    if scale_coords is not None:
        if scale_coords == 'minmax':
            for col in ['umap_2d_1', 'umap_2d_2']:
                v = plot_df[col].values
                vmin, vmax = np.nanmin(v), np.nanmax(v)
                if vmax > vmin:
                    plot_df[col] = (v - vmin) / (vmax - vmin)
        elif scale_coords == 'zscore':
            for col in ['umap_2d_1', 'umap_2d_2']:
                v = plot_df[col].values
                mu, sd = np.nanmean(v), np.nanstd(v)
                if sd > 0:
                    plot_df[col] = (v - mu) / sd
        else:
            raise ValueError("scale_coords must be one of: None, 'minmax', 'zscore'")

    # compute medians
    mx = np.nanmedian(plot_df['umap_2d_1'].values)
    my = np.nanmedian(plot_df['umap_2d_2'].values)

    # quadrant function
    def quadrant(row):
        x = row['umap_2d_1']
        y = row['umap_2d_2']
        if x >= mx and y >= my:
            return 0
        if x < mx and y >= my:
            return 1
        if x < mx and y < my:
            return 2
        return 3

    plot_df['_quad'] = plot_df.apply(quadrant, axis=1)

    # compute distribution per emotion
    grp = plot_df.groupby('source_emotion')
    rows = []
    for label, part in grp:
        counts = part['_quad'].value_counts().to_dict()
        total = len(part)
        pct = [counts.get(i, 0) / total for i in range(4)]
        rows.append({'emotion': label, 'count': total, 'q0': pct[0], 'q1': pct[1], 'q2': pct[2], 'q3': pct[3]})
    dist_df = pd.DataFrame(rows).sort_values('count', ascending=False).reset_index(drop=True)
    dist_df.to_csv(dist_csv, index=False)

    # clustering on the 4-d distributions
    X = dist_df[['q0', 'q1', 'q2', 'q3']].values
    model = AgglomerativeClustering(n_clusters=min(k_clusters, len(dist_df)), linkage='ward')
    labels = model.fit_predict(X)
    dist_df['cluster'] = labels

    # map emotion -> cluster
    cluster_map = dict(zip(dist_df['emotion'], dist_df['cluster']))

    # save cluster mapping
    dist_df.to_csv(dist_csv, index=False)
    pd.DataFrame([{'emotion': e, 'cluster': c} for e, c in cluster_map.items()]).to_csv(cluster_csv, index=False)

    # assign cluster to each point and plot scatter colored by cluster
    plot_df['found_group'] = plot_df['source_emotion'].map(cluster_map).fillna(-1).astype(int)

    # apply small reproducible jitter for plotting only (do not affect clustering/distributions)
    if jitter_frac and jitter_frac > 0:
        rng = np.random.RandomState(UMAP_RANDOM_STATE)
        xstd = float(plot_df['umap_2d_1'].std()) if 'umap_2d_1' in plot_df.columns else 0.0
        ystd = float(plot_df['umap_2d_2'].std()) if 'umap_2d_2' in plot_df.columns else 0.0
        if xstd > 0 or ystd > 0:
            plot_df['umap_2d_1_plot'] = plot_df['umap_2d_1'] + rng.normal(0, xstd * jitter_frac, size=len(plot_df))
            plot_df['umap_2d_2_plot'] = plot_df['umap_2d_2'] + rng.normal(0, ystd * jitter_frac, size=len(plot_df))
        else:
            plot_df['umap_2d_1_plot'] = plot_df['umap_2d_1']
            plot_df['umap_2d_2_plot'] = plot_df['umap_2d_2']

    k_used = int(dist_df['cluster'].nunique())
    cmap = plt.cm.get_cmap('tab20', max(1, k_used))
    colors = {c: cmap(c % cmap.N) for c in range(k_used)}

    plt.figure(figsize=(12,9))
    ax = plt.gca()
    for c in range(k_used):
        subset = plot_df[plot_df['found_group'] == c]
        if subset.empty:
            continue
        xcol = 'umap_2d_1_plot' if 'umap_2d_1_plot' in subset.columns else 'umap_2d_1'
        ycol = 'umap_2d_2_plot' if 'umap_2d_2_plot' in subset.columns else 'umap_2d_2'
        ax.scatter(subset[xcol].values, subset[ycol].values, s=6, c=[colors[c]], alpha=0.7, linewidths=0)

    # prepare legend entries listing members of each discovered cluster
    cluster_members = {c: [] for c in range(k_used)}
    for _, r in dist_df.iterrows():
        cluster_members[int(r['cluster'])].append(r['emotion'])

    handles = []
    for c in range(k_used):
        label_text = f"Group {c}: " + (', '.join(cluster_members[c][:50]))
        handles.append(Patch(color=colors[c], label=label_text))
    legend = ax.legend(handles=handles, loc='upper right', fontsize='small')
    if hasattr(legend, 'get_frame'):
        legend.get_frame().set_edgecolor('black')
        legend.get_frame().set_alpha(1.0)

    ax.set_xlabel('umap_2d_1')
    ax.set_ylabel('umap_2d_2')
    ax.set_title(f'UMAP 2D colored by discovered groups (k={k_used})')
    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches='tight')
    plt.close()

    print(f"Saved discovered 2D grouping chart to {out_path}; distribution saved to {dist_csv}; clusters saved to {cluster_csv}")
    return out_path


def chart_3d_found_emotions(df: pd.DataFrame, out_path: str = 'found_umap_3d_emotions.png', dist_csv: str = 'found_emotion_distribution_3d.csv', cluster_csv: str = 'found_emotion_clusters_3d.csv', k_clusters: int = 5, scale_coords: Optional[str] = None, sample_per_class: Optional[int] = None, point_size: int = 6, alpha: float = 0.6, figsize: Tuple[int, int] = (12, 9), jitter_frac: float = 0.02) -> str:
    """Find emotion groupings based on distribution across 8 octants (median split per axis).

    Saves distribution CSV and cluster mapping CSV, and a 3D scatter PNG colored by discovered groups.
    """
    import numpy as np
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch
    try:
        from sklearn.cluster import AgglomerativeClustering
    except Exception:
        raise ImportError('scikit-learn is required for clustering: pip install scikit-learn')
    from mpl_toolkits.mplot3d import Axes3D  # noqa: F401

    required = ['umap_3d_1', 'umap_3d_2', 'umap_3d_3', 'source_emotion']
    for c in required:
        if c not in df.columns:
            raise ValueError(f"DataFrame must contain column: {c}")

    plot_df = df.copy()
    plot_df['source_emotion'] = plot_df['source_emotion'].fillna('UNKNOWN')

    # optional coord scaling
    if scale_coords is not None:
        if scale_coords == 'minmax':
            for col in ['umap_3d_1', 'umap_3d_2', 'umap_3d_3']:
                v = plot_df[col].values
                vmin, vmax = np.nanmin(v), np.nanmax(v)
                if vmax > vmin:
                    plot_df[col] = (v - vmin) / (vmax - vmin)
        elif scale_coords == 'zscore':
            for col in ['umap_3d_1', 'umap_3d_2', 'umap_3d_3']:
                v = plot_df[col].values
                mu, sd = np.nanmean(v), np.nanstd(v)
                if sd > 0:
                    plot_df[col] = (v - mu) / sd
        else:
            raise ValueError("scale_coords must be one of: None, 'minmax', 'zscore'")

    # downsample per original emotion label if requested
    if sample_per_class is not None and sample_per_class > 0:
        parts = []
        grp = plot_df.groupby('source_emotion')
        for label, part in grp:
            if len(part) > sample_per_class:
                parts.append(part.sample(n=sample_per_class, random_state=UMAP_RANDOM_STATE))
            else:
                parts.append(part)
        plot_df = pd.concat(parts).reset_index(drop=True)
    
    # apply small reproducible jitter to reduce overplotting
    if jitter_frac and jitter_frac > 0:
        rng = np.random.RandomState(UMAP_RANDOM_STATE)
        xstd = float(plot_df['umap_3d_1'].std()) if 'umap_3d_1' in plot_df.columns else 0.0
        ystd = float(plot_df['umap_3d_2'].std()) if 'umap_3d_2' in plot_df.columns else 0.0
        zstd = float(plot_df['umap_3d_3'].std()) if 'umap_3d_3' in plot_df.columns else 0.0
        if xstd > 0 or ystd > 0 or zstd > 0:
            plot_df['umap_3d_1_plot'] = plot_df['umap_3d_1'] + rng.normal(0, xstd * jitter_frac, size=len(plot_df))
            plot_df['umap_3d_2_plot'] = plot_df['umap_3d_2'] + rng.normal(0, ystd * jitter_frac, size=len(plot_df))
            plot_df['umap_3d_3_plot'] = plot_df['umap_3d_3'] + rng.normal(0, zstd * jitter_frac, size=len(plot_df))
        else:
            plot_df['umap_3d_1_plot'] = plot_df['umap_3d_1']
            plot_df['umap_3d_2_plot'] = plot_df['umap_3d_2']
            plot_df['umap_3d_3_plot'] = plot_df['umap_3d_3']

    # build mapping from the top-level lists (reuse lists defined earlier)
    label_to_group: Dict[str, str] = {}
    for lbl in VERY_NEGATIVE:
        label_to_group[lbl] = 'VERY_NEGATIVE'
    for lbl in NEGATIVE:
        label_to_group[lbl] = 'NEGATIVE'
    for lbl in NEUTRAL:
        label_to_group[lbl] = 'NEUTRAL'
    for lbl in POSITIVE:
        label_to_group[lbl] = 'POSITIVE'
    for lbl in VERY_POSITIVE:
        label_to_group[lbl] = 'VERY_POSITIVE'
    label_to_group['surprise'] = 'NEUTRAL'

    plot_df['emotion_group'] = plot_df['source_emotion'].map(label_to_group).fillna('NEUTRAL')

    group_colors = {
        'VERY_NEGATIVE': '#8b0000',  # dark red
        'NEGATIVE': '#d62728',       # red
        'NEUTRAL': '#7f7f7f',        # gray
        'POSITIVE': '#2ca02c',       # green
        'VERY_POSITIVE': '#006400'   # dark green
    }

    fig = plt.figure(figsize=figsize)
    ax = fig.add_subplot(111, projection='3d')

    # plot points colored by group (no per-emotion legend)
    for grp, color in group_colors.items():
        subset = plot_df[plot_df['emotion_group'] == grp]
        if subset.empty:
            continue
        xcol = 'umap_3d_1_plot' if 'umap_3d_1_plot' in subset.columns else 'umap_3d_1'
        ycol = 'umap_3d_2_plot' if 'umap_3d_2_plot' in subset.columns else 'umap_3d_2'
        zcol = 'umap_3d_3_plot' if 'umap_3d_3_plot' in subset.columns else 'umap_3d_3'
        ax.scatter(subset[xcol].values, subset[ycol].values, subset[zcol].values,
                   s=point_size, c=color, label=None, alpha=alpha, linewidths=0)

    # build explicit group legend entries that list member emotions
    group_members: Dict[str, List[str]] = {g: [] for g in group_colors.keys()}
    for lbl in sorted(plot_df['source_emotion'].fillna('UNKNOWN').unique()):
        grp = label_to_group.get(lbl, 'NEUTRAL')
        if lbl not in group_members.get(grp, []):
            group_members.setdefault(grp, []).append(lbl)

    group_handles = []
    for g, color in group_colors.items():
        members = group_members.get(g, [])
        label_text = f"{g}: " + (', '.join(members) if members else '')
        # create patch with long label showing members
        group_handles.append(Patch(color=color, label=label_text))

    legend = ax.legend(handles=group_handles, loc='upper right', fontsize='small')
    if hasattr(legend, 'get_frame'):
        legend.get_frame().set_edgecolor('black')
        legend.get_frame().set_alpha(1.0)

    ax.set_xlabel('umap_3d_1')
    ax.set_ylabel('umap_3d_2')
    ax.set_zlabel('umap_3d_3')
    ax.set_title('UMAP 3D colored by emotion group (colors indicate group)')

    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Saved grouped 3D emotion chart to {out_path} (n_points={len(plot_df)})")
    return out_path


def chart_2d_found_emotions(df: pd.DataFrame, out_path: str = 'found_umap_2d_emotions.png', dist_csv: str = 'found_emotion_distribution_2d.csv', cluster_csv: str = 'found_emotion_clusters_2d.csv', k_clusters: int = 5, scale_coords: Optional[str] = None, jitter_frac: float = 0.02) -> str:
    """Find emotion groupings based on distribution across 4 quadrants (median split).

    - Computes median thresholds on umap_2d_1 and umap_2d_2.
    - For each emotion, computes percentage of points falling in each quadrant (Q1..Q4).
    - Runs agglomerative clustering on these 4-d distributions (k=k_clusters) to find suggested groups.
    - Saves distribution CSV and cluster assignment CSV, and writes a scatter PNG with points colored by discovered group.
    Returns out_path.
    """
    import numpy as np
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch
    try:
        from sklearn.cluster import AgglomerativeClustering
    except Exception:
        raise ImportError('scikit-learn is required for clustering: pip install scikit-learn')

    required = ['umap_2d_1', 'umap_2d_2', 'source_emotion']
    for c in required:
        if c not in df.columns:
            raise ValueError(f"DataFrame must contain column: {c}")

    plot_df = df.copy()
    plot_df['source_emotion'] = plot_df['source_emotion'].fillna('UNKNOWN')

    # optional coordinate scaling (affects quadrant thresholds if used)
    if scale_coords is not None:
        if scale_coords == 'minmax':
            for col in ['umap_2d_1', 'umap_2d_2']:
                v = plot_df[col].values
                vmin, vmax = np.nanmin(v), np.nanmax(v)
                if vmax > vmin:
                    plot_df[col] = (v - vmin) / (vmax - vmin)
        elif scale_coords == 'zscore':
            for col in ['umap_2d_1', 'umap_2d_2']:
                v = plot_df[col].values
                mu, sd = np.nanmean(v), np.nanstd(v)
                if sd > 0:
                    plot_df[col] = (v - mu) / sd
        else:
            raise ValueError("scale_coords must be one of: None, 'minmax', 'zscore'")

    # compute medians
    mx = np.nanmedian(plot_df['umap_2d_1'].values)
    my = np.nanmedian(plot_df['umap_2d_2'].values)

    # quadrant function
    def quadrant(row):
        x = row['umap_2d_1']
        y = row['umap_2d_2']
        if x >= mx and y >= my:
            return 0
        if x < mx and y >= my:
            return 1
        if x < mx and y < my:
            return 2
        return 3

    plot_df['_quad'] = plot_df.apply(quadrant, axis=1)

    # compute distribution per emotion
    grp = plot_df.groupby('source_emotion')
    rows = []
    for label, part in grp:
        counts = part['_quad'].value_counts().to_dict()
        total = len(part)
        pct = [counts.get(i, 0) / total for i in range(4)]
        rows.append({'emotion': label, 'count': total, 'q0': pct[0], 'q1': pct[1], 'q2': pct[2], 'q3': pct[3]})
    dist_df = pd.DataFrame(rows).sort_values('count', ascending=False).reset_index(drop=True)
    dist_df.to_csv(dist_csv, index=False)

    # clustering on the 4-d distributions
    X = dist_df[['q0', 'q1', 'q2', 'q3']].values
    model = AgglomerativeClustering(n_clusters=min(k_clusters, len(dist_df)), linkage='ward')
    labels = model.fit_predict(X)
    dist_df['cluster'] = labels

    # map emotion -> cluster
    cluster_map = dict(zip(dist_df['emotion'], dist_df['cluster']))

    # save cluster mapping
    dist_df.to_csv(dist_csv, index=False)
    pd.DataFrame([{'emotion': e, 'cluster': c} for e, c in cluster_map.items()]).to_csv(cluster_csv, index=False)

    # assign cluster to each point and plot scatter colored by cluster
    plot_df['found_group'] = plot_df['source_emotion'].map(cluster_map).fillna(-1).astype(int)

    # apply small reproducible jitter for plotting only (do not affect clustering/distributions)
    if jitter_frac and jitter_frac > 0:
        rng = np.random.RandomState(UMAP_RANDOM_STATE)
        xstd = float(plot_df['umap_2d_1'].std()) if 'umap_2d_1' in plot_df.columns else 0.0
        ystd = float(plot_df['umap_2d_2'].std()) if 'umap_2d_2' in plot_df.columns else 0.0
        if xstd > 0 or ystd > 0:
            plot_df['umap_2d_1_plot'] = plot_df['umap_2d_1'] + rng.normal(0, xstd * jitter_frac, size=len(plot_df))
            plot_df['umap_2d_2_plot'] = plot_df['umap_2d_2'] + rng.normal(0, ystd * jitter_frac, size=len(plot_df))
        else:
            plot_df['umap_2d_1_plot'] = plot_df['umap_2d_1']
            plot_df['umap_2d_2_plot'] = plot_df['umap_2d_2']

    k_used = int(dist_df['cluster'].nunique())
    cmap = plt.cm.get_cmap('tab20', max(1, k_used))
    colors = {c: cmap(c % cmap.N) for c in range(k_used)}

    plt.figure(figsize=(12,9))
    ax = plt.gca()
    for c in range(k_used):
        subset = plot_df[plot_df['found_group'] == c]
        if subset.empty:
            continue
        xcol = 'umap_2d_1_plot' if 'umap_2d_1_plot' in subset.columns else 'umap_2d_1'
        ycol = 'umap_2d_2_plot' if 'umap_2d_2_plot' in subset.columns else 'umap_2d_2'
        ax.scatter(subset[xcol].values, subset[ycol].values, s=6, c=[colors[c]], alpha=0.7, linewidths=0)

    # prepare legend entries listing members of each discovered cluster
    cluster_members = {c: [] for c in range(k_used)}
    for _, r in dist_df.iterrows():
        cluster_members[int(r['cluster'])].append(r['emotion'])

    handles = []
    for c in range(k_used):
        label_text = f"Group {c}: " + (', '.join(cluster_members[c][:50]))
        handles.append(Patch(color=colors[c], label=label_text))
    legend = ax.legend(handles=handles, loc='upper right', fontsize='small')
    if hasattr(legend, 'get_frame'):
        legend.get_frame().set_edgecolor('black')
        legend.get_frame().set_alpha(1.0)

    ax.set_xlabel('umap_2d_1')
    ax.set_ylabel('umap_2d_2')
    ax.set_title(f'UMAP 2D colored by discovered groups (k={k_used})')
    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches='tight')
    plt.close()

    print(f"Saved discovered 2D grouping chart to {out_path}; distribution saved to {dist_csv}; clusters saved to {cluster_csv}")
    return out_path


def chart_3d_found_emotions(df: pd.DataFrame, out_path: str = 'found_umap_3d_emotions.png', dist_csv: str = 'found_emotion_distribution_3d.csv', cluster_csv: str = 'found_emotion_clusters_3d.csv', k_clusters: int = 5, scale_coords: Optional[str] = None, sample_per_class: Optional[int] = None, point_size: int = 6, alpha: float = 0.6, figsize: Tuple[int, int] = (12, 9), jitter_frac: float = 0.02) -> str:
    """Find emotion groupings based on distribution across 8 octants (median split per axis).

    Saves distribution CSV and cluster mapping CSV, and a 3D scatter PNG colored by discovered groups.
    """
    import numpy as np
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch
    try:
        from sklearn.cluster import AgglomerativeClustering
    except Exception:
        raise ImportError('scikit-learn is required for clustering: pip install scikit-learn')
    from mpl_toolkits.mplot3d import Axes3D  # noqa: F401

    required = ['umap_3d_1', 'umap_3d_2', 'umap_3d_3', 'source_emotion']
    for c in required:
        if c not in df.columns:
            raise ValueError(f"DataFrame must contain column: {c}")

    plot_df = df.copy()
    plot_df['source_emotion'] = plot_df['source_emotion'].fillna('UNKNOWN')

    # optional coord scaling
    if scale_coords is not None:
        if scale_coords == 'minmax':
            for col in ['umap_3d_1', 'umap_3d_2', 'umap_3d_3']:
                v = plot_df[col].values
                vmin, vmax = np.nanmin(v), np.nanmax(v)
                if vmax > vmin:
                    plot_df[col] = (v - vmin) / (vmax - vmin)
        elif scale_coords == 'zscore':
            for col in ['umap_3d_1', 'umap_3d_2', 'umap_3d_3']:
                v = plot_df[col].values
                mu, sd = np.nanmean(v), np.nanstd(v)
                if sd > 0:
                    plot_df[col] = (v - mu) / sd
        else:
            raise ValueError("scale_coords must be one of: None, 'minmax', 'zscore'")

    # downsample per original emotion label if requested
    if sample_per_class is not None and sample_per_class > 0:
        parts = []
        grp = plot_df.groupby('source_emotion')
        for label, part in grp:
            if len(part) > sample_per_class:
                parts.append(part.sample(n=sample_per_class, random_state=UMAP_RANDOM_STATE))
            else:
                parts.append(part)
        plot_df = pd.concat(parts).reset_index(drop=True)
    
    # apply small reproducible jitter to reduce overplotting
    if jitter_frac and jitter_frac > 0:
        rng = np.random.RandomState(UMAP_RANDOM_STATE)
        xstd = float(plot_df['umap_3d_1'].std()) if 'umap_3d_1' in plot_df.columns else 0.0
        ystd = float(plot_df['umap_3d_2'].std()) if 'umap_3d_2' in plot_df.columns else 0.0
        zstd = float(plot_df['umap_3d_3'].std()) if 'umap_3d_3' in plot_df.columns else 0.0
        if xstd > 0 or ystd > 0 or zstd > 0:
            plot_df['umap_3d_1_plot'] = plot_df['umap_3d_1'] + rng.normal(0, xstd * jitter_frac, size=len(plot_df))
            plot_df['umap_3d_2_plot'] = plot_df['umap_3d_2'] + rng.normal(0, ystd * jitter_frac, size=len(plot_df))
            plot_df['umap_3d_3_plot'] = plot_df['umap_3d_3'] + rng.normal(0, zstd * jitter_frac, size=len(plot_df))
        else:
            plot_df['umap_3d_1_plot'] = plot_df['umap_3d_1']
            plot_df['umap_3d_2_plot'] = plot_df['umap_3d_2']
            plot_df['umap_3d_3_plot'] = plot_df['umap_3d_3']

    # default manual mapping of labels -> groups
    # build mapping from the top-level lists
    label_to_group: Dict[str, str] = {}
    for lbl in VERY_NEGATIVE:
        label_to_group[lbl] = 'VERY_NEGATIVE'
    for lbl in NEGATIVE:
        label_to_group[lbl] = 'NEGATIVE'
    for lbl in NEUTRAL:
        label_to_group[lbl] = 'NEUTRAL'
    for lbl in POSITIVE:
        label_to_group[lbl] = 'POSITIVE'
    for lbl in VERY_POSITIVE:
        label_to_group[lbl] = 'VERY_POSITIVE'
    # treat 'surprise' as NEUTRAL by default (can be moved)
    label_to_group['surprise'] = 'NEUTRAL'

    # assign groups, unseen labels -> Other
    plot_df['emotion_group'] = plot_df['source_emotion'].map(label_to_group).fillna('NEUTRAL')

    # group colors
    group_colors = {
        'VERY_NEGATIVE': '#8b0000',  # dark red
        'NEGATIVE': '#d62728',       # red
        'NEUTRAL': '#7f7f7f',        # gray
        'POSITIVE': '#2ca02c',       # green
        'VERY_POSITIVE': '#006400'   # dark green
    }

    fig = plt.figure(figsize=figsize)
    ax = fig.add_subplot(111, projection='3d')

    # plot points colored by group (no per-emotion legend)
    for grp, color in group_colors.items():
        subset = plot_df[plot_df['emotion_group'] == grp]
        if subset.empty:
            continue
        xcol = 'umap_3d_1_plot' if 'umap_3d_1_plot' in subset.columns else 'umap_3d_1'
        ycol = 'umap_3d_2_plot' if 'umap_3d_2_plot' in subset.columns else 'umap_3d_2'
        zcol = 'umap_3d_3_plot' if 'umap_3d_3_plot' in subset.columns else 'umap_3d_3'
        ax.scatter(subset[xcol].values, subset[ycol].values, subset[zcol].values,
                   s=point_size, c=color, label=None, alpha=alpha, linewidths=0)

    # build explicit group legend entries that list member emotions
    group_members: Dict[str, List[str]] = {g: [] for g in group_colors.keys()}
    for lbl in sorted(plot_df['source_emotion'].fillna('UNKNOWN').unique()):
        grp = label_to_group.get(lbl, 'NEUTRAL')
        if lbl not in group_members.get(grp, []):
            group_members.setdefault(grp, []).append(lbl)

    group_handles = []
    for g, color in group_colors.items():
        members = group_members.get(g, [])
        label_text = f"{g}: " + (', '.join(members) if members else '')
        # create patch with long label showing members
        group_handles.append(Patch(color=color, label=label_text))

    legend = ax.legend(handles=group_handles, loc='upper right', fontsize='small')
    if hasattr(legend, 'get_frame'):
        legend.get_frame().set_edgecolor('black')
        legend.get_frame().set_alpha(1.0)

    ax.set_xlabel('umap_3d_1')
    ax.set_ylabel('umap_3d_2')
    ax.set_zlabel('umap_3d_3')
    ax.set_title('UMAP 3D colored by emotion group (colors indicate group)')

    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Saved grouped 3D emotion chart to {out_path} (n_points={len(plot_df)})")
    return out_path


def chart_2d_by_emotion(df: pd.DataFrame, out_path: str = 'umap_2d_by_emotion.png', sample_per_class: Optional[int] = 2000, point_size: int = 6, alpha: float = 0.6, figsize: Tuple[int, int] = (12, 9), jitter_frac: float = 0.15) -> str:
    """Per-emotion 2D scatter: one color per source_emotion (sample per class).

    df must contain ['umap_2d_1','umap_2d_2','source_emotion'].
    """
    import matplotlib.pyplot as plt
    import numpy as np
    from matplotlib.patches import Patch

    required = ['umap_2d_1', 'umap_2d_2', 'source_emotion']
    for c in required:
        if c not in df.columns:
            raise ValueError(f"DataFrame must contain column: {c}")

    plot_df = df.copy()
    plot_df['source_emotion'] = plot_df['source_emotion'].fillna('UNKNOWN')

    # sample per class
    if sample_per_class is not None and sample_per_class > 0:
        parts = []
        grp = plot_df.groupby('source_emotion')
        for label, part in grp:
            if len(part) > sample_per_class:
                parts.append(part.sample(n=sample_per_class, random_state=UMAP_RANDOM_STATE))
            else:
                parts.append(part)
        plot_df = pd.concat(parts).reset_index(drop=True)

    # Apply z-score scaling for better spread
    for col in ['umap_2d_1', 'umap_2d_2']:
        v = plot_df[col].values
        mu, sd = np.nanmean(v), np.nanstd(v)
        if sd > 0:
            plot_df[col] = ((v - mu) / sd) * 2.5

    # increased jitter for better separation
    if jitter_frac and jitter_frac > 0:
        rng = np.random.RandomState(UMAP_RANDOM_STATE)
        xstd = float(plot_df['umap_2d_1'].std()) if 'umap_2d_1' in plot_df.columns else 0.0
        ystd = float(plot_df['umap_2d_2'].std()) if 'umap_2d_2' in plot_df.columns else 0.0
        if xstd > 0 or ystd > 0:
            plot_df['umap_2d_1_plot'] = plot_df['umap_2d_1'] + rng.normal(0, xstd * jitter_frac, size=len(plot_df))
            plot_df['umap_2d_2_plot'] = plot_df['umap_2d_2'] + rng.normal(0, ystd * jitter_frac, size=len(plot_df))
        else:
            plot_df['umap_2d_1_plot'] = plot_df['umap_2d_1']
            plot_df['umap_2d_2_plot'] = plot_df['umap_2d_2']

    # assign colors per emotion
    emotions = sorted(plot_df['source_emotion'].unique())
    n = max(1, len(emotions))
    cmap = plt.cm.get_cmap('tab20', n)
    color_map = {emotions[i]: cmap(i % cmap.N) for i in range(len(emotions))}

    plt.figure(figsize=figsize)
    ax = plt.gca()

    # plot each emotion
    for emo in emotions:
        subset = plot_df[plot_df['source_emotion'] == emo]
        if subset.empty:
            continue
        xcol = 'umap_2d_1_plot' if 'umap_2d_1_plot' in subset.columns else 'umap_2d_1'
        ycol = 'umap_2d_2_plot' if 'umap_2d_2_plot' in subset.columns else 'umap_2d_2'
        ax.scatter(subset[xcol].values, subset[ycol].values,
                   s=point_size, c=[color_map[emo]], label=None, alpha=alpha, linewidths=0)

    # legend (limit length)
    handles = []
    max_legend = 40
    for i, emo in enumerate(emotions[:max_legend]):
        handles.append(Patch(color=color_map[emo], label=emo))
    if handles:
        legend = ax.legend(handles=handles, loc='upper right', fontsize='small')
        if hasattr(legend, 'get_frame'):
            legend.get_frame().set_edgecolor('black')
            legend.get_frame().set_alpha(1.0)

    ax.set_xlabel('umap_2d_1')
    ax.set_ylabel('umap_2d_2')
    ax.set_title('UMAP 2D colored by source_emotion')

    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Saved per-emotion 2D chart to {out_path} (n_points={len(plot_df)}; n_emotions={len(emotions)})")
    return out_path


def chart_3d_by_emotion(df: pd.DataFrame, out_path: str = 'umap_3d_by_emotion.png', sample_per_class: Optional[int] = 2000, point_size: int = 6, alpha: float = 0.6, figsize: Tuple[int, int] = (12, 9), jitter_frac: float = 0.15) -> str:
    """Per-emotion 3D scatter: one color per source_emotion (sample per class).

    df must contain ['umap_3d_1','umap_3d_2','umap_3d_3','source_emotion'].
    """
    import matplotlib.pyplot as plt
    import numpy as np
    from matplotlib.patches import Patch

    required = ['umap_3d_1', 'umap_3d_2', 'umap_3d_3', 'source_emotion']
    for c in required:
        if c not in df.columns:
            raise ValueError(f"DataFrame must contain column: {c}")

    plot_df = df.copy()
    plot_df['source_emotion'] = plot_df['source_emotion'].fillna('UNKNOWN')

    # Apply z-score scaling for better spread
    for col in ['umap_3d_1', 'umap_3d_2', 'umap_3d_3']:
        v = plot_df[col].values
        mu, sd = np.nanmean(v), np.nanstd(v)
        if sd > 0:
            plot_df[col] = ((v - mu) / sd) * 2.5

    # sample per class
    if sample_per_class is not None and sample_per_class > 0:
        parts = []
        grp = plot_df.groupby('source_emotion')
        for label, part in grp:
            if len(part) > sample_per_class:
                parts.append(part.sample(n=sample_per_class, random_state=UMAP_RANDOM_STATE))
            else:
                parts.append(part)
        plot_df = pd.concat(parts).reset_index(drop=True)

    # increased jitter for better separation
    if jitter_frac and jitter_frac > 0:
        rng = np.random.RandomState(UMAP_RANDOM_STATE)
        xstd = float(plot_df['umap_3d_1'].std()) if 'umap_3d_1' in plot_df.columns else 0.0
        ystd = float(plot_df['umap_3d_2'].std()) if 'umap_3d_2' in plot_df.columns else 0.0
        zstd = float(plot_df['umap_3d_3'].std()) if 'umap_3d_3' in plot_df.columns else 0.0
        if xstd > 0 or ystd > 0 or zstd > 0:
            plot_df['umap_3d_1_plot'] = plot_df['umap_3d_1'] + rng.normal(0, xstd * jitter_frac, size=len(plot_df))
            plot_df['umap_3d_2_plot'] = plot_df['umap_3d_2'] + rng.normal(0, ystd * jitter_frac, size=len(plot_df))
            plot_df['umap_3d_3_plot'] = plot_df['umap_3d_3'] + rng.normal(0, zstd * jitter_frac, size=len(plot_df))
        else:
            plot_df['umap_3d_1_plot'] = plot_df['umap_3d_1']
            plot_df['umap_3d_2_plot'] = plot_df['umap_3d_2']
            plot_df['umap_3d_3_plot'] = plot_df['umap_3d_3']

    # assign colors per emotion
    emotions = sorted(plot_df['source_emotion'].unique())
    n = max(1, len(emotions))
    cmap = plt.cm.get_cmap('tab20', n)
    color_map = {emotions[i]: cmap(i % cmap.N) for i in range(len(emotions))}

    fig = plt.figure(figsize=figsize)
    ax = fig.add_subplot(111, projection='3d')

    # plot each emotion
    for emo in emotions:
        subset = plot_df[plot_df['source_emotion'] == emo]
        if subset.empty:
            continue
        xcol = 'umap_3d_1_plot' if 'umap_3d_1_plot' in subset.columns else 'umap_3d_1'
        ycol = 'umap_3d_2_plot' if 'umap_3d_2_plot' in subset.columns else 'umap_3d_2'
        zcol = 'umap_3d_3_plot' if 'umap_3d_3_plot' in subset.columns else 'umap_3d_3'
        ax.scatter(subset[xcol].values, subset[ycol].values, subset[zcol].values,
                   s=point_size, c=[color_map[emo]], label=None, alpha=alpha, linewidths=0)

    # legend (limit length)
    handles = []
    max_legend = 40
    for i, emo in enumerate(emotions[:max_legend]):
        handles.append(Patch(color=color_map[emo], label=emo))
    if handles:
        legend = ax.legend(handles=handles, loc='upper right', fontsize='small')
        if hasattr(legend, 'get_frame'):
            legend.get_frame().set_edgecolor('black')
            legend.get_frame().set_alpha(1.0)

    ax.set_xlabel('umap_3d_1')
    ax.set_ylabel('umap_3d_2')
    ax.set_zlabel('umap_3d_3')
    ax.set_title('UMAP 3D colored by source_emotion')

    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Saved per-emotion 3D chart to {out_path} (n_points={len(plot_df)}; n_emotions={len(emotions)})")
    return out_path