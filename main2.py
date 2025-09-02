import os
import argparse
import numpy as np
import pandas as pd
from utils2 import get_mysql_normalized_stats, transform_2d, transform_3d, UMAP_REDUCED_2D, UMAP_REDUCED_3D, UMAP_RANDOM_STATE


SHOW_STATISTICS = False
REDUCE_2D = True
REDUCE_3D = True
PLOT_2D = True
PLOT_3D = True
SAMPLE = 500000
LARGE_SAMPLE_THRESHOLD = 500000

def main():
    parser = argparse.ArgumentParser(description='Load normalized_data from MySQL and export embeddings.')
    parser.add_argument('--host', default='127.0.0.1')
    parser.add_argument('--port', type=int, default=3306)
    parser.add_argument('--user', default='root')
    parser.add_argument('--password', default='root')
    parser.add_argument('--database', default='souls')
    parser.add_argument('--table', default='normalized_data')
    parser.add_argument('--limit', type=int, default=None)
    parser.add_argument('--out', type=str, default=None, help='Optional .npy output path for embeddings')
    args = parser.parse_args()

    if SHOW_STATISTICS:

        df, stats = get_mysql_normalized_stats(host=args.host, port=args.port, user=args.user, password=args.password, database=args.database, table=args.table, limit=args.limit)

        print('\nStats:')
        for k, v in stats.items():
            print(f'  {k}: {v}')

        # collect embeddings
        vectors = df['vector_parsed'].tolist()
        # filter none
        vecs = [v for v in vectors if isinstance(v, list) and v]
        if vecs:
            arr = np.array(vecs, dtype=float)
            print(f'Embeddings shape: {arr.shape}')
            if args.out:
                np.save(args.out, arr)
                print(f'Wrote embeddings to {args.out}')
        else:
            print('No embeddings found to export.')


    # load data once if we need to run UMAP reductions
    if REDUCE_2D or REDUCE_3D:
        cache_path = f"{args.table}_cache.pkl"
        if os.path.exists(cache_path):
            print(f'Loading cached DataFrame from {cache_path}...')
            import pickle
            with open(cache_path, 'rb') as f:
                df, stats = pickle.load(f)
        else:
            print('Loading data for UMAP reductions from DB...')
            df, stats = get_mysql_normalized_stats(host=args.host, port=args.port, user=args.user, password=args.password, database=args.database, table=args.table, limit=args.limit)
            try:
                import pickle
                with open(cache_path, 'wb') as f:
                    pickle.dump((df, stats), f)
                print(f'Saved DataFrame cache to {cache_path}')
            except Exception as e:
                print(f'Warning: failed to write cache: {e}')
        # ensure output folder for this sample exists
        os.makedirs(str(SAMPLE), exist_ok=True)
        # decide whether to use fit-on-subset optimized flow
        use_fit_subset = SAMPLE >= LARGE_SAMPLE_THRESHOLD
        fit_subset_size = 50000
        chunk_size = 50000
        if REDUCE_2D:
            print('Starting 2D reduction...')
            transform_2d(df=df, n_rows=SAMPLE, out_csv=f"{SAMPLE}/UMAP_REDUCED_2D.csv", fit_on_subset=use_fit_subset, fit_subset_size=fit_subset_size, chunk_size=chunk_size)

        if REDUCE_3D:
            print('Starting 3D reduction...')
            transform_3d(df=df, n_rows=SAMPLE, out_csv=f"{SAMPLE}/UMAP_REDUCED_3D.csv", fit_on_subset=use_fit_subset, fit_subset_size=fit_subset_size, chunk_size=chunk_size)

    # After reductions, optionally create plots (controlled by PLOT_2D / PLOT_3D)
    if PLOT_2D:
        csv_path = UMAP_REDUCED_2D
        sample_csv = f"{SAMPLE}/UMAP_REDUCED_2D.csv"
        if os.path.exists(sample_csv):
            csv_path = sample_csv
        elif not os.path.exists(csv_path) and os.path.exists(sample_csv):
            csv_path = sample_csv
        if os.path.exists(csv_path):
            print(f'Loading reduced CSV {csv_path} and creating chart...')
            df2 = pd.read_csv(csv_path)
            try:
                import utils2 as u2
                chart_2d_emotions = u2.chart_2d_emotions
                chart_2d_found_emotions = u2.chart_2d_found_emotions
                chart_2d_by_emotion = getattr(u2, 'chart_2d_by_emotion', None)
                # ensure sample folder exists for outputs
                os.makedirs(str(SAMPLE), exist_ok=True)
                # pass SAMPLE to per-class sampling for the emotion chart
                chart_2d_emotions(df2, out_path=f'{SAMPLE}/umap_2d_emotions.png', sample_per_class=SAMPLE)
                # prepare a global sample for the discovered-emotion analysis (limit total points to SAMPLE)
                df_plot = df2.copy()
                try:
                    if len(df_plot) > SAMPLE:
                        # global downsample while capping points per original emotion to preserve rare classes
                        per_class_cap = 2000
                        parts = []
                        sampled_idx = []
                        grp = df_plot.groupby('source_emotion')
                        for label, part in grp:
                            if len(part) > per_class_cap:
                                s = part.sample(n=per_class_cap, random_state=UMAP_RANDOM_STATE)
                            else:
                                s = part
                            parts.append(s)
                            sampled_idx.extend(s.index.tolist())
                        capped = pd.concat(parts)
                        # if capped still exceeds SAMPLE, randomly trim; if under SAMPLE, fill from remaining
                        if len(capped) > SAMPLE:
                            df_plot = capped.sample(n=SAMPLE, random_state=UMAP_RANDOM_STATE).reset_index(drop=True)
                        else:
                            remaining = df_plot.drop(index=sampled_idx, errors='ignore')
                            need = SAMPLE - len(capped)
                            if need > 0 and len(remaining) > 0:
                                extra = remaining.sample(n=min(need, len(remaining)), random_state=UMAP_RANDOM_STATE)
                                df_plot = pd.concat([capped, extra]).reset_index(drop=True)
                            else:
                                df_plot = capped.reset_index(drop=True)
                except Exception:
                    pass
                try:
                    chart_2d_found_emotions(
                        df_plot,
                        out_path=f'{SAMPLE}/found_umap_2d_emotions.png',
                        dist_csv=f'{SAMPLE}/found_emotion_distribution_2d.csv',
                        cluster_csv=f'{SAMPLE}/found_emotion_clusters_2d.csv'
                    )
                except Exception as e:
                    print(f'Failed to create found-emotion chart: {e}')
                # also produce per-emotion plot (one color per emotion) with reasonable per-class sampling
                try:
                    if chart_2d_by_emotion:
                        chart_2d_by_emotion(df_plot, out_path=f'{SAMPLE}/umap_2d_by_emotion_sampled.png', sample_per_class=2000)
                    else:
                        print('chart_2d_by_emotion not available in utils2; skipping per-emotion 2D chart')
                except Exception as e:
                    print(f'Failed to create per-emotion 2D chart: {e}')
            except Exception as e:
                print(f'Failed to create chart: {e}')
        else:
            print('Reduced CSV not found; skipping chart creation.')
    # 3D plotting (similar to 2D)
    if PLOT_3D:
        csv3 = UMAP_REDUCED_3D
        sample_csv3 = f"{SAMPLE}/UMAP_REDUCED_3D.csv"
        if os.path.exists(sample_csv3):
            csv3 = sample_csv3
        if os.path.exists(csv3):
            print(f'Loading reduced 3D CSV {csv3} and creating 3D charts...')
            df3 = pd.read_csv(csv3)
            try:
                import utils2 as u2
                chart_3d_emotions = u2.chart_3d_emotions
                chart_3d_found_emotions = u2.chart_3d_found_emotions
                chart_3d_by_emotion = getattr(u2, 'chart_3d_by_emotion', None)
                os.makedirs(str(SAMPLE), exist_ok=True)
                # per-class sampling for 3D grouped chart
                chart_3d_emotions(df3, out_path=f'{SAMPLE}/umap_3d_emotions.png', sample_per_class=SAMPLE)
                # global downsample for discovered grouping
                df3_plot = df3.copy()
                try:
                    if len(df3_plot) > SAMPLE:
                        per_class_cap = 2000
                        parts = []
                        sampled_idx = []
                        grp = df3_plot.groupby('source_emotion')
                        for label, part in grp:
                            if len(part) > per_class_cap:
                                s = part.sample(n=per_class_cap, random_state=UMAP_RANDOM_STATE)
                            else:
                                s = part
                            parts.append(s)
                            sampled_idx.extend(s.index.tolist())
                        capped = pd.concat(parts)
                        if len(capped) > SAMPLE:
                            df3_plot = capped.sample(n=SAMPLE, random_state=UMAP_RANDOM_STATE).reset_index(drop=True)
                        else:
                            remaining = df3_plot.drop(index=sampled_idx, errors='ignore')
                            need = SAMPLE - len(capped)
                            if need > 0 and len(remaining) > 0:
                                extra = remaining.sample(n=min(need, len(remaining)), random_state=UMAP_RANDOM_STATE)
                                df3_plot = pd.concat([capped, extra]).reset_index(drop=True)
                            else:
                                df3_plot = capped.reset_index(drop=True)
                except Exception:
                    pass
                try:
                    chart_3d_found_emotions(
                        df3_plot,
                        out_path=f'{SAMPLE}/found_umap_3d_emotions.png',
                        dist_csv=f'{SAMPLE}/found_emotion_distribution_3d.csv',
                        cluster_csv=f'{SAMPLE}/found_emotion_clusters_3d.csv'
                    )
                except Exception as e:
                    print(f'Failed to create found-emotion 3D chart: {e}')
                # also produce per-emotion 3D plot
                try:
                    if chart_3d_by_emotion:
                        chart_3d_by_emotion(df3_plot, out_path=f'{SAMPLE}/umap_3d_by_emotion_sampled.png', sample_per_class=2000)
                    else:
                        print('chart_3d_by_emotion not available in utils2; skipping per-emotion 3D chart')
                except Exception as e:
                    print(f'Failed to create per-emotion 3D chart: {e}')
            except Exception as e:
                print(f'Failed to create 3D chart: {e}')
        else:
            print('Reduced 3D CSV not found; skipping 3D chart creation.')
    
if __name__ == "__main__":
    main()