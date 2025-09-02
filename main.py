import os
import argparse
from utils import inspect_sqlite_db, get_emotion_stats, create_normalized_table, normalize, add_vectors_to_normalized_table, transfer_sqlite_to_mysql


REBUILD_DATABASE = False

def main():
    parser = argparse.ArgumentParser(description="Inspect a SQLite database and show table heads.")
    default_db = os.path.join(os.path.dirname(__file__), "soul_emotions.db")
    parser.add_argument("--db", type=str, default=default_db, help="Path to sqlite database (default: soul_emotions.db next to main.py)")
    parser.add_argument("-n", "--rows", type=int, default=5, help="Number of rows to show per table")
    args = parser.parse_args()

    try:
        tables = inspect_sqlite_db(args.db, n=args.rows)
        print(f"\nFinished inspecting database. {len(tables)} tables found.")

        stats = get_emotion_stats(args.db, table="soul_emotions", column="source_emotion")
        out_path = os.path.join(os.path.dirname(__file__), "statistics_1.txt")
        with open(out_path, "w", encoding="utf-8") as fh:
            fh.write(stats.to_string(index=False))
        print(f"Wrote emotion statistics to: {out_path}")

        # create normalized_data table
        if REBUILD_DATABASE:
            print("Creating normalized_data table (this will drop/recreate if exists)...")
            rows_written = create_normalized_table(args.db, normalize_fn=normalize, source_table="soul_emotions", dest_table="normalized_data", overwrite=True)
            print(f"normalized_data created with {rows_written} rows.")

            # add vectors
            print("Embedding normalized texts and storing vectors...")
            updated = add_vectors_to_normalized_table(args.db)
            print(f"Added vectors to {updated} rows in normalized_data.")
        
        # Move to mysql data
        print("Transferring SQLite tables to MySQL database 'souls' at 127.0.0.1")
        transfer_results = transfer_sqlite_to_mysql(args.db)
        print(f"Transfer results: {transfer_results}")

    except Exception as err:
        print(f"Error inspecting database: {err}")


if __name__ == "__main__":
    main()