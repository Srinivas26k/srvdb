"""SrvDB Python example: create, add, search, save, reopen and delete.

Run after ``maturin develop`` (or ``pip install srvdb``)::

    python examples/python_demo.py
"""

import json
import os
import random
import tempfile

import srvdb

DIM = 384


def vec():
    return [random.random() - 0.5 for _ in range(DIM)]


def main():
    print(f"SrvDB {srvdb.__version__}")

    # Work in a temporary directory, removed at the end, so the demo never
    # touches a database you already have.
    with tempfile.TemporaryDirectory() as tmp:
        run(os.path.join(tmp, "demo_db"), os.path.join(tmp, "sq8_db"))


def run(demo_path, sq8_path):
    # A new database; its settings are fixed here and recorded on disk.
    with srvdb.create(demo_path, DIM, "hnsw", m=16) as db:
        ids = ["doc1", "doc2", "doc3"]
        embeddings = [vec() for _ in ids]
        metadatas = [json.dumps({"title": f"Document {i}"}) for i in range(1, 4)]
        db.upsert(ids, embeddings, metadatas)
        print(f"{db.count()} vectors in {db}")
        for doc_id, score in db.search(embeddings[0], k=3):
            print(f"  {doc_id:6s} {score:.4f} {db.get(doc_id)}")
        db.delete(["doc2"])
    # The with block saved and closed the database.

    db = srvdb.open(demo_path)  # settings are read from disk
    print(f"Reopened: {db.count()} vectors, ids {sorted(db.get_all_ids())}")
    db.close()

    # SQ8 stores one byte per value; train it on a sample you choose.
    sample = [vec() for _ in range(200)]
    with srvdb.create(sq8_path, DIM, "sq8", training=sample) as sq:
        sq.upsert(["sq1"], [sample[0]], ['{"info": "quantized"}'])
        print(f"SQ8 database: {sq}")

    # srvdb.delete(path) removes a database directory you no longer need.
    srvdb.delete(demo_path)
    print("Deleted the demo database.")


if __name__ == "__main__":
    main()
