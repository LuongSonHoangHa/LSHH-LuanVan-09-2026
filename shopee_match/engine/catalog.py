"""SQLite-backed local product catalog store and 1-to-N matching engine."""

from __future__ import annotations

import csv
import io
import sqlite3
import time
import uuid
import zipfile
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, Iterator, List, Optional, Sequence, Tuple

import numpy as np
from PIL import Image

from shopee_match.config import IMAGE_JPEG_QUALITY, IMAGE_SHORT_SIDE
from shopee_match.engine.retrieval import fuse_weighted_concat, l2_normalize

DATASET_CHOICES: Dict[str, Dict[str, Any]] = {
    "test_vi": {
        "label": "Vietnamese Test Split — test_vi (505 items, 119 groups)",
        "csvs": ("test_vi.csv",),
        "limit": None,
    },
    "test_vi_100": {
        "label": "Quick Vietnamese Sample — first 100 items of test_vi (fast on CPU)",
        "csvs": ("test_vi.csv",),
        "limit": 100,
    },
    "test_en": {
        "label": "English Test Split — test_en (1,705 items, 566 groups)",
        "csvs": ("test_en.csv",),
        "limit": None,
    },
    "test_both": {
        "label": "Combined Test Splits — test_vi + test_en (2,210 items, 685 groups)",
        "csvs": ("test_vi.csv", "test_en.csv"),
        "limit": None,
    },
}


@dataclass(frozen=True)
class CatalogProduct:
    """One product record stored in the local SQLite catalog."""

    id: int
    posting_id: str
    title: str
    label_group: str
    image_kind: str  # "zip" | "file"
    image_ref: str
    created_at: str


@dataclass(frozen=True)
class CatalogMatch:
    """One candidate match returned by 1-to-N catalog search."""

    product: CatalogProduct
    cosine: float
    is_match: bool
    margin: float


@dataclass(frozen=True)
class CatalogSearchResult:
    """Result of matching a new product against the SQLite catalog."""

    model_key: str
    tau: float
    matched: bool
    assigned_group: str
    best_cosine: Optional[float]
    top_matches: List[CatalogMatch]
    group_members: List[CatalogProduct]
    search_ms: float
    total_indexed: int


@dataclass(frozen=True)
class CatalogStats:
    """High-level counters for the local SQLite catalog."""

    total_products: int
    total_groups: int
    indexed_for_model: int
    seed_dataset: str
    db_path: Path


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")


def _resize_for_storage(image: Image.Image, short_side: int = IMAGE_SHORT_SIDE) -> Image.Image:
    rgb = image.convert("RGB")
    w, h = rgb.size
    min_dim = min(w, h)
    if min_dim > short_side and short_side > 0:
        scale = short_side / float(min_dim)
        resample = getattr(Image, "Resampling", Image).LANCZOS
        rgb = rgb.resize((max(1, int(round(w * scale))), max(1, int(round(h * scale)))), resample)
    return rgb


def _row_to_product(row: sqlite3.Row) -> CatalogProduct:
    return CatalogProduct(
        id=int(row["id"]),
        posting_id=str(row["posting_id"]),
        title=str(row["title"]),
        label_group=str(row["label_group"]),
        image_kind=str(row["image_kind"]),
        image_ref=str(row["image_ref"]),
        created_at=str(row["created_at"]),
    )


class SQLiteCatalogStore:
    """Self-contained SQLite catalog storing product metadata and float32 vector embeddings."""

    def __init__(self, catalog_dir: Path):
        self.catalog_dir = Path(catalog_dir)
        self.uploads_dir = self.catalog_dir / "uploads"
        self.db_path = self.catalog_dir / "catalog.db"
        self.catalog_dir.mkdir(parents=True, exist_ok=True)
        self.uploads_dir.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(str(self.db_path), timeout=30.0)
        conn.row_factory = sqlite3.Row
        try:
            conn.execute("PRAGMA foreign_keys = ON;")
            conn.execute("PRAGMA journal_mode = WAL;")
            with conn:
                yield conn
        finally:
            conn.close()

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS meta (
                    key TEXT PRIMARY KEY,
                    value TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS products (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    posting_id TEXT UNIQUE NOT NULL,
                    title TEXT NOT NULL,
                    label_group TEXT NOT NULL,
                    image_kind TEXT NOT NULL,
                    image_ref TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );

                CREATE INDEX IF NOT EXISTS idx_products_group
                    ON products(label_group);

                CREATE TABLE IF NOT EXISTS product_embeddings (
                    product_id INTEGER NOT NULL,
                    model_key TEXT NOT NULL,
                    dim INTEGER NOT NULL,
                    vector BLOB NOT NULL,
                    PRIMARY KEY (product_id, model_key),
                    FOREIGN KEY (product_id) REFERENCES products(id) ON DELETE CASCADE
                );

                CREATE INDEX IF NOT EXISTS idx_embeddings_model
                    ON product_embeddings(model_key);
                """
            )
            # Migrate legacy databases that still contain removed columns (source / is_user_added)
            cols = {str(r["name"]) for r in conn.execute("PRAGMA table_info(products)").fetchall()}
            for legacy_col in ("source", "is_user_added"):
                if legacy_col in cols:
                    conn.execute(f"ALTER TABLE products DROP COLUMN {legacy_col}")

    def get_meta(self, key: str, default: str = "") -> str:
        with self._connect() as conn:
            row = conn.execute("SELECT value FROM meta WHERE key = ?", (key,)).fetchone()
            return str(row["value"]) if row is not None else default

    def set_meta(self, key: str, value: str) -> None:
        with self._connect() as conn:
            conn.execute(
                "INSERT INTO meta(key, value) VALUES(?, ?) ON CONFLICT(key) DO UPDATE SET value = excluded.value",
                (key, str(value)),
            )

    def get_stats(self, model_key: Optional[str] = None) -> CatalogStats:
        with self._connect() as conn:
            total = int(conn.execute("SELECT COUNT(*) FROM products").fetchone()[0])
            groups = int(conn.execute("SELECT COUNT(DISTINCT label_group) FROM products").fetchone()[0])
            indexed = 0
            if model_key:
                indexed = int(
                    conn.execute(
                        "SELECT COUNT(*) FROM product_embeddings WHERE model_key = ?",
                        (model_key,),
                    ).fetchone()[0]
                )
            seed_row = conn.execute("SELECT value FROM meta WHERE key = 'seed_dataset'").fetchone()
            seed_dataset = str(seed_row["value"]) if seed_row is not None else "none"
        return CatalogStats(
            total_products=total,
            total_groups=groups,
            indexed_for_model=indexed,
            seed_dataset=seed_dataset,
            db_path=self.db_path,
        )

    def is_initialized(self) -> bool:
        return self.get_stats().total_products > 0

    def clear_all(self) -> None:
        """Remove all products, embeddings, and user-uploaded image files."""
        with self._connect() as conn:
            conn.execute("DELETE FROM product_embeddings")
            conn.execute("DELETE FROM products")
            conn.execute("DELETE FROM meta")
        for fp in self.uploads_dir.glob("*"):
            if fp.is_file():
                try:
                    fp.unlink()
                except OSError:
                    pass

    def seed_from_splits(
        self,
        splits_dir: Path,
        images_zip: Path,
        dataset_choice: str = "test_vi",
        limit: Optional[int] = None,
    ) -> int:
        """Reset and populate SQLite catalog from prepared split CSVs."""
        if dataset_choice not in DATASET_CHOICES:
            raise ValueError(f"Unknown dataset_choice '{dataset_choice}'. Choose from {list(DATASET_CHOICES)}")
        cfg = DATASET_CHOICES[dataset_choice]
        effective_limit = limit if limit is not None else cfg["limit"]

        if not images_zip.is_file():
            raise FileNotFoundError(f"Missing images archive: {images_zip}")

        with zipfile.ZipFile(images_zip, "r") as zf:
            members = set(zf.namelist())

        rows_to_insert: List[Tuple[str, str, str, str, str, str]] = []
        now = _utc_now_iso()
        seen_postings: set[str] = set()

        for csv_name in cfg["csvs"]:
            csv_path = splits_dir / csv_name
            if not csv_path.is_file():
                raise FileNotFoundError(f"Missing split CSV: {csv_path}")
            with open(csv_path, encoding="utf-8-sig", newline="") as f:
                for row in csv.DictReader(f):
                    member = row.get("zip_member", "")
                    pid = str(row.get("posting_id", "")).strip()
                    if not pid or pid in seen_postings or member not in members:
                        continue
                    seen_postings.add(pid)
                    rows_to_insert.append(
                        (
                            pid,
                            str(row.get("title", "")).strip(),
                            str(row.get("label_group", "")).strip(),
                            "zip",
                            member,
                            now,
                        )
                    )
                    if effective_limit is not None and len(rows_to_insert) >= effective_limit:
                        break
            if effective_limit is not None and len(rows_to_insert) >= effective_limit:
                break

        self.clear_all()
        with self._connect() as conn:
            conn.executemany(
                """
                INSERT INTO products(
                    posting_id, title, label_group, image_kind, image_ref, created_at
                ) VALUES (?, ?, ?, ?, ?, ?)
                """,
                rows_to_insert,
            )
            conn.execute(
                "INSERT INTO meta(key, value) VALUES('seed_dataset', ?) ON CONFLICT(key) DO UPDATE SET value = excluded.value",
                (dataset_choice,),
            )
            conn.execute(
                "INSERT INTO meta(key, value) VALUES('seeded_at', ?) ON CONFLICT(key) DO UPDATE SET value = excluded.value",
                (now,),
            )
        return len(rows_to_insert)

    def delete_product(self, product_id: int) -> bool:
        """Delete a single product by integer ID."""
        with self._connect() as conn:
            row = conn.execute(
                "SELECT image_kind, image_ref FROM products WHERE id = ?",
                (int(product_id),),
            ).fetchone()
            if row is None:
                return False
            conn.execute("DELETE FROM products WHERE id = ?", (int(product_id),))
        if row["image_kind"] == "file":
            img_path = self.uploads_dir / str(row["image_ref"])
            if img_path.is_file():
                try:
                    img_path.unlink()
                except OSError:
                    pass
        return True

    def delete_products(self, product_ids: Sequence[int]) -> int:
        """Delete multiple products by integer IDs and return how many were removed."""
        deleted = 0
        for pid in product_ids:
            if self.delete_product(int(pid)):
                deleted += 1
        return deleted

    def list_products(
        self,
        limit: int = 200,
        label_group: Optional[str] = None,
        search_text: Optional[str] = None,
    ) -> List[CatalogProduct]:
        clauses: List[str] = []
        params: List[Any] = []
        if label_group:
            clauses.append("label_group = ?")
            params.append(label_group.strip())
        if search_text:
            clauses.append("(LOWER(title) LIKE ? OR LOWER(label_group) LIKE ? OR LOWER(posting_id) LIKE ?)")
            pat = f"%{search_text.strip().lower()}%"
            params.extend([pat, pat, pat])

        where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        sql = f"SELECT * FROM products {where_sql} ORDER BY id DESC LIMIT ?"
        params.append(int(limit))
        with self._connect() as conn:
            rows = conn.execute(sql, params).fetchall()
        return [_row_to_product(r) for r in rows]

    def get_group_members(self, label_group: str) -> List[CatalogProduct]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM products WHERE label_group = ? ORDER BY id ASC",
                (str(label_group),),
            ).fetchall()
        return [_row_to_product(r) for r in rows]

    def get_missing_embedding_products(self, model_key: str) -> List[CatalogProduct]:
        """Return products that do not yet have a stored embedding for `model_key`."""
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT p.*
                FROM products p
                LEFT JOIN product_embeddings e
                    ON p.id = e.product_id AND e.model_key = ?
                WHERE e.product_id IS NULL
                ORDER BY p.id ASC
                """,
                (model_key,),
            ).fetchall()
        return [_row_to_product(r) for r in rows]

    def upsert_embeddings(self, model_key: str, product_ids: Sequence[int], vectors: np.ndarray) -> None:
        """Store L2-normalized float32 embeddings as BLOBs inside SQLite."""
        vecs = np.asarray(vectors, dtype=np.float32)
        if vecs.ndim == 1:
            vecs = vecs[None, :]
        if len(product_ids) != len(vecs):
            raise ValueError(f"Mismatched lengths: {len(product_ids)} ids vs {len(vecs)} vectors.")
        if len(product_ids) == 0:
            return
        vecs = l2_normalize(vecs)
        dim = int(vecs.shape[1])
        payload = [
            (int(pid), model_key, dim, sqlite3.Binary(vecs[i].astype(np.float32).tobytes()))
            for i, pid in enumerate(product_ids)
        ]
        with self._connect() as conn:
            conn.executemany(
                """
                INSERT INTO product_embeddings(product_id, model_key, dim, vector)
                VALUES (?, ?, ?, ?)
                ON CONFLICT(product_id, model_key) DO UPDATE SET
                    dim = excluded.dim,
                    vector = excluded.vector
                """,
                payload,
            )

    def load_embeddings(self, model_key: str) -> Tuple[List[CatalogProduct], np.ndarray]:
        """Load all indexed products and their L2-normalized embedding matrix for `model_key`."""
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT p.*, e.dim, e.vector
                FROM products p
                INNER JOIN product_embeddings e
                    ON p.id = e.product_id AND e.model_key = ?
                ORDER BY p.id ASC
                """,
                (model_key,),
            ).fetchall()
        if not rows:
            return [], np.zeros((0, 0), dtype=np.float32)

        products: List[CatalogProduct] = []
        vecs: List[np.ndarray] = []
        for r in rows:
            products.append(_row_to_product(r))
            arr = np.frombuffer(r["vector"], dtype=np.float32)
            vecs.append(arr)
        mat = np.vstack(vecs).astype(np.float32)
        return products, mat

    def load_embeddings_by_ids(self, model_key: str, product_ids: Sequence[int]) -> Dict[int, np.ndarray]:
        """Fetch stored embeddings for a specific set of product IDs."""
        if not product_ids:
            return {}
        out: Dict[int, np.ndarray] = {}
        ids_list = [int(pid) for pid in product_ids]
        chunk_size = 500
        with self._connect() as conn:
            for start in range(0, len(ids_list), chunk_size):
                chunk = ids_list[start : start + chunk_size]
                placeholders = ",".join("?" for _ in chunk)
                rows = conn.execute(
                    f"SELECT product_id, vector FROM product_embeddings WHERE model_key = ? AND product_id IN ({placeholders})",
                    [model_key, *chunk],
                ).fetchall()
                for r in rows:
                    out[int(r["product_id"])] = np.frombuffer(r["vector"], dtype=np.float32).copy()
        return out

    def next_new_group_id(self) -> str:
        """Generate the next sequential NEW_GRP_XXXX label_group ID."""
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT DISTINCT label_group FROM products WHERE label_group LIKE 'NEW_GRP_%'"
            ).fetchall()
        max_num = 0
        for r in rows:
            suffix = str(r["label_group"]).replace("NEW_GRP_", "", 1)
            if suffix.isdigit():
                max_num = max(max_num, int(suffix))
        return f"NEW_GRP_{max_num + 1:04d}"

    def add_uploaded_product(
        self,
        title: str,
        image: Image.Image,
        label_group: str,
        embeddings_by_model: Dict[str, np.ndarray],
    ) -> CatalogProduct:
        """Save a user-uploaded product image + metadata + embeddings into SQLite."""
        clean_title = str(title).strip()
        if not clean_title:
            raise ValueError("Product title cannot be empty.")

        posting_id = f"user_{uuid.uuid4().hex[:10]}"
        filename = f"{posting_id}.jpg"
        out_path = self.uploads_dir / filename
        resized = _resize_for_storage(image)
        resized.save(out_path, format="JPEG", quality=IMAGE_JPEG_QUALITY)

        now = _utc_now_iso()
        with self._connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO products(
                    posting_id, title, label_group, image_kind, image_ref, created_at
                ) VALUES (?, ?, ?, ?, ?, ?)
                """,
                (posting_id, clean_title, str(label_group).strip(), "file", filename, now),
            )
            new_id = int(cur.lastrowid)

        for model_key, vec in embeddings_by_model.items():
            self.upsert_embeddings(model_key, [new_id], np.asarray(vec, dtype=np.float32))

        return CatalogProduct(
            id=new_id,
            posting_id=posting_id,
            title=clean_title,
            label_group=str(label_group).strip(),
            image_kind="file",
            image_ref=filename,
            created_at=now,
        )

    def load_product_image(self, product: CatalogProduct, images_zip: Path) -> Optional[Image.Image]:
        """Load a product's PIL RGB image from uploads/ or images.zip."""
        raw = self.load_product_image_bytes(product, images_zip)
        if raw is None:
            return None
        with Image.open(io.BytesIO(raw)) as im:
            return im.convert("RGB")

    def load_product_image_bytes(self, product: CatalogProduct, images_zip: Path) -> Optional[bytes]:
        """Read raw image bytes for display or model encoding."""
        if product.image_kind == "file":
            fp = self.uploads_dir / product.image_ref
            if fp.is_file():
                return fp.read_bytes()
            return None
        if product.image_kind == "zip" and images_zip.is_file():
            try:
                with zipfile.ZipFile(images_zip, "r") as zf:
                    return zf.read(product.image_ref)
            except (OSError, KeyError, zipfile.BadZipFile):
                return None
        return None

    def search(
        self,
        query_vector: np.ndarray,
        model_key: str,
        tau: float,
        top_k: int = 5,
    ) -> CatalogSearchResult:
        """Compare one L2-normalized query vector against all indexed products in SQLite."""
        t0 = time.perf_counter()
        products, emb_mat = self.load_embeddings(model_key)
        if not products or emb_mat.size == 0:
            new_gid = self.next_new_group_id()
            return CatalogSearchResult(
                model_key=model_key,
                tau=float(tau),
                matched=False,
                assigned_group=new_gid,
                best_cosine=None,
                top_matches=[],
                group_members=[],
                search_ms=(time.perf_counter() - t0) * 1000.0,
                total_indexed=0,
            )

        q = l2_normalize(np.asarray(query_vector, dtype=np.float32).reshape(1, -1))[0]
        if emb_mat.shape[1] != q.shape[0]:
            raise ValueError(
                f"Dimension mismatch for '{model_key}': catalog has {emb_mat.shape[1]}, query has {q.shape[0]}."
            )

        scores = emb_mat @ q
        k_eff = min(max(1, int(top_k)), len(products))
        if k_eff < len(products):
            part = np.argpartition(-scores, kth=k_eff - 1)[:k_eff]
            top_indices = part[np.argsort(-scores[part])]
        else:
            top_indices = np.argsort(-scores)

        top_matches: List[CatalogMatch] = []
        for idx in top_indices:
            sc = float(scores[int(idx)])
            top_matches.append(
                CatalogMatch(
                    product=products[int(idx)],
                    cosine=sc,
                    is_match=bool(sc >= tau),
                    margin=float(sc - tau),
                )
            )

        best_score = top_matches[0].cosine
        if best_score >= tau:
            matched = True
            assigned_group = top_matches[0].product.label_group
            group_members = self.get_group_members(assigned_group)
        else:
            matched = False
            assigned_group = self.next_new_group_id()
            group_members = []

        return CatalogSearchResult(
            model_key=model_key,
            tau=float(tau),
            matched=matched,
            assigned_group=assigned_group,
            best_cosine=best_score,
            top_matches=top_matches,
            group_members=group_members,
            search_ms=(time.perf_counter() - t0) * 1000.0,
            total_indexed=len(products),
        )


def index_missing_products(
    engine: Any,
    store: SQLiteCatalogStore,
    model_key: str,
    images_zip: Path,
    batch_size: int = 32,
    progress_cb: Optional[Callable[[int, int, str], None]] = None,
) -> int:
    """Encode and store SQLite embeddings for any catalog products not yet indexed for `model_key`."""
    missing = store.get_missing_embedding_products(model_key)
    if not missing:
        return 0

    total = len(missing)

    # Fast path for M3 (late_fusion) and M4 (early_concat) if M1 + M2 are already indexed in SQLite
    if model_key in ("late_fusion", "early_concat"):
        missing_ids = [p.id for p in missing]
        txt_map = store.load_embeddings_by_ids("e5_large", missing_ids)
        img_map = store.load_embeddings_by_ids("nfnet_f0", missing_ids)
        if len(txt_map) == total and len(img_map) == total:
            if progress_cb is not None:
                progress_cb(0, total, f"Reusing cached E5 + NFNet vectors in SQLite for {model_key}...")
            img_mat = np.vstack([img_map[pid] for pid in missing_ids]).astype(np.float32)
            txt_mat = np.vstack([txt_map[pid] for pid in missing_ids]).astype(np.float32)
            if model_key == "late_fusion":
                alpha = float(engine.eval_params["late_fusion"].get("alpha", 0.40))
                fused = fuse_weighted_concat(img_mat, txt_mat, alpha=alpha)
            else:
                fused = engine.encode_early_concat_from_base(img_mat, txt_mat)
            store.upsert_embeddings(model_key, missing_ids, fused)
            if progress_cb is not None:
                progress_cb(total, total, f"Indexed {total} products for {model_key}.")
            return total

    # Batch encode using the inference engine (also caches dependency towers in SQLite)
    need_images = model_key != "e5_large"
    zf = zipfile.ZipFile(images_zip, "r") if (need_images and images_zip.is_file()) else None
    processed = 0
    try:
        for start in range(0, total, batch_size):
            chunk = missing[start : start + batch_size]
            ids = [p.id for p in chunk]
            titles = [p.title for p in chunk]
            images: List[Image.Image] = []
            if need_images:
                for p in chunk:
                    if p.image_kind == "file":
                        with Image.open(store.uploads_dir / p.image_ref) as im:
                            images.append(im.convert("RGB"))
                    else:
                        assert zf is not None, f"images.zip not found at {images_zip}"
                        raw = zf.read(p.image_ref)
                        with Image.open(io.BytesIO(raw)) as im:
                            images.append(im.convert("RGB"))
            else:
                # Dummy placeholder not touched by text-only E5 encoder
                images = [Image.new("RGB", (8, 8)) for _ in chunk]

            emb_dict = engine.encode_items(images=images, titles=titles, model_key=model_key)
            for k, mat in emb_dict.items():
                store.upsert_embeddings(k, ids, mat)

            processed += len(chunk)
            if progress_cb is not None:
                progress_cb(processed, total, f"Encoding {model_key}: {processed}/{total} products...")
    finally:
        if zf is not None:
            zf.close()

    return processed
