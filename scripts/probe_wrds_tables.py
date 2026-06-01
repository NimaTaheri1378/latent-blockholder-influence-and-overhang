from __future__ import annotations

from lbi.wrds_io import raw_sql, wrds_connection


def main() -> None:
    conn = wrds_connection()
    try:
        libs = conn.list_libraries()
        print("libraries_with_block_or_sec")
        print([lib for lib in libs if "block" in lib.lower() or "13" in lib.lower() or "sec" in lib.lower()][:200])
        for lib in ["block", "blockholders", "sec", "audit", "wrdssec", "tr_13f"]:
            try:
                tables = conn.list_tables(library=lib)
                print(f"{lib}: {[t for t in tables if 'block' in t.lower() or '13' in t.lower()][:100]}")
            except Exception as exc:
                print(f"{lib}: ERR {exc}")
        exact = raw_sql(
            conn,
            """
            select table_schema, table_name
            from information_schema.tables
            where lower(table_name) = 'block_all'
            order by table_schema, table_name
            """,
        )
        print("exact_block_all")
        print(exact.to_string(index=False))
        candidates = raw_sql(
            conn,
            """
            select table_schema, table_name
            from information_schema.tables
            where position('block' in lower(table_name)) > 0
               or position('13d' in lower(table_name)) > 0
               or position('13g' in lower(table_name)) > 0
            order by table_schema, table_name
            limit 200
            """,
        )
        print("candidate_tables")
        print(candidates.to_string(index=False))
    finally:
        try:
            conn.close()
        except Exception:
            pass


if __name__ == "__main__":
    main()

