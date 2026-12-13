#!/usr/bin/env python3
"""报告一次 wiki 构建的覆盖与质量指标（只读，不改数据）。

用法：python3 scripts/wiki-quality-report.py <wiki目录>
指标：
- 词条数 / 正文总字数 / 平均页长
- 空壳页、复读残留页、超短页
- 双链总数与悬空双链率（指向不存在的 slug）
- sources 路径污染（含本地绝对路径 / 分区名拼接）
- frontmatter 是否残留 source_chunks（新实现应为 0）
- wiki.db FTS 词条数、source_chunks 映射行数与切片引用总数
"""
import sys, os, re, json, sqlite3, base64
from pathlib import Path


def frontmatter(text):
    lines = text.split("\n")
    if not lines or lines[0].strip() != "---":
        return [], text
    for i in range(1, len(lines)):
        if lines[i].strip() in ("---", "..."):
            return lines[1:i], "\n".join(lines[i + 1:])
    return [], text


def main():
    if len(sys.argv) < 2:
        print("用法: wiki-quality-report.py <wiki目录>", file=sys.stderr)
        sys.exit(2)
    wiki = Path(sys.argv[1])
    pages_dir = wiki / "pages"
    md_files = sorted(pages_dir.glob("*.md")) if pages_dir.exists() else []
    meta = {"_index.md", "SKILL.md", "escalations.md"}
    entries = [p for p in md_files if p.name not in meta]

    slugs = {p.stem for p in md_files}
    total_chars = 0
    shells = 0
    short = 0
    loops = 0
    sc_residual = 0
    src_polluted = 0
    wikilinks = 0
    dangling = 0
    tagless = 0
    no_source = 0
    bodies = []
    for p in entries:
        text = p.read_text(encoding="utf-8")
        fm, body = frontmatter(text)
        body = body.strip()
        total_chars += len(body)
        bodies.append((p.stem, len(body)))
        if len(body) < 80:
            shells += 1
        elif len(body) < 200:
            short += 1
        # 复读：任一行重复 >=8 次
        ls = [l.strip() for l in body.split("\n") if len(l.strip()) >= 8]
        if ls:
            from collections import Counter
            if Counter(ls).most_common(1)[0][1] >= 8:
                loops += 1
        for line in fm:
            if line.startswith("source_chunks:"):
                sc_residual += 1
            if line.startswith("sources:"):
                if "/Users/" in line or "\\\\" in line or "//" in line:
                    src_polluted += 1
                if line.strip() in ("sources:", "sources: []") or "[]" in line:
                    no_source += 1
            if line.startswith("tags:"):
                v = line[len("tags:"):].strip()
                if v in ("", "[]"):
                    tagless += 1
        for m in re.finditer(r"\[\[([^\[\]\n]+?)\]\]", body):
            wikilinks += 1
            target = m.group(1).split("|")[0].replace(" ", "")
            if target and target not in slugs:
                dangling += 1

    db = wiki / "wiki.db"
    fts_pages = -1
    map_rows = -1
    ref_total = -1
    if db.exists():
        con = sqlite3.connect(str(db))
        try:
            fts_pages = con.execute("SELECT count(*) FROM wiki").fetchone()[0]
        except Exception:
            pass
        try:
            map_rows = con.execute("SELECT count(*) FROM wiki_source_chunks").fetchone()[0]
            ref_total = sum(len(json.loads(r[0])) for r in
                            con.execute("SELECT refs FROM wiki_source_chunks"))
        except Exception:
            pass
        con.close()

    out = {
        "wiki_dir": str(wiki),
        "entries": len(entries),
        "meta_pages": len(md_files) - len(entries),
        "body_chars_total": total_chars,
        "body_chars_avg": round(total_chars / len(entries)) if entries else 0,
        "shell_pages_lt80": shells,
        "short_pages_80_200": short,
        "loop_residual_pages": loops,
        "wikilinks": wikilinks,
        "dangling_wikilinks": dangling,
        "dangling_rate": round(dangling / wikilinks, 3) if wikilinks else 0,
        "tagless_pages": tagless,
        "no_source_pages": no_source,
        "sources_path_polluted_pages": src_polluted,
        "md_source_chunks_residual_pages": sc_residual,
        "fts_pages": fts_pages,
        "db_source_chunk_rows": map_rows,
        "db_source_chunk_refs": ref_total,
        "smallest_pages": sorted(bodies, key=lambda x: x[1])[:5],
    }
    print(json.dumps(out, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
